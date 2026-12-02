"""Kitten TTS 2 small models (KittenML), mirrored one language per repository.

Upstream keeps a whole family in one repository: one ONNX graph per language, the voice packs of each language in
an NPZ archive, and a config.json covering every language. A mirror here holds one language of one size:

- `model.onnx`: the upstream int8 graph, copied unchanged.
- `voices/<id>.bin`: one voice pack, raw little-endian float32, row-major `[510, 256]` (one style row per input
  length), so the Java side needs no NPZ reader.
- `config.json`: the phoneme vocabulary, the voices, the sample rate and the framing and post-processing constants
  of upstream's inference code (`kittenml.kittentts2_tiny.model`, kittenml 0.9.9).

The English front end (text normalization, misaki lexicon, CMUdict, BART G2P) is not part of this repository.
"""

import json
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

from exporter.base import FileMapping, MirroredModel, ModelCard
from exporter.registry import register

_CODE = "https://github.com/KittenML/KittenTTS"

# Constants of kittenml 0.9.9, kittenml/kittentts2_tiny/model.py and frontend/__init__.py.
_SAMPLE_RATE = 24000
_PREFIX = [0]
_SUFFIX = [10, 0]          # END_TOKEN (the id of "…") and the pad token
_MAX_PHONEMES = 350        # MAX_PHON: phoneme characters per chunk
_SAMPLES_PER_FRAME = 600   # waveform samples per `durations` frame (measured; upstream derives it)
_GAP_SECONDS = 0.15
_FADE_MAX_SAMPLES = 120    # ~5 ms at 24 kHz
_FADE_DIVISOR = 8          # fade length = min(120, len(chunk) // 8)
_SENTENCE_SPLIT = r"(?<=[.!?…।])\s+|(?<=[。！？])"   # SENT_MULTI: where over-long text is cut into chunks


class KittenTts2(MirroredModel):
    """One size and language of Kitten TTS 2 (nano, pico, mini)."""

    source_type = "hf"

    def __init__(self, size: str, lang: str, language_name: str, revision: str) -> None:
        self.size = size
        self.lang = lang
        self.name = f"kitten-tts-2-{size}-{lang}"
        self.repo_id = f"inference4j/{self.name}"
        self.source_repo = f"KittenML/kitten-tts-2-{size}"
        self.revision = revision
        self.graph = f"kitten_tts_2_{size}_{lang}.onnx"
        self.voices_npz = f"voices_{lang}.npz"
        self.files = [FileMapping(src=self.graph, dst="model.onnx")]
        self.card = self._card(language_name)

    def tracked_files(self, siblings: list[str]) -> list[str]:
        return [self.graph, self.voices_npz, "vocab.json", "config.json"]

    def _download(self, filename: str) -> Path:
        print(f"  Downloading {self.source_repo}/{filename} ...")
        return Path(hf_hub_download(repo_id=self.source_repo, filename=filename, revision=self.revision))

    def stage(self, staging_dir: Path) -> None:
        import numpy as np

        if self.revision:
            print(f"  Pinned to {self.source_repo}@{self.revision[:8]}")
        shutil.copy2(self._download(self.graph), staging_dir / "model.onnx")

        upstream = json.loads(self._download("config.json").read_text(encoding="utf-8"))
        vocab = json.loads(self._download("vocab.json").read_text(encoding="utf-8"))
        entry = upstream["languages"][self.lang]
        if entry.get("model_files", {}).get("int8", entry["model_file"]) != self.graph:
            raise RuntimeError(f"upstream config no longer maps {self.lang} int8 to {self.graph}")

        voices_dir = staging_dir / "voices"
        voices_dir.mkdir(exist_ok=True)
        voices = []
        with np.load(self._download(self.voices_npz)) as packs:
            for voice in upstream["voices"][self.lang]:
                pack = packs[voice["key"]]
                if pack.dtype != np.float32 or pack.ndim != 2:
                    raise RuntimeError(f"voice {voice['key']}: unexpected {pack.dtype} {pack.shape}")
                path = f"voices/{voice['key']}.bin"
                (staging_dir / path).write_bytes(np.ascontiguousarray(pack, dtype="<f4").tobytes())
                voices.append({
                    "id": voice["key"],
                    "name": voice["name"],
                    "description": voice["description"],
                    "file": path,
                    "dtype": "float32",
                    "byte_order": "little",
                    "shape": list(pack.shape),
                })
        rows, dim = voices[0]["shape"]

        config = {
            "model_type": "kitten-tts-2",
            "name": f"Kitten TTS 2 {self.size.capitalize()} ({self.lang})",
            "source": {
                "repo": self.source_repo,
                "revision": self.revision,
                "model_file": self.graph,
                "voices_file": self.voices_npz,
                "code": f"{_CODE} (kittenml 0.9.9)",
            },
            "language": self.lang,
            "weights": "int8",
            "phonemizer": "misaki-en-us" if self.lang == "en" else upstream.get("phonemizer", "v1"),
            "sample_rate": int(upstream.get("sample_rate", _SAMPLE_RATE)),
            "vocab": vocab,
            "framing": {
                "prefix_ids": _PREFIX,
                "suffix_ids": _SUFFIX,
                "unknown_symbols": "drop",
                "max_phonemes_per_chunk": _MAX_PHONEMES,
                "sentence_split_regex": _SENTENCE_SPLIT,
            },
            "style": {"rows": rows, "dim": dim},
            "speed": {"default": 1.0, "dtype": "float32", "shape": [1]},
            "postprocessing": {
                "samples_per_frame": _SAMPLES_PER_FRAME,
                "clip_min": -1.0,
                "clip_max": 1.0,
                "trim_start_token_after_first_chunk": True,
                "trim_end_token": True,
                "fade_max_samples": _FADE_MAX_SAMPLES,
                "fade_length_divisor": _FADE_DIVISOR,
                "chunk_gap_seconds": _GAP_SECONDS,
            },
            "notes": [
                "input_ids = prefix_ids + [vocab[c] for c in phonemes if c in vocab] + suffix_ids",
                "style = voice[min(len(input_ids) - 1, style.rows - 1)], shape [1, style.dim]",
                "end-token trim: max(0, durations[-1] - 1) * samples_per_frame samples from the end",
                "start-token trim (every chunk but the first): max(0, durations[0] - 1) * samples_per_frame "
                "samples from the start; trims apply only if lead + trail + samples_per_frame < len(waveform)",
                "fades: n = min(fade_max_samples, len // fade_length_divisor) samples, ramps linspace(0, 1, n) "
                "and linspace(1, 0, n) (both ends inclusive)",
                "chunking: text whose phonemes exceed max_phonemes_per_chunk is split at sentence_split_regex, each "
                "sentence is phonemized on its own, over-long sentences are cut at the last space before the limit, "
                "and sentences are packed into chunks of at most max_phonemes_per_chunk characters",
                "the graph holds one RandomNormalLike node without a seed (decoder noise): the same inputs give "
                "slightly different waveforms on every run (about 35 dB SNR); durations are deterministic",
            ],
            "default_voice": voices[0]["id"],
            "voices": voices,
        }
        (staging_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8")
        print(f"    -> model.onnx, config.json, {len(voices)} voices in voices/")

    def _card(self, language_name: str) -> ModelCard:
        size = self.size.capitalize()
        source_url = f"https://huggingface.co/{self.source_repo}"
        return ModelCard(
            title=f"Kitten TTS 2 {size} ({language_name}) — ONNX",
            description=(
                f"The {language_name} model of [Kitten TTS 2 {size}]({source_url}) by KittenML, a small text-to-speech "
                "model that turns phonemes into 24 kHz speech. This repository holds one language: the upstream int8 "
                "ONNX graph unchanged, its voice packs as raw float32 files, and a `config.json` with the phoneme "
                "vocabulary and the constants of the upstream inference code."
            ),
            license="apache-2.0",
            pipeline_tag="text-to-speech",
            tags=["kitten-tts", "text-to-speech", "tts", "audio", "speech-synthesis"],
            original_source_url=source_url,
            original_author="KittenML",
            java_usage=f"""\
// Needs an inference4j release with text-to-speech support (KittenSynthesizer).
try (var tts = KittenSynthesizer.{self.size}()
        .voice("eleanor")
        .build()) {{
    AudioWriter.write(tts.synthesize("Hello from inference4j."), Path.of("hello.wav"));
}}""",
            model_details={
                "Architecture": "ALBERT text encoder, duration predictor and iSTFTNet decoder (`istftnet_mini_2`), per upstream `config.json`; 17M parameters",
                "Task": "Text-to-speech (phoneme ids to waveform)",
                "Language": f"{language_name} (`{self.lang}`)",
                "Weights": "int8 (symmetric, per output channel, DequantizeLinear); float32 activations",
                "Inputs": "`input_ids` int64 `[1, T]`, `style` float32 `[1, 256]`, `speed` float32 `[1]`",
                "Outputs": "`waveform` float32 `[samples]` (24 kHz), `durations` int64 `[T]` (600 samples per frame)",
                "Voices": "10 (`voices/*.bin`, float32 `[510, 256]` each, listed in `config.json`)",
                "Upstream revision": f"`{self.revision}`",
            },
            license_text=(
                "Apache License 2.0, as stated by KittenML for the models, voice packs and bundled G2P files "
                f"([upstream card]({source_url})). Original model by [KittenML]({_CODE})."
            ),
            extra_sections=f"""\
## Training data

KittenML does not document the training data of the Kitten TTS 2 small models. The upstream card states only that
the English voices "carry the names of the same characters in KittenTTS 2" (a larger model under a different
license), and it does not say whether that model's output was used for training. The weights are Apache-2.0; the
provenance of the data behind them is unknown. Take this into account before using the model where data provenance
matters.

## Files

| File | Content |
|------|---------|
| `model.onnx` | `{self.graph}` from upstream, unchanged |
| `voices/<id>.bin` | One voice of `{self.voices_npz}`: raw little-endian float32, row-major `[510, 256]` |
| `config.json` | Phoneme vocabulary (symbol to id), voices, sample rate, framing and post-processing constants |

## Inference

Text must first be turned into phonemes in misaki's alphabet (upstream uses misaki's lexicon, CMUdict and a small
BART G2P model for English). The phonemizer is not part of this repository. For one chunk of at most 350 phonemes:

1. Map each phoneme character to its id with `vocab`; drop characters that are not in it.
2. Frame the ids: `[0] + ids + [10, 0]`.
3. Pick the style row `voice[min(len(input_ids) - 1, 509)]` from the voice file.
4. Run the graph with `speed` (1.0 is normal; higher is faster).
5. Clip the waveform to [-1, 1], cut `max(0, durations[-1] - 1) * 600` samples from the end (the end token) and,
   on every chunk but the first, `max(0, durations[0] - 1) * 600` samples from the start; apply linear fades of
   `min(120, len // 8)` samples at both ends.
6. Join chunks with 0.15 s of silence.

The graph draws random noise (one `RandomNormalLike` node without a seed), so the same input gives a slightly
different waveform on every run, about 35 dB apart; the `durations` output is deterministic.

## Provenance

| Part | Origin |
|------|--------|
| Code | [KittenML/KittenTTS]({_CODE}), Apache-2.0 |
| Weights and voices | [{self.source_repo}]({source_url}) at `{self.revision}`, Apache-2.0 |
| ONNX export | KittenML (`{self.graph}`) |
| Training data | Not documented upstream |
| Changes in this mirror | Graph copied unchanged; `{self.voices_npz}` split into one raw float32 file per voice; `config.json` written from upstream `config.json`, `vocab.json` and inference code |
""",
        )


register(KittenTts2("nano", "en", "English", "0843ae614780b04e4260c91b601e374c4b81250d"))
