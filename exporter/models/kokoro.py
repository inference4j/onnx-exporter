"""Kokoro-82M v1.0 text-to-speech, mirrored from onnx-community.

Publishes one ONNX graph as `model.onnx`, the English voices as raw float32 files and a trimmed
`config.json` holding the phoneme vocabulary, the voice index and the framing constants of
Kokoro's reference pipeline (`kokoro.KPipeline` / `kokoro.KModel`, version 0.9.4).
"""

import json
from pathlib import Path

from huggingface_hub import hf_hub_download

from exporter.base import FileMapping, MirroredModel, ModelCard
from exporter.registry import register

_SOURCE_REPO = "onnx-community/Kokoro-82M-v1.0-ONNX"

# The upstream graph published as model.onnx: the int8 (q8) graph, chosen by listening against fp32,
# fp16 and q8f16 (validation/kokoro_validate.py precision). Every precision upstream shares the same
# inputs and outputs.
_GRAPH = "onnx/model_quantized.onnx"
_PRECISION = "q8"

# English voices of Kokoro v1.0 (hexgrad/Kokoro-82M VOICES.md): name -> (gender, grade).
# `voices/af.bin` upstream is an older 512-row voice that is not part of v1.0; it is skipped.
_VOICES = {
    "af_heart": ("female", "A"),
    "af_alloy": ("female", "C"),
    "af_aoede": ("female", "C+"),
    "af_bella": ("female", "A-"),
    "af_jessica": ("female", "D"),
    "af_kore": ("female", "C+"),
    "af_nicole": ("female", "B-"),
    "af_nova": ("female", "C"),
    "af_river": ("female", "D"),
    "af_sarah": ("female", "C+"),
    "af_sky": ("female", "C-"),
    "am_adam": ("male", "F+"),
    "am_echo": ("male", "D"),
    "am_eric": ("male", "D"),
    "am_fenrir": ("male", "C+"),
    "am_liam": ("male", "D"),
    "am_michael": ("male", "C+"),
    "am_onyx": ("male", "D"),
    "am_puck": ("male", "C+"),
    "am_santa": ("male", "D-"),
    "bf_alice": ("female", "D"),
    "bf_emma": ("female", "B-"),
    "bf_isabella": ("female", "C"),
    "bf_lily": ("female", "D"),
    "bm_daniel": ("male", "D"),
    "bm_fable": ("male", "C"),
    "bm_george": ("male", "C"),
    "bm_lewis": ("male", "D+"),
}

_STYLE_DIM = 256
_STYLE_ROWS = 510
_SAMPLE_RATE = 24000
_PAD_ID = 0
_MAX_PHONEMES = 510  # context length 512 minus the two pad tokens


def _language(voice: str) -> str:
    return "en-us" if voice.startswith("a") else "en-gb"


class Kokoro82M(MirroredModel):
    """Kokoro-82M v1.0 (StyleTTS 2 + iSTFTNet), English voices."""

    name = "kokoro-82m-v1.0"
    repo_id = "inference4j/kokoro-82m-v1.0"
    source_repo = _SOURCE_REPO
    source_type = "hf"
    files = [FileMapping(src=_GRAPH, dst="model.onnx")] + [
        FileMapping(src=f"voices/{v}.bin", dst=f"voices/{v}.bin") for v in _VOICES
    ]

    def tracked_files(self, siblings: list[str]) -> list[str]:
        # The vocabulary in config.json is derived from the upstream tokenizer.json.
        return [f.src for f in self.files] + ["tokenizer.json"]

    def stage(self, staging_dir: Path) -> None:
        (staging_dir / "voices").mkdir(parents=True, exist_ok=True)
        super().stage(staging_dir)
        for v in _VOICES:
            size = (staging_dir / "voices" / f"{v}.bin").stat().st_size
            if size != _STYLE_ROWS * _STYLE_DIM * 4:
                raise RuntimeError(f"voices/{v}.bin: {size} bytes, expected {_STYLE_ROWS}x{_STYLE_DIM} float32")
        tokenizer = hf_hub_download(self.source_repo, "tokenizer.json", revision=self.revision)
        with open(tokenizer, encoding="utf-8") as fh:
            vocab = json.load(fh)["model"]["vocab"]
        config = build_config(vocab)
        (staging_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"    -> {staging_dir / 'config.json'} ({len(vocab)} symbols, {len(_VOICES)} voices)")

    card = ModelCard(
        title="Kokoro-82M v1.0 — ONNX",
        description=(
            "[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) v1.0, an 82-million-parameter "
            "text-to-speech model (StyleTTS 2 architecture with an iSTFTNet decoder), with its 28 English "
            "voices (20 American, 8 British). The ONNX graph is mirrored unchanged from the "
            "[onnx-community export](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX); the voice "
            "files are its raw float32 voice tensors, unchanged."
        ),
        license="apache-2.0",
        pipeline_tag="text-to-speech",
        tags=["kokoro", "styletts2", "text-to-speech", "tts", "audio"],
        original_source_url="https://huggingface.co/hexgrad/Kokoro-82M",
        original_author="hexgrad (ONNX export by onnx-community)",
        java_usage="""\
try (var synthesizer = KokoroSynthesizer.builder().build()) {
    AudioData audio = synthesizer.synthesize("The quick brown fox jumps over the lazy dog.");
    AudioWriter.write(audio, Path.of("speech.wav"));
}""",
        model_details={
            "Architecture": "StyleTTS 2 with an iSTFTNet decoder, 82M parameters",
            "Release": "Kokoro v1.0 (2025-01-27)",
            "Precision": f"{_PRECISION.upper()}, int8 weights (`{_GRAPH}` upstream), opset 20",
            "Inputs": "`input_ids` `[1, T]` int64, `style` `[1, 256]` float32, `speed` `[1]` float32",
            "Output": "`waveform` `[1, N]` float32, mono, 24 kHz",
            "Languages": "English (American `af_*`/`am_*`, British `bf_*`/`bm_*`)",
            "Phonemes": "misaki alphabet; vocabulary in `config.json`",
            "Max input": "510 phoneme tokens per call (512 with the two pad tokens)",
        },
        license_text=(
            "The Kokoro-82M weights and voices are licensed under the "
            "[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). "
            "Original model by [hexgrad](https://huggingface.co/hexgrad/Kokoro-82M), built on the "
            "[StyleTTS 2](https://github.com/yl4579/StyleTTS2) architecture by Li et al.; "
            "ONNX conversion by [onnx-community](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX)."
        ),
        extra_sections="""\
## Training data

As stated by the upstream model card, Kokoro v1.0 was trained on a few hundred hours of permissive or
non-copyrighted audio with IPA phoneme labels: public domain audio, audio under licenses such as Apache
or MIT, and synthetic audio generated by closed text-to-speech models from large providers (no synthetic
audio from open models or voice clones). Two CC BY corpora are part of the training set: the Japanese
[Koniwa](https://github.com/koniwa/koniwa) `tnc` (CC BY 3.0, under 1 hour) and the French
[SIWIS](https://datashare.ed.ac.uk/handle/10283/2353) (CC BY 4.0, under 11 hours). The other sources are
not listed upstream.

## Files

| File | Content |
|---|---|
| `model.onnx` | The ONNX graph |
| `voices/<name>.bin` | One voice: 510 x 256 float32, little-endian, no header (522,240 bytes) |
| `config.json` | Phoneme vocabulary, voice index, sample rate and framing constants |

## Inference

The framing follows Kokoro's reference pipeline (`kokoro` 0.9.4, `KPipeline` and `KModel`):

1. Convert text to phonemes in the misaki alphabet (American or British English, to match the voice).
   At most 510 phonemes per call; split longer text at sentence or clause punctuation.
2. Map each phoneme character to its id in `config.json` `vocab`, dropping characters not in it, and
   add the pad id `0` at both ends: `input_ids = [0, ids..., 0]`.
3. Pick the style: row `len(phonemes) - 1` of the voice file, where `len(phonemes)` is the number of
   phoneme characters (before dropping unknown ones). Each row is one `[1, 256]` style vector.
4. `speed` is a duration divisor: `1.0` is normal, `1.2` is 20% faster.
5. The output `waveform` is mono float32 PCM at 24 kHz. The reference pipeline concatenates the
   waveforms of consecutive chunks without added silence.

This ONNX graph does not draw random noise, so equal inputs give equal outputs. Its output is about
3 dB louder (a factor of about 1.41) than the PyTorch reference model on the same inputs; the spectra
otherwise agree.

## Voices

American English (`en-us`): af_heart, af_alloy, af_aoede, af_bella, af_jessica, af_kore, af_nicole, af_nova,
af_river, af_sarah, af_sky, am_adam, am_echo, am_eric, am_fenrir, am_liam, am_michael, am_onyx, am_puck,
am_santa. British English (`en-gb`): bf_alice, bf_emma, bf_isabella, bf_lily, bm_daniel, bm_fable,
bm_george, bm_lewis. `config.json` lists each voice's gender and the upstream overall grade
([VOICES.md](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md)); `af_heart` and `af_bella`
grade highest.

## Limits

- English only in this mirror. Kokoro also has Japanese, Mandarin, Spanish, French, Hindi, Italian and
  Portuguese voices upstream; they are not mirrored.
- Upstream notes weaker output on very short inputs (under about 10 to 20 phonemes) and rushing on
  long ones (over about 400 phonemes).
""",
    )


def build_config(vocab: dict[str, int]) -> dict:
    """The trimmed config.json: vocabulary, voices and the reference pipeline's framing."""
    return {
        "model_type": "kokoro",
        "version": "1.0",
        "precision": _PRECISION,
        "sample_rate": _SAMPLE_RATE,
        "phoneme_alphabet": "misaki",
        "pad_token_id": _PAD_ID,
        "start_token_id": _PAD_ID,
        "end_token_id": _PAD_ID,
        "max_phonemes": _MAX_PHONEMES,
        "style_dim": _STYLE_DIM,
        "style_rows": _STYLE_ROWS,
        "style_index": "len(phonemes) - 1",
        "default_speed": 1.0,
        "default_voice": "af_heart",
        "vocab": dict(sorted(vocab.items(), key=lambda kv: kv[1])),
        "voices": {
            v: {
                "file": f"voices/{v}.bin",
                "language": _language(v),
                "gender": gender,
                "grade": grade,
            }
            for v, (gender, grade) in _VOICES.items()
        },
    }


register(Kokoro82M())
