"""Validate a staged Kitten TTS 2 mirror against upstream and write the Java reference fixture.

Two checks, each on the same inputs:

1. Graph parity: the upstream ONNX graph with the upstream NPZ voice pack against the mirrored `model.onnx`
   with the mirrored `voices/<id>.bin`, for every voice and several phoneme strings and speeds. Expected:
   identical bytes and bit-identical outputs.
2. End to end: upstream `kittenml` (`KittenTTS(...).generate`) against a minimal reimplementation that reads only
   the mirrored files (`config.json`, `model.onnx`, `voices/*.bin`). Both get the phoneme chunks from upstream's
   front end, so this proves that `config.json` carries every constant synthesis needs.

The graph is stochastic: it holds one `RandomNormalLike` node without a seed (noise excitation in the decoder), so
the same inputs give a different waveform on every run and in every process (about 34 dB SNR between two runs;
`durations` do not change). ONNX Runtime seeds that node from a process-wide seed when the session is created.
Exact comparisons therefore call `onnxruntime.set_seed(SEED)` and create fresh sessions before each case, so both
sides draw the same noise in the same order. The Java API cannot set that seed, so the fixture also records the
spread between runs with different seeds, the tolerance a Java comparison of the waveform has to allow.

The upstream pipeline needs `kittenml`, its English front end (misaki, spaCy `en_core_web_sm`, transformers) and
`soundfile`, which do not belong in the exporter's environment. Run it from a separate venv:

    uv venv --python 3.12 /tmp/kitten-venv
    uv pip install --python /tmp/kitten-venv/bin/python kittenml==0.9.9 \
        "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
    /tmp/kitten-venv/bin/python -I validation/kitten_tts_2_validate.py \
        /tmp/candidate/inference4j/kitten-tts-2-nano-en --fixtures /tmp/kitten-fixtures
"""

from __future__ import annotations

import argparse
import hashlib
import json
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import snapshot_download

SOURCE_REPO = "KittenML/kitten-tts-2-nano"
REVISION = "0843ae614780b04e4260c91b601e374c4b81250d"
LANG = "en"
GRAPH = "kitten_tts_2_nano_en.onnx"
VOICES_NPZ = "voices_en.npz"

SENTENCES = [
    "Hello there, this is Kitten TTS 2 Nano.",
    "Marie Curie won two Nobel prizes, in 1903 and 1911.",
    "The quick brown fox jumps over the lazy dog!",
    "Is it really twenty past seven? I thought we had more time.",
]
# Long enough for several chunks (MAX_PHON = 350), so the leading-frame trim and the gap are exercised.
LONG_TEXT = " ".join([
    "Leonardo da Vinci filled thousands of notebook pages with drawings of machines, birds and water.",
    "He wrote most of them in mirror script, from right to left, and many were never published in his lifetime.",
    "Centuries later, engineers built some of his designs and found that several of them actually worked.",
    "Others remained sketches, ideas waiting for materials and tools that did not exist yet.",
    "Today the notebooks are spread across libraries and private collections around the world.",
])
SPEEDS = [1.0, 0.8, 1.25]

FIXTURE_TEXT = "Marie Curie won two Nobel prizes, in 1903 and 1911."
FIXTURE_VOICE = "eleanor"
FIXTURE_SPEED = 1.0
SEED = 1234
PROVIDERS = ["CPUExecutionProvider"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Mirror:
    """Synthesis from the mirrored files only: config.json, model.onnx and voices/*.bin."""

    def __init__(self, root: Path):
        self.root = root
        self.config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        self.session = None
        self.reset()
        self.voices = {v["id"]: v for v in self.config["voices"]}

    def reset(self, seed: int = SEED) -> None:
        """A fresh session whose RandomNormalLike starts from `seed`."""
        ort.set_seed(seed)
        self.session = ort.InferenceSession(str(self.root / "model.onnx"), providers=PROVIDERS)

    def voice(self, voice_id: str) -> np.ndarray:
        v = self.voices[voice_id]
        return np.fromfile(self.root / v["file"], dtype="<f4").reshape(v["shape"])

    def input_ids(self, phonemes: str) -> list[int]:
        vocab, framing = self.config["vocab"], self.config["framing"]
        return framing["prefix_ids"] + [vocab[c] for c in phonemes if c in vocab] + framing["suffix_ids"]

    def style_row(self, input_ids: list[int]) -> int:
        return min(len(input_ids) - 1, self.config["style"]["rows"] - 1)

    def run(self, input_ids: list[int], style: np.ndarray, speed: float):
        return self.session.run(None, {
            "input_ids": np.array([input_ids], dtype=np.int64),
            "style": style[None].astype(np.float32),
            "speed": np.array([speed], dtype=np.float32),
        })

    def chunk(self, phonemes: str, voice_id: str, speed: float, first: bool) -> np.ndarray:
        post = self.config["postprocessing"]
        ids = self.input_ids(phonemes)
        wav, dur = self.run(ids, self.voice(voice_id)[self.style_row(ids)], speed)
        w = np.clip(wav.astype(np.float32), post["clip_min"], post["clip_max"])
        spf = post["samples_per_frame"]
        lead = 0 if first or not post["trim_start_token_after_first_chunk"] else max(0, int(dur[0]) - 1) * spf
        trail = max(0, int(dur[-1]) - 1) * spf if post["trim_end_token"] else 0
        if lead + trail + spf < len(w):
            w = w[lead:len(w) - trail] if trail else w[lead:]
        w = np.ascontiguousarray(w)
        f = min(post["fade_max_samples"], len(w) // post["fade_length_divisor"])
        if f:
            w[:f] *= np.linspace(0, 1, f, dtype=np.float32)
            w[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
        return w

    def synthesize(self, chunks: list[str], voice_id: str, speed: float) -> np.ndarray:
        gap = np.zeros(int(self.config["postprocessing"]["chunk_gap_seconds"] * self.config["sample_rate"]),
                       dtype=np.float32)
        out = []
        for i, ps in enumerate(chunks):
            out += [self.chunk(ps, voice_id, speed, first=(i == 0)), gap]
        return np.concatenate(out[:-1]) if out else np.zeros(0, dtype=np.float32)


def max_abs(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return float("inf")
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.size else 0.0


def snr_db(reference: np.ndarray, other: np.ndarray) -> float:
    err = reference.astype(np.float64) - other.astype(np.float64)
    return float(10 * np.log10(np.sum(reference.astype(np.float64) ** 2) / max(np.sum(err ** 2), 1e-30)))


def envelope_correlation(a: np.ndarray, b: np.ndarray, frame: int = 600) -> float:
    """Pearson correlation of the per-frame RMS envelopes (600 samples = one duration frame)."""
    n = min(len(a), len(b)) // frame * frame
    ea = np.sqrt(np.mean(a[:n].reshape(-1, frame).astype(np.float64) ** 2, axis=1))
    eb = np.sqrt(np.mean(b[:n].reshape(-1, frame).astype(np.float64) ** 2, axis=1))
    return float(np.corrcoef(ea, eb)[0, 1])


def write_wav16(path: Path, audio: np.ndarray, rate: int) -> None:
    pcm = (np.clip(audio, -1, 1) * 32767).round().astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("staged", type=Path, help="staged mirror directory (…/inference4j/kitten-tts-2-nano-en)")
    parser.add_argument("--fixtures", type=Path, help="write the Java reference fixture here")
    args = parser.parse_args()

    upstream_dir = Path(snapshot_download(
        SOURCE_REPO, revision=REVISION,
        allow_patterns=["config.json", "vocab.json", "g2p/*", "g2p/**", GRAPH, VOICES_NPZ]))
    mirror = Mirror(args.staged)
    failures = []

    # --- files --------------------------------------------------------------------------------------
    same_graph = sha256(upstream_dir / GRAPH) == sha256(args.staged / "model.onnx")
    print(f"model.onnx sha256 equals upstream {GRAPH}: {same_graph}")
    failures += [] if same_graph else ["model.onnx bytes differ"]
    with np.load(upstream_dir / VOICES_NPZ) as npz:
        packs = {k: npz[k].astype(np.float32) for k in npz.files}
    if sorted(packs) != sorted(mirror.voices):
        failures.append(f"voice ids differ: {sorted(packs)} vs {sorted(mirror.voices)}")
    for vid in mirror.voices:
        if not np.array_equal(packs[vid], mirror.voice(vid)):
            failures.append(f"voice {vid} differs")
    print(f"voices: {len(mirror.voices)} packs, bit-identical: {not any('voice ' in f for f in failures)}")

    # --- upstream pipeline ---------------------------------------------------------------------------
    from kittenml import KittenTTS
    import kittenml

    tts = KittenTTS(str(upstream_dir), backend="cpu")

    def upstream_reset(seed: int = SEED) -> None:
        ort.set_seed(seed)
        tts._sessions.clear()  # the next chunk creates a fresh session from `seed`
    upstream_vocab = json.loads((upstream_dir / "vocab.json").read_text(encoding="utf-8"))
    if upstream_vocab != mirror.config["vocab"]:
        failures.append("vocab differs")

    # --- 1. graph parity -----------------------------------------------------------------------------
    graph_runs, graph_max = 0, 0.0
    for text in SENTENCES:
        for ps in tts.phonemize(text, LANG):
            ids_up = tts._tokens(ps)
            ids = mirror.input_ids(ps)
            if ids_up != ids:
                failures.append(f"input_ids differ for {text!r}")
            for vid in mirror.voices:
                for speed in SPEEDS:
                    row = min(len(ids_up) - 1, packs[vid].shape[0] - 1)
                    ort.set_seed(SEED)
                    upstream_session = ort.InferenceSession(str(upstream_dir / GRAPH), providers=PROVIDERS)
                    mirror.reset()
                    up = upstream_session.run(None, {
                        "input_ids": np.array([ids_up], dtype=np.int64),
                        "style": packs[vid][row][None],
                        "speed": np.array([speed], dtype=np.float32)})
                    ours = mirror.run(ids, mirror.voice(vid)[mirror.style_row(ids)], speed)
                    graph_max = max(graph_max, max_abs(up[0], ours[0]))
                    if not np.array_equal(up[1], ours[1]):
                        failures.append(f"durations differ ({text!r}, {vid}, {speed})")
                    graph_runs += 1
    print(f"graph parity: {graph_runs} runs, waveform max |diff| = {graph_max:.3g}")
    if graph_max != 0.0:
        failures.append(f"graph waveform differs by {graph_max}")

    # --- 2. end to end -------------------------------------------------------------------------------
    e2e_max, e2e_runs = 0.0, 0
    cases = [(t, v, s) for t in SENTENCES for v, s in [("eleanor", 1.0), ("otis", 1.25), ("max", 0.8)]]
    cases += [(LONG_TEXT, v, 1.0) for v in mirror.voices]
    for text, vid, speed in cases:
        chunks = tts.phonemize(text, LANG)
        upstream_reset()
        reference = tts.generate(text, voice=vid, speed=speed)
        mirror.reset()
        ours = mirror.synthesize(chunks, vid, speed)
        diff = max_abs(reference, ours)
        e2e_max = max(e2e_max, diff)
        e2e_runs += 1
        if diff != 0.0:
            failures.append(f"end to end differs for {text[:30]!r} ({vid}, {speed}): {diff}")
    long_chunks = len(tts.phonemize(LONG_TEXT, LANG))
    print(f"end to end: {e2e_runs} runs (long text = {long_chunks} chunks), max |diff| = {e2e_max:.3g}")

    # --- fixture -------------------------------------------------------------------------------------
    if args.fixtures:
        out = args.fixtures
        out.mkdir(parents=True, exist_ok=True)
        chunks = tts.phonemize(FIXTURE_TEXT, LANG)
        if len(chunks) != 1:
            raise RuntimeError(f"fixture text should be one chunk, got {len(chunks)}")
        ids = mirror.input_ids(chunks[0])
        row = mirror.style_row(ids)
        mirror.reset()
        raw, dur = mirror.run(ids, mirror.voice(FIXTURE_VOICE)[row], FIXTURE_SPEED)
        upstream_reset()
        audio = tts.generate(FIXTURE_TEXT, voice=FIXTURE_VOICE, speed=FIXTURE_SPEED)
        mirror.reset()
        if not np.array_equal(audio, mirror.synthesize(chunks, FIXTURE_VOICE, FIXTURE_SPEED)):
            failures.append("fixture audio differs between upstream and mirror")
        # Run-to-run spread: the same inputs with other seeds, against the seed-SEED reference.
        snrs, corrs = [], []
        for seed in range(1, 21):
            mirror.reset(seed)
            other = mirror.synthesize(chunks, FIXTURE_VOICE, FIXTURE_SPEED)
            if other.shape != audio.shape:
                failures.append(f"fixture length changes with seed {seed}")
                continue
            snrs.append(snr_db(audio, other))
            corrs.append(envelope_correlation(audio, other))
        print(f"fixture spread over 20 seeds: SNR {min(snrs):.1f} to {max(snrs):.1f} dB, "
              f"envelope correlation >= {min(corrs):.4f}")
        write_wav16(out / "reference.wav", audio, mirror.config["sample_rate"])
        audio.astype("<f4").tofile(out / "reference.f32")
        raw.astype("<f4").tofile(out / "reference-raw-waveform.f32")
        meta = {
            "model": "inference4j/kitten-tts-2-nano-en",
            "upstream": {"repo": SOURCE_REPO, "revision": REVISION, "kittenml": kittenml.__version__
                         if hasattr(kittenml, "__version__") else "0.9.9",
                         "onnxruntime": ort.__version__},
            "model_onnx_sha256": sha256(args.staged / "model.onnx"),
            "text": FIXTURE_TEXT,
            "normalized_text": tts.frontend.g2p(LANG)(FIXTURE_TEXT).text,
            "phonemes": chunks[0],
            "voice": FIXTURE_VOICE,
            "speed": FIXTURE_SPEED,
            "input_ids": ids,
            "style_row": row,
            "durations": [int(d) for d in dur],
            "raw_waveform_samples": int(raw.shape[0]),
            "raw_waveform_file": "reference-raw-waveform.f32 (graph output, little-endian float32)",
            "audio_samples": int(audio.shape[0]),
            "audio_file": "reference.f32 (after clip, end-token trim and fades, little-endian float32)",
            "wav_file": "reference.wav (the same audio as 16-bit PCM, 24 kHz mono)",
            "sample_rate": mirror.config["sample_rate"],
            "onnxruntime_seed": SEED,
            "seed_spread": {
                "note": "the graph has an unseeded RandomNormalLike; same inputs with 20 other seeds vs this audio",
                "snr_db_min": round(min(snrs), 2),
                "snr_db_max": round(max(snrs), 2),
                "rms_envelope_correlation_min": round(min(corrs), 5),
                "envelope_frame_samples": 600,
                "exact": ["input_ids", "style_row", "durations", "raw_waveform_samples", "audio_samples"],
            },
        }
        (out / "reference.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
        print(f"fixture written to {out}")

    if failures:
        print("FAILED:\n  " + "\n  ".join(failures[:20]))
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
