"""Validate the kokoro-82m-v1.0 mirror and write Java reference fixtures.

Needs the `kokoro` reference package (0.9.4) next to onnxruntime and transformers. It pulls in
torch and spaCy, so it runs in its own environment rather than the exporter's .venv:

    uv venv --python 3.12 .venv-kokoro
    VIRTUAL_ENV=.venv-kokoro uv pip install kokoro==0.9.4 soundfile onnxruntime jiwer "transformers<5"
    .venv-kokoro/bin/python -I validation/kokoro_validate.py parity <staged>/inference4j/kokoro-82m-v1.0 \
        --fixtures <dir> [--graph onnx/model_quantized.onnx]
    .venv-kokoro/bin/python -I validation/kokoro_validate.py precision <dir>

`parity` checks:
  1. the mirrored files are byte-identical to upstream (graph given by --graph, voices) and the voices hold the same
     values as hexgrad's original `.pt` voice tensors; config.json's vocab equals hexgrad's;
  2. the upstream graph and the mirrored graph give identical waveforms;
  3. Kokoro's reference pipeline (`KPipeline` + `KModel`, PyTorch) against a minimal reimplementation
     that reads only the mirrored files (config.json vocab and framing, voices/<name>.bin, model.onnx);
and writes the Java fixture (phonemes, input ids, voice, style row, speed, reference waveform). Each
fixture waveform is computed twice to check that the graph is deterministic.

`precision` compares the upstream fp32, fp16, q8 and q8f16 graphs: size, CPU latency, similarity to
fp32 and word error rate after transcription with Whisper.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import hf_hub_download

ONNX_SOURCE = "onnx-community/Kokoro-82M-v1.0-ONNX"
ONNX_REVISION = "1939ad2a8e416c0acfeecc08a694d14ef25f2231"
TORCH_SOURCE = "hexgrad/Kokoro-82M"
TORCH_REVISION = "f3ff3571791e39611d31c381e3a41a3af07b4987"
ASR_MODEL = "openai/whisper-base.en"
THREADS = 4
SAMPLE_RATE = 24000

# (voice, speed, text). One American and one British pipeline.
CASES = [
    ("af_heart", 1.0, "The quick brown fox jumps over the lazy dog."),
    ("af_bella", 1.0, "Kokoro is an open-weight text to speech model with eighty-two million parameters."),
    ("am_michael", 1.2, "Please call Stella and ask her to bring these things with her from the store."),
    ("bf_emma", 1.0, "The birch canoe slid on the smooth planks."),
    ("bm_george", 0.9, "Glue the sheet to the dark blue background."),
]

# Precision comparison: one ten-word sentence, plus a few more for the word error rate.
PRECISION_SENTENCE = "The quick brown fox jumps over the lazy dog near the riverbank."
WER_SENTENCES = [
    PRECISION_SENTENCE,
    "Please call Stella and ask her to bring these things with her from the store.",
    "The birch canoe slid on the smooth planks.",
    "Glue the sheet to the dark blue background.",
    "It is easy to tell the depth of a well.",
    "These days a chicken leg is a rare dish.",
]
# The upstream graph mirrored as model.onnx (exporter/models/kokoro.py _GRAPH).
DEFAULT_GRAPH = "onnx/model_quantized.onnx"
PRECISIONS = {
    "fp32": "onnx/model.onnx",
    "fp16": "onnx/model_fp16.onnx",
    "q8": "onnx/model_quantized.onnx",
    "q8f16": "onnx/model_q8f16.onnx",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def session(path: Path | str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = THREADS
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def write_wav(path: Path, samples: np.ndarray) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).round().astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())


class MirrorTts:
    """The minimal reimplementation: reads only the mirrored files."""

    def __init__(self, model_dir: Path, graph: Path | None = None):
        self.dir = model_dir
        self.config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.session = session(graph or model_dir / "model.onnx")

    def voice(self, name: str) -> np.ndarray:
        raw = np.fromfile(self.dir / self.config["voices"][name]["file"], dtype="<f4")
        return raw.reshape(self.config["style_rows"], self.config["style_dim"])

    def frame(self, phonemes: str, voice: str) -> tuple[list[int], int, np.ndarray]:
        cfg = self.config
        assert len(phonemes) <= cfg["max_phonemes"], len(phonemes)
        ids = [cfg["vocab"][p] for p in phonemes if p in cfg["vocab"]]
        ids = [cfg["start_token_id"], *ids, cfg["end_token_id"]]
        row = len(phonemes) - 1
        return ids, row, self.voice(voice)[row][None, :]

    def run(self, ids: list[int], style: np.ndarray, speed: float) -> np.ndarray:
        out = self.session.run(["waveform"], {
            "input_ids": np.array([ids], dtype=np.int64),
            "style": style.astype(np.float32),
            "speed": np.array([speed], dtype=np.float32),
        })[0]
        return out[0]


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    n = min(len(a), len(b))
    corr = float(np.corrcoef(a[:n], b[:n])[0, 1]) if n else float("nan")
    gain = float(np.dot(a[:n], b[:n]) / np.dot(a[:n], a[:n])) if n else float("nan")
    return {
        "samples": [int(len(a)), int(len(b))],
        "max_abs_diff": float(np.max(np.abs(a[:n] - b[:n]))) if n else None,
        "peak": [round(float(np.max(np.abs(a))), 4), round(float(np.max(np.abs(b))), 4)],
        "correlation": round(corr, 6),
        "mel_distance_db": round(mel_distance(a, b), 3),
        "mel_dtw_distance_db": round(mel_dtw_distance(a, b), 3),
        # Least-squares gain of b relative to a, and the distance once that gain is removed.
        "gain_db": round(20 * float(np.log10(abs(gain))), 2),
        "mel_distance_db_gain_matched": round(mel_distance(a * gain, b), 3),
    }


def log_mel(x: np.ndarray, n_fft: int = 1024, hop: int = 256, n_mels: int = 80) -> np.ndarray:
    """Log-mel spectrogram in dB, floored 80 dB below its peak; shape [frames, n_mels]."""
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    spec = torch.stft(t, n_fft, hop, window=torch.hann_window(n_fft), return_complex=True).abs() ** 2
    freqs = torch.linspace(0, SAMPLE_RATE / 2, n_fft // 2 + 1)
    mel = lambda f: 2595 * np.log10(1 + f / 700)  # noqa: E731
    edges = 700 * (10 ** (np.linspace(mel(0), mel(SAMPLE_RATE / 2), n_mels + 2) / 2595) - 1)
    fb = torch.zeros(n_mels, len(freqs))
    for m in range(n_mels):
        lo, c, hi = edges[m], edges[m + 1], edges[m + 2]
        fb[m] = torch.clamp(torch.minimum((freqs - lo) / (c - lo), (hi - freqs) / (hi - c)), min=0)
    db = 10 * torch.log10(fb @ spec + 1e-10)
    return torch.clamp(db, min=float(db.max()) - 80.0).T.numpy()


def mel_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute log-mel difference (dB) over the common length, frame by frame."""
    n = min(len(a), len(b))
    return float(np.abs(log_mel(a[:n]) - log_mel(b[:n])).mean())


def mel_dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute log-mel difference (dB) along a DTW alignment, for outputs whose durations differ."""
    x, y = log_mel(a), log_mel(b)
    cost = np.abs(x[:, None, :] - y[None, :, :]).mean(axis=2)
    acc = np.full((len(x) + 1, len(y) + 1), np.inf)
    steps = np.zeros_like(acc)
    acc[0, 0] = 0.0
    for i in range(1, len(x) + 1):
        for j in range(1, len(y) + 1):
            k = int(np.argmin((acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1])))
            prev = ((i - 1, j - 1), (i - 1, j), (i, j - 1))[k]
            acc[i, j] = cost[i - 1, j - 1] + acc[prev]
            steps[i, j] = steps[prev] + 1
    return float(acc[-1, -1] / steps[-1, -1])


def reference_pipelines():
    import os

    from phonemizer.backend.espeak.wrapper import EspeakWrapper
    from misaki import espeak  # noqa: F401  (points EspeakWrapper at espeakng_loader's build)
    from kokoro import KModel, KPipeline

    # espeakng_loader's macOS build looks for its data under the CI path it was built in. Point
    # misaki's espeak fallback (out-of-lexicon words only) at a system espeak-ng instead.
    if os.environ.get("ESPEAK_LIBRARY"):
        EspeakWrapper.set_library(os.environ["ESPEAK_LIBRARY"])
        EspeakWrapper.set_data_path(os.environ["ESPEAK_DATA"])

    config = hf_hub_download(TORCH_SOURCE, "config.json", revision=TORCH_REVISION)
    weights = hf_hub_download(TORCH_SOURCE, "kokoro-v1_0.pth", revision=TORCH_REVISION)
    model = KModel(repo_id=TORCH_SOURCE, config=config, model=weights).eval()
    pipes = {
        "a": KPipeline(lang_code="a", repo_id=TORCH_SOURCE, model=model),
        "b": KPipeline(lang_code="b", repo_id=TORCH_SOURCE, model=model),
    }
    return model, pipes, json.loads(Path(config).read_text(encoding="utf-8"))


def torch_voice(name: str) -> torch.Tensor:
    path = hf_hub_download(TORCH_SOURCE, f"voices/{name}.pt", revision=TORCH_REVISION)
    return torch.load(path, weights_only=True)


def parity(model_dir: Path, fixtures: Path | None, graph: str = DEFAULT_GRAPH) -> dict:
    torch.set_num_threads(THREADS)
    report: dict = {"onnx_source": f"{ONNX_SOURCE}@{ONNX_REVISION}", "torch_source": f"{TORCH_SOURCE}@{TORCH_REVISION}"}
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))

    # 1. Files.
    precision_label = next(k for k, v in PRECISIONS.items() if v == graph)
    upstream_graph = Path(hf_hub_download(ONNX_SOURCE, graph, revision=ONNX_REVISION))
    graph_sha256 = sha256(model_dir / "model.onnx")
    report["graph"] = graph
    report["graph_identical"] = sha256(upstream_graph) == graph_sha256
    voices_identical, voices_match_pt = [], []
    for name, meta in cfg["voices"].items():
        up = Path(hf_hub_download(ONNX_SOURCE, f"voices/{name}.bin", revision=ONNX_REVISION))
        mine = model_dir / meta["file"]
        voices_identical.append(up.read_bytes() == mine.read_bytes())
        pt = torch_voice(name).numpy().reshape(-1, cfg["style_dim"])
        voices_match_pt.append(bool(np.array_equal(pt, np.fromfile(mine, "<f4").reshape(pt.shape))))
    report["voices"] = len(voices_identical)
    report["voices_identical_to_upstream_bin"] = all(voices_identical)
    report["voices_equal_to_hexgrad_pt"] = all(voices_match_pt)

    model, pipes, torch_cfg = reference_pipelines()
    vocab = dict(cfg["vocab"])
    pad = vocab.pop("$", None)
    report["vocab_equals_hexgrad"] = vocab == torch_cfg["vocab"] and pad == 0

    # 2. Upstream graph against mirror, and 3. reference pipeline against the reimplementation.
    mirror = MirrorTts(model_dir)
    upstream = session(upstream_graph)
    cases, fixture_cases = [], []
    for voice, speed, text in CASES:
        results = list(pipes[voice[0]](text, voice=str(hf_hub_download(TORCH_SOURCE, f"voices/{voice}.pt", revision=TORCH_REVISION)), speed=speed))
        assert len(results) == 1, f"expected one chunk for {text!r}"
        phonemes = results[0].phonemes
        ref_audio = results[0].audio.numpy()

        ids, row, style = mirror.frame(phonemes, voice)
        ours = mirror.run(ids, style, speed)
        again = mirror.run(ids, style, speed)
        theirs = upstream.run(["waveform"], {
            "input_ids": np.array([ids], dtype=np.int64),
            "style": style,
            "speed": np.array([speed], dtype=np.float32),
        })[0][0]
        # Same framing fed to the PyTorch model, to separate framing errors from graph numerics.
        with torch.no_grad():
            torch_audio, _ = model.forward_with_tokens(
                torch.LongTensor([ids]), torch.from_numpy(style), speed)
            torch_again, _ = model.forward_with_tokens(
                torch.LongTensor([ids]), torch.from_numpy(style), speed)
        torch_audio = torch_audio.numpy()

        case = {
            "voice": voice, "speed": speed, "text": text, "phonemes": phonemes,
            "phoneme_count": len(phonemes), "style_row": row, "input_ids": ids,
            "upstream_vs_mirror_max_abs_diff": float(np.max(np.abs(ours - theirs))) if len(ours) == len(theirs) else None,
            "upstream_vs_mirror_identical": bool(np.array_equal(ours, theirs)),
            "mirror_run_to_run_identical": bool(np.array_equal(ours, again)),
            "pipeline_vs_mirror": compare(ref_audio, ours),
            # KModel draws random noise for its harmonic source, so two PyTorch runs differ too.
            "torch_run_to_run": compare(torch_audio, torch_again.numpy()),
            "torch_vs_mirror": compare(torch_audio, ours),
        }
        # The off-by-one alternative some ports use (row = len(ids without pads)).
        alt = mirror.run(ids, mirror.voice(voice)[min(len(ids) - 2, cfg["style_rows"] - 1)][None, :], speed)
        case["pipeline_vs_mirror_row_len_ids"] = compare(ref_audio, alt)
        cases.append(case)
        print(json.dumps({k: v for k, v in case.items() if k != "input_ids"}, ensure_ascii=False))

        if fixtures is not None:
            fixtures.mkdir(parents=True, exist_ok=True)
            stem = f"{voice}-{str(speed).replace('.', '_')}"
            ours.astype("<f4").tofile(fixtures / f"{stem}.f32")
            write_wav(fixtures / f"{stem}.wav", ours)
            fixture_cases.append({
                "voice": voice, "speed": speed, "text": text, "phonemes": phonemes,
                "input_ids": ids, "style_row": row, "samples": int(len(ours)),
                "waveform_f32": f"{stem}.f32", "wav": f"{stem}.wav",
                "reference_pipeline_samples": int(len(ref_audio)),
            })
    report["cases"] = cases
    report["deterministic"] = all(c["mirror_run_to_run_identical"] for c in cases)

    if fixtures is not None:
        (fixtures / "kokoro-82m-v1.0.json").write_text(json.dumps({
            "model": "inference4j/kokoro-82m-v1.0",
            "source": f"{ONNX_SOURCE}@{ONNX_REVISION} {graph} ({precision_label})",
            "graph": "model.onnx",
            "precision": precision_label,
            "graph_sha256": graph_sha256,
            "deterministic": report["deterministic"],
            "sample_rate": SAMPLE_RATE,
            "generated_with": f"onnxruntime {ort.__version__}, CPU, intra_op_num_threads={THREADS}",
            "waveform_format": "raw little-endian float32, mono; .wav is 16-bit PCM for listening",
            "phonemes_from": "kokoro 0.9.4 KPipeline (misaki 0.9.4, lang 'a' for af_/am_, 'b' for bf_/bm_)",
            "cases": fixture_cases,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def precision(out_dir: Path) -> dict:
    import jiwer
    from transformers import pipeline as hf_pipeline

    torch.set_num_threads(THREADS)
    out_dir.mkdir(parents=True, exist_ok=True)
    _, pipes, _ = reference_pipelines()
    voice = "af_heart"
    voice_pt = str(hf_hub_download(TORCH_SOURCE, f"voices/{voice}.pt", revision=TORCH_REVISION))
    pack = torch_voice(voice).numpy().reshape(-1, 256)
    framed = []
    for text in WER_SENTENCES:
        res = list(pipes["a"](text, voice=voice_pt))
        assert len(res) == 1
        ps = res[0].phonemes
        vocab = pipes["a"].model.vocab
        ids = [0, *[vocab[p] for p in ps if p in vocab], 0]
        framed.append((text, ps, ids, pack[len(ps) - 1][None, :]))

    asr = hf_pipeline("automatic-speech-recognition", model=ASR_MODEL, device="cpu")
    norm = jiwer.Compose([jiwer.ToLowerCase(), jiwer.RemovePunctuation(), jiwer.RemoveMultipleSpaces(), jiwer.Strip()])

    def to16k(x: np.ndarray) -> np.ndarray:
        t = np.arange(0, len(x), SAMPLE_RATE / 16000)
        return np.interp(t, np.arange(len(x)), x).astype(np.float32)

    report: dict = {"voice": voice, "sentence": PRECISION_SENTENCE, "phonemes": framed[0][1],
                    "threads": THREADS, "asr": ASR_MODEL, "onnxruntime": ort.__version__, "precisions": {}}
    fp32_audio = None
    for label, src in PRECISIONS.items():
        path = Path(hf_hub_download(ONNX_SOURCE, src, revision=ONNX_REVISION))
        sess = session(path)

        def run(ids, style):
            return sess.run(["waveform"], {"input_ids": np.array([ids], dtype=np.int64), "style": style,
                                           "speed": np.array([1.0], dtype=np.float32)})[0][0]

        _, _, ids0, style0 = framed[0]
        run(ids0, style0)  # warm-up
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            audio = run(ids0, style0)
            times.append(time.perf_counter() - t0)
        write_wav(out_dir / f"kokoro-{label}.wav", audio)
        if label == "fp32":
            fp32_audio = audio

        refs, hyps = [], []
        for text, _, ids, style in framed:
            a = audio if ids is ids0 else run(ids, style)
            hyps.append(norm(asr({"raw": to16k(a), "sampling_rate": 16000})["text"]))
            refs.append(norm(text))
        entry = {
            "file": src,
            "size_mb": round(path.stat().st_size / 1e6, 1),
            "latency_ms_median": round(statistics.median(times) * 1000, 1),
            "latency_ms_min": round(min(times) * 1000, 1),
            "audio_seconds": round(len(audio) / SAMPLE_RATE, 2),
            "real_time_factor": round(statistics.median(times) / (len(audio) / SAMPLE_RATE), 3),
            "vs_fp32": compare(fp32_audio, audio),
            "wer": round(jiwer.wer(refs, hyps), 4),
            "transcript": hyps[0],
            "transcripts": hyps,
        }
        report["precisions"][label] = entry
        print(label, json.dumps({k: v for k, v in entry.items() if k != "transcripts"}))
    (out_dir / "precision.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parity")
    p.add_argument("model_dir", type=Path)
    p.add_argument("--fixtures", type=Path)
    p.add_argument("--report", type=Path)
    p.add_argument("--graph", default=DEFAULT_GRAPH, choices=sorted(PRECISIONS.values()),
                   help="upstream graph mirrored as model.onnx (default: %(default)s)")
    q = sub.add_parser("precision")
    q.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    if args.cmd == "parity":
        report = parity(args.model_dir, args.fixtures, args.graph)
        summary = {k: v for k, v in report.items() if k != "cases"}
        print(json.dumps(summary, indent=2))
        if args.report:
            args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        precision(args.out_dir)


if __name__ == "__main__":
    main()
