"""Parity and accuracy check for the TrOCR exports against transformers, on IAM handwriting lines.

Three steps, each writing JSON into a working directory:

    # 1. Reference: fp32 PyTorch (transformers) `generate`, greedy, on a seeded sample of IAM test lines.
    #    Also writes the sampled lines as RGB PNG files, so the Java side can read the very same pixels.
    .venv/bin/python validation/trocr_validate.py reference --out <dir>
    # 2. ONNX: the staged graphs under the ONNX Runtime the Java side uses, decoded as inference4j decodes them
    .venv/bin/python validation/trocr_validate.py onnx --staged <candidate>/inference4j --out <dir>
    # 3. Compare: identical token sequences and texts, logit and confidence differences, character error rate
    .venv/bin/python validation/trocr_validate.py compare --out <dir> [--summary validation/reference/trocr.json]

The lines come from `Teklia/IAM-line` (the IAM test split as line images, grayscale JPEG, 128 pixels high). IAM
is published for non-commercial research: the images and transcriptions stay in the working directory and are
never committed; the summary holds only numbers and the indices of the sampled lines.

Both sides decode greedily for at most 64 new tokens, one line at a time. ONNX Runtime is capped at 4 threads.
The character error rate is the edit distance over the reference length, summed over the sample (jiwer), on the
text as the dataset has it and again with all spaces removed: IAM writes punctuation as separate words
("start ."), a convention TrOCR learned and other recognizers do not follow.
"""

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

THREADS = 4
MAX_NEW_TOKENS = 64
DATASET = "Teklia/IAM-line"
DATASET_REVISION = "fbdad97500ce54635c0d1ba306bf535cb40656cf"
SPLIT = "test"
SEED = 128
LINES = 500
FULL_LOGITS_LINES = 50   # lines whose whole first-step logits are compared, not only the tokens chosen
HF_DEFAULT_MAX_LENGTH = 20


def checkpoints(names):
    from exporter.models.trocr import _CHECKPOINTS

    selected = names or list(_CHECKPOINTS)
    return {name: _CHECKPOINTS[name] for name in selected}


def sample(total: int, count: int) -> list[int]:
    return sorted(random.Random(SEED).sample(range(total), min(count, total)))


def line_file(out: Path, index: int) -> Path:
    return out / "lines" / f"{index:04d}.png"


def load_lines(out: Path, count: int):
    """The sampled IAM lines as RGB images, written to `<out>/lines` on first use."""
    from datasets import load_dataset
    from PIL import Image

    listing = out / "lines.json"
    if listing.exists():
        lines = json.loads(listing.read_text())
        if len(lines) == count:
            return [(line, Image.open(line_file(out, line["index"])).convert("RGB")) for line in lines]

    dataset = load_dataset(DATASET, split=SPLIT, revision=DATASET_REVISION)
    (out / "lines").mkdir(parents=True, exist_ok=True)
    loaded = []
    for index in sample(len(dataset), count):
        example = dataset[index]
        image = example["image"].convert("RGB")
        image.save(line_file(out, index))
        loaded.append(({"index": index, "text": example["text"], "width": image.width, "height": image.height},
                       image))
    listing.write_text(json.dumps([line for line, _ in loaded], ensure_ascii=False, indent=1))
    return loaded


def cmd_reference(args):
    import numpy as np
    import torch
    import transformers
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = load_lines(out, args.lines)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    torch.set_num_threads(THREADS)

    for name, checkpoint in checkpoints(args.models).items():
        repo = f"microsoft/{name}"
        processor = TrOCRProcessor.from_pretrained(repo, revision=checkpoint.revision, use_fast=False)
        model = VisionEncoderDecoderModel.from_pretrained(repo, revision=checkpoint.revision).eval().to(device)
        eos = model.generation_config.eos_token_id
        results, first_logits = [], []
        started = time.perf_counter()
        for position, (line, image) in enumerate(lines):
            pixel_values = processor(images=image, return_tensors="pt").pixel_values
            with torch.no_grad():
                generated = model.generate(pixel_values.to(device), max_new_tokens=MAX_NEW_TOKENS, num_beams=1,
                                           do_sample=False, output_scores=True, return_dict_in_generate=True)
            sequence = generated.sequences[0].tolist()
            tokens = sequence[1:]                       # without the decoder start token
            if eos in tokens:
                tokens = tokens[:tokens.index(eos)]
            scores = [step[0].double().cpu() for step in generated.scores]
            probabilities = [float(torch.softmax(scores[k], dim=-1)[token]) for k, token in enumerate(tokens)]
            if position < FULL_LOGITS_LINES:
                first_logits.append(scores[0].float().numpy())
            results.append({
                "index": line["index"],
                "tokens": tokens,
                "text": processor.batch_decode(generated.sequences, skip_special_tokens=True,
                                               clean_up_tokenization_spaces=False)[0],
                "probabilities": probabilities,
                "confidence": sum(probabilities) / len(probabilities) if probabilities else 0.0,
            })
        np.save(out / f"first-logits-reference-{name}.npy", np.stack(first_logits))
        (out / f"reference-{name}.json").write_text(json.dumps({
            "model": repo,
            "revision": checkpoint.revision,
            "reference": f"transformers {transformers.__version__} VisionEncoderDecoderModel.generate, fp32, "
                         f"torch {torch.__version__}, {device}; greedy, max_new_tokens={MAX_NEW_TOKENS}",
            "lines": results,
        }, ensure_ascii=False, indent=1))
        print(f"{name}: {len(results)} lines in {time.perf_counter() - started:.0f} s on {device}")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()


def cmd_onnx(args):
    import numpy as np
    import onnxruntime as ort
    from transformers import TrOCRProcessor

    from exporter.models.trocr import greedy_decode, load_sessions

    out = Path(args.out)
    lines = load_lines(out, args.lines)
    for name, checkpoint in checkpoints(args.models).items():
        model_dir = Path(args.staged) / name
        # The same pixels as the reference: this step measures the graphs, not the preprocessing
        processor = TrOCRProcessor.from_pretrained(f"microsoft/{name}", revision=checkpoint.revision, use_fast=False)
        sessions = load_sessions(model_dir, THREADS)
        results, first_logits, seconds = [], [], []
        for position, (line, image) in enumerate(lines):
            pixel_values = processor(images=image, return_tensors="np").pixel_values
            started = time.perf_counter()
            tokens, probabilities = greedy_decode(model_dir, pixel_values, MAX_NEW_TOKENS, sessions)
            seconds.append(time.perf_counter() - started)
            if position < FULL_LOGITS_LINES:
                first_logits.append(_first_logits(sessions, model_dir, pixel_values))
            results.append({
                "index": line["index"],
                "tokens": tokens,
                "text": processor.tokenizer.decode(tokens, skip_special_tokens=True,
                                                   clean_up_tokenization_spaces=False),
                "probabilities": probabilities,
                "confidence": sum(probabilities) / len(probabilities) if probabilities else 0.0,
            })
        np.save(out / f"first-logits-onnx-{name}.npy", np.stack(first_logits))
        (out / f"onnx-{name}.json").write_text(json.dumps({
            "onnxruntime": ort.__version__,
            "threads": THREADS,
            "lines": results,
        }, ensure_ascii=False, indent=1))
        print(f"{name}: {len(results)} lines, median {statistics.median(seconds) * 1000:.0f} ms per line")


def _first_logits(sessions, model_dir: Path, pixel_values):
    import numpy as np

    from exporter.models.trocr import special_ids

    start, _ = special_ids(model_dir)
    encoder, decoder, _ = sessions
    hidden = encoder.run(["last_hidden_state"], {"pixel_values": pixel_values})[0]
    return decoder.run(["logits"], {"input_ids": np.array([[start]], dtype=np.int64),
                                    "encoder_hidden_states": hidden})[0][0, -1]


def error_rates(truth: list[str], read: list[str]) -> dict:
    import jiwer

    def unspaced(texts):
        return ["".join(text.split()) for text in texts]

    return {
        "cer": jiwer.cer(truth, read),
        "cer_ignoring_spaces": jiwer.cer(unspaced(truth), unspaced(read)),
        "wer": jiwer.wer(truth, read),
    }


def cmd_compare(args):
    import numpy as np

    out = Path(args.out)
    truth = {line["index"]: line["text"] for line in json.loads((out / "lines.json").read_text())}
    summary = {
        "dataset": f"{DATASET}@{DATASET_REVISION[:8]}, split {SPLIT}",
        "lines": len(truth),
        "sample": f"random.Random({SEED}).sample(range(split size), {len(truth)}), sorted",
        "line_indices": sorted(truth),
        "decoding": f"greedy, at most {MAX_NEW_TOKENS} new tokens, one line at a time",
        "checkpoints": {},
    }
    for name in checkpoints(args.models):
        reference = json.loads((out / f"reference-{name}.json").read_text())
        onnx = json.loads((out / f"onnx-{name}.json").read_text())
        pairs = list(zip(reference["lines"], onnx["lines"]))
        assert all(r["index"] == o["index"] for r, o in pairs)

        different = [r["index"] for r, o in pairs if r["tokens"] != o["tokens"]]
        probability_diff = max(
            (abs(a - b) for r, o in pairs if r["tokens"] == o["tokens"]
             for a, b in zip(r["probabilities"], o["probabilities"])), default=0.0)
        confidence_diff = max(abs(r["confidence"] - o["confidence"]) for r, o in pairs
                              if r["tokens"] == o["tokens"])
        logit_diff = float(np.abs(np.load(out / f"first-logits-reference-{name}.npy")
                                  - np.load(out / f"first-logits-onnx-{name}.npy")).max())
        lengths = [len(r["tokens"]) for r in reference["lines"]]
        order = [r["index"] for r in reference["lines"]]
        summary["checkpoints"][name] = {
            "reference": reference["reference"],
            "onnxruntime": f"{onnx['onnxruntime']}, CPU, {onnx['threads']} threads",
            "identical_token_sequences": f"{len(pairs) - len(different)}/{len(pairs)}",
            "identical_texts": f"{sum(r['text'] == o['text'] for r, o in pairs)}/{len(pairs)}",
            "lines_with_different_tokens": different,
            "max_abs_first_step_logit": logit_diff,
            "first_step_logits_compared_on_lines": min(FULL_LOGITS_LINES, len(pairs)),
            "max_abs_token_probability": probability_diff,
            "max_abs_confidence": confidence_diff,
            "tokens_per_line": {"median": statistics.median(lengths), "max": max(lengths),
                                f"over_{HF_DEFAULT_MAX_LENGTH - 1}": sum(n > HF_DEFAULT_MAX_LENGTH - 1 for n in lengths),
                                f"at_limit_{MAX_NEW_TOKENS}": sum(n >= MAX_NEW_TOKENS for n in lengths)},
            "reference_vs_ground_truth": error_rates([truth[i] for i in order],
                                                     [r["text"] for r in reference["lines"]]),
            "onnx_vs_ground_truth": error_rates([truth[i] for i in order], [o["text"] for o in onnx["lines"]]),
        }
    text = json.dumps(summary, indent=1)
    print(text)
    if args.summary:
        Path(args.summary).write_text(text + "\n")
        print(f"summary -> {args.summary}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["reference", "onnx", "compare"])
    parser.add_argument("--out", required=True, help="working directory: line images and intermediate JSON")
    parser.add_argument("--staged", help="<candidate>/inference4j, for the onnx step")
    parser.add_argument("--models", nargs="*", help="checkpoints to run (default: all)")
    parser.add_argument("--lines", type=int, default=LINES, help=f"IAM test lines to sample (default {LINES})")
    parser.add_argument("--cpu", action="store_true", help="run the reference on the CPU even when CUDA is there")
    parser.add_argument("--summary", help="where compare also writes its summary JSON")
    args = parser.parse_args()
    {"reference": cmd_reference, "onnx": cmd_onnx, "compare": cmd_compare}[args.step](args)


if __name__ == "__main__":
    main()
