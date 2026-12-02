"""Parity and speed check for the CLIP ViT-B/32 ONNX encoders (inference4j issue #249).

Compares the staged text_model.onnx (dynamic batch and sequence) with
transformers CLIPModel.get_text_features, and vision_model.onnx with get_image_features.

    .venv/bin/python -I validation/clip_text_dynamic_validate.py \
        output/clip-249/candidate/inference4j/clip-vit-base-patch32 [published_dir] [image ...]

Inputs are tokenized the way inference4j's ClipTextEncoder does: <|startoftext|> + BPE + <|endoftext|>,
padded with id 0 and attention_mask 0. ORT and torch are capped at 4 threads.
"""

import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from transformers import CLIPModel, CLIPProcessor, CLIPTokenizer

torch.set_num_threads(4)

HF_ID = "openai/clip-vit-base-patch32"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
EOS = 49407

LABELS = ["a photo of a cat", "a photo of a dog", "a photo of a car"]
MIXED = [
    "cat",
    "a photo of a cat sitting on a sofa",
    "a busy city street at night with neon signs reflecting on wet asphalt, "
    "taxis waiting at a red light and people with umbrellas crossing the road",
    "a bowl of soup",
]


def session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def encode(tok: CLIPTokenizer, texts: list[str], length: int | None, pad_id: int = 0):
    """inference4j-style ids: BOS + BPE + EOS, truncated to 77, padded to `length` (None = longest)."""
    rows = [tok(t, truncation=True, max_length=77)["input_ids"] for t in texts]
    width = length or max(len(r) for r in rows)
    ids = np.full((len(rows), width), pad_id, dtype=np.int64)
    mask = np.zeros((len(rows), width), dtype=np.int64)
    for i, r in enumerate(rows):
        ids[i, : len(r)] = r
        mask[i, : len(r)] = 1
    return ids, mask


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return (a * b).sum(-1)


def report(name: str, onnx_out: np.ndarray, ref: np.ndarray) -> None:
    diff = float(np.abs(onnx_out - ref).max())
    cos = cosine(onnx_out, ref)
    print(f"  {name:<44} shape {tuple(onnx_out.shape)}  max|diff| {diff:.2e}  min cos {cos.min():.8f}")


def main() -> None:
    staged = Path(sys.argv[1])
    published = Path(sys.argv[2]) if len(sys.argv) > 2 and Path(sys.argv[2]).is_dir() else None
    images = [Path(p) for p in sys.argv[3 if published else 2:]]

    model = CLIPModel.from_pretrained(HF_ID, revision=REVISION).eval()
    tok = CLIPTokenizer.from_pretrained(HF_ID, revision=REVISION)
    text = session(staged / "text_model.onnx")

    def ref_text(ids, mask):
        with torch.no_grad():
            return model.get_text_features(
                input_ids=torch.from_numpy(ids), attention_mask=torch.from_numpy(mask)
            ).numpy()

    def run_text(sess, ids, mask):
        return sess.run(["text_embeds"], {"input_ids": ids, "attention_mask": mask})[0]

    print("Text encoder vs CLIPModel.get_text_features")
    # (a) batch 1 padded to 77, today's Java input, one label at a time.
    a_out, a_ref = [], []
    for label in LABELS:
        ids, mask = encode(tok, [label], 77)
        a_out.append(run_text(text, ids, mask))
        a_ref.append(ref_text(ids, mask))
    report("(a) batch 1 x 3 labels, padded to 77", np.concatenate(a_out), np.concatenate(a_ref))

    # (b) batch 3 padded to the longest label.
    ids_b, mask_b = encode(tok, LABELS, None)
    b_out = run_text(text, ids_b, mask_b)
    report(f"(b) batch 3 padded to longest ({ids_b.shape[1]} tokens)", b_out, ref_text(ids_b, mask_b))

    # (c) short and long texts in one batch.
    ids_c, mask_c = encode(tok, MIXED, None)
    c_out = run_text(text, ids_c, mask_c)
    report(f"(c) mixed batch 4 padded to longest ({ids_c.shape[1]})", c_out, ref_text(ids_c, mask_c))

    # Padding to the longest vs to 77: same embedding? Pooled index = argmax(input_ids) = first EOS.
    a_cat = np.concatenate(a_out)
    print("\nPadding length independence (ONNX vs ONNX)")
    print(f"  pooled index per label (argmax of ids):     {ids_b.argmax(-1).tolist()} "
          f"(EOS id {EOS} at {[int(np.where(r == EOS)[0][0]) for r in ids_b]})")
    report("(b) padded to longest vs (a) padded to 77", b_out, a_cat)
    c77 = np.concatenate([run_text(text, *encode(tok, [t], 77)) for t in MIXED])
    report("(c) padded to longest vs each padded to 77", c_out, c77)
    ids_hf, mask_hf = encode(tok, MIXED, None, pad_id=EOS)
    report("(c) pad id 49407 (HF tokenizer) vs pad id 0", run_text(text, ids_hf, mask_hf), c_out)
    # HF processor output, as a reference user would call it.
    hf = tok(MIXED, padding=True, return_tensors="np")
    report("(c) HF tokenizer padding=True vs ours",
           run_text(text, hf["input_ids"].astype(np.int64), hf["attention_mask"].astype(np.int64)), c_out)

    if published:
        old = session(published / "text_model.onnx")
        old_a = np.concatenate([run_text(old, *encode(tok, [t], 77)) for t in LABELS])
        report("published text_model.onnx vs staged, (a) inputs", a_cat, old_a)

    # Speed: batch 3 short vs 3 x batch 1 / 77.
    def bench(fn, n=50):
        for _ in range(5):
            fn()
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
        return np.median(times) * 1000, np.percentile(times, 90) * 1000

    singles = [encode(tok, [label], 77) for label in LABELS]
    print("\nSpeed (ORT CPU, 4 intra-op threads, median / p90 over 50 runs)")
    for name, sess in [("staged", text)] + ([("published", old)] if published else []):
        med, p90 = bench(lambda: [run_text(sess, i, m) for i, m in singles])
        print(f"  {name:<9} 3 x batch 1 / 77 tokens:         {med:6.2f} ms / {p90:6.2f} ms")
    med, p90 = bench(lambda: run_text(text, ids_b, mask_b))
    print(f"  staged    batch 3 / {ids_b.shape[1]} tokens:            {med:6.2f} ms / {p90:6.2f} ms")
    ids_77, mask_77 = encode(tok, LABELS, 77)
    med, p90 = bench(lambda: run_text(text, ids_77, mask_77))
    print(f"  staged    batch 3 / 77 tokens:             {med:6.2f} ms / {p90:6.2f} ms")

    if images:
        from PIL import Image

        processor = CLIPProcessor.from_pretrained(HF_ID, revision=REVISION)
        pixels = processor(images=[Image.open(p).convert("RGB") for p in images],
                           return_tensors="np")["pixel_values"].astype(np.float32)
        with torch.no_grad():
            ref = model.get_image_features(pixel_values=torch.from_numpy(pixels)).numpy()
        vision = session(staged / "vision_model.onnx")
        out = vision.run(["image_embeds"], {"pixel_values": pixels})[0]
        print("\nVision encoder vs CLIPModel.get_image_features")
        report(f"staged, batch {len(images)}", out, ref)
        if published:
            old_v = session(published / "vision_model.onnx")
            report(f"published, batch {len(images)}",
                   old_v.run(["image_embeds"], {"pixel_values": pixels})[0], ref)

        # Zero-shot sanity: label ranking per image with the batched text embeddings.
        sims = cosine(out[:, None, :], b_out[None, :, :])
        for p, row in zip(images, sims):
            print(f"  {p.name}: best label '{LABELS[int(row.argmax())]}' ({row.max():.4f})")


if __name__ == "__main__":
    main()
