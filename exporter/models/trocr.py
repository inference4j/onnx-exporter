"""TrOCR (Microsoft): transformer text-line recognizers, exported for inference4j's `TrOcrRecognizer`.

One repository per checkpoint, the way inference4j presets resolve. Each holds the three graphs Optimum's
`image-to-text-with-past` export writes, which is the layout `EncoderDecoderSession` runs:

- `encoder_model.onnx`: `pixel_values` `[batch, 3, 384, 384]` float32 -> `last_hidden_state`
  `[batch, patches, hidden]`. The encoder is a ViT (base) or a DeiT (small, one more token for distillation).
- `decoder_model.onnx`, the first step: `input_ids` `[batch, sequence]` int64 and `encoder_hidden_states` ->
  `logits` and `present.N.{decoder,encoder}.{key,value}`.
- `decoder_with_past_model.onnx`, every later step: `input_ids` `[batch, 1]` and
  `past_key_values.N.{decoder,encoder}.{key,value}` -> `logits` and `present.N.decoder.{key,value}`.

Unlike the text encoder-decoders (BART, T5, Marian), neither decoder has an `encoder_attention_mask` input: an
image has no padding to mask.

The two sizes differ in more than width:

| | small | base |
|---|---|---|
| Image processor | DeiT, bicubic resize | ViT, bilinear resize |
| Tokenizer | SentencePiece Unigram (`tokenizer.json`), 64,002 pieces | RoBERTa byte-level BPE (`vocab.json`, `merges.txt`) |

`sentencepiece.bpe.model` in the small checkpoints is a Unigram model despite its name, as in XLM-RoBERTa. The
logits of the small decoders have 64,044 entries; ids from 64,002 up are fairseq padding entries with no piece.
"""

from dataclasses import dataclass
from pathlib import Path

from exporter.base import ExportedModel
from exporter.registry import register

_GRAPHS = ("encoder_model.onnx", "decoder_model.onnx", "decoder_with_past_model.onnx")

# What the Java side reads besides the graphs. Both vocabularies name their special tokens <s>, <pad>, </s>,
# <unk> and <mask>, which TrOcrRecognizer leaves out of the text by name, so no tokenizer_config.json is needed.
_TOKENIZER_FILES = {
    "unigram": ("tokenizer.json",),
    "bpe": ("vocab.json", "merges.txt"),
}
# generation_config.json holds decoder_start_token_id and eos_token_id. transformers no longer writes them
# into config.json for these models, so TrOcrRecognizer reads them where `generate` does.
_CONFIG_FILES = ("config.json", "generation_config.json", "preprocessor_config.json")

_UNILM = "https://github.com/microsoft/unilm/tree/master/trocr"
_PAPER = "https://arxiv.org/abs/2109.10282"

# The line staged graphs are checked on. Any image exercises the graphs; text keeps the decode a realistic length.
_SMOKE_TEXT = "inference4j reads line 128"
_SMOKE_MAX_NEW_TOKENS = 32


@dataclass(frozen=True)
class _Checkpoint:
    revision: str        # upstream commit the export is pinned to
    size: str            # "small" | "base"
    script: str          # "handwritten" | "printed"
    card_license: bool   # whether the upstream model card declares the MIT license itself
    upstream_metric: str
    logit_diff: float    # largest first-step logit difference from PyTorch, validation/trocr_validate.py


_CHECKPOINTS = {
    "trocr-small-handwritten": _Checkpoint(
        revision="b4648cfa171985a6745f37ddd637e98c0da958ac", size="small", script="handwritten",
        card_license=False, upstream_metric="4.22 CER on the IAM test set (beam search, per the TrOCR authors)",
        logit_diff=0.0008,
    ),
    "trocr-base-handwritten": _Checkpoint(
        revision="eaacaf452b06415df8f10bb6fad3a4c11e609406", size="base", script="handwritten",
        card_license=True, upstream_metric="3.42 CER on the IAM test set (beam search, per the TrOCR authors)",
        logit_diff=0.0003,
    ),
    "trocr-small-printed": _Checkpoint(
        revision="04e994ab854b0089d4929f48c2b4dbe2ce78a340", size="small", script="printed",
        card_license=False, upstream_metric="95.86 F1 on SROIE task 2 (beam search, per the TrOCR authors)",
        logit_diff=0.0003,
    ),
    "trocr-base-printed": _Checkpoint(
        revision="93450be3f1ed40a930690d951ef3932687cc1892", size="base", script="printed",
        card_license=False, upstream_metric="96.34 F1 on SROIE task 2 (beam search, per the TrOCR authors)",
        logit_diff=0.0001,
    ),
}

_SIZES = {
    "small": {
        "tokenizer": "unigram",
        "parameters": "62M",
        "architecture": "DeiT-small encoder (12 layers, hidden 384) and a 6-layer decoder (hidden 256) "
                        "initialized from MiniLM",
        "processor": "bicubic (`resample: 3`, DeiT image processor)",
        "tokenizer_text": "SentencePiece Unigram, 64,002 pieces (`tokenizer.json`)",
        "hidden_states": "`[batch, 578, 384]`",
    },
    "base": {
        "tokenizer": "bpe",
        "parameters": "334M",
        "architecture": "ViT-base encoder (12 layers, hidden 768, initialized from BEiT) and a 12-layer decoder "
                        "(hidden 1024) initialized from RoBERTa-large",
        "processor": "bilinear (`resample: 2`, ViT image processor)",
        "tokenizer_text": "RoBERTa byte-level BPE, 50,265 tokens (`vocab.json`, `merges.txt`)",
        "hidden_states": "`[batch, 577, 768]`",
    },
}


def smoke_image():
    """A rendered line of text, 384 pixels wide: the same pixels on every machine with the same Pillow."""
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (384, 64), "white")
    ImageDraw.Draw(image).text((8, 16), _SMOKE_TEXT, fill="black", font=ImageFont.load_default(size=24))
    return image


def greedy_decode(model_dir: Path, pixel_values, max_new_tokens: int, sessions=None):
    """Greedy decoding with the three staged graphs, the way inference4j runs them.

    Returns `(token_ids, probabilities)` without the start and end tokens: the ids generated before
    `eos_token_id`, and the softmax probability each was chosen with.
    """
    import numpy as np

    start, eos = special_ids(model_dir)
    encoder, decoder, with_past = sessions or load_sessions(model_dir)

    hidden = encoder.run(["last_hidden_state"], {"pixel_values": pixel_values})[0]
    names = [o.name for o in decoder.get_outputs()]
    outputs = decoder.run(None, {"input_ids": np.array([[start]], dtype=np.int64),
                                 "encoder_hidden_states": hidden})
    past = {n.replace("present.", "past_key_values."): v for n, v in zip(names[1:], outputs[1:])}
    past_names = [o.name for o in with_past.get_outputs()]

    tokens, probabilities = [], []
    logits = outputs[0][0, -1]
    for step in range(max_new_tokens):
        token = int(logits.argmax())
        if token == eos:
            break
        shifted = logits.astype(np.float64) - logits.max()
        probabilities.append(float(1.0 / np.exp(shifted).sum()))
        tokens.append(token)
        if step == max_new_tokens - 1:
            break
        outputs = with_past.run(None, {"input_ids": np.array([[token]], dtype=np.int64), **past})
        for n, v in zip(past_names[1:], outputs[1:]):
            past[n.replace("present.", "past_key_values.")] = v
        logits = outputs[0][0, -1]
    return tokens, probabilities


def load_sessions(model_dir: Path, threads: int = 4):
    """The encoder, first-step decoder and with-past decoder sessions of a staged checkpoint."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return tuple(ort.InferenceSession(str(Path(model_dir) / name), options, providers=["CPUExecutionProvider"])
                 for name in _GRAPHS)


def special_ids(model_dir: Path) -> tuple[int, int]:
    """`(decoder_start_token_id, eos_token_id)` from the generation_config.json of a staged checkpoint."""
    import json

    generation = json.loads((Path(model_dir) / "generation_config.json").read_text())
    return int(generation["decoder_start_token_id"]), int(generation["eos_token_id"])


class TrOcr(ExportedModel):
    """One TrOCR checkpoint."""

    tracked_patterns = ExportedModel.tracked_patterns + ("sentencepiece.bpe.model",)

    def __init__(self, name: str) -> None:
        self.name = name
        self.repo_id = f"inference4j/{name}"
        self.source_repo = f"microsoft/{name}"
        self.checkpoint = _CHECKPOINTS[name]
        self.revision = self.checkpoint.revision

    def stage(self, staging_dir: Path) -> None:
        from optimum.exporters.onnx import main_export

        print(f"  Exporting {self.source_repo}@{self.revision[:8]} to ONNX (encoder, decoder, decoder with past)...")
        main_export(
            model_name_or_path=self.source_repo,
            revision=self.revision,
            output=staging_dir,
            task="image-to-text-with-past",
            no_post_process=True,   # no decoder_model_merged.onnx: inference4j runs the two decoders
        )

        tokenizer = _SIZES[self.checkpoint.size]["tokenizer"]
        keep = set(_GRAPHS) | set(_CONFIG_FILES) | set(_TOKENIZER_FILES[tokenizer])
        for path in staging_dir.iterdir():
            if path.is_file() and path.name not in keep:
                path.unlink()
        missing = sorted(keep - {p.name for p in staging_dir.iterdir()})
        if missing:
            raise RuntimeError(f"{self.name}: the export did not write {missing}")

        self._smoke_test(staging_dir)

    def _smoke_test(self, staging_dir: Path) -> None:
        """The staged graphs must generate the tokens transformers generates for the same pixels."""
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        processor = TrOCRProcessor.from_pretrained(self.source_repo, revision=self.revision, use_fast=False)
        model = VisionEncoderDecoderModel.from_pretrained(self.source_repo, revision=self.revision).eval()
        pixel_values = processor(images=smoke_image(), return_tensors="pt").pixel_values
        with torch.no_grad():
            generated = model.generate(pixel_values, max_new_tokens=_SMOKE_MAX_NEW_TOKENS,
                                       num_beams=1, do_sample=False)[0].tolist()
        _, eos = special_ids(staging_dir)
        expected = generated[1:]                      # drop the decoder start token
        if eos in expected:
            expected = expected[:expected.index(eos)]

        tokens, _ = greedy_decode(staging_dir, pixel_values.numpy(), _SMOKE_MAX_NEW_TOKENS)
        text = processor.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        print(f"  Smoke test: {len(tokens)} tokens, {text!r}")
        if tokens != expected:
            raise RuntimeError(f"{self.name}: ONNX generated {tokens}, transformers {expected}")

    def render_card(self) -> str:
        c = self.checkpoint
        s = _SIZES[c.size]
        factory = f"{c.size}{c.script.capitalize()}"
        if c.script == "handwritten":
            reads = "handwritten English text"
            fine_tuned = (
                "fine-tuned on the [IAM Handwriting Database](https://fki.tic.heia-fr.ch/databases/"
                "iam-handwriting-database) (English handwriting by 657 writers)"
            )
            data_note = (
                "The IAM database is published for non-commercial research. That restriction is the "
                "dataset's; the weights themselves are MIT-licensed. Check that it suits your use."
            )
        else:
            reads = "printed English text, receipts in particular"
            fine_tuned = (
                "fine-tuned on [SROIE](https://rrc.cvc.uab.es/?ch=13) (scanned English receipts, ICDAR 2019)"
            )
            data_note = (
                "SROIE was published for the ICDAR 2019 competition on scanned receipts; its terms are the "
                "competition's, not a standard open license. Check that it suits your use."
            )
        if c.card_license:
            license_text = (
                f"MIT, as declared on the [upstream model card](https://huggingface.co/{self.source_repo}). "
            )
        else:
            license_text = (
                f"MIT. The [upstream model card](https://huggingface.co/{self.source_repo}) declares no license "
                f"of its own; the checkpoint is the Hugging Face conversion of `{self.name}.pt` from the "
                f"[TrOCR model zoo]({_UNILM}), which Microsoft publishes under the MIT License of the "
                "[unilm repository](https://github.com/microsoft/unilm/blob/master/LICENSE). "
            )
        if s["tokenizer"] == "unigram":
            tokenizer_rows = (
                "| `tokenizer.json` | SentencePiece Unigram tokenizer (the checkpoint's `sentencepiece.bpe.model`, "
                "converted with XLM-RoBERTa's id layout). Special ids: `<s>` 0, `<pad>` 1, `</s>` 2, `<unk>` 3, "
                "`<mask>` 64001 |"
            )
            decode_text = (
                "join the pieces, turn `▁` into a space and drop the leading space. Ids from 64,002 to 64,043 "
                "have no piece (fairseq padding entries) and are skipped"
            )
        else:
            tokenizer_rows = (
                "| `vocab.json`, `merges.txt` | RoBERTa byte-level BPE vocabulary. Special ids: `<s>` 0, `<pad>` 1, "
                "`</s>` 2, `<unk>` 3, `<mask>` 50264 |"
            )
            decode_text = "concatenate the tokens and map the byte-level characters back to UTF-8 (`Ġ` is a space)"
        if c.size == "small":
            color_text = (
                "This checkpoint was fine-tuned on gray scans and depends on it: it misreads a line in blue ink or "
                "on yellowed paper, and reads the same line correctly once it is gray. inference4j therefore turns "
                "every line gray first (Pillow's `convert(\"L\")`, repeated in the three channels); do the same "
                "when running the graphs yourself. A gray image is not changed by it."
            )
        else:
            color_text = (
                "inference4j turns every line gray first (Pillow's `convert(\"L\")`, repeated in the three "
                "channels), because the small TrOCR checkpoints misread colored ink. This checkpoint reads colored "
                "lines either way."
            )
        agreement = (
            "The same tokens as the PyTorch checkpoint on each of 500 IAM test lines (greedy decoding, ONNX Runtime "
            f"1.28 on CPU); first-step logits within {c.logit_diff}, confidences within 0.0001"
        )

        return f"""\
---
library_name: onnx
tags:
  - trocr
  - ocr
  - text-recognition
  - {c.script}
  - vision-encoder-decoder
  - image-to-text
  - onnx
  - inference4j
license: mit
pipeline_tag: image-to-text
language:
  - en
base_model: {self.source_repo}
---

# TrOCR {c.size} ({c.script}) — ONNX

ONNX export of [{self.source_repo}](https://huggingface.co/{self.source_repo}) by Microsoft: a transformer \
that reads one line of {reads} from an image. TrOCR ([Li et al., 2021]({_PAPER})) pairs an image encoder with \
a text decoder that writes the line token by token.

Exported for use with [inference4j](https://github.com/inference4j/inference4j), an inference-only AI library \
for Java.

## Original Source

- **Repository:** [{self.source_repo}](https://huggingface.co/{self.source_repo}) at `{c.revision[:8]}`
- **Code and original checkpoints:** [microsoft/unilm, trocr]({_UNILM})
- **License:** MIT

## Usage with inference4j

```java
try (var recognizer = TrOcrRecognizer.{factory}().build()) {{
    RecognizedText line = recognizer.recognize(lineImage);   // an image of one line of text
    System.out.println(line.text());
}}
```

The model reads a single line. For a page, find the lines first:

```java
try (var ocr = OcrPipeline.builder()
        .recognizer(TrOcrRecognizer.{factory}().build())
        .build()) {{
    for (TextLine line : ocr.read(Path.of("page.jpg"))) {{
        System.out.println(line.text());
    }}
}}
```

## Files

| File | Content |
|------|---------|
| `encoder_model.onnx` | Image encoder: `pixel_values` `[batch, 3, 384, 384]` float32 -> `last_hidden_state` {s["hidden_states"]} |
| `decoder_model.onnx` | Decoder, first step: `input_ids` `[batch, sequence]` int64, `encoder_hidden_states` -> `logits`, `present.N.{{decoder,encoder}}.{{key,value}}` |
| `decoder_with_past_model.onnx` | Decoder with KV cache: `input_ids` `[batch, 1]`, `past_key_values.N.{{decoder,encoder}}.{{key,value}}` -> `logits`, `present.N.decoder.{{key,value}}` |
| `config.json` | Model configuration; `decoder.max_position_embeddings` is 512 |
| `generation_config.json` | `decoder_start_token_id` (2) and `eos_token_id` (2), both `</s>` |
| `preprocessor_config.json` | Image preprocessing: size, resampling filter, mean and standard deviation |
{tokenizer_rows}

The decoders have no `encoder_attention_mask` input: an image has no padding.

## Inference

1. Convert the line image to RGB and resize it to 384 × 384 without keeping its aspect ratio, as Pillow's \
`Image.resize` does: {s["processor"]}.
2. Scale to `[0, 1]` and normalize each channel with mean 0.5 and standard deviation 0.5 (`pixel / 127.5 - 1`), \
in channels-first layout.
3. Run the encoder once, then the decoder from `decoder_start_token_id` (2, `</s>`), taking the most likely \
token at each step until `eos_token_id` (2) is produced. The first step uses `decoder_model.onnx`; later steps \
feed its `present.*` outputs to `decoder_with_past_model.onnx` as `past_key_values.*`.
4. Decode the tokens: {decode_text}.

**Line length.** Hugging Face's `generate` stops at a total length of 20 tokens unless told otherwise, which \
cuts long lines short; inference4j reads up to 64 tokens by default.

**Color.** {color_text}

## Model Details

| Property | Value |
|----------|-------|
| Architecture | {s["architecture"]}; {s["parameters"]} parameters |
| Task | Text recognition of one line ({c.script}, English) |
| Input | One RGB line image, resized to 384 × 384 |
| Tokenizer | {s["tokenizer_text"]} |
| Precision | float32 |
| Reported accuracy | {c.upstream_metric} |
| Agreement with PyTorch | {agreement} |
| Original framework | PyTorch (fairseq, converted to transformers) |
| Export method | Hugging Face Optimum, `image-to-text-with-past` |

## Training data

Pre-trained on synthetic printed and handwritten text lines, then {fine_tuned}. {data_note}

## License

{license_text}Original model by [Microsoft]({_UNILM}); see the \
[TrOCR paper]({_PAPER}) for details.
"""


for _name in _CHECKPOINTS:
    register(TrOcr(_name))
