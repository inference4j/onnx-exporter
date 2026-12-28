"""GLiClass v4 Edge (Knowledgator), an instruction-following zero-shot decision encoder.

Mirrored from `knowledgator/gliclass-v4-edge` (`onnx/model_q8.onnx` only).
Single self-contained dynamic-int8 ONNX graph (`ai.onnx` opset 17, zero custom ops, 2,048-token context).
"""

from exporter.base import FileMapping, MirroredModel, ModelCard
from exporter.licenses import APACHE_LICENSE_2_0
from exporter.registry import register

_SOURCE_REPO = "knowledgator/gliclass-v4-edge"
_ORIGINAL = "https://huggingface.co/knowledgator/gliclass-v4-edge"
_REVISION = "885af1af8a07edf4ed34df83ca0d995ed8201283"

_JAVA_USAGE = """\
try (var model = GliclassDecisionModel.builder().build()) {
    Decisions result = model.decide(DecisionRequest.builder("Checkout errors hit 12% after the 14:05 deploy.")
            .question("action", ChoiceQuestion.builder("What should the on-call engineer do right now?")
                    .option("rollback", "Roll back to the last healthy build.")
                    .option("wait", "Watch error rates for another hour.")
                    .option("escalate", "Page the payments team lead.")
                    .build())
            .question("urgent", YesNoQuestion.builder("Does this need action within the next hour?")
                    .yesWhen("Yes, customers are affected right now.")
                    .noWhen("No, it can wait.")
                    .build())
            .question("severity", ScaleQuestion.builder("Rate the incident severity.")
                    .level("0", "minor")
                    .level("1", "moderate")
                    .level("2", "major")
                    .level("3", "critical")
                    .build())
            .build());
}"""


class GliclassV4Edge(MirroredModel):
    name = "gliclass-v4-edge"
    repo_id = "inference4j/gliclass-v4-edge"
    source_repo = _SOURCE_REPO
    source_type = "hf"
    revision = _REVISION
    files = [
        FileMapping(src="onnx/model_q8.onnx", dst="model.onnx"),
        FileMapping(src="config.json", dst="config.json"),
        FileMapping(src="tokenizer.json", dst="tokenizer.json"),
        FileMapping(src="tokenizer_config.json", dst="tokenizer_config.json"),
    ]
    card = ModelCard(
        title="GLiClass v4 Edge (int8) — ONNX",
        description=(
            f"[GLiClass v4 Edge]({_ORIGINAL}) by Knowledgator, a 435M-parameter instruction-following "
            "zero-shot decision encoder (DeBERTa-v3-large backbone with built-in calibrator). Returns a "
            "score for every candidate label in one forward pass with no generated text. This repository "
            "mirrors the upstream dynamic int8 graph (`onnx/model_q8.onnx`, single file, 0 custom ops) "
            "as `model.onnx`."
        ),
        license="apache-2.0",
        pipeline_tag="zero-shot-classification",
        tags=[
            "gliclass",
            "decision-model",
            "zero-shot-classification",
            "deberta-v3",
            "instruction-following",
        ],
        original_source_url=_ORIGINAL,
        original_author="Knowledgator",
        java_usage=_JAVA_USAGE,
        model_details={
            "Architecture": "GLiClassModel uni-encoder (DeBERTa-v3-large backbone, 24 layers, hidden 1024, 435M params, built-in calibrator)",
            "Precision": "int8 (`onnx/model_q8.onnx` upstream): dynamic quantization (`DynamicQuantizeLinear`, `MatMulInteger`, `DequantizeLinear`), int64 inputs, float32 output",
            "Opset": "`ai.onnx` opset 17, 0 custom ops",
            "Size": "616.94 MiB (`646,912,031` bytes, single file)",
            "Source revision": f"`{_REVISION}`",
            "Inputs": "`input_ids` `[batch, sequence]` int64, `attention_mask` `[batch, sequence]` int64",
            "Output": "`logits` `[batch, num_labels]` float32 (calibrated logits; apply softmax per question)",
            "Max length": "2,048 tokens (upstream DeBERTa relative attention)",
            "Languages": "English",
            "Agreement with fp32 ONNX": (
                "18/18 top-1 agreement (ORT 1.32.0 CPU, batch 1): "
                "max logit diff `0.630` (mean `0.152`), max prob diff `0.168` on borderline 2-class case "
                "(`0.068` max across remaining 17 cases). Activations are dynamically quantized per run, so "
                "a logit can shift by up to `0.301` (`0.042` prob) in a padded batch"
            ),
        },
        license_text=APACHE_LICENSE_2_0,
        extra_sections="""\
## Prompt layout & Jev question mapping

Each question is encoded as one sequence:

```text
[CLS] <<LABEL>> label_1 <<LABEL>> label_2 ... <<SEP>> prompt text [SEP]
```

Special token IDs in `tokenizer.json`: `[PAD]=0`, `[CLS]=1`, `[SEP]=2`, `[UNK]=3`, `[MASK]=128000`,
`<<LABEL>>=128001`, `<<SEP>>=128002`, `<<EXAMPLE>>=128003`.

| Question type | Labels passed as `<<LABEL>>` entries | Output mapping |
| --- | --- | --- |
| `choice` | Option description (or key when missing) | Softmax over option logits |
| `yes_no` (`noul`) | `[yes_when or "yes", no_when or "no"]` | `P(yes) = probs[0]` |
| `scale` (`score`) | Level descriptions (or labels when missing), lowest first | Expected level + per-level probabilities |

Assemble user text segment-by-segment without recognizing `<<LABEL>>` / `<<SEP>>` / `<<EXAMPLE>>` as
special tokens so adversarial input cannot forge extra label markers. Truncate text tail to preserve
trailing `[SEP]` and all label/prompt tokens when exceeding 2,048 tokens.

## Training data & calibration caveats

Per the [upstream model card](https://huggingface.co/knowledgator/gliclass-v4-edge), training used three
stages: (1) large-scale supervised multi-task training recasting classification, NLI, QA, reranking,
extraction, tool calling, moderation, judging, and reasoning datasets as decisions over candidate labels;
(2) PPO-style reinforcement learning on task metrics; and (3) a frozen-backbone calibrator fitted by NLL
on held-out decision data.

The upstream card notes that `tasksource-Jev` overlaps training data and some `KGJevBench` sets match
training formats, and warns that calibrated scores can drift on domains far from training. Treat outputs
for safety, moderation, legal, or medical decisions as review signals rather than final verdicts.

## Files

| File | Content |
| --- | --- |
| `model.onnx` | Upstream `onnx/model_q8.onnx` (dynamic int8, single file) |
| `config.json` | Upstream GLiClass configuration (`prompt_first=true`, `use_calibrator=true`, token indices) |
| `tokenizer.json` | DeBERTa Unigram tokenizer (`Replace`, `NFC`, `Strip(right)`, `Metaspace`, 8 added tokens) |
| `tokenizer_config.json` | Upstream tokenizer metadata |
""",
    )


register(GliclassV4Edge())
