"""BGE reranker v2 m3 (BAAI), a multilingual XLM-RoBERTa cross-encoder, mirrored from onnx-community.

One repository per precision, the way inference4j presets resolve: a preset is a model id, and every model id
holds one `model.onnx`.

- `inference4j/bge-reranker-v2-m3`: int8 (default). Upstream `onnx/model_int8.onnx`, which is byte-identical
  to `onnx/model_quantized.onnx` (same LFS sha256): dynamic quantization with symmetric int8 weights, per
  channel. `onnx/model_uint8.onnx` (asymmetric uint8) is a different graph and is not used.
- `inference4j/bge-reranker-v2-m3-fp16`: upstream `onnx/model_fp16.onnx`, float16 weights with float32
  inputs and outputs.

There is no fp32 preset: the fp32 graph is 2.27 GB with external data.
"""

from exporter.base import FileMapping, MirroredModel, ModelCard
from exporter.registry import register

_SOURCE_REPO = "onnx-community/bge-reranker-v2-m3-ONNX"
_ORIGINAL = "https://huggingface.co/BAAI/bge-reranker-v2-m3"

# Files the Java side reads besides the graph. tokenizer.json is the XLM-R SentencePiece Unigram tokenizer
# with the pair template `<s> A </s></s> B </s>`; it matches BAAI's tokenizer.json (same vocabulary and
# scores up to float printing, same normalizer and post-processor).
_SIDE_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]

_PRESETS = {
    # suffix -> (upstream graph, precision label, approximate size)
    "": ("onnx/model_int8.onnx", "int8", "571 MB"),
    "-fp16": ("onnx/model_fp16.onnx", "fp16", "1.14 GB"),
}

# Measured by validation/bge_reranker_v2_m3_validate.py: 31 query-passage pairs in English, Portuguese, German,
# Chinese and Japanese (up to 512 tokens), batch 1, ONNX Runtime 1.28.0 CPU vs fp32 PyTorch.
_AGREEMENT = {
    "int8": (
        "max logit difference 0.41 (mean 0.13), max score difference 0.027; same ranking for every query. "
        "Activations are quantized per batch, so a logit can shift by up to about 0.4 with the other pairs "
        "of a padded batch"
    ),
    "fp16": "max logit difference 0.0054, max score difference 0.0006; same ranking for every query",
}


class BgeRerankerV2M3(MirroredModel):
    """bge-reranker-v2-m3 at one precision."""

    source_repo = _SOURCE_REPO
    source_type = "hf"

    def __init__(self, suffix: str) -> None:
        graph, precision, size = _PRESETS[suffix]
        self.name = f"bge-reranker-v2-m3{suffix}"
        self.repo_id = f"inference4j/{self.name}"
        self.graph = graph
        self.precision = precision
        self.files = [FileMapping(src=graph, dst="model.onnx")] + [FileMapping(src=f, dst=f) for f in _SIDE_FILES]
        self.card = _card(self.name, graph, precision, size, default=(suffix == ""))


def _precision_text(precision: str, graph: str) -> str:
    if precision == "int8":
        return (
            f"int8 (`{graph}` upstream, identical to `onnx/model_quantized.onnx`): dynamic quantization, "
            "symmetric per-channel int8 weights, float32 inputs and outputs"
        )
    return f"fp16 (`{graph}` upstream): float16 weights, float32 inputs and outputs"


def _card(name: str, graph: str, precision: str, size: str, default: bool) -> ModelCard:
    if default:
        preset_line = "This is the default preset of `BgeSearchReranker` (int8)."
        builder = "BgeSearchReranker.builder().build()"
        other = (
            "An fp16 graph (1.14 GB) is published as "
            "[inference4j/bge-reranker-v2-m3-fp16](https://huggingface.co/inference4j/bge-reranker-v2-m3-fp16)."
        )
    else:
        preset_line = "This is the fp16 preset of `BgeSearchReranker`."
        builder = 'BgeSearchReranker.builder()\n        .modelId("inference4j/bge-reranker-v2-m3-fp16")\n        .build()'
        other = (
            "The int8 graph (571 MB, the default) is published as "
            "[inference4j/bge-reranker-v2-m3](https://huggingface.co/inference4j/bge-reranker-v2-m3)."
        )
    return ModelCard(
        title=f"bge-reranker-v2-m3 ({precision}) — ONNX",
        description=(
            f"[bge-reranker-v2-m3]({_ORIGINAL}) by BAAI, a multilingual cross-encoder (XLM-RoBERTa large, 568M "
            "parameters, initialized from bge-m3) that scores how relevant a passage is to a query. The ONNX "
            f"graph is the {precision} graph of the "
            f"[onnx-community export](https://huggingface.co/{_SOURCE_REPO}), mirrored unchanged. {preset_line}"
        ),
        license="apache-2.0",
        pipeline_tag="text-classification",
        tags=["cross-encoder", "reranking", "text-classification", "xlm-roberta", "multilingual", "bge"],
        original_source_url=_ORIGINAL,
        original_author="BAAI (ONNX export by onnx-community)",
        java_usage=f"""\
try (var reranker = {builder}) {{
    float score = reranker.score("What is the capital of France?",
            "Paris is the capital and largest city of France.");
    System.out.printf("Relevance: %.4f%n", score);   // sigmoid of the logit, in [0, 1]
}}""",
        model_details={
            "Architecture": "XLMRobertaForSequenceClassification, 24 layers, hidden 1024, 568M parameters",
            "Precision": _precision_text(precision, graph),
            "Size": size,
            "Agreement with fp32 PyTorch": _AGREEMENT[precision],
            "Inputs": "`input_ids` `[batch, sequence]` int64, `attention_mask` `[batch, sequence]` int64",
            "Output": "`logits` `[batch, 1]` float32, the raw relevance logit",
            "Score": "sigmoid(logit), as the upstream card recommends (FlagEmbedding `normalize=True`)",
            "Max length": "512 tokens per pair, as in the upstream usage examples (positions go to 8192)",
            "Languages": "Multilingual (XLM-RoBERTa vocabulary, 250,002 tokens)",
        },
        license_text=(
            "The bge-reranker-v2-m3 weights are licensed under the "
            "[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). Original model by "
            f"[BAAI]({_ORIGINAL}) ([FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding)); ONNX "
            f"conversion and quantization by [onnx-community](https://huggingface.co/{_SOURCE_REPO})."
        ),
        extra_sections=f"""\
## Training data

As stated by the upstream model card, the v2 rerankers are trained on a mixture of multilingual datasets:
[bge-m3-data](https://huggingface.co/datasets/Shitao/bge-m3-data), the Quora and FEVER training data, and
others. The model is initialized from [bge-m3](https://huggingface.co/BAAI/bge-m3).

## Files

| File | Content |
|---|---|
| `model.onnx` | The ONNX graph ({precision}, single file) |
| `tokenizer.json` | XLM-RoBERTa SentencePiece Unigram tokenizer, with the pair template |
| `tokenizer_config.json`, `special_tokens_map.json` | Special tokens: `<s>` 0, `<pad>` 1, `</s>` 2, `<unk>` 3 |
| `config.json` | The upstream model configuration |

## Inference

1. Tokenize the query and the passage as a pair with `tokenizer.json`:
   `<s> query </s></s> passage </s>`, ids `[0, query..., 2, 2, passage..., 2]`. There is no `token_type_ids`
   input.
2. Truncate the pair to at most 512 tokens (the passage first), pad with id `1` and mask the padding with
   `attention_mask = 0`.
3. The output `logits[i, 0]` is the raw relevance logit; higher means more relevant.
   `sigmoid(logit)` maps it to `[0, 1]`.

{other}
""",
    )


register(BgeRerankerV2M3(""))
register(BgeRerankerV2M3("-fp16"))
