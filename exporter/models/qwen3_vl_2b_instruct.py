"""Qwen3-VL-2B-Instruct, mirrored from onnx-community's prebuilt onnxruntime-genai export (INT4, CPU).

Every file is copied unchanged except `processor_config.json`, whose `max_pixels` is lowered from the
upstream 12,845,056 to 1,310,720 (about 1,280 image tokens). With the upstream budget a 12 MP photo
becomes about 11,750 image tokens: it exceeds a 4,096-token `max_length` at once, and with a larger
limit the vision prefill runs for minutes on CPU.
"""

import json
import re
from pathlib import Path

from exporter.base import FileMapping, MirroredModel, ModelCard
from exporter.registry import register

_PREFIX = "onnxruntime/cpu_and_mobile/cpu-int4-rtn-block-32"

# The image budget Qwen's own README uses as an example (`longest_edge = 1280 * 32 * 32`).
MAX_PIXELS = 1280 * 32 * 32
UPSTREAM_MAX_PIXELS = 12845056

_FILES = (
    "genai_config.json",
    "processor_config.json",
    "text.onnx",
    "text.onnx.data",
    "embedding.onnx",
    "embedding.onnx.data",
    "vision.onnx",
    "vision.onnx.data",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)

CHAT_TEMPLATE = (
    "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{prompt}<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def _resize_attrs(config: dict) -> dict:
    """The attrs of the processor's single Resize transform."""
    resizes = [
        t["operation"].get("attrs", {})
        for t in config["processor"]["transforms"]
        if t["operation"].get("type") == "Resize"
    ]
    if len(resizes) != 1:
        raise RuntimeError(f"expected one Resize transform in processor_config.json, found {len(resizes)}")
    return resizes[0]


def lower_max_pixels(text: str, max_pixels: int = MAX_PIXELS) -> str:
    """Rewrite `max_pixels` in processor_config.json text, leaving every other byte as it was.

    A textual replacement keeps upstream's formatting, so the published file differs from the
    source in that one number only. The result is parsed back to prove nothing else moved.
    """
    before = json.loads(text)
    current = _resize_attrs(before).get("max_pixels")
    if current != UPSTREAM_MAX_PIXELS:
        raise RuntimeError(
            f"processor_config.json max_pixels is {current}, expected upstream {UPSTREAM_MAX_PIXELS}; "
            "review the pixel budget before re-pinning"
        )

    pattern = re.compile(r'("max_pixels"\s*:\s*)' + str(current) + r"\b")
    rewritten, count = pattern.subn(lambda m: m.group(1) + str(max_pixels), text)
    if count != 1:
        raise RuntimeError(f"expected one max_pixels entry in processor_config.json, found {count}")

    after = json.loads(rewritten)
    _resize_attrs(before)["max_pixels"] = max_pixels
    if after != before:
        raise RuntimeError("processor_config.json changed beyond max_pixels")
    return rewritten


class Qwen3Vl2BInstruct(MirroredModel):
    name = "qwen3-vl-2b-instruct"
    repo_id = "inference4j/qwen3-vl-2b-instruct"
    source_repo = "onnx-community/Qwen3-VL-2B-Instruct-ONNX"
    source_type = "hf"
    # "Add response template (#4)", 2026-10-07: the folder was last changed by #1
    # ("Add optimized models for ORT GenAI", 2026-04-20).
    revision = "5dc9194ba42fa62c2f1440d98a71f7cd5280afe2"
    files = [FileMapping(src=f"{_PREFIX}/{name}", dst=name) for name in _FILES]

    def stage(self, staging_dir: Path) -> None:
        super().stage(staging_dir)
        path = staging_dir / "processor_config.json"
        # Bytes in and out: upstream uses CRLF line endings, which text mode would rewrite.
        path.write_bytes(lower_max_pixels(path.read_bytes().decode("utf-8")).encode("utf-8"))
        print(f"  processor_config.json: max_pixels {UPSTREAM_MAX_PIXELS} -> {MAX_PIXELS}")

    card = ModelCard(
        title="Qwen3-VL-2B-Instruct — ONNX (INT4, onnxruntime-genai)",
        description=(
            "INT4-quantized ONNX export of "
            "[Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct), "
            "a 2B-parameter vision-language model from the Qwen team (Alibaba Cloud), in "
            "[onnxruntime-genai](https://github.com/microsoft/onnxruntime-genai) format. "
            "Accepts one image and a text prompt and generates text: image description, visual Q&A, "
            "reading text in images. Optimized for CPU inference with INT4 RTN block-32 quantization.\n\n"
            "This is a mirror of the `onnxruntime/cpu_and_mobile/cpu-int4-rtn-block-32/` folder of "
            "[onnx-community/Qwen3-VL-2B-Instruct-ONNX](https://huggingface.co/onnx-community/Qwen3-VL-2B-Instruct-ONNX) "
            "at revision `5dc9194b`. Every file is byte-identical to the source except "
            "`processor_config.json`; see [Image size budget](#image-size-budget)."
        ),
        license="apache-2.0",
        pipeline_tag="image-text-to-text",
        tags=["image-text-to-text", "qwen3-vl", "vision", "multimodal", "onnxruntime-genai", "int4", "cpu"],
        original_source_url="https://huggingface.co/onnx-community/Qwen3-VL-2B-Instruct-ONNX",
        original_author="Qwen / onnx-community",
        java_usage="""\
try (var vision = VisionLanguageModel.builder()
        .model(ModelSources.qwen3Vl2B())
        .build()) {
    GenerationResult result = vision.generate(
            new VisionInput(Path.of("receipt.jpg"), "What is the total amount?"));
    System.out.println(result.text());
}""",
        model_details={
            "Architecture": "Qwen3-VL (2B parameters: ViT vision encoder with DeepStack, Qwen3 decoder, 28 layers)",
            "Task": "Image description, visual Q&A, text reading (OCR)",
            "onnxruntime-genai model type": "`qwen3_vl`",
            "Quantization": "INT4 RTN block-32 (text decoder)",
            "ONNX files": "3 models (`vision.onnx`, `embedding.onnx`, `text.onnx`), each with external data",
            "Image budget": f"`min_pixels` 3136, `max_pixels` {MAX_PIXELS} (upstream {UPSTREAM_MAX_PIXELS})",
            "Original framework": "PyTorch (transformers)",
        },
        license_text=(
            "The model weights are licensed under the "
            "[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0), as stated on "
            "[Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct). "
            "Original model by the [Qwen team, Alibaba Cloud](https://huggingface.co/Qwen); "
            "ONNX conversion by [onnx-community](https://huggingface.co/onnx-community). "
            "The source ONNX repository carries no license statement of its own.\n\n"
            "Training data: Qwen does not disclose the datasets used to train Qwen3-VL."
        ),
        extra_sections=f"""\
## Prompt format

`VisionLanguageModel` formats the prompt with the preset's chat template (one image, no system prompt):

```
{CHAT_TEMPLATE.rstrip(chr(10))}
```

The prompt must contain exactly one `<|vision_start|>...<|vision_end|>` pair per image; the processor
expands the single `<|image_pad|>` into one token per 32x32-pixel block of the resized image. Generation
stops at `<|im_end|>` (151645) or `<|endoftext|>` (151643).

## Decoding

`genai_config.json` keeps the upstream search defaults (`do_sample: true`, `temperature: 0.7`,
`top_k: 20`, `top_p: 0.8`). inference4j sets `do_sample` explicitly, so with its default
`temperature(0.0)` decoding is greedy and deterministic; a temperature above 0 samples.

## Image size budget

The only change from the source is `max_pixels` in the `Resize` step of `processor_config.json`:
{UPSTREAM_MAX_PIXELS} upstream, {MAX_PIXELS} here (`1280 * 32 * 32`, the budget Qwen's README uses as an example).
Images are resized (`smart_resize`) so that height and width are multiples of 32 and the area stays within
`min_pixels`..`max_pixels`; the image then costs `(H / 32) * (W / 32)` tokens, at most about 1,280 here.
With the upstream value a 12 MP photo becomes about 11,750 image tokens, which exceeds a 4,096-token
`max_length` and takes minutes of CPU prefill.

To restore full resolution, use the upstream `processor_config.json` (or your own `max_pixels`): copy this
repository's files into a local directory, replace `processor_config.json`, and load it through a local
model source with the chat template above, for example
`VisionLanguageModel.builder().modelSource(new LocalModelSource(parentDir)).modelId("qwen3-vl-2b-instruct")`
`.chatTemplate(...)`. Raise `maxLength` accordingly.
""",
    )


register(Qwen3Vl2BInstruct())
