"""Greedy reference run of an onnxruntime-genai vision-language model folder, for parity with inference4j.

Runs the upstream onnxruntime-genai Python package (the version inference4j's Java jar is built from, 0.17.0)
on one image and prompt with `do_sample=False`, every session capped at 4 intra-op threads, and prints the
prompt length, the generated token ids and the decoded text as JSON. Compare the ids with the same run
through the Java binding (`MultiModalProcessor.processImages` + `Generator`): greedy decoding on the same
files should give identical ids.

    python validation/qwen3_vl_genai_parity.py <model-dir> <image> "Describe this image."

The default template is the Qwen3-VL single-image prompt used by inference4j's preset.
"""

import argparse
import json
import time

import onnxruntime_genai as og

QWEN3_VL_TEMPLATE = (
    "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{prompt}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
THREADS = {"session_options": {"intra_op_num_threads": 4}}


def run(model_dir: str, image: str, prompt: str, max_length: int, template: str) -> dict:
    config = og.Config(model_dir)
    config.overlay(json.dumps({"model": {"decoder": THREADS, "vision": THREADS, "embedding": THREADS}}))
    model = og.Model(config)
    processor = model.create_multimodal_processor()
    tokenizer = og.Tokenizer(model)

    full_prompt = template.format(prompt=prompt)
    inputs = processor(full_prompt, images=og.Images.open(image))

    params = og.GeneratorParams(model)
    params.set_search_options(do_sample=False, max_length=max_length)
    generator = og.Generator(model, params)

    start = time.perf_counter()
    generator.set_inputs(inputs)
    prompt_tokens = len(generator.get_sequence(0))
    while not generator.is_done():
        generator.generate_next_token()
    seconds = time.perf_counter() - start

    sequence = [int(t) for t in generator.get_sequence(0)]
    generated = sequence[prompt_tokens:]
    return {
        "image": image,
        "prompt": prompt,
        "genai_version": og.__version__,
        "prompt_tokens": prompt_tokens,
        "text_only_tokens": len(tokenizer.encode(full_prompt)),
        "generated_tokens": len(generated),
        "token_ids": generated,
        "text": tokenizer.decode(generated),
        "seconds": round(seconds, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model_dir")
    parser.add_argument("image")
    parser.add_argument("prompt")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--template", default=QWEN3_VL_TEMPLATE)
    args = parser.parse_args()
    print(json.dumps(run(args.model_dir, args.image, args.prompt, args.max_length, args.template)))


if __name__ == "__main__":
    main()
