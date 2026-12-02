"""The Qwen3-VL mirror changes max_pixels in processor_config.json and nothing else."""

import json

import pytest

from exporter.models.qwen3_vl_2b_instruct import MAX_PIXELS, UPSTREAM_MAX_PIXELS, lower_max_pixels


def _config(max_pixels: int, newline: str = "\r\n") -> str:
    config = {
        "processor": {
            "name": "qwen3_vl_image_processor",
            "transforms": [
                {"operation": {"name": "decode_image", "type": "DecodeImage", "attrs": {"color_space": "RGB"}}},
                {"operation": {"name": "resize", "type": "Resize", "attrs": {
                    "width": 540, "height": 360, "smart_resize": 1,
                    "min_pixels": 3136, "max_pixels": max_pixels, "patch_size": 16, "merge_size": 2,
                }}},
            ],
        }
    }
    return json.dumps(config, indent=2).replace("\n", newline)


def test_rewrites_only_max_pixels_and_keeps_line_endings():
    source = _config(UPSTREAM_MAX_PIXELS)

    rewritten = lower_max_pixels(source)

    assert rewritten == _config(MAX_PIXELS)
    assert rewritten.count("\r\n") == source.count("\r\n")
    assert MAX_PIXELS == 1310720


def test_refuses_an_unexpected_upstream_value():
    with pytest.raises(RuntimeError, match="expected upstream"):
        lower_max_pixels(_config(4_000_000))
