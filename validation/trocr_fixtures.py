"""Line images and reference readings for inference4j's `TrOcrRecognizerModelTest`.

IAM and SROIE images cannot be redistributed, so the Java model tests read lines rendered here instead: a
handwritten note and two single lines in open handwriting fonts, and a receipt line in a typewriter font. The
fonts are from google/fonts at a pinned commit, each under the SIL Open Font License, and are checked by sha256;
a rendered image is not covered by a font's license.

For every image the script records what transformers reads with each checkpoint (greedy `generate`, at most 64
new tokens) from the image turned gray, which is what `TrOcrRecognizer` feeds the model by default, and from
the image in color, which shows why: the small checkpoints misread colored ink.

    .venv/bin/python validation/trocr_fixtures.py OUT_DIR

writes `OUT_DIR/*.png` and `OUT_DIR/trocr-lines.json`. Copy them to
`inference4j-core/src/modelTest/resources/fixtures/` in the inference4j repository.
"""

import argparse
import datetime
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MAX_NEW_TOKENS = 64
FONTS_COMMIT = "ff5f6bca9517e1875f133deba6cc680c1212a936"  # google/fonts
FONTS = {
    "patrick-hand": ("ofl/patrickhand/PatrickHand-Regular.ttf",
                     "0f173b3e6cb6d1af25babf7f0057c5ac4ee11f9992b0469bb817e967ef4ad0fc"),
    "caveat": ("ofl/caveat/Caveat%5Bwght%5D.ttf",
               "0bdb6b660482d31531b3945849fba5916b3ef8695da7024a9e6b9ee3c4157988"),
    "kalam": ("ofl/kalam/Kalam-Regular.ttf",
              "57cecb63d4608019371954274ae1d8c397764debd5b19d4a33c1efa4dc923c0b"),
    "courier-prime": ("ofl/courierprime/CourierPrime-Regular.ttf",
                      "72f793376f8e2841656bf21d77a5de010f2929bd6956a22ee848ad0c7eb978af"),
}

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
BLUE_INK = (24, 44, 150)
PENCIL = (70, 70, 70)
CREAM = (250, 247, 238)

# A note of four lines, written in blue ink on cream paper: the page OcrPipeline reads
NOTE_LINES = [
    "The meeting was moved to Thursday at ten.",
    "Please bring the signed forms with you.",
    "We walked along the river until sunset.",
    "Call me when you arrive at the station.",
]

# (file, font, size, ink, paper, text, the checkpoints that read it)
LINES = [
    ("trocr-handwritten-blue.png", "caveat", 64, BLUE_INK, WHITE,
     "She left the keys on the kitchen table.", "handwritten"),
    ("trocr-handwritten-pencil.png", "kalam", 48, PENCIL, WHITE,
     "Nothing is as far away as one minute ago.", "handwritten"),
    ("trocr-printed-receipt.png", "courier-prime", 40, BLACK, WHITE,
     "TOTAL AMOUNT DUE 24.90", "printed"),
]


def font_file(cache: Path, key: str) -> Path:
    path, sha256 = FONTS[key]
    target = cache / Path(path).name.replace("%5Bwght%5D", "")
    if not target.exists():
        cache.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/google/fonts/{FONTS_COMMIT}/{path}"
        print(f"  Downloading {url}")
        urllib.request.urlretrieve(url, target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if sha256 is not None and digest != sha256:
        raise RuntimeError(f"{target.name}: sha256 {digest} does not match the pinned {sha256}")
    return target


def render_line(cache: Path, key: str, size: int, ink, paper, text: str):
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(str(font_file(cache, key)), size)
    left, top, right, bottom = font.getbbox(text)
    image = Image.new("RGB", (right - left + 40, bottom - top + 30), paper)
    ImageDraw.Draw(image).text((20 - left, 15 - top), text, fill=ink, font=font)
    return image


def render_note(cache: Path):
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(str(font_file(cache, "patrick-hand")), 52)
    image = Image.new("RGB", (1000, 120 + 110 * len(NOTE_LINES)), CREAM)
    draw = ImageDraw.Draw(image)
    for row, text in enumerate(NOTE_LINES):
        draw.text((60 + 14 * (row % 2), 70 + 110 * row), text, fill=BLUE_INK, font=font)
    return image


def read(model, processor, image, device):
    import torch

    eos = model.generation_config.eos_token_id
    pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
    with torch.no_grad():
        generated = model.generate(pixel_values, max_new_tokens=MAX_NEW_TOKENS, num_beams=1, do_sample=False,
                                   output_scores=True, return_dict_in_generate=True)
    tokens = generated.sequences[0].tolist()[1:]
    if eos in tokens:
        tokens = tokens[:tokens.index(eos)]
    probabilities = [float(torch.softmax(generated.scores[k][0].double(), dim=-1)[token])
                     for k, token in enumerate(tokens)]
    return {
        "text": processor.batch_decode(generated.sequences, skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False)[0],
        "tokens": tokens,
        "confidence": round(sum(probabilities) / len(probabilities), 6) if probabilities else 0.0,
    }


def main():
    import torch
    import transformers
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    from exporter.models.trocr import _CHECKPOINTS

    parser = argparse.ArgumentParser()
    parser.add_argument("out", help="where the images and trocr-lines.json are written")
    parser.add_argument("--fonts", default="output/fonts", help="font download cache")
    args = parser.parse_args()
    out, cache = Path(args.out), Path(args.fonts)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    images = {}
    for file, font, size, ink, paper, text, script in LINES:
        images[file] = (render_line(cache, font, size, ink, paper, text), text, script)
        images[file][0].save(out / file)
    note = render_note(cache)
    note.save(out / "trocr-handwritten-note.png")

    lines = {file: {"written": text, "script": script, "checkpoints": {}}
             for file, (_, text, script) in images.items()}
    for name, checkpoint in _CHECKPOINTS.items():
        repo = f"microsoft/{name}"
        processor = TrOCRProcessor.from_pretrained(repo, revision=checkpoint.revision, use_fast=False)
        model = VisionEncoderDecoderModel.from_pretrained(repo, revision=checkpoint.revision).eval()
        for file, (image, _, script) in images.items():
            if script != checkpoint.script:
                continue
            gray = read(model, processor, image.convert("L").convert("RGB"), "cpu")
            gray["text_in_color"] = read(model, processor, image, "cpu")["text"]
            lines[file]["checkpoints"][name] = gray
            print(f"{name:26s} {file:30s} {gray['text']!r} ({gray['confidence']:.4f}); "
                  f"in color {gray['text_in_color']!r}")

    (out / "trocr-lines.json").write_text(json.dumps({
        "meta": {
            "generated": datetime.date.today().isoformat(),
            "generator": "onnx-exporter validation/trocr_fixtures.py",
            "reference": f"transformers {transformers.__version__} VisionEncoderDecoderModel.generate, fp32, "
                         f"torch {torch.__version__}, cpu; greedy, max_new_tokens={MAX_NEW_TOKENS}",
            "fonts": f"google/fonts@{FONTS_COMMIT}: " + ", ".join(Path(path).name.replace("%5Bwght%5D", "")
                                                               for path, _ in FONTS.values())
                     + " (SIL Open Font License 1.1)",
            "fields": {
                "written": "the text rendered into the image",
                "text": "read from the image turned gray with Pillow's convert('L'), as TrOcrRecognizer does "
                        "by default",
                "tokens": "the token ids of that reading, without the start and end tokens",
                "confidence": "the mean softmax probability of those tokens",
                "text_in_color": "read from the image as it is, which is TrOcrRecognizer with grayscale(false)",
            },
            "note": {"image": "trocr-handwritten-note.png", "written": NOTE_LINES},
        },
        "lines": lines,
    }, ensure_ascii=False, indent=1) + "\n")
    print(f"fixtures -> {out}")


if __name__ == "__main__":
    main()
