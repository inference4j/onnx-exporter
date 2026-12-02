"""Parity of the g2p-en-us ONNX export against transformers.

Greedy-decodes about 1,000 words with the three exported graphs (encoder, decoder,
decoder with KV cache, the way inference4j runs them) and with
`BartForConditionalGeneration.generate`, and reports the exact-match rate. Also reports
the largest logit difference on the first decoding step, and, for information, how often
the model agrees with the lexicon entry the word came from.

    python -m exporter run g2p-en-us --stage-to /tmp/g2p
    python validation/g2p_en_us_parity.py /tmp/g2p/inference4j/g2p-en-us [--json out.json]
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exporter.models.g2p_en_us import G2pEnUs, UNK_TOKEN_ID, _greedy  # noqa: E402

# Names and rare words beyond the lexicons: Kitten TTS 2 sends exactly these to the BART.
EXTRA_WORDS = """
Kevin Klein Diego Paul Siobhan Niamh Saoirse Aoife Joaquin Xiomara Nguyen Thibault Wojciech
Przemyslaw Szczepanski Oyelaran Adebayo Chukwuemeka Nakamura Hiroshi Takahashi Yamamoto Zhao
Xiaoming Qiu Seo-yeon Jae-hyun Rahul Priyanka Venkatesh Sundaram Ramanujan Gauss Euler Noether
Lovelace Hopper Dijkstra Knuth Turing Shannon Feynman Schrodinger Heisenberg Planck Boltzmann
Maxwell Faraday Kepler Copernicus Galileo Fibonacci Archimedes Pythagoras Hypatia Avicenna
Leeuwenhoek Mendeleev Lavoisier Pasteur Curie Meitner Hodgkin Franklin Goodall Attenborough
inference4j kubectl nginx postgres kafka grafana webpack dockerfile async refactor
microservice middleware serializer deserialize tokenizer quantization embeddings
phonemizer vocoder spectrogram autoregressive transformer backpropagation hyperparameter
floccinaucinihilipilification antidisestablishmentarianism sesquipedalian defenestration
borborygmus callipygian lugubrious pulchritudinous quixotic syzygy xylophonist zeugma
onomatopoeia triskaidekaphobia hippopotomonstrosesquippedaliophobia pneumatic gnocchi
quinoa chipotle sriracha bruschetta espresso croissant jalapeno tzatziki shawarma pho
Worcestershire Leicester Loughborough Edinburgh Llanelli Aberystwyth Gloucester Greenwich
Reykjavik Eyjafjallajokull Tegucigalpa Ouagadougou Antananarivo Ljubljana Wroclaw Bydgoszcz
Szeged Plovdiv Thessaloniki Yogyakarta Chiangmai Kaohsiung Nagoya Sapporo Queenstown
Albuquerque Tucson Schenectady Poughkeepsie Wilkes-Barre Coeur Boise Spokane Kalamazoo
""".split()


def _words(lexicon_dir: Path, grapheme_chars: str, seed: int = 31) -> list[tuple[str, str, str | None]]:
    """(word, origin, lexicon phonemes or None), about 1,000 in all."""
    allowed = set(grapheme_chars[4:])

    def usable(w: str) -> bool:
        return 1 < len(w) <= 62 and set(w) <= allowed

    gold = json.loads((lexicon_dir / "us_gold.json").read_text(encoding="utf-8"))
    silver = json.loads((lexicon_dir / "us_silver.json").read_text(encoding="utf-8"))
    cmu = json.loads((lexicon_dir / "cmu_misaki_us.json").read_text(encoding="utf-8"))
    rng = random.Random(seed)

    def sample(lexicon: dict, n: int, exclude=()) -> list[tuple[str, str]]:
        keys = sorted(k for k, v in lexicon.items()
                      if isinstance(v, str) and usable(k) and k not in exclude)
        return [(k, lexicon[k]) for k in rng.sample(keys, n)]

    known = set(gold) | set(silver)
    known_lower = {k.lower() for k in known}
    words = [(w, "gold", p) for w, p in sample(gold, 400)]
    words += [(w, "silver", p) for w, p in sample(silver, 200)]
    cmu_only = {k: v for k, v in cmu.items() if k not in known_lower}
    words += [(w, "cmudict-only", p) for w, p in sample(cmu_only, 250)]
    extra = [w for w in dict.fromkeys(EXTRA_WORDS) if set(w) <= allowed]
    words += [(w, "names-rare", None) for w in extra]
    return words


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("staged", type=Path, help="staged inference4j/g2p-en-us directory")
    parser.add_argument("--json", type=Path, help="write per-word results here")
    args = parser.parse_args()

    import numpy as np
    import onnxruntime as ort
    import torch
    from transformers import BartForConditionalGeneration

    cfg = json.loads((args.staged / "config.json").read_text(encoding="utf-8"))
    model = G2pEnUs()
    torch_model = BartForConditionalGeneration.from_pretrained(
        model.source_repo, revision=model.revision).eval()
    g2i = {c: i for i, c in enumerate(cfg["grapheme_chars"]) if i > 3}
    i2p = {i: c for i, c in enumerate(cfg["phoneme_chars"]) if i > 3}

    def encode(word: str) -> list[int]:
        return [cfg["bos_token_id"]] + [g2i.get(c, UNK_TOKEN_ID) for c in word] + [cfg["eos_token_id"]]

    def reference(word: str) -> str:
        with torch.no_grad():
            gen = torch_model.generate(input_ids=torch.tensor([encode(word)]),
                                       max_length=cfg["max_position_embeddings"],
                                       num_beams=1, do_sample=False)
        return "".join(i2p.get(int(t), "") for t in gen[0])

    # First-step logits: ONNX encoder + decoder against the torch forward pass.
    enc = ort.InferenceSession(str(args.staged / "encoder_model.onnx"))
    dec = ort.InferenceSession(str(args.staged / "decoder_model.onnx"))
    max_logit_diff = 0.0

    words = _words(args.staged, cfg["grapheme_chars"])
    rows, by_origin = [], {}
    for word, origin, lexicon in words:
        ref = reference(word)
        got = _greedy(args.staged, word, cfg)
        ids = np.array([encode(word)], dtype=np.int64)
        mask = np.ones_like(ids)
        hidden = enc.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        onnx_logits = dec.run(["logits"], {
            "input_ids": np.array([[cfg["decoder_start_token_id"]]], dtype=np.int64),
            "encoder_attention_mask": mask, "encoder_hidden_states": hidden})[0]
        with torch.no_grad():
            torch_logits = torch_model(
                input_ids=torch.tensor(ids),
                decoder_input_ids=torch.tensor([[cfg["decoder_start_token_id"]]])).logits.numpy()
        max_logit_diff = max(max_logit_diff, float(np.abs(onnx_logits - torch_logits).max()))

        stats = by_origin.setdefault(origin, {"words": 0, "onnx_eq_torch": 0, "model_eq_lexicon": 0})
        stats["words"] += 1
        stats["onnx_eq_torch"] += got == ref
        if lexicon is not None:
            stats["model_eq_lexicon"] += ref.replace("ɾ", "T").replace("ʔ", "t") == lexicon
        rows.append({"word": word, "origin": origin, "onnx": got, "transformers": ref,
                     "lexicon": lexicon})

    total = len(rows)
    matches = sum(r["onnx"] == r["transformers"] for r in rows)
    print(f"words: {total}")
    print(f"ONNX greedy == transformers greedy: {matches}/{total} ({100 * matches / total:.2f}%)")
    print(f"max |logit diff|, first step: {max_logit_diff:.2e}")
    for origin, s in by_origin.items():
        line = f"  {origin:13s} {s['words']:4d} words, ONNX==torch {s['onnx_eq_torch']}"
        if origin != "names-rare":
            line += f", model==lexicon {s['model_eq_lexicon']} ({100 * s['model_eq_lexicon'] / s['words']:.1f}%)"
        print(line)
    for r in rows:
        if r["onnx"] != r["transformers"]:
            print(f"  MISMATCH {r['word']!r}: onnx {r['onnx']!r}, transformers {r['transformers']!r}")
    if args.json:
        args.json.write_text(json.dumps({"words": total, "exact_match": matches,
                                         "max_logit_diff": max_logit_diff, "by_origin": by_origin,
                                         "rows": rows}, ensure_ascii=False, indent=1),
                             encoding="utf-8")
    return 0 if matches == total else 1


if __name__ == "__main__":
    sys.exit(main())
