"""English (US) grapheme-to-phoneme data for inference4j's text-to-speech front end.

One repository holds everything the Java phonemizer reads, all in misaki's phoneme
alphabet:

- the character-level BART G2P `PeterReid/graphemes_to_phonemes_en_us`, exported with
  Optimum as encoder / decoder / decoder-with-past, for words no lexicon knows;
- misaki's `us_gold.json` and `us_silver.json` lexicons (hexgrad/misaki);
- `cmu_misaki_us.json`, CMUdict converted to misaki's alphabet, as bundled with
  Kitten TTS 2 (KittenML/kitten-tts-2-nano, `g2p/`).

The lock tracks the BART repository. The lexicons are pinned here by commit and sha256,
so staging fails if their bytes change.
"""

import json
import shutil
import urllib.request
from pathlib import Path

from exporter.base import ExportedModel, _verify_sha256
from exporter.models.flan_t5_small import _validate_encoder_decoder
from exporter.registry import register

MISAKI_COMMIT = "fba1236595f2d2bf21d414ba6e57d25256afada3"  # misaki 0.9.4 data
MISAKI_LEXICONS = {
    "us_gold.json": "dc414872a49a28ae6c141463d502fd945f3b2fde040484fdc47d00cc4612686f",
    "us_silver.json": "de8f67be911bb6c659187b4a65fd966b6a30e56350e0f790d763210b053ac475",
}
KITTEN_REPO = "KittenML/kitten-tts-2-nano"
KITTEN_REVISION = "0843ae614780b04e4260c91b601e374c4b81250d"
CMU_FILE = "g2p/cmu_misaki_us.json"
CMU_SHA256 = "ae564e1a76df3501058a5ec99d135d016759c9475042fb6c3811374daee1ef04"

# Unknown graphemes map to id 3. The upstream tokenizer reserves it but the config
# does not name it; config.json gets it so the Java side reads every special id.
UNK_TOKEN_ID = 3

# Staging compares a few greedy decodes with transformers; the 1,000-word parity check
# is validation/g2p_en_us_parity.py.
SMOKE_WORDS = ("hello", "phoneme", "inference", "Kevin", "Montgomery-Smith", "zyzzyva")


def _reference(source_repo: str, revision: str, words, cfg: dict) -> dict:
    """Greedy decodes from transformers, the way Kitten TTS 2 calls the model."""
    import torch
    from transformers import BartForConditionalGeneration

    model = BartForConditionalGeneration.from_pretrained(source_repo, revision=revision).eval()
    g2i = {c: i for i, c in enumerate(cfg["grapheme_chars"]) if i > 3}
    i2p = {i: c for i, c in enumerate(cfg["phoneme_chars"]) if i > 3}
    out = {}
    for word in words:
        ids = torch.tensor([[1] + [g2i.get(c, UNK_TOKEN_ID) for c in word] + [2]])
        with torch.no_grad():
            gen = model.generate(input_ids=ids, max_length=cfg["max_position_embeddings"],
                                 num_beams=1, do_sample=False)
        out[word] = "".join(i2p.get(int(t), "") for t in gen[0])
    return out


def _greedy(staging_dir: Path, word: str, cfg: dict) -> str:
    """Greedy decode one word with the three exported graphs."""
    import numpy as np
    import onnxruntime as ort

    g2i = {c: i for i, c in enumerate(cfg["grapheme_chars"]) if i > 3}
    i2p = {i: c for i, c in enumerate(cfg["phoneme_chars"]) if i > 3}
    enc = ort.InferenceSession(str(staging_dir / "encoder_model.onnx"))
    dec = ort.InferenceSession(str(staging_dir / "decoder_model.onnx"))
    dwp = ort.InferenceSession(str(staging_dir / "decoder_with_past_model.onnx"))

    ids = np.array([[cfg["bos_token_id"]] + [g2i.get(c, UNK_TOKEN_ID) for c in word]
                    + [cfg["eos_token_id"]]], dtype=np.int64)
    mask = np.ones_like(ids)
    hidden = enc.run(None, {"input_ids": ids, "attention_mask": mask})[0]
    names = [o.name for o in dec.get_outputs()]
    out = dec.run(None, {"input_ids": np.array([[cfg["decoder_start_token_id"]]], dtype=np.int64),
                         "encoder_attention_mask": mask, "encoder_hidden_states": hidden})
    past = {n.replace("present", "past_key_values"): v for n, v in zip(names[1:], out[1:])}
    tokens = []
    for _ in range(cfg["max_position_embeddings"] - 1):
        nxt = int(out[0][0, -1].argmax())
        if nxt == cfg["eos_token_id"]:
            break
        tokens.append(nxt)
        out = dwp.run(None, {"input_ids": np.array([[nxt]], dtype=np.int64),
                             "encoder_attention_mask": mask, **past})
        for n, v in zip([o.name for o in dwp.get_outputs()][1:], out[1:]):
            past[n.replace("present", "past_key_values")] = v
    return "".join(i2p.get(t, "") for t in tokens)


class G2pEnUs(ExportedModel):
    name = "g2p-en-us"
    repo_id = "inference4j/g2p-en-us"
    source_repo = "PeterReid/graphemes_to_phonemes_en_us"
    revision = "a5631b285d18d59483c32c0c3379cb9fac924f4b"

    def stage(self, staging_dir: Path) -> None:
        from huggingface_hub import hf_hub_download
        from optimum.exporters.onnx import main_export

        print("  Exporting the BART G2P to ONNX (encoder-decoder with KV cache)...")
        main_export(
            model_name_or_path=self.source_repo,
            revision=self.revision,
            output=staging_dir,
            task="text2text-generation-with-past",
            no_post_process=False,
        )
        for name in ("decoder_model_merged.onnx", "generation_config.json"):
            p = staging_dir / name
            if p.exists():
                p.unlink()

        # Upstream config.json, unchanged apart from the explicit unk id: it carries the
        # character maps (grapheme_chars, phoneme_chars), special ids and max length.
        src = hf_hub_download(repo_id=self.source_repo, filename="config.json",
                              revision=self.revision)
        cfg = json.loads(Path(src).read_text(encoding="utf-8"))
        cfg["unk_token_id"] = UNK_TOKEN_ID
        (staging_dir / "config.json").write_text(
            json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        for filename, sha256 in MISAKI_LEXICONS.items():
            url = (f"https://raw.githubusercontent.com/hexgrad/misaki/{MISAKI_COMMIT}"
                   f"/misaki/data/{filename}")
            dst = staging_dir / filename
            print(f"  Downloading {url} ...")
            urllib.request.urlretrieve(url, dst)
            _verify_sha256(dst, sha256)

        print(f"  Downloading {KITTEN_REPO}/{CMU_FILE} ...")
        src = hf_hub_download(repo_id=KITTEN_REPO, filename=CMU_FILE, revision=KITTEN_REVISION)
        dst = staging_dir / "cmu_misaki_us.json"
        shutil.copy2(src, dst)
        _verify_sha256(dst, CMU_SHA256)

        _validate_encoder_decoder(staging_dir)
        reference = _reference(self.source_repo, self.revision, SMOKE_WORDS, cfg)
        for word, expected in reference.items():
            got = _greedy(staging_dir, word, cfg)
            print(f"  {word!r} -> {got!r}")
            if got != expected:
                raise RuntimeError(f"G2P smoke test: {word!r} gave {got!r}, transformers {expected!r}")

    def render_card(self) -> str:
        return """\
---
library_name: onnx
tags:
  - text-to-speech
  - grapheme-to-phoneme
  - g2p
  - bart
  - encoder-decoder
  - onnx
  - inference4j
license: apache-2.0
language:
  - en
---

# English (US) G2P: BART fallback and lexicons — ONNX

Grapheme-to-phoneme data for American English, in the phoneme alphabet of \
[misaki](https://github.com/hexgrad/misaki), the alphabet Kokoro and Kitten TTS 2 were \
trained on. It holds three lexicons and a small character-level BART that guesses the \
pronunciation of words no lexicon contains.

Prepared for use with [inference4j](https://github.com/inference4j/inference4j), \
an inference-only AI library for Java.

## Files

| File | Content | Source |
|------|---------|--------|
| `encoder_model.onnx` | BART encoder | [PeterReid/graphemes_to_phonemes_en_us](https://huggingface.co/PeterReid/graphemes_to_phonemes_en_us), exported with Hugging Face Optimum |
| `decoder_model.onnx` | BART decoder, first step | same |
| `decoder_with_past_model.onnx` | BART decoder with KV cache | same |
| `config.json` | Upstream BART config: character maps (`grapheme_chars`, `phoneme_chars`), special token ids, `max_position_embeddings` (64). `unk_token_id` (3) added | same |
| `us_gold.json` | misaki gold lexicon, about 90,000 entries; homographs map to an object keyed by POS tag with a `DEFAULT` | [hexgrad/misaki](https://github.com/hexgrad/misaki/tree/fba1236595f2d2bf21d414ba6e57d25256afada3/misaki/data) at `fba1236` (misaki 0.9.4) |
| `us_silver.json` | misaki silver lexicon | same |
| `cmu_misaki_us.json` | CMUdict converted to misaki's alphabet | [KittenML/kitten-tts-2-nano](https://huggingface.co/KittenML/kitten-tts-2-nano/tree/0843ae614780b04e4260c91b601e374c4b81250d/g2p) at `0843ae6`, file `g2p/cmu_misaki_us.json` |

The lexicons are byte-identical copies of the upstream files.

## How the pieces fit

Kitten TTS 2 phonemizes English with misaki's lexicons first, then CMUdict for the words \
they lack, then the BART for the rest. The BART is the last stage because it guesses \
names poorly; CMUdict covers most of them.

The BART reads one word, character by character:

- input ids: `[1] + [grapheme_chars.index(c) for c in word] + [2]`, unknown characters \
map to 3; at most 62 characters per pass (64 positions, minus the two special tokens);
- greedy decoding from `decoder_start_token_id` (1) until `eos_token_id` (2), at most 64 \
positions;
- output: `phoneme_chars[id]` for every id above 3. Kitten then replaces `ɾ` with `T` and \
`ʔ` with `t`, the substitution misaki applies to its own lexicon output.

Both character strings start with four `_` placeholders for `<pad>`, `<s>`, `</s>` and \
`<unk>`, so a character's index in the string is its token id.

## Model Details

| Property | Value |
|----------|-------|
| Architecture | BART encoder-decoder, d_model 128, 1 encoder + 1 decoder layer, 1 attention head, about 0.75M parameters |
| Vocabulary | 63 ids shared by graphemes and phonemes |
| Training data | misaki's US gold and silver dictionaries, plus regular plurals derived from WikiText (per the upstream training script) |
| Original framework | PyTorch (transformers) |
| Export method | Hugging Face Optimum (encoder-decoder with KV cache) |

## License and provenance

- **BART weights**: Apache-2.0, as stated on \
[PeterReid/graphemes_to_phonemes_en_us](https://huggingface.co/PeterReid/graphemes_to_phonemes_en_us). \
Kitten TTS 2 bundles the same weights (identical `model.safetensors`).
- **`us_gold.json`, `us_silver.json`**: from [misaki](https://github.com/hexgrad/misaki) \
by hexgrad, Apache-2.0. The misaki repository does not list the sources its dictionaries \
were built from.
- **`cmu_misaki_us.json`**: converted by KittenML from the \
[CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict) and published with \
Kitten TTS 2 Nano, whose model card states Apache-2.0 for "the models, voice packs and \
the bundled G2P files". CMUdict itself is distributed under a BSD-style license; its \
notice follows.

```
Copyright (C) 1993-2015 Carnegie Mellon University. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
   The contents of this file are deemed to be source code.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in
   the documentation and/or other materials provided with the
   distribution.

This work was supported in part by funding from the Defense Advanced
Research Projects Agency, the Office of Naval Research and the National
Science Foundation of the United States of America, and by member
companies of the Carnegie Mellon Sphinx Speech Consortium. We acknowledge
the contributions of many volunteers to the expansion and improvement of
this dictionary.

THIS SOFTWARE IS PROVIDED BY CARNEGIE MELLON UNIVERSITY ``AS IS'' AND
ANY EXPRESSED OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL CARNEGIE MELLON UNIVERSITY
NOR ITS EMPLOYEES BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
""" + PARITY_SECTION


# Numbers from validation/g2p_en_us_parity.py.
PARITY_SECTION = """
## Export parity

Greedy decoding with the exported graphs (encoder, decoder, decoder with KV cache) \
matches `transformers` `generate(num_beams=1)` on 1,000 of 1,000 words (400 from \
`us_gold.json`, 200 from `us_silver.json`, 250 found only in CMUdict, 150 names and rare \
words). The largest first-step logit difference is 2.7e-5.

For reference, the model reproduces the lexicon entry for 57.8% of the sampled gold \
words, 80.5% of the silver words and 40.0% of the CMUdict-only words, which is why it \
runs only after the lexicons.
"""


register(G2pEnUs())
