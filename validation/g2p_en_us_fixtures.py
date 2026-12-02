"""Reference phonemes for inference4j's English phonemizer, from Kitten TTS 2's front end.

Runs Kitten TTS 2's English G2P (KittenML/KittenTTS, `kittentts2_tiny/frontend`): its
`tts_norm` text normalization, then `misaki.en.G2P(trf=False)` with spaCy
`en_core_web_sm`, misaki's US lexicons, and the CMUdict-then-BART fallback in place of
espeak. espeak is blocked: importing it raises, and the run fails if an espeak library is
loaded.

Writes one JSON file per input set (Harvard sentences, extra lines), with per-token
details for debugging: token text, spaCy tag, phonemes, misaki rating and the stage that
produced it (gold, silver, special_case, stem_s/ed/ing, nnp_letters, number, cmudict,
bart, punct, ...).

Needs `pip install misaki==0.9.4 --ignore-requires-python` (pure Python; it declares
<3.13 only), `num2words`, `addict` and spaCy's `en_core_web_sm`.

    python validation/g2p_en_us_fixtures.py OUT_DIR
"""

import argparse
import ctypes
import datetime
import hashlib
import html
import importlib
import json
import re
import sys
import tempfile
import urllib.request
from pathlib import Path

KITTEN_COMMIT = "dfe8686a70661832881e08dbe2086f058ea8ae91"  # KittenML/KittenTTS
KITTEN_FRONTEND = ("english.py", "phonemize_v1.py", "tts_norm.py")
NANO_REPO = "KittenML/kitten-tts-2-nano"
NANO_REVISION = "0843ae614780b04e4260c91b601e374c4b81250d"
HARVARD_URL = "https://www.cs.columbia.edu/~hgs/audio/harvard.html"
EXTRA_LINES = Path(__file__).with_name("reference") / "g2p_en_us_extra_lines.txt"


def _fetch_frontend(dst: Path) -> None:
    """Kitten's front end as a package `kitten_frontend`, pinned to a commit."""
    pkg = dst / "kitten_frontend"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    for name in KITTEN_FRONTEND:
        url = (f"https://raw.githubusercontent.com/KittenML/KittenTTS/{KITTEN_COMMIT}"
               f"/kittenml/kittentts2_tiny/frontend/{name}")
        urllib.request.urlretrieve(url, pkg / name)


def _loaded_libraries() -> list[str]:
    """Shared libraries mapped into this process (macOS dyld or Linux /proc)."""
    if Path("/proc/self/maps").exists():
        return [ln.split()[-1] for ln in open("/proc/self/maps") if "/" in ln]
    libc = ctypes.CDLL(None)
    libc._dyld_image_count.restype = ctypes.c_uint32
    libc._dyld_get_image_name.restype = ctypes.c_char_p
    return [libc._dyld_get_image_name(i).decode() for i in range(libc._dyld_image_count())]


def _harvard() -> list[str]:
    raw = urllib.request.urlopen(HARVARD_URL, timeout=60).read().decode("utf-8", "replace")
    sentences = [html.unescape(re.sub(r"<[^>]+>", "", s)).strip()
                 for s in re.findall(r"<li>(.*?)</li>", raw, re.S)]
    if len(sentences) != 720:
        raise RuntimeError(f"expected 720 Harvard sentences, found {len(sentences)}")
    return sentences


class StageTracer:
    """Records which Lexicon path produced each word misaki looked up."""

    METHODS = ("get_word", "get_special_case", "lookup", "get_NNP", "stem_s", "stem_ed",
               "stem_ing", "get_number")

    def __init__(self, lexicon_cls):
        self.events: list[dict] = []
        self._stack: list[dict] = []
        cls = lexicon_cls
        for name in self.METHODS:
            setattr(cls, name, self._wrap(getattr(cls, name), name))
        original_call = cls.__call__
        tracer = self

        def call(lexicon, tk, ctx):
            root = {"m": "__call__", "children": []}
            tracer._stack.append(root)
            try:
                ps, rating = original_call(lexicon, tk, ctx)
            finally:
                tracer._stack.pop()
            if ps is not None:
                tracer.events.append({"text": tk.text, "phonemes": ps, "rating": rating,
                                      "stage": tracer._classify(root)})
            return ps, rating

        cls.__call__ = call

    def _wrap(self, fn, name):
        tracer = self

        def wrapped(*args, **kwargs):
            node = {"m": name, "children": []}
            if tracer._stack:
                tracer._stack[-1]["children"].append(node)
            tracer._stack.append(node)
            try:
                result = fn(*args, **kwargs)
            finally:
                tracer._stack.pop()
            node["ok"] = result[0] is not None
            node["rating"] = result[1]
            return result

        return wrapped

    @staticmethod
    def _lookup_source(node) -> str:
        if any(c["m"] == "get_NNP" and c.get("ok") for c in node["children"]):
            return "nnp_letters"
        return {4: "gold", 3: "silver"}.get(node.get("rating"), "lexicon")

    def _classify(self, root) -> str:
        for top in root["children"]:
            if top["m"] == "get_number" and top.get("ok"):
                return "number"
            if top["m"] != "get_word" or not top.get("ok"):
                continue
            last = [c for c in top["children"] if c.get("ok")][-1]
            if last["m"] == "get_special_case":
                return "special_case"
            if last["m"] == "lookup":
                return self._lookup_source(last)
            inner = [c for c in last["children"] if c["m"] == "lookup" and c.get("ok")]
            source = self._lookup_source(inner[-1]) if inner else "?"
            return f"{last['m']}({source})"
        return "?"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import snapshot_download

    work = Path(tempfile.mkdtemp(prefix="kitten-frontend-"))
    _fetch_frontend(work)
    sys.path.insert(0, str(work))
    nano = Path(snapshot_download(NANO_REPO, revision=NANO_REVISION,
                                  allow_patterns=["g2p/*", "vocab.json"]))

    english = importlib.import_module("kitten_frontend.english")

    def assert_no_espeak() -> None:
        loaded = sorted(m for m in sys.modules if english._is_espeak(m) and sys.modules[m] is not None)
        if loaded:
            raise RuntimeError(f"espeak modules are imported: {loaded}")
        libs = sorted({lib for lib in _loaded_libraries() if "espeak" in lib.lower()})
        if libs:
            raise RuntimeError(f"espeak shared libraries are loaded: {libs}")

    english.assert_no_espeak = assert_no_espeak  # Kitten's reads /proc, Linux only
    english.block_espeak()

    import misaki
    import spacy
    from misaki import en as misaki_en

    tracer = StageTracer(misaki_en.Lexicon)

    vocab = json.loads((nano / "vocab.json").read_text(encoding="utf-8"))
    v1 = {k: v for k, v in vocab.items() if k != "ʉ"}  # Frontend.g2p("en"), as in Kitten
    g2p = english.EnglishG2P(v1, str(nano / "g2p"))

    fallback_calls: list[dict] = []
    original_say = g2p.fallback.say

    def say(text):
        ps, source = original_say(text)
        fallback_calls.append({"text": text, "phonemes": ps, "source": source})
        return ps, source

    g2p.fallback.say = say

    captured = {}
    original_run = g2p._run

    def run(text):
        ps, tokens = original_run(text)
        captured["raw"], captured["tokens"] = ps, tokens
        return ps, tokens

    g2p._run = run

    def stage_of(tk, events, fallbacks) -> str:
        ps = tk.phonemes
        if ps is None:
            return "unsaid"
        for f in fallbacks:
            if f["text"] == tk.text and f["phonemes"] == ps:
                return {"CMUdict": "cmudict", "BART": "bart"}.get(f["source"], f["source"].lower())
        fix = lambda p: p.replace("ɾ", "T").replace("ʔ", "t")
        matches = [e for e in events if e["text"] == tk.text and fix(e["phonemes"]) == ps]
        if matches:
            return matches[-1]["stage"]
        # Hyphenated or dotted words: misaki looks up each piece, then may lower the
        # stress of some pieces, so the joined string need not match exactly.
        pieces = re.findall(r"[A-Za-z']+|\d+", tk.text)
        if pieces:
            stages = []
            for piece in pieces:
                hits = [e for e in events if e["text"] == piece]
                if not hits:
                    break
                stages.append(hits[-1]["stage"])
            else:
                return "+".join(stages)
        if not any(c.isalnum() for c in tk.text):
            return "punct"
        if ps == "" and tk.tag == "$":
            return "currency_symbol"
        return "?"

    def process(lines: list[str]) -> list[dict]:
        out = []
        for line in lines:
            tracer.events.clear()
            fallback_calls.clear()
            result = g2p(line)
            tokens = [{
                "text": tk.text,
                "tag": tk.tag,
                "whitespace": tk.whitespace,
                "phonemes": tk.phonemes,
                "rating": tk._.rating if tk._.rating is not None else getattr(tk, "rating", None),
                "stage": stage_of(tk, tracer.events, fallback_calls),
            } for tk in captured["tokens"]]
            out.append({
                "input": line,
                "normalized": result.text,
                "misaki": captured["raw"],
                "phonemes": result.phonemes,
                "fallback": [list(f) for f in result.fallback],
                "skipped": result.skipped,
                "dropped": result.dropped,
                "tokens": tokens,
            })
        return out

    meta = {
        "generated": datetime.date.today().isoformat(),
        "generator": "onnx-exporter validation/g2p_en_us_fixtures.py",
        "pipeline": ("Kitten TTS 2 EnglishG2P: tts_norm -> misaki.en.G2P(trf=False, british=False, "
                     "unk='') -> fallback CMUdict then BART; espeak blocked; phonemize_v1 FOLD; "
                     "filtered to the v1 vocab"),
        "kitten_commit": KITTEN_COMMIT,
        "kitten_nano_revision": NANO_REVISION,
        "misaki_version": misaki.__version__ if hasattr(misaki, "__version__") else "0.9.4",
        "spacy_version": spacy.__version__,
        "spacy_model": "en_core_web_sm " + spacy.load("en_core_web_sm").meta["version"],
        "fields": {
            "input": "text given to the front end",
            "normalized": "after Kitten's tts_norm, what misaki saw",
            "misaki": "misaki's phoneme string, before FOLD and the vocab filter",
            "phonemes": "final front-end output (what Kitten feeds the TTS model)",
            "fallback": "[word, phonemes, source] for words misaki's lexicon could not say",
            "tokens[].tag": "spaCy en_core_web_sm fine-grained (Penn Treebank) tag",
            "tokens[].rating": "misaki rating: 5 user, 4 gold or rule, 3 silver or rule, 2 fallback",
            "tokens[].stage": ("gold | silver | special_case | stem_s(x) | stem_ed(x) | stem_ing(x) | "
                               "nnp_letters | number | cmudict | bart | punct | currency_symbol | "
                               "a+b for merged subtokens | ? when unattributed (debug aid only)"),
        },
    }

    sets = {
        "harvard": _harvard(),
        "extra": [ln for ln in EXTRA_LINES.read_text(encoding="utf-8").splitlines()
                  if ln.strip() and not ln.startswith("#")],
    }
    for name, lines in sets.items():
        entries = process(lines)
        path = args.out / f"g2p-en-us-{name}.json"
        payload = {"meta": {**meta, "set": name, "count": len(entries)}, "entries": entries}
        if name == "harvard":
            payload["meta"]["source"] = HARVARD_URL
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        stages: dict[str, int] = {}
        for e in entries:
            for t in e["tokens"]:
                stages[t["stage"]] = stages.get(t["stage"], 0) + 1
        fb = sum(len(e["fallback"]) for e in entries)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        print(f"{path} ({path.stat().st_size / 1024:.0f} KB, sha256 {digest}): "
              f"{len(entries)} lines, {fb} fallback words, stages {dict(sorted(stages.items()))}")
    assert_no_espeak()
    return 0


if __name__ == "__main__":
    sys.exit(main())
