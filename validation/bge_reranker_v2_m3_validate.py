"""Parity check for the bge-reranker-v2-m3 mirrors (int8 and fp16 ONNX) against the fp32 PyTorch reference.

Three steps, each in the environment that has its dependencies:

    # 1. Reference: BAAI weights in fp32 PyTorch (transformers), plus token-id parity of the staged tokenizer.json
    .venv/bin/python validation/bge_reranker_v2_m3_validate.py reference --staged <candidate>/inference4j --out <dir>
    # 2. ONNX: the staged graphs under the ONNX Runtime the Java side uses (only numpy + onnxruntime needed)
    <ort-venv>/bin/python validation/bge_reranker_v2_m3_validate.py onnx --staged <candidate>/inference4j --out <dir>
    # 3. Compare: max abs diff of logits and sigmoid scores, Spearman and top-1 agreement per query
    .venv/bin/python validation/bge_reranker_v2_m3_validate.py compare --out <dir>

Pairs are scored one at a time (batch 1, no padding), truncated to 512 tokens as in the upstream card. A padded
batch of all pairs is also run through each ONNX graph to check that padding does not change the logits.
Threads are capped at 4.
"""

import argparse
import json
import math
import sys
from pathlib import Path

THREADS = 4
MAX_LENGTH = 512
BAAI_REPO = "BAAI/bge-reranker-v2-m3"
BAAI_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
PRESETS = {"int8": "bge-reranker-v2-m3", "fp16": "bge-reranker-v2-m3-fp16"}

_LONG = (
    "The history of the bicycle spans more than two centuries. Early designs such as the draisine, built in 1817 "
    "by Karl Drais in Mannheim, had no pedals; riders pushed themselves along with their feet. In the 1860s "
    "French makers added pedals to the front wheel, producing the velocipede, nicknamed the boneshaker because "
    "of its iron tyres and rigid frame. The high-wheeler, or penny-farthing, followed in the 1870s: a very large "
    "front wheel gave more distance per turn of the pedals, but the rider sat high above the ground and falls "
    "were frequent and dangerous. The safety bicycle of the 1880s, popularised by John Kemp Starley's Rover, "
    "solved this with two wheels of similar size and a chain drive to the rear wheel. Pneumatic tyres, "
    "patented by John Boyd Dunlop in 1888, made riding far more comfortable, and the bicycle boom of the 1890s "
    "followed in Europe and North America. Bicycles changed social life: they gave cheap personal mobility to "
    "workers, and many historians link them to the growing independence of women at the end of the nineteenth "
    "century, including changes in clothing. Later improvements included the freewheel, the derailleur gear "
    "systems developed in France and Italy in the early twentieth century, lighter steel alloys, and after the "
    "Second World War aluminium frames. From the 1970s onward, mountain bikes appeared in California, built for "
    "rough trails with wide tyres and many gears, while racing bicycles became lighter with carbon fibre frames "
    "in the 1990s. In the twenty-first century, electric bicycles with small motors and lithium batteries have "
    "become common in cities, and many municipalities have built protected cycle lanes and public bike-sharing "
    "schemes. Today there are estimated to be more than a billion bicycles in the world, roughly twice the "
    "number of cars, and cycling remains a main form of transport in countries such as the Netherlands, "
    "Denmark and China. The bicycle is also used for sport: road racing events like the Tour de France, first "
    "held in 1903, track cycling at the Olympic Games, cyclocross, BMX and mountain bike competitions. "
    "Engineers continue to study the stability of the bicycle, which depends on the geometry of the steering, "
    "the trail of the front wheel and gyroscopic effects, and which is still not completely explained by "
    "simple models. Maintenance of a bicycle involves keeping the chain lubricated, the tyres inflated to the "
    "right pressure, the brakes adjusted, and the gears indexed so that the chain moves cleanly between sprockets."
)

# The first 11 sentences of _LONG: with the query below the pair is 470 tokens, so it fits without truncation.
_LONG_FIT = ". ".join(_LONG.split(". ")[:11]) + "."

# (query id, query, [(passage, relevant)])
QUERIES = [
    ("en-panda", "what is panda?", [
        ("The giant panda (Ailuropoda melanoleuca), sometimes called a panda bear or simply panda, is a bear "
         "species endemic to China.", True),
        ("hi", False),
        ("Pandas is a Python library for data manipulation and analysis.", False),
        ("The red panda is a small mammal native to the eastern Himalayas and southwestern China.", True),
    ]),
    ("en-capital", "What is the capital of France?", [
        ("Paris is the capital and largest city of France.", True),
        ("Berlin is the capital of Germany.", False),
        ("France is a country in Western Europe with a population of about 68 million.", False),
        ("The Eiffel Tower was built for the 1889 World's Fair in Paris, the French capital.", True),
    ]),
    ("en-java", "How do I read a file line by line in Java?", [
        ("Use Files.lines(Path) or a BufferedReader with readLine() in a loop to read a file line by line.", True),
        ("Java is an island of Indonesia, home to more than half of the country's population.", False),
        ("Python's open() returns a file object that can be iterated line by line.", False),
    ]),
    ("en-long", "When was the safety bicycle introduced and who popularised it?", [
        (_LONG, True),
        ("The steam locomotive was developed in Britain in the early nineteenth century.", False),
        ("The Rover safety bicycle of 1885 was designed by John Kemp Starley.", True),
    ]),
    ("en-women", "How did the bicycle change the lives of women?", [
        (_LONG_FIT, True),
        ("The sewing machine was patented by Elias Howe in 1846.", False),
    ]),
    ("pt-sono", "Quantas horas de sono um adulto precisa por noite?", [
        ("A maioria dos adultos precisa de sete a nove horas de sono por noite para manter a saúde.", True),
        ("O Brasil é o maior país da América do Sul.", False),
        ("Dormir pouco aumenta o risco de doenças cardiovasculares e prejudica a memória.", True),
        ("Adults generally need seven to nine hours of sleep per night.", True),
    ]),
    ("de-zug", "Wie lange dauert die Zugfahrt von Berlin nach München?", [
        ("Mit dem ICE dauert die Fahrt von Berlin nach München etwa vier Stunden.", True),
        ("München ist bekannt für das Oktoberfest.", False),
        ("Der Flug von Berlin nach München dauert ungefähr eine Stunde.", False),
    ]),
    ("zh-tea", "绿茶有什么健康益处？", [
        ("绿茶含有丰富的儿茶素等抗氧化物质，可能有助于降低心血管疾病的风险。", True),
        ("长城是中国古代的军事防御工程。", False),
        ("Green tea contains antioxidants called catechins that may support heart health.", True),
        ("咖啡因过量可能导致失眠和心悸。", False),
    ]),
    ("ja-fuji", "富士山の高さはどれくらいですか？", [
        ("富士山は標高3776メートルで、日本で最も高い山です。", True),
        ("東京は日本の首都です。", False),
        ("Mount Fuji is 3,776 metres tall, the highest mountain in Japan.", True),
        ("寿司は日本の伝統的な料理です。", False),
    ]),
]


def pairs():
    for qid, query, passages in QUERIES:
        for i, (passage, relevant) in enumerate(passages):
            yield {"id": f"{qid}-{i}", "query_id": qid, "query": query, "passage": passage, "relevant": relevant}


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def cmd_reference(args):
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(THREADS)
    hf_tok = AutoTokenizer.from_pretrained(BAAI_REPO, revision=BAAI_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        BAAI_REPO, revision=BAAI_REVISION, torch_dtype=torch.float32).eval()

    staged = {p: Tokenizer.from_file(str(Path(args.staged) / repo / "tokenizer.json")) for p, repo in PRESETS.items()}
    for tok in staged.values():
        tok.enable_truncation(MAX_LENGTH, strategy="longest_first")

    out = []
    mismatches = 0
    for p in pairs():
        enc = hf_tok(p["query"], p["passage"], truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
        ids = enc["input_ids"][0].tolist()
        untruncated = len(hf_tok(p["query"], p["passage"])["input_ids"])
        for name, tok in staged.items():
            if tok.encode(p["query"], p["passage"]).ids != ids:
                mismatches += 1
                print(f"  token mismatch {p['id']} ({name})", file=sys.stderr)
        with torch.no_grad():
            logit = model(**enc).logits[0, 0].item()
        out.append({**p, "input_ids": ids, "tokens_untruncated": untruncated, "logit_torch_fp32": logit})
        print(f"  {p['id']:<12} len={len(ids):>3} logit={logit:+.4f} score={sigmoid(logit):.4f}")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "reference.json").write_text(json.dumps({
        "reference": f"transformers AutoModelForSequenceClassification, {BAAI_REPO}@{BAAI_REVISION}, fp32, "
                     f"torch {torch.__version__}",
        "max_length": MAX_LENGTH,
        "tokenizer_mismatches": mismatches,
        "pairs": out,
    }, ensure_ascii=False, indent=1))
    print(f"token-id mismatches vs HF tokenizer: {mismatches}")


def cmd_onnx(args):
    import numpy as np
    import onnxruntime as ort

    ref = json.loads((Path(args.out) / "reference.json").read_text())
    so = ort.SessionOptions()
    so.intra_op_num_threads = THREADS
    so.inter_op_num_threads = 1
    result = {"onnxruntime": ort.__version__, "presets": {}}
    for precision, repo in PRESETS.items():
        sess = ort.InferenceSession(str(Path(args.staged) / repo / "model.onnx"), so,
                                    providers=["CPUExecutionProvider"])
        single = []
        for p in ref["pairs"]:
            ids = np.array([p["input_ids"]], dtype=np.int64)
            logit = sess.run(["logits"], {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0]
            assert logit.shape == (1, 1) and logit.dtype == np.float32
            single.append(float(logit[0, 0]))
        # padded batch of every pair
        width = max(len(p["input_ids"]) for p in ref["pairs"])
        ids = np.ones((len(ref["pairs"]), width), dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, p in enumerate(ref["pairs"]):
            ids[i, :len(p["input_ids"])] = p["input_ids"]
            mask[i, :len(p["input_ids"])] = 1
        batched = sess.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0][:, 0].tolist()
        result["presets"][precision] = {"logits": single, "logits_padded_batch": batched}
        print(f"  {precision}: done ({len(single)} pairs)")
        del sess
    (Path(args.out) / "onnx.json").write_text(json.dumps(result, indent=1))


def _ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    for rank, i in enumerate(order):
        r[i] = float(rank)
    return r


def spearman(a, b):
    ra, rb = _ranks(a), _ranks(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = math.sqrt(sum((x - ma) ** 2 for x in ra))
    vb = math.sqrt(sum((y - mb) ** 2 for y in rb))
    return cov / (va * vb)


def cmd_compare(args):
    ref = json.loads((Path(args.out) / "reference.json").read_text())
    onnx = json.loads((Path(args.out) / "onnx.json").read_text())
    torch_logits = [p["logit_torch_fp32"] for p in ref["pairs"]]
    summary = {}
    for precision, data in onnx["presets"].items():
        lg = data["logits"]
        d_logit = max(abs(a - b) for a, b in zip(lg, torch_logits))
        d_score = max(abs(sigmoid(a) - sigmoid(b)) for a, b in zip(lg, torch_logits))
        d_batch = max(abs(a - b) for a, b in zip(lg, data["logits_padded_batch"]))
        per_query, top1 = [], 0
        for qid, _, _ in QUERIES:
            idx = [i for i, p in enumerate(ref["pairs"]) if p["query_id"] == qid]
            t = [torch_logits[i] for i in idx]
            o = [lg[i] for i in idx]
            per_query.append(spearman(t, o))
            top1 += int(max(range(len(t)), key=t.__getitem__) == max(range(len(o)), key=o.__getitem__))
        summary[precision] = {
            "max_abs_logit": d_logit,
            "max_abs_sigmoid": d_score,
            "spearman_all_pairs": spearman(torch_logits, lg),
            "spearman_per_query_min": min(per_query),
            "spearman_per_query_mean": sum(per_query) / len(per_query),
            "top1_agreement": f"{top1}/{len(QUERIES)}",
            "max_abs_logit_padded_batch_vs_single": d_batch,
        }
        long_idx = [i for i, p in enumerate(ref["pairs"]) if len(p["input_ids"]) > 400]
        summary[precision]["long_pairs"] = [
            {"id": ref["pairs"][i]["id"], "tokens": len(ref["pairs"][i]["input_ids"]),
             "abs_logit_diff": abs(lg[i] - torch_logits[i])} for i in long_idx]
    print(json.dumps(summary, indent=1))

    fixtures = {
        "model": BAAI_REPO,
        "reference": ref["reference"],
        "onnxruntime": onnx["onnxruntime"],
        "max_length": ref["max_length"],
        "pair_template": "<s> query </s></s> passage </s>",
        "score": "sigmoid(logit)",
        "summary": summary,
        "pairs": [
            {
                "id": p["id"], "query_id": p["query_id"], "query": p["query"], "passage": p["passage"],
                "relevant": p["relevant"], "input_ids": p["input_ids"],
                "tokens_untruncated": p["tokens_untruncated"],
                "logit_torch_fp32": p["logit_torch_fp32"],
                "logit_onnx_int8": onnx["presets"]["int8"]["logits"][i],
                "logit_onnx_fp16": onnx["presets"]["fp16"]["logits"][i],
            }
            for i, p in enumerate(ref["pairs"])
        ],
    }
    target = Path(args.fixtures) if args.fixtures else Path(args.out)
    target.mkdir(parents=True, exist_ok=True)
    (target / "bge-reranker-v2-m3-parity.json").write_text(json.dumps(fixtures, ensure_ascii=False, indent=1))
    print(f"fixtures -> {target / 'bge-reranker-v2-m3-parity.json'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["reference", "onnx", "compare"])
    ap.add_argument("--staged", help="<candidate>/inference4j")
    ap.add_argument("--out", required=True, help="working directory for intermediate JSON")
    ap.add_argument("--fixtures", help="where compare writes the fixture JSON (default: --out)")
    args = ap.parse_args()
    {"reference": cmd_reference, "onnx": cmd_onnx, "compare": cmd_compare}[args.step](args)


if __name__ == "__main__":
    main()
