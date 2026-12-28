"""Read-only comparison on Tiro's fictional case. Never opens the app database."""

import argparse
import json
import time

import numpy as np

from checkpoint import BASE, EXPECTED, ROOT, fingerprint
from encode import Encoder
from experiment import OUT
from probes import demo_case


def documents(case, model, model_sha, encoder):
    passages = case["passages"]
    key = json.dumps(passages, ensure_ascii=False)
    cache = ROOT / (model.stem + ".fictional.npz")
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as data:
            if str(data["sha"]) == model_sha and str(data["corpus"]) == key:
                return data["matrix"]
    matrix = np.stack([encoder.encode(p["text"])["vec"] for p in passages])
    np.savez(cache, matrix=matrix, sha=model_sha, corpus=key)
    return matrix


def main():
    parser = argparse.ArgumentParser(description="Compare two local GGUFs on the fictional case")
    parser.add_argument("query", nargs="?", default="f20", help="Turkish question or fixture ID")
    parser.add_argument("--full", action="store_true", help="Print all vector values")
    parser.add_argument("--top", type=int, default=3, choices=range(1, 27))
    args = parser.parse_args()
    case = demo_case()
    questions = {q["qid"]: q for q in case["queries"]}
    query = questions.get(args.query, {}).get("query", args.query).strip()
    if not query:
        parser.error("Enter a question")
    targets = next((q["positive_ids"] for q in case["queries"] if q["query"] == query), [])
    print(f"Doğu Ekspresi · Kurgu · 26 pasaj\n{query}")
    export_sha = json.loads((ROOT / "training.json").read_text())["export_sha"]
    for title, model, sha in (("BGE-M3", BASE, EXPECTED), ("Tiro-Embed v1", OUT, export_sha)):
        if fingerprint(model) != sha:
            raise ValueError("Unexpected model revision")
        enc = Encoder(model)
        try:
            matrix = documents(case, model, sha, enc)
            start = time.perf_counter()
            vec = enc.encode(query)["vec"]
            encoded = time.perf_counter()
            scores = matrix @ vec
            order = np.argsort(-scores, kind="stable")
        finally:
            enc.close()
        print(
            f"\n{title} · {len(vec)} boyut · L2 {np.linalg.norm(vec):.4f} · {(encoded - start) * 1000:.1f} ms"
        )
        if args.full:
            print(json.dumps(vec.tolist()))
        else:
            print("İlk sekiz değer", np.round(vec[:8], 5))
        for rank, j in enumerate(order[: args.top], 1):
            p = case["passages"][j]
            line = " ".join(p["text"].split()).replace(chr(8212), ",")
            print(f"{rank}. {p['pid']}  {scores[j]:.4f}  {line[:125]}")
        if targets:
            ranks = [str(i) for i, j in enumerate(order, 1) if case["passages"][j]["pid"] in targets]
            print("İlgili pasaj sırası", ", ".join(ranks))
            for p in case["passages"]:
                if p["pid"] in targets:
                    print("Kaynak", p["pid"], " ".join(p["text"].split()).replace(chr(8212), ","))


if __name__ == "__main__":
    main()
