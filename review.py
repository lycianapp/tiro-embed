"""Write generated review inputs only. Human annotation belongs in a separate file."""

import json

import numpy as np

from checkpoint import EXPECTED, ROOT, Checkpoint
from experiment import cached_adapter, corpus, load_cache
from prepare import dump


def main():
    meta, idx = load_cache("base.npz", EXPECTED)
    name = json.loads((ROOT / "training.json").read_text())["selected"]
    candidate = cached_adapter(name, meta, Checkpoint())
    cases = {r["id"]: r for r in corpus() if r["split"] == "train"}
    records = json.loads((ROOT / "mined.json").read_text())
    queue = []
    for r in records:
        case = cases[r["case_id"]]
        mapping = {p["pid"]: p["text"] for p in case["passages"]}
        assert set(r["pos"] + r["neg"]) <= set(mapping)
        assert not set(r["pos"]) & set(r["neg"])
        pids = list(mapping)
        ids = [idx[mapping[k]] for k in pids]
        ranks = {}
        for method, v in (("base", meta["vec"]), ("adapter_before_export", candidate)):
            order = [pids[i] for i in np.argsort(-(v[ids] @ v[idx[r["query"]]]), kind="stable")]
            ranks[method] = {
                "first_positive": min(order.index(pid) + 1 for pid in r["pos"]),
                "top": order[0],
                "top_text": mapping[order[0]],
            }
        queue.append(
            dict(
                **r,
                source=case["source"],
                decision_date=case["karar_tarihi"],
                text_by_id={p: mapping[p] for p in r["pos"] + r["neg"]},
                ranks=ranks,
            )
        )
    queue.sort(key=lambda r: -max(v["first_positive"] for v in r["ranks"].values()))
    dump(ROOT / "review-input.jsonl", queue)
    dump(
        ROOT / "train-weak.jsonl",
        [
            {
                "query": r["query"],
                "pos": [r["text_by_id"][k] for k in r["pos"]],
                "neg": [r["text_by_id"][k] for k in r["neg"]],
            }
            for r in queue
        ],
    )
    print(len(queue), "training records,", sum(len(r["neg"]) for r in queue), "candidate negatives")


if __name__ == "__main__":
    main()
