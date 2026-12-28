"""Fit and evaluate a low-rank update to the installed BGE-M3 last FFN projection."""

import argparse
import json
import math
import random
import re
import time
import unicodedata
from collections import Counter, defaultdict

import numpy as np

from checkpoint import EXPECTED, NORM, ROOT, Checkpoint, fingerprint

SEED = 2626
METRICS = ("nDCG@10", "Recall@5", "Recall@10", "Recall@20", "MRR@10")
OUT = ROOT / "tiro-embed-pilot-v1-Q8_0.gguf"


def save(name, value):
    (ROOT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def corpus():
    cases = [json.loads(l) for l in (ROOT / "cases.jsonl").read_text().splitlines()]
    assert {c["split"] for c in cases} == {"train", "dev", "test"}
    for key in ("id", "esas_no", "raw_sha256"):
        assert len({c[key] for c in cases}) == len(cases)
    seen = {}
    for c in cases:
        pids = {p["pid"] for p in c["passages"]}
        assert len(pids) == len(c["passages"])
        for q in c["queries"]:
            assert q["positive_ids"] and set(q["positive_ids"]) <= pids
        for s in [p["text"] for p in c["passages"]] + [q["query"] for q in c["queries"]]:
            assert seen.setdefault(s, c["split"]) == c["split"], "Exact text leakage"
    return cases


def load_cache(name, sha):
    meta = np.load(ROOT / name, allow_pickle=False)
    if str(meta["data_sha"]) != fingerprint(ROOT / "cases.jsonl") or str(meta["model_sha"]) != sha:
        raise ValueError("Stale cache. Encode the current corpus and checkpoint first.")
    idx = {s: i for i, s in enumerate(meta["texts"].tolist())}
    return meta, idx


def metrics(order, positives):
    r = np.array([i + 1 for i, p in enumerate(order) if p in positives], dtype=int)
    if len(r) != len(positives) or not len(r):
        raise ValueError("Incomplete rankings")
    ideal = sum(1 / math.log2(i + 2) for i in range(min(10, len(positives))))
    return np.array(
        [
            sum(1 / math.log2(i + 1) for i in r if i <= 10) / ideal,
            *[float((r <= k).mean()) for k in (5, 10, 20)],
            1 / r[0] if r[0] <= 10 else 0.0,
        ]
    )


def scored(cases, idx, matrix):
    by_case = {}
    for case in cases:
        ids = [p["pid"] for p in case["passages"]]
        pv = matrix[[idx[p["text"]] for p in case["passages"]]]
        rows = []
        for q in case["queries"]:
            scores = pv @ matrix[idx[q["query"]]]
            order = [ids[i] for i in np.argsort(-scores, kind="stable")]
            rows.append(metrics(order, set(q["positive_ids"])))
        by_case[case["id"]] = np.mean(rows, axis=0)
    return np.stack(list(by_case.values()))


def bm25(cases):
    def tokens(text):
        text = unicodedata.normalize("NFKD", text.casefold()).replace("ı", "i")
        return re.findall(r"\w+", "".join(x for x in text if not unicodedata.combining(x)))

    results = []
    for c in cases:
        docs = [Counter(tokens(p["text"])) for p in c["passages"]]
        lengths = [sum(row.values()) for row in docs]
        avg = sum(lengths) / len(lengths)
        df = Counter(w for d in docs for w in d)
        rows = []
        for q in c["queries"]:

            def score(i, q=q, docs=docs, df=df, lengths=lengths, avg=avg):
                s = 0.0
                for w in tokens(q["query"]):
                    idf = math.log(1 + (len(docs) - df[w] + 0.5) / (df[w] + 0.5))
                    tf = docs[i][w]
                    s += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * lengths[i] / avg))
                return s

            order = sorted(range(len(docs)), key=lambda i: -score(i))
            rows.append(metrics([c["passages"][i]["pid"] for i in order], set(q["positive_ids"])))
        results.append(np.mean(rows, axis=0))
    return np.stack(results)


def report(arr):
    return dict(zip(METRICS, arr.mean(0).tolist()))


def paired(a, b):
    delta = (a - b)[:, 0]
    rng = np.random.default_rng(SEED)
    boot = rng.choice(delta, (10000, len(delta))).mean(1)
    return {
        "delta": float(delta.mean()),
        "interval95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "improved": int(sum(delta > 1e-6)),
        "tied": int(sum(abs(delta) <= 1e-6)),
        "worse": int(sum(delta < -1e-6)),
    }


def mine(train, idx, vec):
    records = []
    for case in train:
        assert case["split"] == "train"
        passages = {p["pid"]: p for p in case["passages"]}
        for q in case["queries"]:
            qv = vec[idx[q["query"]]]
            # Use other attributed sources in this judgment, never unassigned paragraphs.
            other = [
                p
                for p in passages.values()
                if p["source_role"] and p["source_role"] != q["role"] and len(p["text"]) >= 100
            ]
            ranking = sorted(other, key=lambda p: -float(qv @ vec[idx[p["text"]]]))
            hard = [p["pid"] for p in ranking[:2]]
            assert len(hard) == 2 and not set(hard) & set(q["positive_ids"])
            records.append(
                {
                    "case_id": case["id"],
                    "qid": q["qid"],
                    "query": q["query"],
                    "role": q["role"],
                    "pos": q["positive_ids"],
                    "neg": hard,
                    "status": "weak_unreviewed",
                }
            )
    return records


def batches(records, epoch):
    # At most one query per source role in a batch. This avoids obvious false negatives.
    rng = random.Random(SEED + epoch)
    groups = defaultdict(list)
    for r in records:
        groups[r["role"]].append(r)
    # Spread each role over distinct batches and balance their sizes.
    pool = [[] for _ in range(max(map(len, groups.values())))]
    for g in sorted(groups.values(), key=len, reverse=True):
        rng.shuffle(g)
        rng.shuffle(pool)
        pool.sort(key=len)
        for batch, r in zip(pool, g):
            batch.append(r)
    for batch in pool:
        rng.shuffle(batch)
        if not 2 <= len(batch) <= 8:
            raise ValueError("Check role balance and batch budget")
        yield batch


def train_models(train, dev, meta, idx):
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(4)
    cp = Checkpoint()
    t0 = time.perf_counter()
    vec = meta["vec"]
    records = mine(train, idx, vec)
    save("mined.json", records)
    pid = {p["pid"]: idx[p["text"]] for c in train for p in c["passages"]}
    x, z = [torch.tensor(meta[k]) for k in ("x", "z")]
    weight = torch.tensor(cp.get(NORM + "weight"))
    bias = torch.tensor(cp.get(NORM + "bias"))
    eligible = sorted(
        {
            idx[t]
            for c in dev
            for t in [q["query"] for q in c["queries"]] + [p["text"] for p in c["passages"]]
        }
    )

    def forward(ids, a, b):
        delta = F.linear(F.linear(x[ids], a), b)
        return F.normalize(F.layer_norm(z[ids] + delta, (1024,), weight, bias, eps=1e-5), dim=1)

    with torch.no_grad():
        orig = forward(eligible, torch.zeros(1, 4096), torch.zeros(1024, 1)).numpy()
        if np.min((orig * vec[eligible]).sum(1)) < 0.99999:
            raise ValueError("Frozen features do not reproduce model output")
    config = {
        "seed": SEED,
        "rank": 16,
        "learning_rate": 0.002,
        "temperature": 0.05,
        "max_epochs": 8,
        "batch_limit": 8,
        "optimizer": "AdamW",
        "weight_decay": 0.01,
        "trainable_parameters": 16 * (4096 + 1024),
        "base_sha": EXPECTED,
        "data_sha": fingerprint(ROOT / "cases.jsonl"),
        "torch": torch.__version__,
    }
    history = {"config": config, "dev_base": report(scored(dev, idx, vec))}
    for mode in ("in_batch", "hard"):
        torch.manual_seed(SEED)
        a = torch.nn.Parameter(torch.randn(config["rank"], 4096) / 64)
        b = torch.nn.Parameter(torch.zeros(1024, config["rank"]))
        opt = torch.optim.AdamW([a, b], lr=config["learning_rate"], weight_decay=config["weight_decay"])
        rows = []
        for epoch in range(1, config["max_epochs"] + 1):
            losses = []
            for batch in batches(records, epoch):
                rng = random.Random(SEED + epoch + len(losses))
                qids = [idx[r["query"]] for r in batch]
                pos = [pid[rng.choice(r["pos"])] for r in batch]
                neg = [pid[t] for r in batch for t in r["neg"]] if mode == "hard" else []
                n = len(batch)
                v = forward(qids + pos + neg, a, b)
                logits = v[:n] @ v[n : n * 2].T
                if neg:
                    same_case = (v[:n, None] * v[n * 2 :].reshape(n, 2, -1)).sum(-1)
                    logits = torch.cat((logits, same_case), dim=1)
                loss = F.cross_entropy(logits / config["temperature"], torch.arange(n))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([a, b], 1.0)
                opt.step()
                losses.append(loss.item())
            with torch.no_grad():
                candidate = vec.copy()
                candidate[eligible] = forward(eligible, a, b).numpy()
                dev_scores = report(scored(dev, idx, candidate))
                if not rows or dev_scores["nDCG@10"] > max(r["dev"]["nDCG@10"] for r in rows):
                    np.savez(
                        ROOT / (mode + ".npz"),
                        a=a.numpy(force=True),
                        b=b.numpy(force=True),
                        epoch=epoch,
                        base_sha=EXPECTED,
                        data_sha=config["data_sha"],
                    )
                rows.append(
                    {
                        "epoch": epoch,
                        "batches": len(losses),
                        "loss": float(np.mean(losses)),
                        "dev": dev_scores,
                    }
                )
        best = max(rows, key=lambda r: r["dev"]["nDCG@10"])
        history[mode] = {"best": best, "epochs": rows}
        print(mode, best, flush=True)
    history["training_seconds"] = time.perf_counter() - t0
    winner = max(("in_batch", "hard"), key=lambda k: history[k]["best"]["dev"]["nDCG@10"])
    history["selected"] = winner
    adapter = np.load(ROOT / (winner + ".npz"))
    cp.export(OUT, adapter["b"] @ adapter["a"])
    history["export_sha"] = fingerprint(OUT)
    save("training.json", history)
    print("selected on development data:", winner, "exported", OUT)


def cached_adapter(name, meta, cp):
    params = np.load(ROOT / (name + ".npz"))
    assert params["data_sha"] == meta["data_sha"] and params["base_sha"] == EXPECTED
    a, b = params["a"], params["b"]
    z = meta["z"] + (meta["x"] @ a.T) @ b.T
    y = (z - z.mean(1, keepdims=True)) / np.sqrt(z.var(1, keepdims=True) + 1e-5)
    y = y * cp.get(NORM + "weight") + cp.get(NORM + "bias")
    return y / np.linalg.norm(y, axis=1, keepdims=True)


def evaluate(test, meta, idx):
    history = json.loads((ROOT / "training.json").read_text())
    winner = history["selected"]
    cp = Checkpoint()
    tuned = {name: cached_adapter(name, meta, cp) for name in ("hard", "in_batch")}
    assert fingerprint(OUT) == history["export_sha"]
    result, tidx = load_cache("export-test.npz", history["export_sha"])
    q8 = result["vec"]
    cosine = (q8 * tuned[winner][[idx[k] for k in tidx]]).sum(1)
    scores = {
        "BM25": bm25(test),
        "base_q8": scored(test, idx, meta["vec"]),
        "in_batch": scored(test, idx, tuned["in_batch"]),
        "hard": scored(test, idx, tuned["hard"]),
        "pilot_q8": scored(test, tidx, q8),
    }
    comparisons = {
        "pilot_vs_installed": paired(scores["pilot_q8"], scores["base_q8"]),
        "hard_vs_in_batch": paired(scores["hard"], scores["in_batch"]),
    }
    summary = {
        "selected": winner,
        "test_cases": len(test),
        "test_queries": sum(len(c["queries"]) for c in test),
        "test_passages": sum(len(c["passages"]) for c in test),
        "unique_questions": len({q["query"] for c in test for q in c["queries"]}),
        "cases_under_20": sum(len(c["passages"]) < 20 for c in test),
        "test": {k: report(a) for k, a in scores.items()},
        "paired": comparisons,
        "merge_cosine_min": float(cosine.min()),
        "merge_cosine_mean": float(cosine.mean()),
    }
    save("evaluation.json", summary)
    save(
        "case_metrics.json",
        {
            c["id"]: {k: dict(zip(METRICS, a[i].tolist())) for k, a in scores.items()}
            for i, c in enumerate(test)
        },
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("train", "evaluate"))
    args = ap.parse_args()
    cases = corpus()
    meta, idx = load_cache("base.npz", EXPECTED)
    if args.action == "train":
        train_models(
            [c for c in cases if c["split"] == "train"],
            [c for c in cases if c["split"] == "dev"],
            meta,
            idx,
        )
    else:
        evaluate([c for c in cases if c["split"] == "test"], meta, idx)
