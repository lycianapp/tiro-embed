"""Post-training diagnostics on the fixed test split and fictional demo, excluded from fitting."""

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

from checkpoint import BASE, EXPECTED, ROOT, fingerprint
from encode import Encoder
from experiment import OUT, corpus, load_cache, report, save, scored

# Two model-blind authored examples per test judgment. Offsets are zero-based
# in the frozen local passage list. Each points to a supporting excerpt.
PROBES = [
    ("Tanıklar kazadan hemen önce aracın hızı ve sesli uyarısı hakkında ne dedi?", [4]),
    ("Ölümle sonuçlanan travma kafatasında ve iç organlarda ne tür hasar bırakmış?", [11]),
    ("Galeride sorun çıkabileceğini önceden haber alan polis memurunun anlatımı ne?", [2]),
    (
        "Sanık hangi telefon konuşmasının ardından çalıştığı yerden ayrılıp babasının yanına gitti?",
        [10],
    ),
    ("Uzman incelemesine göre sigara paketlerinde hangi kurumların işaretleri eksikti?", [7]),
    ("Sanık üç olay için de pişmanlık duyduğunu kabul etmiş mi?", [8]),
    ("Atışın yakınlığını değerlendirmek için yaraların çevresinde hangi kalıntılar tarif edildi?", [4]),
    ("Tamire verilen aracın kül tablasındaki kadın DNA'sı ile olay yerindeki örnek eşleşmiş mi?", [6]),
    ("Yolun kuru mu ıslak mı olduğu konusunda tutanak, sürücü ve araçtakiler ne diyor?", [1, 8, 9]),
    ("Araçtakiler başka bir otomobilin önlerine kırmasıyla ilgili ne söylüyor?", [8]),
    ("Sanık amacının öldürmek mi yoksa korkutmak mı olduğunu nasıl açıklamış?", [7]),
    (
        "Markete doğru kaçan kişinin geri döndüğünde silahın ateş almadığına ilişkin anlatımı nerede?",
        [5],
    ),
    ("Düşük çözünürlüklü görüntüler fotoğraf alınmadan önce nasıl iyileştirildi?", [3]),
    ("Sanığın yüzündeki şişlik tam olarak neredeydi?", [13]),
    ("Boyun ve omuzdaki sıyrıklar için doktorun değerlendirmesi ne?", [5]),
    ("Bıçakla yaralama sonrasında polis şüpheliyi nerede ve ne zaman yakaladı?", [2]),
    ("Ekipler ölen kişiyi çöp kamyonunun hangi tarafında ve nasıl bir pozisyonda bulmuş?", [2]),
    ("Ölü muayenesinde solunumun ve dolaşımın durması hangi kafa yaralanmasına bağlanmış?", [3]),
    ("Kamyon şoförü işe hangi gün başladı ve şantiyeye ne götürüyordu?", [3]),
    ("Makine mühendisleri yolun kayganlığı ile asfaltın durumunu nasıl ilişkilendirmiş?", [9]),
    ("Geçici sağlık raporunda sanığın vücudunda dışarıdan görülebilen bir yara saptanmış mı?", [4]),
    ("Boş kovanlar hangi çapta fişek kullanan silahlarla uyumlu bulunmuş?", [8]),
    ("Hangi solunum bulgusu üzerine tomografi istenmiş?", [1]),
    ("Tarihsiz bilirkişi raporuna göre katılan kızının götürüldüğü odaya nasıl girdi?", [6]),
]

# Passage IDs for 24 factual questions in Tiro's existing fictional chat fixture.
DEMO = {
    "f02": "02.1 04.3",
    "f03": "03.3",
    "f04": "03.3",
    "f05": "03.3",
    "f07": "03.3",
    "f08": "02.2",
    "f10": "02.2",
    "f11": "02.1",
    "f14": "06.1",
    "f16": "04.2",
    "f17": "04.1 04.4",
    "f19": "01.4",
    "f20": "01.4",
    "f24": "02.3",
    "f25": "03.2 03.3",
    "f28": "03.1",
    "f32": "04.1",
    "f33": "04.1",
    "f34": "05.2",
    "f35": "06.3",
    "f36": "05.3",
    "f41": "02.3",
    "f44": "04.2",
    "x03": "06.2",
}


def demo_case():
    sys.path.insert(0, str(Path("../app/backend/src").resolve()))
    os.environ["LANGFUSE_ENABLED"] = "false"
    from app.infrastructure.rag.ingest import process_document_for_chunks

    source = Path("../app/docs/demo-cases/dogu-ekspresi-cinayeti")
    questions = {q["id"]: q["q"] for q in json.loads((source / "chat-eval.json").read_text())}
    passages = [
        {"pid": f"{f.name[:2]}.{n}", "text": p["content"]}
        for f in sorted(source.glob("0[1-7]-*.md"))
        for n, p in enumerate(process_document_for_chunks(f.read_text())[0], 1)
    ]
    assert len(passages) == 26
    return {
        "id": "fictional",
        "passages": passages,
        "queries": [
            {"query": questions[k], "positive_ids": v.split(), "qid": k} for k, v in DEMO.items()
        ],
    }


def rank(case, idx, vec):
    report_rows = []
    for q in case["queries"]:
        pids = [p["pid"] for p in case["passages"]]
        sims = vec[[idx[p["text"]] for p in case["passages"]]] @ vec[idx[q["query"]]]
        order = np.argsort(-sims, kind="stable")
        report_rows.append(
            {
                "qid": q["qid"],
                "target_ranks": sorted(
                    n for n, i in enumerate(order, 1) if pids[i] in q["positive_ids"]
                ),
                "top3": [pids[i] for i in order[:3]],
            }
        )
    return report_rows


def measure(name):
    test = [c for c in corpus() if c["split"] == "test"]
    assert len(test) == 12 and len(PROBES) == 24
    cfg = json.loads((ROOT / "training.json").read_text())
    if cfg["config"]["data_sha"] != "d81860c03ea61a9225fa37d42307bc4896302967015798e56dfc1cc576d207d8":
        raise ValueError("Recheck all authored labels on the new split")
    for i, case in enumerate(test):
        case["queries"] = [
            {
                "query": q,
                "positive_ids": [case["passages"][k]["pid"] for k in ids],
                "qid": f"content-{i + 1}-{j + 1}",
            }
            for j, (q, ids) in enumerate(PROBES[i * 2 : i * 2 + 2])
        ]
    if name == "base":
        model = BASE
        cache, idx = load_cache("base-test.npz", EXPECTED)
    else:
        model = OUT
        cache, idx = load_cache("export-test.npz", cfg["export_sha"])
    assert fingerprint(model) == cache["model_sha"]
    start = time.perf_counter()
    enc = Encoder(model)
    elapsed = time.perf_counter() - start
    demo = demo_case()
    vec = list(cache["vec"])
    enc.encode("Kaynak pasajı bul.")
    try:
        for p in demo["passages"]:
            idx[p["text"]] = len(vec)
            vec.append(enc.encode(p["text"])["vec"])
        times = []
        for case in test + [demo]:
            for q in case["queries"]:
                t = time.perf_counter()
                v = enc.encode(q["query"])["vec"]
                times.append(1000 * (time.perf_counter() - t))
                idx[q["query"]] = len(vec)
                vec.append(v)
    finally:
        enc.close()
    vec = np.stack(vec)
    result = {
        "model": model.name,
        "load_s": elapsed,
        "warm_queries": len(times),
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "peak_process_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        "test_indexing_s": float(
            sum(cache["duration"][idx[p["text"]]] for c in test for p in c["passages"])
        ),
        "content": report(scored(test, idx, vec)),
        "demo": report(scored([demo], idx, vec)),
    }
    print(json.dumps(result, indent=2))
    result["ranks"] = [r for c in test + [demo] for r in rank(c, idx, vec)]
    save(name + "-probes.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["base", "pilot"])
    measure(parser.parse_args().model)
