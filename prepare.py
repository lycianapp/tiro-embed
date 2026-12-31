"""Local-only discovery and weak supervision from Yargıtay criminal judgments."""

import argparse
import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from checkpoint import ROOT

SOURCE = Path("../turkish-court-decisions/data")
START = re.compile(
    r"(?:dosya|evrak) (?:içeriğinden|kapsamından|kapsamı incelendiğinde|münderecatından|muhteviyatından)[,;:.\s]",
    re.IGNORECASE,
)
END = re.compile(
    r"\n(?:anlaşılmaktadır|anlaşıldığı|anlaşılmıştır|uyuşmazlık|ayrıntıları|bu açıklamalar|öte yandan|bu aşamada)",
    re.IGNORECASE,
)
EXCLUDE = re.compile(
    "cinsel|mağdure|çocuk|küçük yaş|istismar|tecavüz|örgüt|terör|uyuşturucu", re.IGNORECASE
)
# Narrow sample for local experiments. This does not certify anonymity.
IDENTIFIER = re.compile(
    r"\d{7,}|@|\bTR\s*\d{2}\s*\d{4}|(?:\+?90\s*)?0?5\d{2}[ -]?\d{3}[ -]?\d{2}[ -]?\d{2}|\b\d\d\s*[A-Z]{1,3}\s*\d{2,4}\b|\b[A-ZÇĞİÖŞÜ][a-zçğıöşü]+ [A-ZÇĞİÖŞÜ]{3,}\b"
)
# Source attribution is inferred from the start of an evidence paragraph.
# Each split uses a different question, with no source text pasted into it.
TYPES = {
    "witness": (
        r"^(?:dinlenen |olay )?tanık(?:lar)?(?:\s|[.;:,])",
        "Olayı gören ya da duyan tanıklar ifadelerinde ne anlatmış?",
        "Şahitlerin olay hakkındaki anlatımları neler?",
        "Dosyada tanık sıfatıyla dinlenen kişiler nasıl beyanda bulundu?",
    ),
    "defence": (
        r"^sanık(?:lar)?(?:\s+\.{2,}|[;:,]|\s+(?:kollukta|soruşturma|savcılıkta|mahkemede|savunma|kovuşturma|aşamalarda|ilk derece))",
        "Sanık savunmasında olayın nasıl gerçekleştiğini söylüyor?",
        "Hakkında dava açılan kişi kendi ifadesinde ne anlattı?",
        "Suçlanan kişinin iddialara karşı açıklaması neydi?",
    ),
    "complainant": (
        r"^(?:katılan(?: mağdur)?|mağdur|müşteki|şikâyetçi)(?:\s+\.{2,}|[;:,]|\s+(?:kollukta|aşamalarda|mahkemede))",
        "Mağdur veya müşteki ifadesinde neler söyledi?",
        "Şikâyette bulunan taraf olayı nasıl aktardı?",
        "Suçtan zarar gören kişinin beyanı ne yönde?",
    ),
    "scene": (
        r"olay yeri.{0,45}(?:inceleme|tespit|görgü|tutana|rapor)",
        "Olay yeri incelemesindeki maddi bulgular nelerdir?",
        "Olay mahallinde polis hangi izleri kayda geçirmiş?",
        "Hadisenin gerçekleştiği yerde yapılan incelemede ne bulundu?",
    ),
    "autopsy": (
        r"otopsi|ölü (?:muayene|inceleme)",
        "Otopsi ve ölü muayenesinde ne saptandı?",
        "Cesedin incelenmesi hangi sonuçları verdi?",
        "Ölüm sonrasında yapılan adli muayenenin bulguları nedir?",
    ),
    "camera": (
        r"(?:görüntü|kamera|video).{0,55}(?:izle|çöz|incele|tespit|tutanak|tutanağ|rapor)",
        "Kamera kayıtlarının inceleme tutanağında ne tespit edilmiş?",
        "Güvenlik görüntülerini izleyen görevliler ne görmüş?",
        "Video kayıtlarının çözümünde hangi olaylar görülüyor?",
    ),
    "traffic": (
        r"(?:trafik kazası|kaza tespit|kaza yeri|trafik kaza).{0,45}(?:tespit|tutana|rapor)",
        "Trafik kazası tespit tutanağında ne yazıyor?",
        "Kaza mahalline gelen ekipler çarpışmayı nasıl kaydetmiş?",
        "Yoldaki kazaya ilişkin polis tespitleri neler?",
    ),
    "phone": (
        r"\bhts\b|baz istasyonu|iletişimin tespiti|telefon görüşme (?:kay|dök)|arama kayıtları",
        "Telefon trafiği veya HTS incelemesinde ne belirlendi?",
        "Kimin kiminle irtibat kurduğunu gösteren kayıtlar ne söylüyor?",
        "Telekomünikasyon verilerinden hangi bağlantılar tespit edildi?",
    ),
    "expert": (
        r"bilirkişi.{0,75}(?:rapor|inceleme)|uzmanlık rapor",
        "Bilirkişi raporundaki tespitler neler?",
        "Dosyaya görüş sunan uzman hangi değerlendirmeyi yaptı?",
        "Teknik incelemeyi yapan bilirkişinin vardığı sonuç nedir?",
    ),
    "medical": (
        r"(?:adli tıp|hastane|hekim|doktor|sağlık|adli muayene|epikriz|adli tabip).{0,105}(?:rapor|muayene|yazı)",
        "Tıbbi raporda hangi bulgulara yer verilmiş?",
        "Sağlık kuruluşunun düzenlediği belgede ne saptanmış?",
        "Dosyaya giren adli tıp veya hastane incelemesinin sonuçları neler?",
    ),
    "search": (
        r"arama (?:ve (?:el koyma|elkoyma|yakalama) )?(?:tutana|tutanak)|el koyma tutana|elkoyma tutana",
        "Arama ve el koyma tutanağında neler kayıtlı?",
        "Yapılan aramada hangi eşyalar ele geçirildi?",
        "Aramayı yapan ekiplerin muhafaza altına aldığı materyaller neler?",
    ),
    "arrest": (
        r"yakalama.{0,45}tutana|olay ve yakalama",
        "Yakalama tutanağı olayı nasıl aktarıyor?",
        "Şüphelinin ele geçirilmesi konusunda kolluk ne yazmış?",
        "Kişiyi yakalayan polislerin tuttuğu kayıtta ne anlatılıyor?",
    ),
}
RULES = {k: re.compile(v[0], re.IGNORECASE) for k, v in TYPES.items()}
SPLITS = ("train", "dev", "test")


def digest(text):
    return sha256(text.encode()).hexdigest()


def dump(path, rows):
    with path.open("w", encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def extract(text):
    if EXCLUDE.search(text):
        return None
    start = START.search(text)
    if not start:
        return None
    end = END.search(text, start.end())
    if not end:
        return None
    lines = [l.strip() for l in text[start.end() : end.start()].splitlines() if len(l.strip()) > 50]
    if len(lines) < 6:
        return None
    return lines


def scan(all_criminal_chambers=False):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    counts = Counter()
    cases = []
    for path in sorted(SOURCE.glob("*/*.parquet")):
        p = pq.ParquetFile(path)
        counts["all"] += p.metadata.num_rows
        if path.parent.name != "yargitay":
            continue
        for i in range(p.num_row_groups):
            b = p.read_row_group(i, columns=["court", "text_len"])
            crime = pc.match_substring(b["court"], "Ceza")
            long = pc.greater_equal(b["text_len"], 10000)
            board = pc.equal(b["court"], "Ceza Genel Kurulu")
            counts["yargitay"] += len(b)
            counts["criminal_court"] += pc.sum(crime).as_py() or 0
            counts["criminal_10k"] += pc.sum(pc.and_(crime, long)).as_py() or 0
            counts["board_10k"] += pc.sum(pc.and_(board, long)).as_py() or 0
            courts = crime if all_criminal_chambers else board
            mask = pc.and_(pc.and_(courts, long), pc.less_equal(b["text_len"], 65000))
            if not pc.any(mask).as_py():
                continue
            fields = ["id", "esas_no", "karar_no", "karar_tarihi", "text", "raw_sha256", "masked_count"]
            for row in p.read_row_group(i, columns=fields).filter(mask).to_pylist():
                lines = extract(row.pop("text"))
                if lines is None:
                    continue
                counts["sections"] += 1
                text = "\n".join(lines)
                if "..." not in text or IDENTIFIER.search(text) or row["masked_count"]:
                    continue
                cases.append(dict(row, lines=lines, source=path.name))
    counts["screened"] = len(cases)
    dump(ROOT / "candidates.jsonl", cases)
    print(counts, flush=True)
    (ROOT / "discovery.json").write_text(json.dumps(counts, indent=2) + "\n")


def parts(line):
    while len(line) > 900:
        boundary = max(line.rfind(" ", 0, 900), line.rfind(",", 0, 900))
        if boundary < 500:
            boundary = 900
        yield line[:boundary].strip()
        line = line[boundary:].strip()
    if line:
        yield line


def classify(line):
    head = re.sub(r"^(?:[-•]|\(?\d{1,2}[-)]|\d{1,2}\. )\s*", "", line)[:190]
    for key, pat in RULES.items():
        if pat.search(head):
            if key in {"witness", "complainant", "defence"}:
                if not re.search(r";|beyan|ifade|savunma|anlattı|söyledi", head, re.IGNORECASE):
                    continue
                if re.match(
                    r"^(?:katılan|sanık|tanık|mağdur) [^;]{0,50}(?:hakkında|müdafi|rapor|vekili|tarihli|ait |yönelik)",
                    head,
                    re.IGNORECASE,
                ):
                    continue
            return key
    return None


def build(limit, max_passages=30, extend_training_from=None):
    seen, docket, fingerprints = set(), set(), set()
    groups = []
    candidates = [json.loads(l) for l in (ROOT / "candidates.jsonl").read_text().splitlines()]
    for c in sorted(candidates, key=lambda row: digest("tiro1" + row["id"])):
        if not c["esas_no"] or not c["raw_sha256"] or c["raw_sha256"] in seen or c["esas_no"] in docket:
            continue
        # Reject decisions sharing long passages or substantial wording regardless of dates.
        grams = set()
        for line in c["lines"]:
            toks = re.findall(r"[a-zçğıöşü]+", line.casefold())
            grams.update(digest(" ".join(toks[i : i + 20]))[:20] for i in range(len(toks) - 19))
        if len(grams & fingerprints) > max(2, len(grams) * 0.08):
            continue
        by_type = defaultdict(list)
        passages = []
        for ln, line in enumerate(c["lines"], 1):
            role = classify(line)
            for k, t in enumerate(parts(line)):
                pid = f"{c['id']}/{ln}.{k}"
                passages.append({"pid": pid, "text": t, "source_role": role, "line": ln})
                if role and len(t) >= 100:
                    by_type[role].append(pid)
        if not (8 <= len(passages) <= max_passages and len(by_type) >= 3):
            continue
        seen.add(c["raw_sha256"])
        docket.add(c["esas_no"])
        fingerprints.update(grams)
        groups.append(({k: v for k, v in c.items() if k != "lines"}, passages, by_type))
    groups.sort(key=lambda g: not set(g[2]) & {"witness", "defence", "complainant"})
    print("Distinct eligible judgments", len(groups))
    split_counts = Counter()
    kinds = Counter()
    records = []
    prior_splits = {}
    if extend_training_from is not None:
        with extend_training_from.open(encoding="utf-8") as source:
            prior_splits = {r["id"]: r["split"] for r in map(json.loads, source)}
        selected_ids = {meta["id"] for meta, _, _ in groups[:limit]}
        if not prior_splits or not prior_splits.keys() <= selected_ids:
            raise ValueError("An expanded dataset must include every original case.")
    for index, (meta, passages, by_type) in enumerate(groups[:limit]):
        if prior_splits:
            split = prior_splits.get(meta["id"], "train")
        else:
            split = "test" if index % 10 in (0, 5) else "dev" if index % 10 in (3, 7) else "train"
        queries = []
        for role, pids in sorted(by_type.items()):
            queries.append(
                {
                    "qid": meta["id"] + "/" + role,
                    "role": role,
                    "query": TYPES[role][1 + SPLITS.index(split)],
                    "positive_ids": pids,
                    "label_source": "automatic_source_role",
                    "review_status": "unreviewed",
                }
            )
            kinds[role] += 1
        split_counts[split + "_cases"] += 1
        split_counts[split + "_passages"] += len(passages)
        split_counts[split + "_queries"] += len(queries)
        records.append(dict(**meta, split=split, passages=passages, queries=queries))
    dump(ROOT / "cases.jsonl", records)
    stats = dict(eligible=len(groups), **split_counts, roles=dict(kinds))
    print(stats)
    (ROOT / "split.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--all-criminal-chambers", action="store_true", help="Scan all Yargıtay courts labeled Ceza")
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--max-passages", type=int, default=30, help="Maximum passages per decision (pilot: 30)")
    ap.add_argument("--extend-training-from", type=Path, metavar="CASES_JSONL",
                    help="Keep each original decision in its split and add new cases to training")
    args = ap.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    if args.scan or args.all_criminal_chambers:
        scan(args.all_criminal_chambers)
    build(args.limit, args.max_passages, args.extend_training_from)
