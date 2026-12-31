"""Build the standalone HTML deck or run local models for its optional desktop window."""
import argparse
import base64
import html
import inspect
import json
import os
import re
import sys
import textwrap
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
# The two encoders still run on CPU. Allow Metal for the local chat model.
if __name__ == "__main__" and "native" in sys.argv:
    os.environ.setdefault("GGML_METAL_DEVICES", "1")
from demo import BASE, EXPECTED, OUT, ROOT, Encoder, demo_case, documents, fingerprint
from case_chat import CaseChat
from experiment import train_models
import numpy as np

ASSETS = Path("../app/landing-page")
DECK = Path("output/Tiro-Embed.html")
CACHE = ROOT / "deck" / "vectors.json"
TEMPLATE = Path("presentation/slides.html")


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def models():
    return [(BASE, EXPECTED), (OUT, read("training")["export_sha"])]


def pack(array):
    return base64.b64encode(np.asarray(array, dtype="<f4").tobytes()).decode()


def collect():
    case = demo_case()
    data = {"passages": case["passages"], "queries": case["queries"], "models": []}
    for (path, sha), ref in zip(models(), ["base-probes", "pilot-probes"]):
        if fingerprint(path) != sha:
            raise ValueError(f"Unexpected checkpoint {path.name}")
        enc = Encoder(path)
        try:
            matrix = documents(case, path, sha, enc)
            queries = np.stack([enc.encode(q["query"])["vec"] for q in case["queries"]])
        finally:
            enc.close()
        reference = {r["qid"]: r for r in read(ref)["ranks"]}
        for q, v in zip(case["queries"], queries):
            ids = [case["passages"][i]["pid"] for i in np.argsort(-(matrix @ v), kind="stable")]
            row = reference[q["qid"]]
            assert ids[:3] == row["top3"]
            assert sorted(ids.index(k) + 1 for k in q["positive_ids"]) == sorted(row["target_ranks"])
        data["models"].append({"sha": sha, "passages": pack(matrix), "queries": pack(queries)})
        print(path.name, queries.shape, matrix.shape, "all ranks verified")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(data, ensure_ascii=False).replace(chr(8212), ",").replace("</", "<\\/"))


def uri(path, mime):
    return "data:" + mime + ";base64," + base64.b64encode(path.read_bytes()).decode()


def build():
    css = (ASSETS / "css/site.css").read_text().split(":root")[0]
    css = re.sub(r'url\("(/assets/fonts/[^"]+)"\)',
                 lambda m: 'url("' + uri(ASSETS / m[1][1:], "font/woff2") + '")', css)
    diagram = Path("../../deeplearning/proposal/output/diagrams/tiro-architecture.svg").read_text()
    # Keep the original diagram geometry and remove the old proposal footer.
    diagram = re.sub(r'<text [^\n]*(?:Training data \(planned\)|Tiro \| System architecture)[^\n]*', '', diagram)
    diagram = diagram.replace('width="1800" height="1420" viewBox="0 0 1800 1420"', 'viewBox="26 137 1748 1197"')
    diagram = diagram.replace('Arial, Helvetica, sans-serif', 'Source Sans 3, sans-serif')
    diagram = diagram.replace('fill="white"', 'fill="#f7f5f0"').replace('#ffffff', '#fcfbf8')
    diagram = diagram.replace('#000000', '#1f1c19').replace('stroke="black"', 'stroke="#4f4942"')
    for size, new in [(24, 28), (22, 25), (21, 23), (19, 22)]:
        diagram = diagram.replace(f'font-size="{size}"', f'font-size="{new}"')
    metrics = read("evaluation")["test"]
    probes = [read("base-probes"), read("pilot-probes")]
    scores = [[metrics[m]["nDCG@10"] for m in ("base_q8", "pilot_q8")]]
    scores.extend([[p[k]["nDCG@10"] for p in probes] for k in ("content", "demo")])
    values = {"fonts": css, "icon": uri(ASSETS / "assets/tiro_icon.svg", "image/svg+xml"),
              "diagram": diagram, "vectors": CACHE.read_text(), "scores": json.dumps(scores),
              "license": Path("presentation/fonts.txt").read_text()}
    values.update(json.loads(Path("presentation/icons.json").read_text()))
    values["product"] = uri(ASSETS / "assets/urun/01-genel.webp", "image/webp")
    values["mascot"] = uri(ASSETS / "assets/tiro.jpg", "image/jpeg")
    values["recordings"] = Path("presentation/recorded-chat.json").read_text()
    values["notes"] = Path("presentation/notes.html").read_text()
    training = inspect.getsource(train_models)
    start = training.index("                v = forward(")
    stop = training.index("                losses.append(", start)
    values["updates"] = escape_code(textwrap.dedent(training[start:stop]).strip())
    values["trainingCode"] = escape_code(training)
    html = TEMPLATE.read_text().replace("</body>", '<script type="text/plain" id="iconLicense">' +
                       Path("presentation/icons-license.txt").read_text() + '</script>\n</body>')
    for k, v in values.items():
        html = html.replace("{{" + k + "}}", v)
    assert "{{" not in html and chr(8212) not in html
    DECK.parent.mkdir(exist_ok=True)
    DECK.write_text(html)
    print(DECK, DECK.stat().st_size, "bytes")


def escape_code(text):
    return re.sub(r"\b(if|def|for|in|return|import|as|with|else)\b", r"<em>\1</em>", html.escape(text))


def native():
    """Process one local question per line over the desktop launcher's private pipes."""
    dataset = json.loads(DECK.read_text().split('<script id="dataset" type="application/json">', 1)[1]
                         .split("</script>", 1)[0])
    encoders = []
    chat = None
    try:
        for (path, sha), model in zip(models(), dataset["models"], strict=True):
            if sha != model["sha"] or fingerprint(path) != sha:
                sys.exit("Rebuild the slides for the current checkpoints.")
            encoders.append(Encoder(path))
        chat = CaseChat(dataset, encoders[1])
        for line in sys.stdin:
            request = json.loads(line)
            key = request["id"]
            try:
                question = request["query"].strip()
                if not 1 <= len(question) <= 350:
                    raise ValueError("Invalid question length")
                if request["action"] == "chat":
                    passages = chat.retrieve(question)
                    print(json.dumps({"id": key, "sources": [p["pid"] for p in passages]}), flush=True)
                    result = chat.answer(question, passages)
                elif request["action"] == "encode":
                    result = [pack(e.encode(question)["vec"]) for e in encoders]
                else:
                    raise ValueError("Invalid action")
                print(json.dumps({"id": key, "result": result}), flush=True)
            except (RuntimeError, OSError, ValueError) as error:
                print(json.dumps({"id": key, "error": str(error)}), flush=True)
    finally:
        if chat is not None:
            chat.close()
        for enc in encoders:
            enc.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["collect", "build", "native"])
    args = parser.parse_args()
    if args.action == "collect":
        collect()
    elif args.action == "build":
        if not CACHE.exists():
            collect()
        build()
    else:
        native()
