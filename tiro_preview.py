"""Run the modified Tiro renderer with its own local data and the normal backend."""
import os
import shutil
import socket
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP = ROOT / "local/tiro"
DATA = ROOT / "local/demo-data"
FRONTEND = APP / "desktop/dist/renderer"
DATA.mkdir(parents=True, exist_ok=True)
os.environ.update(DATA_DIR=str(DATA), MODELS_DIR=str(DATA / "models"),
                  LAW_JSON_DIR=str(DATA / "law_json"), LANGFUSE_ENABLED="false",
                  LLM_WARMUP_ENABLED="false", PYTHONDONTWRITEBYTECODE="1")
sys.path.insert(0, str(APP / "backend/src"))
from app.main import app as backend
from app.settings import settings
from starlette.applications import Starlette
from starlette.routing import Mount
from starlette.staticfiles import StaticFiles
import uvicorn

assert Path(settings.data_dir) == DATA and Path(settings.models_dir) == DATA / "models"
renderer = StaticFiles(directory=FRONTEND, html=True)
# Serve the UI separately so Tiro can display its normal activation screen.
app = Starlette(routes=[Mount("/assets", app=StaticFiles(directory=FRONTEND / "assets")),
                        Mount("/", app=backend)], lifespan=backend.router.lifespan_context)


async def preview(scope, receive, send):
    if scope["type"] == "http" and scope["path"] in {"/", "/tiro_icon.svg"}:
        return await renderer(scope, receive, send)
    await app(scope, receive, send)


if __name__ == "__main__":
    os.umask(0o077)
    (DATA / "law_json").mkdir(exist_ok=True)
    # The isolated profile uses the same machine's licence and its standard verification.
    existing = Path.home() / "Library/Application Support/Tiro/license.tiro"
    if existing.is_file() and not (DATA / "license.tiro").exists():
        with (DATA / "license.tiro").open("xb") as dest, existing.open("rb") as source:
            shutil.copyfileobj(source, dest)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        class PreviewServer(uvicorn.Server):
            async def startup(self, sockets=None):
                await super().startup(sockets)
                if self.started:
                    url = f"http://127.0.0.1:{port}/"
                    print(url, flush=True)
                    webbrowser.open(url)
        PreviewServer(uvicorn.Config(preview, host="127.0.0.1", port=port)).run(sockets=[sock])
