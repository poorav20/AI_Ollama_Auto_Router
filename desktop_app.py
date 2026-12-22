from __future__ import annotations

import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

# PyInstaller --windowed sets sys.stdout/stderr to None, which breaks uvicorn/tqdm isatty()
if getattr(sys, "frozen", False):
    _log_dir = Path(sys.executable).resolve().parent
    _log_file = open(_log_dir / "router_app.log", "a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = _log_file
    if sys.stderr is None:
        sys.stderr = _log_file

import httpx
import uvicorn
import webview

from app.main import create_app


def get_app_paths() -> tuple[Path, Path]:
    """Return (config_path, db_path) next to the executable or project root."""
    if getattr(sys, "frozen", False):
        app_dir = Path(sys.executable).resolve().parent
        bundle_dir = Path(getattr(sys, "_MEIPASS", app_dir))
    else:
        app_dir = Path(__file__).resolve().parent
        bundle_dir = app_dir

    config_path = app_dir / "routes.yaml"
    if not config_path.exists():
        bundled_cfg = bundle_dir / "routes.yaml"
        if bundled_cfg.exists():
            shutil.copy2(bundled_cfg, config_path)

    db_path = app_dir / "router_logs.db"
    return config_path, db_path


def find_free_port(preferred: int = 8000) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def ensure_ollama_running() -> None:
    """Start `ollama serve` in the background if Ollama is not already listening."""
    try:
        resp = httpx.get("http://127.0.0.1:11434/api/tags", timeout=1.5)
        if resp.status_code == 200:
            return
    except Exception:
        pass

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
    except FileNotFoundError:
        pass


def wait_for_server(url: str, timeout: float = 60.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(url, timeout=1.0)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.25)
    return False


def main() -> None:
    ensure_ollama_running()
    config_path, db_path = get_app_paths()
    port = find_free_port(8000)

    fastapi_app = create_app(config_path=config_path, db_path=db_path)
    server_config = uvicorn.Config(
        fastapi_app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        log_config=None,
    )
    server = uvicorn.Server(server_config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    wait_for_server(f"{base_url}/health", timeout=60.0)

    webview.create_window(
        title=f"Ollama AI Auto-Router ({base_url})",
        url=base_url,
        width=1140,
        height=820,
        min_size=(820, 600),
    )
    webview.start()

    server.should_exit = True
    thread.join(timeout=3.0)


if __name__ == "__main__":
    main()
