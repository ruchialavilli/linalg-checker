"""
Entry point for the DS3000 Linear Algebra Checker desktop app.

Dev usage:
    cd linalg_checker
    .venv/bin/python run.py

Starts the Flask backend in a background thread and opens it in a native
pywebview window.
"""

import socket
import threading

import webview

from backend.server import create_app


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main() -> None:
    app = create_app()
    port = _free_port()
    thread = threading.Thread(
        target=lambda: app.run(
            host="127.0.0.1", port=port, debug=False, use_reloader=False, threaded=True
        ),
        daemon=True,
    )
    thread.start()

    webview.create_window(
        "DS3000 Linear Algebra Checker",
        f"http://127.0.0.1:{port}",
        width=1280,
        height=820,
        min_size=(960, 640),
    )
    webview.start()


if __name__ == "__main__":
    main()
