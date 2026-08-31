"""Lorekeeper Desktop — launch the local, offline, encrypted companion app."""
import os
import sys
import threading
import time
import urllib.request
import webbrowser

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run from any cwd

from app.server import run

URL = "http://127.0.0.1:8756"


def _open_when_ready():
    # Wait until the server actually answers before opening the browser, so the
    # user never lands on a "can't connect" page.
    for _ in range(120):
        try:
            urllib.request.urlopen(URL + "/api/state", timeout=2)
            webbrowser.open(URL)
            return
        except Exception:
            time.sleep(0.5)


if __name__ == "__main__":
    print("=" * 58)
    print("  Lorekeeper Desktop")
    print(f"  A browser tab will open at {URL}")
    print("  (localhost only — nothing leaves this machine)")
    print("  Keep this window open while you use the app.")
    print("=" * 58)
    threading.Thread(target=_open_when_ready, daemon=True).start()
    run()
