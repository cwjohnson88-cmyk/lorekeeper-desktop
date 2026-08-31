"""Isolated DEMO/TEST server — real app code, throwaway vault, fake engine (no models in RAM).
Permanent home (the session scratchpad kept deleting the old copy). NEVER touches the real
vault/app: own vault file + ports 8857/8877/8878.
Run:  .venv\\Scripts\\python.exe tests\\demo_server.py
"""
import os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
APP_ROOT = os.path.dirname(HERE)
STATIC = os.path.join(APP_ROOT, "app", "static")
VAULT = os.path.join(HERE, "_demo_vault.db")
MODE_MODELS = os.path.join(HERE, "_demo_mode_models.json")

for p in [VAULT + ext for ext in ("", "-wal", "-shm")] + [MODE_MODELS]:
    if os.path.exists(p):
        os.remove(p)

os.environ["LK_VAULT_PATH"] = VAULT
os.environ["LK_MODE_MODEL_PATH"] = MODE_MODELS   # never touch the real install's model pick
os.environ["LK_PORT"] = "8857"
os.environ["LK_CHAT_PORT"] = "8877"
os.environ["LK_EMBED_PORT"] = "8878"

sys.path.insert(0, APP_ROOT)
from app import server  # noqa: E402
from flask import send_from_directory  # noqa: E402


class FakeEngine:
    def __init__(self):
        self.model_name = "Impish_Mind_8B.i1-Q4_K_M.gguf"
        self.n_ctx = 8192
        self.chat_model_path = os.path.join(server.MODELS, self.model_name)

    def load_chat(self, path, should_abort=None):
        target = os.path.basename(path)
        self.model_name = ""
        for _ in range(6):
            if should_abort and should_abort():
                raise server.LoadAborted()
            time.sleep(0.05)
        self.model_name = target
        self.chat_model_path = path

    def build_messages(self, vault, conv_id, text, mode="chat", responder_id=0, others=None):
        rc = vault.get_character(responder_id) or {}
        return ([{"role": "system", "content": f"Your name is {rc.get('name','?')}."},
                 {"role": "user", "content": text}], 0)

    def build_scene(self, vault, conv_id, text, mode):
        return ([{"role": "system", "content": "Scene."},
                 {"role": "user", "content": text}], 0)

    def generate(self, msgs, temperature=0.8, mode="chat"):
        import re
        time.sleep(1.5)
        if mode in ("cyoa", "campaign"):
            return ("The corridor splits ahead, torchlight guttering against wet stone.\n\n"
                    "1. Charge down the left passage, blade drawn.\n"
                    "2. Whisper to Nadine, \"Cover me from the shadows.\"\n"
                    "3. Search the old altar for a hidden switch.")
        if mode == "story":
            return "The scene unfolds around you in vivid prose. The ash settles."
        m = re.search(r"Your name is ([^.]+)\.", msgs[0]["content"])
        return f"[{m.group(1) if m else '?'}] Heard you. (stub reply)"

    def update_story_bible(self, *a, **k):
        pass

    def update_character_memory(self, *a, **k):
        pass

    def tidy_character_memory(self, vault, char_id):
        mem = "- Riya and I agreed to meet at the docks."
        vault.set_character_memory(char_id, mem)
        return mem


def _fake_load(*a, **k):
    def w():
        time.sleep(1.0)
        server._state["engine"] = FakeEngine()
        server._state["status"] = "ready"
    import threading as _t
    _t.Thread(target=w, daemon=True).start()
server._load_engine_async = _fake_load


def _index():
    resp = send_from_directory(STATIC, "index.html")
    resp.headers["Cache-Control"] = "no-store"
    return resp
server.app.view_functions["index"] = _index

print("DEMO SERVER on http://127.0.0.1:8857  (vault:", VAULT, ")")
server.app.run(host="127.0.0.1", port=8857, threaded=True, use_reloader=False)
