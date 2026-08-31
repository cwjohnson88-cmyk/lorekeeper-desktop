"""
Local web server for Lorekeeper Desktop.

Binds ONLY to 127.0.0.1 — it is not reachable from any other machine, and the app
makes zero outbound network calls. Combined with the encrypted vault, this gives
the same "nothing leaves this device, nothing readable without your passphrase"
guarantee as the phone app.
"""
from __future__ import annotations

import json
import os
import secrets
import socket
import tempfile
import threading
import time

from flask import Flask, jsonify, request, send_from_directory

import re

from .engine import Engine, LoadAborted, MODES, memory_add_bullets, strip_speaker_prefix
from .vault import Vault


def _subst_ph(text: str, char_name: str, user_addr: str = "you") -> str:
    """Roleplay models sometimes emit literal {{user}} / {{char}} placeholder tokens.
    Replace them with real words so the reader never sees the template syntax. `user_addr`
    is what this character calls the user (their custom term, the player's name, or 'you')."""
    if not text:
        return text
    text = re.sub(r"\{\{\s*user\s*\}\}", user_addr or "you", text, flags=re.I)
    text = re.sub(r"\{\{\s*char\s*\}\}", char_name or "they", text, flags=re.I)
    return text

PORT = int(os.environ.get("LK_PORT") or 8756)   # env override lets tests run isolated
REMOTE_TOKEN_FILE = None  # set below once ROOT is known


def _lan_ip() -> str:
    """This PC's address on the local network, for the phone to connect to."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))   # no data sent; just selects the outbound interface
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS = os.path.join(ROOT, "models")
BIN = os.path.join(ROOT, "bin")
# Your real vault. Overridable via env ONLY so tests can point at a throwaway file
# and never touch (or risk) your actual vault + password.
VAULT_PATH = os.environ.get("LK_VAULT_PATH") or os.path.join(ROOT, "vault.db")
REMOTE_TOKEN_FILE = os.path.join(ROOT, "remote_token.txt")


def _remote_token() -> str:
    """Stable pairing token the phone must send. Generated once, then persisted."""
    if os.path.exists(REMOTE_TOKEN_FILE):
        t = open(REMOTE_TOKEN_FILE, encoding="utf-8").read().strip()
        if t:
            return t
    t = secrets.token_hex(4)   # 8 hex chars — short enough to type on a phone
    with open(REMOTE_TOKEN_FILE, "w", encoding="utf-8") as f:
        f.write(t)
    return t


TOKEN = _remote_token()

SELECTED_FILE = os.path.join(MODELS, ".selected")


def _list_chat_models() -> list[str]:
    """All chat-model .gguf files (everything except the embedder)."""
    if not os.path.isdir(MODELS):
        return []
    return sorted(f for f in os.listdir(MODELS)
                  if f.lower().endswith(".gguf") and "embed" not in f.lower())


def _selected_model() -> str | None:
    models = _list_chat_models()
    if not models:
        return None
    if os.path.exists(SELECTED_FILE):
        try:
            name = open(SELECTED_FILE, encoding="utf-8").read().strip()
            if name in models:
                return name
        except Exception:
            pass
    return models[0]


def _set_selected(name: str):
    with open(SELECTED_FILE, "w", encoding="utf-8") as f:
        f.write(name)


# Per-mode model override — the user's explicit pick in Settings (e.g. run Chat on the 24B
# instead of the default smallest). JSON {"chat": "<file>.gguf"}. A flat file, NOT the vault:
# the startup loader consults it before the vault is open. Env-overridable so tests and the
# demo server never touch the real install's choice.
MODE_MODEL_FILE = os.environ.get("LK_MODE_MODEL_PATH") or os.path.join(MODELS, ".mode_models.json")


def _mode_overrides() -> dict:
    try:
        with open(MODE_MODEL_FILE, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _set_mode_override(mode: str, name):
    d = _mode_overrides()
    if name:
        d[mode] = name
    else:
        d.pop(mode, None)
    try:
        with open(MODE_MODEL_FILE, "w", encoding="utf-8") as f:
            json.dump(d, f)
    except Exception:
        pass


CTX_FILE = os.path.join(MODELS, ".n_ctx")
CTX_OPTIONS = [2048, 4096, 8192, 16384, 32768]


def _selected_ctx() -> int:
    if os.path.exists(CTX_FILE):
        try:
            return int(open(CTX_FILE, encoding="utf-8").read().strip())
        except Exception:
            pass
    return 8192


def _set_ctx(n: int):
    with open(CTX_FILE, "w", encoding="utf-8") as f:
        f.write(str(int(n)))


app = Flask(__name__, static_folder=None)

_state = {
    "vault": Vault(VAULT_PATH),
    "engine": None,
    "status": "locked",   # locked | loading | ready | error
    "error": "",
    "rev": 0,             # bumps on every data mutation → lets phone & desktop live-sync
    "desired_mode": None, # latest mode whose model we want loaded (coalesces rapid switches)
    "pending": set(),     # conv_ids whose reply is generating right now (survives client disconnect)
    "pending_who": {},    # conv_id -> [character names composing] — drives per-character typing dots
}

# POSTs that change model/session state but NOT stored data — they must not trigger a
# cross-device data refresh (and must not bump the revision).
_NO_REV_PATHS = {"/api/mode/select", "/api/rev", "/api/remote/ping", "/api/unlock"}
_lock = threading.Lock()   # llama.cpp calls are serialized (single local user)
_reconcile_flag = threading.Event()   # true while a model-reconcile loop is running
# Makes the reconciler's "am I done?" decision and _kick_reconcile's "is one running?" check
# ATOMIC. Without it a mode switch landing in the gap between the worker's final desired_mode
# check and its flag-clear is dropped — no worker running, status stuck on "loading" forever.
_reconcile_gate = threading.Lock()


@app.before_request
def _guard():
    """Access control:
      - localhost (the desktop app itself) can reach everything.
      - the phone, over the LAN, can reach everything TOO — but only with the correct
        pairing token (sent as an X-LK-Token header, a ?token= query param, or, for the
        legacy /api/remote/* endpoints, in the JSON body). This is what lets the phone
        mirror the full desktop UI while a random device on the network still can't.
    """
    # CORS preflight carries no auth (the browser strips custom headers), so let it through;
    # the actual GET/POST that follows still needs the token. after_request adds the headers.
    if request.method == "OPTIONS":
        return ("", 204)
    # Locked-vault gate: while the vault is locked, every data endpoint answers a clean
    # 409 JSON instead of a raw 500 traceback (vault methods would deref a None connection).
    if (request.path.startswith("/api/") and not _state["vault"].is_open
            and request.path not in ("/api/unlock", "/api/state", "/api/rev",
                                     "/api/connection", "/api/lock", "/api/tts")):
        return jsonify(ok=False, error="Vault is locked — unlock first."), 409
    # Brand art is public (no vault data) — the page's <img> sub-requests can't carry the
    # pairing token, so these three would otherwise 403 on the phone and render broken.
    if request.path in ("/brand_seal.png", "/brand_wordmark.png", "/brand_tagline.png"):
        return None
    if request.remote_addr in ("127.0.0.1", "::1"):
        return None
    tok = request.headers.get("X-LK-Token") or request.args.get("token") or ""
    if not tok and request.path.startswith("/api/remote/"):
        tok = str((request.get_json(silent=True) or {}).get("token", ""))
    if tok and secrets.compare_digest(str(tok), TOKEN):
        return None
    return jsonify(ok=False, error="forbidden"), 403


@app.after_request
def _cors(resp):
    """Allow the phone's bundled WebView (whose origin may be opaque under
    loadDataWithBaseURL) to read responses. The pairing TOKEN is still the real gate —
    CORS only controls which origins may READ a reply, not who may make the request."""
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "X-LK-Token, Content-Type"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    # Never let the phone's WebView serve a stale GET from its HTTP cache — that made
    # deleted chats/stories reappear after they were already gone from the vault.
    if request.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        resp.headers["Pragma"] = "no-cache"
        resp.headers["Expires"] = "0"
        # A successful mutating POST bumps the shared revision so the OTHER device
        # (phone or desktop) notices and refreshes — instant two-way sync.
        if (request.method == "POST" and resp.status_code < 400
                and request.path not in _NO_REV_PATHS):
            _state["rev"] += 1
        # Every response carries the current revision; clients read it so the device that
        # made the change updates its own marker and doesn't needlessly re-refresh.
        resp.headers["X-LK-Rev"] = str(_state["rev"])
        resp.headers["Access-Control-Expose-Headers"] = "X-LK-Rev"
    return resp


def _warm_cache():
    """Pre-process the active character's stable system prefix (persona + memory +
    lore digest + recent history) right after the model is ready, so the user's FIRST
    real message reuses it from llama.cpp's prompt cache instead of paying the cold
    ~60s prompt-eval. Runs once in the background; failures are harmless."""
    try:
        v: Vault = _state["vault"]
        engine: Engine = _state["engine"]
        if not (v.is_open and engine):
            return
        # READ-ONLY lookup: active_conversation() would CREATE a thread when none exists,
        # resurrecting a "New conversation" ghost after every unlock/model swap (the exact
        # bug find_conversation was added to prevent). No thread → nothing to warm.
        cid = v.find_conversation(mode="chat")
        if not cid:
            return
        with _lock:
            msgs, _ = engine.build_messages(v, cid, "", "chat")
            engine._raw_complete(msgs, max_tokens=1, temperature=0.7)
    except Exception:
        pass


def _mark_ready_and_warm():
    # Ready immediately; warm the cache QUIETLY in the background so loading is never a
    # long hang. The warm pass caches the character prefix so a message sent a little
    # later is fast; a message sent mid-warm just queues briefly behind it.
    _state["status"] = "ready"
    threading.Thread(target=_warm_cache, daemon=True).start()


def _load_engine_async(_requested_threads: int = 0):
    cores = os.cpu_count() or 8
    # Generation threads: about half the logical cores — leaves the OS responsive so a
    # long reply doesn't freeze the PC. Prompt (batch) threads: nearly all cores, since
    # prompt processing is a short parallel burst and is the main latency to first token.
    n_threads = int(os.environ.get("LK_GEN_THREADS", "0")) or max(4, cores // 2)
    n_threads_batch = int(os.environ.get("LK_BATCH_THREADS", "0")) or max(n_threads, cores - 2)

    def worker():
        try:
            # Open on CHAT's model (the smallest/fastest, 8B) so the app starts quickly in Chat;
            # the mode reconciler swaps to a bigger model if the user switches to Story etc.
            _state["desired_mode"] = "chat"
            name = _model_for_mode("chat") or _selected_model()
            if not name:
                _state["status"] = "error"
                _state["error"] = f"No chat model .gguf found in {MODELS}"
                return
            model = os.path.join(MODELS, name)
            emb = os.path.join(MODELS, "embedder.gguf")
            _state["engine"] = Engine(model, emb, BIN, n_ctx=MODE_CTX.get("chat", 8192),
                                      n_threads=n_threads, n_threads_batch=n_threads_batch)
            _mark_ready_and_warm()
        except Exception as e:  # noqa
            _state["status"] = "error"
            _state["error"] = str(e)
    threading.Thread(target=worker, daemon=True).start()


# --- static UI -----------------------------------------------------------
@app.get("/")
def index():
    resp = send_from_directory(os.path.join(HERE, "static"), "index.html")
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


@app.get("/brand_seal.png")
@app.get("/brand_wordmark.png")
@app.get("/brand_tagline.png")
def brand_asset():
    resp = send_from_directory(os.path.join(HERE, "static"), request.path.lstrip("/"))
    resp.headers["Cache-Control"] = "public, max-age=86400"
    return resp


# --- character voice (local Kokoro TTS) ---------------------------------
# An 82M-param neural voice model running on this PC's CPU (~3x faster than
# real-time on the i7). Fully offline: model files live in models/tts/. The
# page falls back to the device's system TTS when this answers 503.
_TTS = {"engine": None, "err": None}
_TTS_LOAD = threading.Lock()
_TTS_RUN = threading.Lock()      # one synthesis at a time — the ONNX session isn't re-entrant


def _tts_engine():
    with _TTS_LOAD:
        if _TTS["engine"] is not None or _TTS["err"]:
            return _TTS["engine"]
        mp = os.path.join(MODELS, "tts", "kokoro-v1.0.onnx")
        vp = os.path.join(MODELS, "tts", "voices-v1.0.bin")
        if not (os.path.exists(mp) and os.path.exists(vp)):
            _TTS["err"] = "voice model not installed"
            return None
        try:
            from kokoro_onnx import Kokoro
            _TTS["engine"] = Kokoro(mp, vp)
        except Exception as e:  # noqa
            _TTS["err"] = str(e)
        return _TTS["engine"]


@app.post("/api/tts")
def tts():
    data = request.get_json(force=True)
    text = (data.get("text") or "").strip()[:600]
    voice = str(data.get("voice") or "af_heart")
    try:
        speed = min(1.5, max(0.6, float(data.get("speed") or 1.0)))
    except Exception:  # noqa
        speed = 1.0
    if not text:
        return jsonify(ok=False, error="empty text"), 400
    eng = _tts_engine()
    if eng is None:
        return jsonify(ok=False, error=_TTS["err"] or "voice unavailable"), 503
    try:
        import io
        import wave

        import numpy as np
        with _TTS_RUN:
            if voice not in eng.get_voices():
                voice = "af_heart"
            samples, sr = eng.create(text, voice=voice, speed=speed)
        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(pcm.tobytes())
        resp = app.response_class(buf.getvalue(), mimetype="audio/wav")
        resp.headers["Cache-Control"] = "no-store"
        return resp
    except Exception as e:  # noqa
        return jsonify(ok=False, error=str(e)), 500


# --- vault + model lifecycle --------------------------------------------
@app.post("/api/unlock")
def unlock():
    data = request.get_json(force=True)
    passphrase = data.get("passphrase", "")
    if not passphrase:
        return jsonify(ok=False, error="Enter a passphrase."), 400
    v: Vault = _state["vault"]
    if not v.open(passphrase):
        return jsonify(ok=False, error="Wrong passphrase, or the vault is corrupt."), 403
    # Status check-then-set under the lock: two simultaneous unlocks (desktop + phone racing)
    # must not spawn two Engines — the second's port cleanup would kill the first's servers.
    with _lock:
        eng_alive = _state["engine"] is not None
        start_load = (not eng_alive) and _state["status"] in ("locked", "error")
        if start_load:
            _state["status"] = "loading"
        elif eng_alive and _state["status"] == "locked":
            _state["status"] = "ready"    # engine survived a soft lock — no reload needed
    if start_load:
        _load_engine_async()
    return jsonify(ok=True, first_run=False)


@app.post("/api/lock")
def lock_vault():
    """Actually lock the vault server-side. Without this the UI's 'Lock vault' was cosmetic:
    it flipped client state while the server stayed open, so any page reload walked straight
    back in without the passphrase."""
    v: Vault = _state["vault"]
    if v.is_open:
        v.lock()
    _state["status"] = "locked"
    _state["desired_mode"] = None
    return jsonify(ok=True)


@app.get("/api/state")
def state():
    v: Vault = _state["vault"]
    out = {
        "unlocked": v.is_open,
        "status": _state["status"],
        "error": _state["error"],
        "first_run": not v.exists(),
    }
    if v.is_open:
        out["model_name"] = _state["engine"].model_name if _state["engine"] else None
        out["conversations"] = v.list_conversations()
        out.update(_world_state(v))
    return jsonify(out)


# --- model selection -----------------------------------------------------
@app.get("/api/models")
def models():
    cur = _state["engine"].model_name if _state["engine"] else _selected_model()
    return jsonify(models=_list_chat_models(), current=cur,
                   chat_model=_model_for_mode("chat"), status=_state["status"])


@app.post("/api/model/select")
def select_model():
    """A pick in Settings — persisted as that mode's model from now on (default: chat).
    The load itself goes through the reconciler so it gets the mode's context size and
    survives races with mode switches, instead of the old direct load that bypassed both."""
    data = request.get_json(force=True)
    name = data.get("model", "")
    mode = data.get("mode") or _state.get("desired_mode") or "chat"
    if name not in _list_chat_models():
        return jsonify(ok=False, error="unknown model"), 400
    if mode not in MODE_CTX:
        mode = "chat"
    _set_mode_override(mode, name)
    engine = _state["engine"]
    if (engine is not None and (_state.get("desired_mode") or "chat") == mode
            and engine.model_name != name):
        _state["status"] = "loading"
        _kick_reconcile()
    return jsonify(ok=True, model=name, mode=mode)


# --- persona -------------------------------------------------------------
@app.get("/api/persona")
def get_persona():
    return jsonify(_state["vault"].get_persona())


@app.post("/api/persona")
def set_persona():
    d = request.get_json(force=True)
    _state["vault"].set_persona(d["name"], d["world"], d["persona"], d["rules"],
                                gender=d.get("gender"), traits=d.get("traits"))
    return jsonify(ok=True)


# --- default character template (every new character starts from this) ----
@app.get("/api/default-template")
def get_default_template():
    v: Vault = _state["vault"]
    return jsonify(persona=v.default_persona(), rules=v.default_rules())


@app.post("/api/default-template")
def set_default_template():
    d = request.get_json(force=True)
    _state["vault"].set_default_template((d.get("persona") or "").strip(),
                                         (d.get("rules") or "").strip())
    return jsonify(ok=True)


# --- worlds & characters (the filing system) -----------------------------
def _world_state(v: Vault) -> dict:
    """Everything the UI needs to render the world + character pickers."""
    return {
        "worlds": v.list_worlds(),
        "active_world": v.active_world(),
        "characters": v.list_characters(),
        "active_char": v.active_character(),
        "costar": v.costar(),
        "party": v.active_party(),          # the full cast now in the conversation (any size)
    }


@app.get("/api/worlds")
def worlds():
    return jsonify(_world_state(_state["vault"]))


@app.post("/api/world/new")
def world_new():
    v: Vault = _state["vault"]
    name = (request.get_json(force=True).get("name") or "New World").strip()
    wid = v.create_world(name, time.time())
    v.create_character(wid, "Companion", now=time.time())  # a world always has someone in it
    v.set_active_world(wid)
    return jsonify(ok=True, world_id=wid, **_world_state(v))


@app.post("/api/world/select")
def world_select():
    v: Vault = _state["vault"]
    v.set_active_world(int(request.get_json(force=True)["world_id"]))
    return jsonify(ok=True, **_world_state(v))


@app.post("/api/world/rename")
def world_rename():
    d = request.get_json(force=True)
    _state["vault"].rename_world(int(d["world_id"]), (d.get("name") or "").strip())
    return jsonify(ok=True, **_world_state(_state["vault"]))


@app.post("/api/world/delete")
def world_delete():
    v: Vault = _state["vault"]
    try:
        v.delete_world(int(request.get_json(force=True)["world_id"]))
    except ValueError as e:
        return jsonify(ok=False, error=str(e)), 400
    return jsonify(ok=True, **_world_state(v))


@app.post("/api/character/new")
def character_new():
    v: Vault = _state["vault"]
    d = request.get_json(force=True)
    wid = int(d.get("world_id") or 0) or v.active_world()
    cid = v.create_character(wid, (d.get("name") or "Companion").strip(),
                             (d.get("persona") or "").strip(), (d.get("rules") or "").strip(),
                             now=time.time(), gender=(d.get("gender") or "").strip(),
                             traits=(d.get("traits") or "").strip(),
                             user_address=(d.get("user_address") or "").strip())
    v.set_active_character(cid)   # also switches the active world to wid
    return jsonify(ok=True, char_id=cid, **_world_state(v))


@app.get("/api/character/get")
def character_get():
    """Full detail for ANY character (persona/rules/gender/traits/memory) without
    changing who's active — used by the character-card editor in the new UI."""
    v: Vault = _state["vault"]
    cid = int(request.args.get("char_id", "0"))
    c = v.get_character(cid)
    if not c:
        return jsonify(ok=False, error="no such character"), 404
    c["memory"] = v.get_character_memory(cid)
    return jsonify(ok=True, **c)


@app.post("/api/character/update")
def character_update():
    """Edit an existing character in place (no active-character side effects)."""
    v: Vault = _state["vault"]
    d = request.get_json(force=True)
    cid = int(d["char_id"])
    cur = v.get_character(cid) or {}

    def keep(field):
        # A field the client didn't send keeps its stored value — a partial update (e.g. a
        # rename) must never silently wipe the hand-written persona/rules/traits.
        return (d[field] if field in d and d[field] is not None else (cur.get(field) or "")).strip()

    v.update_character(cid, (d.get("name") or cur.get("name") or "Companion").strip(),
                       keep("persona"), keep("rules"),
                       gender=keep("gender"), traits=keep("traits"),
                       user_address=d.get("user_address"))
    return jsonify(ok=True, **_world_state(v))


@app.post("/api/character/select")
def character_select():
    v: Vault = _state["vault"]
    cid = int(request.get_json(force=True)["char_id"])
    v.set_active_party([cid])        # selecting one character makes it the whole cast
    return jsonify(ok=True, **_world_state(v))


# --- the player: the user's OWN character (identity + RPG sheet) ----------
@app.get("/api/player")
def player_get():
    return jsonify(ok=True, **_state["vault"].get_player_sheet())


@app.post("/api/player")
def player_set():
    d = request.get_json(force=True, silent=True) or {}
    merged = _state["vault"].set_player_sheet(d)
    return jsonify(ok=True, **merged)


# --- whether a mode saves into characters' lasting memory ----------------
@app.get("/api/memory-fold")
def memory_fold_get():
    v: Vault = _state["vault"]
    mode = request.args.get("mode", "story")
    if mode not in MODES:
        mode = "story"
    return jsonify(ok=True, mode=mode, enabled=v.mem_fold_enabled(mode))


@app.post("/api/memory-fold")
def memory_fold_set():
    d = request.get_json(force=True, silent=True) or {}
    mode = d.get("mode") if d.get("mode") in MODES else "story"
    _state["vault"].set_mem_fold(mode, bool(d.get("enabled")))
    return jsonify(ok=True, mode=mode, enabled=_state["vault"].mem_fold_enabled(mode))


# --- campaigns: live, AI-run tabletop adventures with your character -------
@app.get("/api/campaign/list")
def campaign_list():
    return jsonify(ok=True, campaigns=_state["vault"].list_campaigns())


@app.get("/api/campaign/get")
def campaign_get():
    """Load one campaign thread (its messages + party) to resume play."""
    v: Vault = _state["vault"]
    conv_id = int(request.args.get("conv_id", "0"))
    party = v.conversation_party(conv_id)
    names = [c["name"] for c in (v.get_character(p) for p in party) if c]
    return jsonify(ok=True, conv_id=conv_id, party=party, party_names=names,
                   messages=v.load_messages(conv_id))


@app.post("/api/campaign/start")
def campaign_start():
    """Create a new campaign thread with a party + premise, and generate the GM's
    opening scene. Play then continues through /api/chat with mode='campaign'."""
    if _state["status"] != "ready":
        return jsonify(ok=False, error="Model still loading."), 409
    v: Vault = _state["vault"]
    engine: Engine = _state["engine"]
    d = request.get_json(force=True, silent=True) or {}
    party = [int(x) for x in (d.get("party") or []) if x]
    if not party:   # fall back to the active pair if the caller sent none
        party = [x for x in (v.active_character(), v.costar()) if x]
    if not party:
        return jsonify(ok=False, error="Pick at least one character for the party."), 400
    title = (d.get("title") or "New campaign").strip() or "New campaign"
    brief = (d.get("brief") or "").strip()
    rules = (d.get("rules") or "").strip()
    with _lock:
        _ensure_model_for_mode("campaign")   # biggest model + most memory
        conv_id = v.create_conversation(
            time.time(), title=title, char_id=party[0],
            char2_id=(party[1] if len(party) > 1 else 0), mode="campaign", party=party)
        seed = []
        if rules:
            seed.append("House rules for this campaign: " + rules)
        if brief:
            seed.append("Campaign premise: " + brief)
        if seed:
            v.set_summary(conv_id, "\n".join(seed))
        opener = ("Begin the campaign now. Open on a vivid, immersive establishing scene that drops the "
                  "hero straight into the world, bring the party into play in their own voices, and end by "
                  "putting a clear, concrete situation or choice in front of the hero."
                  + (f" Build the opening around this premise: {brief}" if brief else ""))
        # The opener is a hidden GM cue — append it to the prompt but never store it, so the
        # visible campaign starts cleanly with the GM's opening scene.
        msgs, _ = engine.build_scene(v, conv_id, opener, "campaign")
        msgs.append({"role": "user", "content": opener})
        reply = engine.generate(msgs, mode="campaign").strip()
        pname = (v.get_player_sheet().get("name") or "").strip()
        reply = _subst_ph(reply, (v.get_character(party[0]) or {}).get("name", ""), pname or "you")
        aid = v.add_message(conv_id, "assistant", reply, time.time())
        v.touch_conversation(conv_id, time.time())
    return jsonify(ok=True, conv_id=conv_id, opening=reply, assistant_id=aid, title=title)


@app.post("/api/character/costar")
def character_costar():
    """Set (or clear with 0) the 2nd character to talk to alongside the primary."""
    v: Vault = _state["vault"]
    co = int(request.get_json(force=True).get("char_id") or 0)
    v.set_costar(0 if co == v.active_character() else co)
    return jsonify(ok=True, **_world_state(v))


@app.post("/api/characters/active")
def set_active_pair():
    """Set the whole cast in the conversation in one shot. Preferred: a `party` list of
    character ids (any number — chat/story/adventure allow a few, campaign allows many).
    Falls back to the legacy primary/costar fields for older clients."""
    v: Vault = _state["vault"]
    d = request.get_json(force=True)
    party = d.get("party")
    if isinstance(party, list):
        v.set_active_party([int(x) for x in party if x])
    else:
        prim = int(d.get("primary") or 0)
        co = int(d.get("costar") or 0)
        ids = [x for x in (prim, co) if x]
        v.set_active_party(ids or [v.active_character()])
    return jsonify(ok=True, **_world_state(v))


@app.post("/api/character/delete")
def character_delete():
    v: Vault = _state["vault"]
    try:
        v.delete_character(int(request.get_json(force=True)["char_id"]))
    except ValueError as e:
        return jsonify(ok=False, error=str(e)), 400
    return jsonify(ok=True, **_world_state(v))


# --- character memory (spans all their conversations) --------------------
@app.get("/api/character/memory")
def get_character_memory():
    v: Vault = _state["vault"]
    cid = int(request.args.get("char_id", "0")) or v.active_character()
    c = v.get_character(cid)
    return jsonify(char_id=cid, name=(c["name"] if c else ""), memory=v.get_character_memory(cid))


@app.post("/api/character/memory")
def set_character_memory():
    v: Vault = _state["vault"]
    d = request.get_json(force=True)
    v.set_character_memory(int(d["char_id"]), (d.get("memory") or "").strip())
    return jsonify(ok=True)


@app.post("/api/character/memory/clear")
def clear_character_memory():
    v: Vault = _state["vault"]
    v.set_character_memory(int(request.get_json(force=True)["char_id"]), "")
    return jsonify(ok=True)


# --- world lore digest (compressed, always-in-context) -------------------
@app.get("/api/world/digest")
def get_world_digest():
    v: Vault = _state["vault"]
    wid = v.active_world()
    stories = v.list_stories(wid)
    undigested = sum(1 for s in stories if not v.get_story_digest(s["id"]).strip())
    return jsonify(world_id=wid, world=v.world_name(wid), digest=v.get_world_digest(wid),
                   stories=len(stories), undigested=undigested,
                   status=_state.get("digest", {}).get("status", "idle"))


@app.post("/api/world/digest")
def save_world_digest():
    v: Vault = _state["vault"]
    d = request.get_json(force=True)
    v.set_world_digest(int(d.get("world_id") or v.active_world()), (d.get("digest") or "").strip())
    return jsonify(ok=True)


@app.get("/api/world/digest/status")
def world_digest_status():
    return jsonify(_state.get("digest", {"status": "idle"}))


@app.post("/api/world/digest/build")
def build_world_digest():
    if _state["status"] != "ready":
        return jsonify(ok=False, error="Unlock the vault + load the model first."), 409
    if _state.get("digest", {}).get("status") == "running":
        return jsonify(ok=False, error="A digest is already building."), 409
    v: Vault = _state["vault"]
    engine: Engine = _state["engine"]
    world_id = v.active_world()
    body = request.get_json(silent=True) or {}
    force = bool(body.get("force"))
    # Optional explicit selection (the Lore page's book checklist): digest exactly those books.
    # No selection → only books that still lack a digest (no more re-digesting everything).
    sel = body.get("story_ids")
    sel_ids = {int(x) for x in sel} if sel else None
    _state["digest"] = {"status": "running", "message": "Starting…", "progress": 0.0}

    def worker():
        try:
            stories = v.list_stories(world_id)
            pending = [s for s in stories
                       if (sel_ids is None or s["id"] in sel_ids)
                       and (force or sel_ids is not None
                            or not v.get_story_digest(s["id"]).strip())]
            total = len(pending)
            for idx, s in enumerate(pending):
                _state["digest"]["message"] = f"Compressing “{s['title']}” ({idx + 1}/{total})…"

                def prog(done, tot, idx=idx):
                    _state["digest"]["progress"] = min(0.95, (idx + done / max(1, tot)) / max(1, total))
                engine.digest_story(v, s["id"], s["title"], progress=prog, lock=_lock)
            _state["digest"]["message"] = "Combining books into the world digest…"
            engine.rebuild_world_digest(v, world_id, lock=_lock)
            _state["digest"] = {"status": "done", "progress": 1.0,
                                "message": f"Lore digest built from {len(stories)} book(s)."}
        except Exception as e:  # noqa
            _state["digest"] = {"status": "error", "message": str(e)}

    threading.Thread(target=worker, daemon=True).start()
    return jsonify(ok=True)


# --- conversations -------------------------------------------------------
@app.post("/api/conversation/new")
def new_conversation():
    v: Vault = _state["vault"]
    # Create the thread in the CURRENT mode so a new/clear on Story never touches Chat, etc.
    d = request.get_json(force=True, silent=True) or {}
    mode = d.get("mode") if d.get("mode") in MODES else "chat"
    # The new thread uses the FULL active cast (any number of characters).
    party = v.active_party()
    cid = v.create_conversation(
        time.time(), char_id=(party[0] if party else None),
        char2_id=(party[1] if len(party) >= 2 else 0), mode=mode, party=party)
    return jsonify(conv_id=cid)


@app.post("/api/conversation/delete")
def delete_conversation():
    _state["vault"].delete_conversation(request.get_json(force=True)["conv_id"])
    return jsonify(ok=True)


@app.get("/api/messages")
def messages():
    cid = int(request.args.get("conv_id", "0"))
    return jsonify(messages=_state["vault"].load_messages(cid))


@app.get("/api/conversation/for-mode")
def conversation_for_mode():
    """The active thread + its messages for the current character/pair in ONE mode
    (chat/story/cyoa). Each mode is a separate thread, so switching modes never mixes them."""
    v: Vault = _state["vault"]
    mode = request.args.get("mode", "chat")
    if mode not in MODES:
        mode = "chat"
    # READ-ONLY: don't create a thread just for viewing. A new thread is created lazily
    # when the user actually sends (see _run_chat). This stops a deleted chat/story from
    # instantly reappearing as an empty "ghost" the moment its mode is re-opened.
    conv_id = v.find_conversation(mode=mode)
    return jsonify(conv_id=(conv_id or None), mode=mode,
                   messages=(v.load_messages(conv_id) if conv_id else []))


@app.post("/api/message/delete")
def delete_message():
    _state["vault"].delete_message(request.get_json(force=True)["msg_id"])
    return jsonify(ok=True)


@app.post("/api/message/remember")
def message_remember():
    """Long-press → 'Save to memory': fold ONE chosen message verbatim into the lasting memory of
    every character in that conversation. An explicit user save outranks the auto-fold rules —
    this is how the good stuff survives the rolling message window."""
    v: Vault = _state["vault"]
    m = v.get_message(int(request.get_json(force=True).get("msg_id") or 0))
    if not m:
        return jsonify(ok=False, error="Message not found."), 404
    party = (v.conversation_party(m["conv_id"])
             or [p for p in v.conversation_participants(m["conv_id"]) if p])
    if not party:
        return jsonify(ok=False, error="No characters in this conversation."), 400
    pname = (v.get_player_sheet().get("name") or "").strip() or "the reader"
    text = m["content"].strip()
    if len(text) > 400:
        text = text[:400].rstrip() + "…"
    narration = v.conversation_mode(m["conv_id"]) in ("story", "cyoa", "campaign")
    saved = 0
    for pid in party:
        name = (v.get_character(pid) or {}).get("name", "")
        if m["role"] == "user":
            line = f"{pname} said: \"{text}\""
        elif m.get("speaker") and m["speaker"] != name:
            line = f"{m['speaker']} said: \"{text}\""
        elif not m.get("speaker") and narration:
            line = f"A moment from our story I want to remember: {text}"
        else:
            line = f"I said: \"{text}\""
        # Filed under [Saved moments] in the categorized memory; duplicates are skipped inside.
        saved += memory_add_bullets(v, pid, [("moments", line)])
    return jsonify(ok=True, saved=saved)


@app.post("/api/character/memory/tidy")
def tidy_character_memory_ep():
    """'Clean up' button in the memory sheet: rewrite a character's existing memory into short,
    named, milestone-only bullets (drops he-said-she-said and 'they' soup). Reports honestly:
    `changed` says whether anything actually differs, `note:"empty"` means there was nothing to
    clean, and a model failure is a real error — not a fake 'cleaned up'."""
    if _state["status"] != "ready":
        return jsonify(ok=False, error="Model still loading — try again in a moment."), 409
    engine: Engine = _state["engine"]
    v: Vault = _state["vault"]
    cid = int(request.get_json(force=True).get("char_id") or 0)
    if not v.get_character(cid):
        return jsonify(ok=False, error="No such character."), 404
    before = (v.get_character_memory(cid) or "").strip()
    if not before:
        return jsonify(ok=True, memory="", changed=False, note="empty")
    with _lock:
        out = engine.tidy_character_memory(v, cid)
    if out is None:
        return jsonify(ok=False, error="The model couldn't clean this memory — try again."), 502
    return jsonify(ok=True, memory=out, changed=(out.strip() != before))


# --- chat ----------------------------------------------------------------
def _last_reply_speakers(msgs: list) -> list:
    """Names of everyone who replied LAST turn — the block of assistant messages right before
    the newest user message(s). One name if the reader was in a 1-on-1 exchange; several if the
    whole group answered. Empty at the start of a thread."""
    out = []
    for m in reversed(msgs):
        if m["role"] == "user":
            if out:
                break                 # reached the turn before the previous reply block
            continue                  # skip the just-stored message (and any double-send)
        sp = m.get("speaker") or ""
        if sp and sp not in out:
            out.append(sp)
    return out


def _choose_responders(text: str, chars: list, last_speakers=None) -> list:
    """Decide who replies in a multi-character conversation — STICKY AUDIENCE. Rules:
      - Name one or more characters → only they reply.
      - Say 'everyone' / 'all of you' / 'you both' / 'you two' … → the whole group replies.
      - Otherwise → the same audience as last turn: whoever replied to you last (one character
        if you were in a back-and-forth with one, the whole group if everyone was talking).
      - Start of a thread (nobody has spoken yet) → the whole group replies.
    So a vague message to the group gets the group, while addressing someone by name narrows
    the conversation to them until you open it back up."""
    tl = text.lower()
    if re.search(r"\b(everyone|everybody|all of you|you all|you both|both of you|you guys|"
                 r"you two|you three|y'all|ladies|gentlemen|girls|guys|folks)\b", tl):
        return chars
    named = [(cid, nm) for cid, nm in chars
             if nm and re.search(r"\b" + re.escape(nm.lower()) + r"\b", tl)]
    if named:
        return named
    ls = set(last_speakers or [])
    if ls:
        cont = [(cid, nm) for cid, nm in chars if nm in ls]
        if cont:
            return cont
    return chars                      # fresh thread / unknown audience → everyone answers


def _planned_responders(v, conv_id, mode: str) -> list:
    """Names that will speak for the turn just queued — SAME logic + data as _run_chat will use,
    so the per-character typing dots always match who actually replies. Scene modes return []
    (a single narrator voice, not the characters)."""
    if mode != "chat":
        return []
    cast = [(pid, (v.get_character(pid) or {}).get("name", ""))
            for pid in v.conversation_party(conv_id) if pid]
    cast = [(pid, nm) for pid, nm in cast if nm]
    if len(cast) <= 1:
        return [nm for _, nm in cast]
    msgs = v.load_messages(conv_id)
    text = ""
    for m in reversed(msgs):
        if m["role"] == "user":
            text = m["content"]
            break
    return [nm for _, nm in _choose_responders(text, cast, _last_reply_speakers(msgs))]


# Each mode gets its own model + context: Story = the biggest model + the most memory (depth
# matters more than speed), Adventure = the middle model, Chat = the smallest/fastest.
MODE_CTX = {"campaign": 32768, "story": 16384, "cyoa": 16384, "chat": 8192}

# Rolling window: a conversation keeps at most this many messages — the oldest are deleted as new
# ones arrive so long-running threads never bog the app down. Continuity survives via the story
# bible / character memory, and any specific message can be long-press saved to memory first.
CHAT_KEEP = 40


def _models_by_size() -> list:
    ms = _list_chat_models()
    try:
        return sorted(ms, key=lambda m: os.path.getsize(os.path.join(MODELS, m)), reverse=True)
    except Exception:
        return ms


def _model_for_mode(mode: str):
    ms = _models_by_size()          # biggest first
    if not ms:
        return None
    # The user's explicit pick for this mode (Settings) wins. Every caller — startup, the
    # reconciler, mode select, and the per-message ensure — resolves through here, so honoring
    # the override in this one place means nothing can fight it back. A pick whose .gguf was
    # deleted is silently ignored and the defaults below take over.
    ov = _mode_overrides().get(mode)
    if ov in ms:
        return ov
    # Story, Adventure and Campaign all get the BIGGEST model (best writing/continuity);
    # Chat gets the smallest/fastest.
    if mode in ("campaign", "story", "cyoa"):
        return ms[0]
    # Chat gets the SMALLEST model whenever there's a choice at all (>= 2 models). The old
    # "> 2" made a two-model install run Chat on the BIG model — slow replies for no reason.
    return ms[-1] if len(ms) >= 2 else ms[0]


def _ensure_model_for_mode(mode: str, should_abort=None):
    """Load the model + context this mode wants, only when it differs from what's loaded (a
    reload costs ~a minute for the 24B, so never do it needlessly). `should_abort` lets an
    in-progress load be cancelled the moment the user switches to a different model. On failure,
    restore the previous model so chat never ends up on a dead server."""
    engine: Engine = _state["engine"]
    if not engine:
        return
    want, want_ctx = _model_for_mode(mode), MODE_CTX.get(mode, 8192)
    if not want or (engine.model_name == want and engine.n_ctx == want_ctx):
        return
    old_path, old_ctx = getattr(engine, "chat_model_path", None), engine.n_ctx
    try:
        engine.n_ctx = want_ctx
        engine.load_chat(os.path.join(MODELS, want), should_abort=should_abort)
    except LoadAborted:
        engine.n_ctx = old_ctx
        raise                       # let the reconciler load the newly-wanted model instead
    except Exception:
        engine.n_ctx = old_ctx
        if old_path:
            try:
                engine.load_chat(old_path)
            except Exception:
                pass


def _run_chat(text: str, conv_id=None, temperature: float = 0.8, mode: str = "chat",
              add_user: bool = True) -> dict:
    """Shared chat logic for the desktop UI and the phone (remote). Generates the assistant
    reply(ies) and SAVES them to the vault. `add_user=False` means the user message is already
    stored (the async path adds it up front so it shows instantly on both devices)."""
    v: Vault = _state["vault"]
    engine: Engine = _state["engine"]
    if mode not in MODES:
        mode = "chat"
    # Hold the lock for the WHOLE turn so concurrent requests can't interleave the log
    # (the cause of the "2+ assistant messages" 400 that broke chat).
    with _lock:
        _ensure_model_for_mode(mode)   # Story→biggest model, Adventure→middle, Chat→fastest
        conv_id = conv_id or v.active_conversation(time.time(), mode=mode)
        now = time.time()
        if add_user:
            first = len(v.load_messages(conv_id)) == 0
            v.add_message(conv_id, "user", text, now)
            if first:
                v.rename_conversation(conv_id, (text[:40] + "…") if len(text) > 40 else text)
        # The full cast in this thread (any number of characters).
        cast = [(pid, v.get_character(pid) or {}) for pid in v.conversation_party(conv_id) if pid]
        if not cast:
            ac = v.active_character()
            cast = [(ac, v.get_character(ac) or {})]
        pname = (v.get_player_sheet().get("name") or "").strip()   # the user's chosen name
        def _addr(ch):
            return ((ch.get("user_address") if ch else "") or "").strip() or pname or "you"
        lore_used = 0
        replies = []
        if mode in ("story", "cyoa", "campaign"):
            # Story/Adventure/Campaign: ONE narrator voice depicting all the characters + interplay.
            msgs, lore_used = engine.build_scene(v, conv_id, text, mode)
            reply = engine.generate(msgs, temperature=temperature, mode=mode).strip()
            reply = _subst_ph(reply, cast[0][1].get("name", ""), pname or "you")
            aid = v.add_message(conv_id, "assistant", reply, time.time())
            replies.append({"speaker": "", "reply": reply, "assistant_id": aid})
        elif len(cast) <= 1:
            rid, rc = cast[0]
            msgs, lore_used = engine.build_messages(v, conv_id, text, mode)
            reply = engine.generate(msgs, temperature=temperature, mode=mode).strip()
            reply = _subst_ph(reply, rc.get("name", ""), _addr(rc))
            aid = v.add_message(conv_id, "assistant", reply, time.time())
            replies.append({"speaker": "", "reply": reply, "assistant_id": aid})
        else:
            # Multi-character chat: whoever is addressed (or everyone) answers the USER in their
            # own voice. Generate every reply from the state BEFORE anyone has spoken this turn,
            # so each answers the user independently instead of drifting into a private back-and-forth.
            names = [(pid, c.get("name", "")) for pid, c in cast]
            by_id = {pid: c for pid, c in cast}
            # STICKY AUDIENCE: an unaddressed message continues with whoever replied last turn —
            # one character mid-back-and-forth, the whole group if everyone was in it.
            responders = _choose_responders(text, names,
                                            _last_reply_speakers(v.load_messages(conv_id)))
            generated = []
            for rid, rname in responders:
                others = [nm for pid, nm in names if pid != rid and nm]
                msgs, lu = engine.build_messages(v, conv_id, text, mode,
                                                 responder_id=rid, others=others)
                lore_used = max(lore_used, lu)
                raw = engine.generate(msgs, temperature=temperature, mode=mode).strip()
                reply = raw
                for onm in [rname] + others:        # strip any "<name>:" label the model adds
                    reply = strip_speaker_prefix(reply, onm)
                reply = _subst_ph(reply, rname, _addr(by_id.get(rid, {})))
                generated.append((rname, reply))
            for rname, reply in generated:
                aid = v.add_message(conv_id, "assistant", reply, time.time(), speaker=rname)
                replies.append({"speaker": rname, "reply": reply, "assistant_id": aid})
        v.touch_conversation(conv_id, time.time())
        # Rolling window: drop the oldest messages past the cap so the thread stays fast.
        # (Runs AFTER the reply is saved; anything vital should be long-press saved to memory.)
        v.trim_conversation(conv_id, keep=CHAT_KEEP)

    # NOTE: the story-bible + character-memory updates used to run here on every 6th message,
    # holding the model lock for a big summary — which delayed the user's next reply (the "chats
    # take forever / time out" bug). They now run in _after_reply(), gated on the model being
    # IDLE, so they never block an in-flight or queued message.

    solo = len(replies) == 1 and not replies[0]["speaker"]
    reply_text = (replies[0]["reply"] if solo
                  else "\n\n".join(f"{r['speaker']}: {r['reply']}" for r in replies))
    return {"conv_id": conv_id, "reply": reply_text, "assistant_id": replies[-1]["assistant_id"],
            "lore_used": lore_used, "mode": mode, "replies": replies}


@app.post("/api/chat")
def chat():
    if _state["status"] != "ready":
        return jsonify(ok=False, error="Model still loading."), 409
    d = request.get_json(force=True)
    text = (d.get("text") or "").strip()
    if not text:
        return jsonify(ok=False, error="empty"), 400
    v: Vault = _state["vault"]
    mode = d.get("mode", "chat")
    if mode not in MODES:
        mode = "chat"
    temp = float(d.get("temperature", 0.8))
    # Store the user's message + name the conversation RIGHT NOW so it appears instantly on both
    # devices, then generate the reply. The reply generation happens under the model lock inside
    # _run_chat (add_user=False).
    conv_id = d.get("conv_id") or v.active_conversation(time.time(), mode=mode)
    first = len(v.load_messages(conv_id)) == 0
    v.add_message(conv_id, "user", text, time.time())
    if first:
        v.rename_conversation(conv_id, (text[:40] + "…") if len(text) > 40 else text)

    # `wait=True` (campaign) generates synchronously and returns the reply. Otherwise the
    # generation runs in the BACKGROUND and the client picks up the reply via the sync poll —
    # so it completes even if the app is backgrounded / the screen changes, and the reply shows
    # up on its own without re-sending.
    # Who will speak this turn — powers the per-character typing dots on every device.
    who = _planned_responders(v, conv_id, mode)
    if d.get("wait"):
        _state["pending"].add(conv_id)
        _state["pending_who"][conv_id] = who
        try:
            result = _run_chat(text, conv_id, temp, mode, add_user=False)
        finally:
            _state["pending"].discard(conv_id)
            _state["pending_who"].pop(conv_id, None)
            _state["rev"] += 1
        _after_reply(conv_id, mode)
        return jsonify(ok=True, **result)

    _state["pending"].add(conv_id)
    _state["pending_who"][conv_id] = who

    def _bg():
        ok = False
        for _try in range(2):        # one retry if generation blips (so a reply rarely just vanishes)
            try:
                _run_chat(text, conv_id, temp, mode, add_user=False)
                ok = True
                break
            except Exception:
                time.sleep(1.0)
        if not ok:
            # Don't leave the user with nothing — record a short in-character-ish notice so they
            # know it failed and can resend, instead of a silent dead end.
            try:
                v.add_message(conv_id, "assistant",
                              "(…the thread slips away — something went wrong generating that. Try again.)",
                              time.time())
            except Exception:
                pass
        _state["pending"].discard(conv_id)
        _state["pending_who"].pop(conv_id, None)
        _state["rev"] += 1            # reply saved → the other device (and this one) refreshes
        _after_reply(conv_id, mode)   # bible/memory, only if the model is now idle
    threading.Thread(target=_bg, daemon=True).start()
    return jsonify(ok=True, conv_id=conv_id, mode=mode, pending=True, responders=who)


def _after_reply(conv_id, mode):
    """After a reply is saved, update the story 'bible' (continuity memory) and any opted-in
    character memory — but ONLY while the model is IDLE (no reply generating/queued), so these
    heavy background summaries never delay the user's next message. Bails the moment a new
    message queues up."""
    if _state["pending"]:
        return                        # a reply is in flight/queued — do this later, don't hog the model
    v: Vault = _state["vault"]
    engine: Engine = _state["engine"]
    if not engine or mode not in MODES:
        return
    summarize = MODES[mode]["summarize"]
    fold = v.mem_fold_enabled(mode)
    if not (summarize or fold) or len(v.load_messages(conv_id)) < 4:
        return
    parts = v.conversation_party(conv_id) or [p for p in v.conversation_participants(conv_id) if p]

    def _work():
        time.sleep(1.5)               # grace period: if the user fires back right away, yield to them
        if _state["pending"]:
            return
        with _lock:
            if _state["pending"]:     # a message arrived while we waited for the lock — yield to it
                return
            if summarize:
                engine.update_story_bible(v, conv_id)
            if _state["pending"]:     # re-check between the two heavy jobs
                return
            if fold:
                for pid in parts:
                    engine.update_character_memory(v, pid, conv_id, mode=mode)
    threading.Thread(target=_work, daemon=True).start()


@app.get("/api/rev")
def rev():
    """Cheap poll target for live two-way sync: the current data revision (clients refresh when
    it moves past what they last saw), the loaded model + status (so a model swap on one device
    shows on the other), and `pending` — the conversations whose reply is generating now (so the
    thinking dots keep going and the reply appears even if you backed out and came back)."""
    eng = _state["engine"]
    return jsonify(ok=True, rev=_state["rev"], status=_state["status"],
                   model=(eng.model_name if eng else None),
                   pending=list(_state["pending"]),
                   # conv_id -> [names composing] (JSON keys are strings) — per-character dots
                   pending_who={str(k): vv for k, vv in _state["pending_who"].items()})


def _reconcile_worker():
    """Keep loading chat models until the one loaded matches the LATEST desired mode:
    Chat→smallest (8B), Story/Adventure/Campaign→biggest (24B). This survives the startup load (waits for the
    engine to exist first), coalesces rapid mode switches (always re-reads desired_mode), and
    never hot-loops on a model that fails to load."""
    try:
        while True:
            eng: Engine = _state["engine"]
            if not eng:
                if not _state["vault"].is_open or _state["status"] == "error":
                    return                        # locked / startup load failed — stop, don't spin
                time.sleep(0.3)
                continue                          # startup load still in flight — wait for it
            dm = _state.get("desired_mode") or "chat"
            want, want_ctx = _model_for_mode(dm), MODE_CTX.get(dm, 8192)
            if not want or (eng.model_name == want and eng.n_ctx == want_ctx):
                # ATOMIC exit: only stop if the desired mode hasn't moved since we checked.
                # A switch landing in this gap would otherwise be dropped with status stuck
                # on "loading" (kick sees the flag still set; we exit without acting on it).
                # Since the Settings override made the WANTED MODEL mutable without the mode
                # moving, re-validate the model too — a pick landing in the gap must not be
                # swallowed by an exiting worker whose kick was a no-op.
                with _reconcile_gate:
                    if ((_state.get("desired_mode") or "chat") == dm
                            and _model_for_mode(dm) == want):
                        _state["status"] = "ready"
                        _reconcile_flag.clear()
                        return                    # already on the right model
                continue                          # desired mode/model moved under us — go again
            _state["status"] = "loading"
            try:
                with _lock:
                    dm2 = _state.get("desired_mode") or dm
                    want2 = _model_for_mode(dm2)
                    # Abort this load the instant the user switches to a DIFFERENT model, so a
                    # slow 24B load can't block a quick switch back to 8B Chat.
                    _ensure_model_for_mode(
                        dm2, should_abort=lambda: _model_for_mode(_state.get("desired_mode") or dm2) != want2)
            except LoadAborted:
                continue                          # a new model is wanted — loop and load it now
            _state["status"] = "ready"
            eng = _state["engine"]
            # If the target didn't change but the load didn't reach it (e.g. a model that
            # won't fit), stop instead of hammering. Otherwise loop to pick up any new target.
            # `or "chat"` matters: /api/lock nulls desired_mode mid-flight, and None == dm2 is
            # never true — without the normalization this gate was unreachable and a failing
            # load would retry forever. Re-check the wanted model too (same reason as above):
            # a pick made during the slow restore load must loop, not be dropped.
            if eng and eng.model_name != want2:
                with _reconcile_gate:
                    if ((_state.get("desired_mode") or "chat") == dm2
                            and _model_for_mode(dm2) == want2):
                        _reconcile_flag.clear()
                        return
    finally:
        _reconcile_flag.clear()                   # safety net for exceptional exits


def _kick_reconcile():
    with _reconcile_gate:
        if _reconcile_flag.is_set():
            return                                # one is running; its exit check is atomic with us
        _reconcile_flag.set()
    threading.Thread(target=_reconcile_worker, daemon=True).start()


@app.post("/api/mode/select")
def mode_select():
    """Load the model+context a mode wants THE MOMENT the user switches to it (not just on
    send): Chat→smallest (8B), Story/Adventure/Campaign→biggest (24B). A background reconciler does the swap
    (a 24B load takes ~a minute) so the UI stays responsive; status polling shows 'loading'.
    Always records the desired mode so a switch made DURING a load isn't dropped."""
    d = request.get_json(force=True, silent=True) or {}
    mode = d.get("mode") if d.get("mode") in MODES else "chat"
    _state["desired_mode"] = mode
    want, want_ctx = _model_for_mode(mode), MODE_CTX.get(mode, 8192)
    eng: Engine = _state["engine"]
    if eng and _state["status"] == "ready" and want \
            and eng.model_name == want and eng.n_ctx == want_ctx:
        return jsonify(ok=True, mode=mode, changing=False, model=want)
    # Flip to 'loading' synchronously (before the client's next status poll) so the UI shows
    # the swap immediately instead of racing the background reconciler.
    if eng:
        _state["status"] = "loading"
    _kick_reconcile()
    return jsonify(ok=True, mode=mode, changing=True, model=want)


# --- phone (remote over LAN) ---------------------------------------------
@app.get("/api/connection")
def connection():
    """Localhost-only: the IP + token the user types into the phone to pair."""
    return jsonify(ip=_lan_ip(), port=PORT, token=TOKEN)


@app.post("/api/remote/ping")
def remote_ping():
    """Connection test from the phone (token already checked in _guard)."""
    v = _state["vault"]
    return jsonify(ok=True, unlocked=v.is_open, status=_state["status"],
                   model=_state["engine"].model_name if _state["engine"] else None)


@app.post("/api/remote/chat")
def remote_chat():
    if _state["status"] != "ready":
        return jsonify(ok=False, error="The PC's model isn't ready yet."), 409
    if not _state["vault"].is_open:
        return jsonify(ok=False, error="The vault is locked on the PC — unlock it there first."), 409
    d = request.get_json(force=True)
    text = (d.get("text") or "").strip()
    if not text:
        return jsonify(ok=False, error="empty"), 400
    return jsonify(ok=True, **_run_chat(text, d.get("conv_id"),
                                        float(d.get("temperature", 0.8)), d.get("mode", "chat")))


@app.post("/api/remote/persona")
def remote_persona():
    """The phone pushes its character card (name / world / persona / rules) so the
    desktop's companion matches the phone's."""
    if not _state["vault"].is_open:
        return jsonify(ok=False, error="The vault is locked on the PC."), 409
    d = request.get_json(force=True)
    _state["vault"].set_persona(
        (d.get("name") or "Companion").strip(),
        (d.get("world") or "My World").strip(),
        (d.get("persona") or "").strip(),
        (d.get("rules") or "").strip(),
    )
    return jsonify(ok=True)


@app.post("/api/remote/import")
def remote_import():
    """The phone pushes a story's text here; the PC re-chunks + re-embeds it into
    the desktop vault so both share the same lore."""
    if _state["status"] != "ready":
        return jsonify(ok=False, error="The PC's model isn't ready yet."), 409
    if not _state["vault"].is_open:
        return jsonify(ok=False, error="The vault is locked on the PC."), 409
    d = request.get_json(force=True)
    title = (d.get("title") or "Untitled").strip()
    text = (d.get("text") or "").strip()
    if not text:
        return jsonify(ok=False, error="empty"), 400
    with _lock:
        sid, n = _state["engine"].ingest_story(_state["vault"], title, text)
    return jsonify(ok=True, story_id=sid, chunks=n)


@app.post("/api/remote/models")
def remote_models():
    """Phone reads the PC's model list + current model + context size."""
    eng = _state["engine"]
    return jsonify(ok=True, models=_list_chat_models(),
                   current=(eng.model_name if eng else _selected_model()),
                   ctx=(eng.n_ctx if eng else _selected_ctx()),
                   ctx_options=CTX_OPTIONS, status=_state["status"])


@app.post("/api/remote/select-model")
def remote_select_model():
    """Phone switches the PC's chat model — persisted as the chat override, loaded via the
    reconciler (same path and reasons as /api/model/select)."""
    name = request.get_json(force=True).get("model") or ""
    if name not in _list_chat_models():
        return jsonify(ok=False, error="unknown model"), 400
    _set_mode_override("chat", name)
    eng = _state["engine"]
    if (eng is not None and (_state.get("desired_mode") or "chat") == "chat"
            and eng.model_name != name):
        _state["status"] = "loading"
        _kick_reconcile()
    return jsonify(ok=True)


@app.post("/api/remote/context")
def remote_context():
    """Phone changes the PC's context size (reloads the model)."""
    n = int(request.get_json(force=True).get("n_ctx", 8192))
    _set_ctx(n)
    eng = _state["engine"]
    if eng is None or eng.n_ctx == n:
        return jsonify(ok=True)
    _state["status"] = "loading"

    def worker():
        try:
            with _lock:
                eng.set_context(n)
            _mark_ready_and_warm()
        except Exception as e:  # noqa
            _state["status"] = "error"; _state["error"] = str(e)
    threading.Thread(target=worker, daemon=True).start()
    return jsonify(ok=True)


@app.post("/api/remote/worlds")
def remote_worlds():
    """Phone reads/switches which world + character the PC is using."""
    v: Vault = _state["vault"]
    if not v.is_open:
        return jsonify(ok=False, error="The vault is locked on the PC."), 409
    d = request.get_json(force=True)
    if d.get("world_id") is not None:
        v.set_active_world(int(d["world_id"]))
    if d.get("char_id") is not None:
        v.set_active_character(int(d["char_id"]))
    return jsonify(ok=True, **_world_state(v))


# --- story / adventure archives ------------------------------------------
def _compile_transcript(v: Vault, conv_id: int) -> str:
    """Turn a conversation into a readable saved run: the narrative with the reader's
    inputs marked, so it can be re-read as lore later."""
    parts = []
    for m in v.load_messages(conv_id):
        if m["role"] == "user":
            parts.append(f"» {m['content'].strip()}")
        else:
            parts.append(m["content"].strip())
    return "\n\n".join(p for p in parts if p)


@app.get("/api/archives")
def archives():
    return jsonify(archives=_state["vault"].list_archives())


@app.post("/api/archive/save")
def archive_save():
    v: Vault = _state["vault"]
    d = request.get_json(force=True)
    conv_id = int(d.get("conv_id") or 0) or v.active_conversation(time.time())
    kind = d.get("kind") if d.get("kind") in ("story", "cyoa") else "story"
    content = _compile_transcript(v, conv_id)
    if not content.strip():
        return jsonify(ok=False, error="This conversation is empty — nothing to save."), 400
    title = (d.get("title") or "").strip()
    if not title:
        convs = {c["id"]: c["title"] for c in v.list_conversations()}
        title = convs.get(conv_id) or ("Adventure" if kind == "cyoa" else "Story")
    aid = v.add_archive(v.active_world(), kind, title, content, time.time())
    return jsonify(ok=True, archive_id=aid, archives=v.list_archives())


@app.post("/api/archive/to-lore")
def archive_to_lore():
    if _state["status"] != "ready":
        return jsonify(ok=False, error="Model still loading."), 409
    v: Vault = _state["vault"]
    a = v.get_archive(int(request.get_json(force=True)["archive_id"]))
    if not a:
        return jsonify(ok=False, error="Archive not found."), 404
    with _lock:
        sid, n = _state["engine"].ingest_story(v, a["title"], a["content"])
    return jsonify(ok=True, story_id=sid, chunks=n)


@app.post("/api/archive/delete")
def archive_delete():
    _state["vault"].delete_archive(int(request.get_json(force=True)["archive_id"]))
    return jsonify(ok=True, archives=_state["vault"].list_archives())


# --- stories / RAG import ------------------------------------------------
@app.get("/api/stories")
def stories():
    return jsonify(stories=_state["vault"].list_stories())


@app.post("/api/import")
def import_story():
    if _state["status"] != "ready":
        return jsonify(ok=False, error="Model still loading."), 409
    d = request.get_json(force=True)
    # Optional world_id: the Import sheet's "Add to world" chips actually file the lore into
    # the chosen world (they used to be decorative — everything landed in the active world).
    wid = d.get("world_id")
    with _lock:
        sid, n = _state["engine"].ingest_story(_state["vault"], d["title"], d["text"],
                                               world_id=(int(wid) if wid else None))
    return jsonify(ok=True, story_id=sid, chunks=n)


@app.post("/api/story/delete")
def delete_story():
    _state["vault"].delete_story(request.get_json(force=True)["story_id"])
    return jsonify(ok=True)


# --- transcribe (audio file / YouTube → lore) ----------------------------
def _finish_transcribe(title: str, text: str):
    if not (text or "").strip():
        _state["transcribe"] = {"status": "error", "message": "No speech or captions found."}
        return
    _state["transcribe"]["message"] = "Embedding into your lore…"
    try:
        with _lock:
            _, n = _state["engine"].ingest_story(_state["vault"], title, text)
        _state["transcribe"] = {"status": "done",
                                "message": f"Added “{title}” — {n} lore chunks.",
                                "title": title, "chunks": n}
    except Exception as e:  # noqa
        _state["transcribe"] = {"status": "error", "message": f"Embedding failed: {e}"}


def _run_transcribe(kind: str, arg: str, title_hint: str = ""):
    _state["transcribe"] = {"status": "running", "progress": 0.0, "message": "Starting…"}

    def worker():
        try:
            from . import transcribe as T

            def prog(p):
                _state["transcribe"]["progress"] = p
                _state["transcribe"]["message"] = f"Transcribing… {int(p * 100)}%"

            if kind == "youtube":
                _state["transcribe"]["message"] = "Fetching the video…"
                title, text = T.youtube_to_text(arg, prog)
            else:
                _state["transcribe"]["message"] = "Transcribing the audio…"
                text = T.transcribe_audio(arg, prog)
                title = title_hint or "Audio"
            _finish_transcribe(title, text)
        except Exception as e:  # noqa
            _state["transcribe"] = {"status": "error", "message": str(e)}

    threading.Thread(target=worker, daemon=True).start()


@app.get("/api/transcribe/status")
def transcribe_status():
    return jsonify(_state.get("transcribe", {"status": "idle"}))


@app.post("/api/transcribe/youtube")
def transcribe_youtube():
    if _state["status"] != "ready":
        return jsonify(ok=False, error="Unlock the vault + load the model first."), 409
    if _state.get("transcribe", {}).get("status") == "running":
        return jsonify(ok=False, error="A transcription is already running."), 409
    url = (request.get_json(force=True).get("url") or "").strip()
    if not url:
        return jsonify(ok=False, error="Enter a YouTube link."), 400
    _run_transcribe("youtube", url)
    return jsonify(ok=True)


@app.post("/api/transcribe/audio")
def transcribe_audio_upload():
    if _state["status"] != "ready":
        return jsonify(ok=False, error="Unlock the vault + load the model first."), 409
    if _state.get("transcribe", {}).get("status") == "running":
        return jsonify(ok=False, error="A transcription is already running."), 409
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify(ok=False, error="No audio file."), 400
    safe = os.path.basename(f.filename)
    tmp = os.path.join(tempfile.gettempdir(), "lk_audio_" + safe)
    f.save(tmp)
    _run_transcribe("audio", tmp, os.path.splitext(safe)[0])
    return jsonify(ok=True)


def run(host: str = "0.0.0.0", port: int = PORT):
    from .engine import free_ports
    free_ports([port])   # clear a stale Flask instance from a previous run
    # Bind to the LAN so the phone (Desktop mode) can reach /api/remote/*. The
    # _guard() hook keeps the web UI + normal /api/* localhost-only, and the phone
    # endpoints require the pairing token — so LAN exposure stays safe.
    # threaded=True so /api/state polling works while the model loads; llama calls
    # are still serialized by _lock.
    app.run(host=host, port=port, threaded=True, debug=False)
