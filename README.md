# Lorekeeper Desktop

A fully-offline, encrypted AI companion for Windows — the desktop sibling of the
phone app, but running a much larger model your PC can handle.

## Launch
Double-click **`Start Lorekeeper.bat`** (or run `.venv\Scripts\python.exe run.py`).
A browser tab opens at `http://127.0.0.1:8756`. Keep the console window open while
you use it. Close the window to shut everything down.

First run: choose a passphrase to create your encrypted vault. **There is no
recovery** — if you forget it, the vault's contents are gone.

## What it is
- **Model:** Impish_Nemo_12B (uncensored roleplay, ~7 GB) via the official
  `llama.cpp` `llama-server` (CPU, ~4 tok/s on an i7-1355U).
- **RAG:** a small MiniLM embedder grounds replies in stories you import (Lore).
  Add lore by **uploading whole `.txt`/`.md` files** (Lore panel → pick one or many)
  or by pasting text. Each file is chunked, embedded, and retrieved when relevant.
  Retrieval is scoped to **that character's world** (not whatever world is currently
  selected), and near-duplicate chunks are skipped so the model isn't fed the same
  paragraph twice.
- **Character card:** editable name / world / persona / hard rules.

## Security model (same guarantees as the phone app)
- **Offline:** no outbound network calls anywhere. The web server and both
  `llama-server` instances bind to `127.0.0.1` only — unreachable from any other
  machine.
- **Encrypted:** every message, story, and persona field is encrypted at rest with
  AES-256-GCM, keyed from your passphrase (scrypt). On disk it's ciphertext; without
  the passphrase it's unreadable.

## Layout
```
Start Lorekeeper.bat   one-click launcher
run.py                 entry point (opens the browser)
app/vault.py           encrypted SQLite vault
app/engine.py          spawns llama-server (chat + embed), RAG, prompt building
app/server.py          Flask app, localhost-only API + UI
app/static/index.html  the chat UI
models/                the .gguf models (chat + embedder)
bin/                   llama.cpp binaries (runtime CPU dispatch)
vault.db               your encrypted data (created on first unlock)
```

## Swapping models
Drop any `.gguf` into `models/` (and remove the old one). The app loads the first
non-embedder `.gguf` it finds. Bigger = better/slower; your 32 GB RAM can handle a
24 B model too (~2-3 tok/s).
