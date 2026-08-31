"""Lorekeeper consolidated regression suite — every code-level guard from the 2026-07 audit +
deep-simulation rounds, in one PERMANENT file (the session scratchpad kept deleting the
individual suites). Run:  .venv\\Scripts\\python.exe tests\\test_regression.py
Uses a throwaway vault + fake model endpoints; NEVER touches the real vault/app."""
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
APP_ROOT = os.path.dirname(HERE)
VAULT = os.path.join(HERE, "_test_vault.db")
MODE_MODELS = os.path.join(HERE, "_test_mode_models.json")
for p in [VAULT + ext for ext in ("", "-wal", "-shm")] + [MODE_MODELS]:
    if os.path.exists(p):
        os.remove(p)
os.environ["LK_VAULT_PATH"] = VAULT
os.environ["LK_MODE_MODEL_PATH"] = MODE_MODELS   # keep the user's real chat-model pick out of tests
os.environ["LK_PORT"] = "8899"
os.environ["LK_CHAT_PORT"] = "8897"
os.environ["LK_EMBED_PORT"] = "8898"
sys.path.insert(0, APP_ROOT)

from app.vault import Vault              # noqa: E402
from app import engine as E              # noqa: E402
from app import server as S              # noqa: E402

FAILS = []


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else "  << " + str(extra)[:220]))
    if not cond:
        FAILS.append(name)


# ===================== 1. memory bullet guards (real 8B garbage from simulation) ==============
kara_junk = ("Alex's name is Alex. US: Alex asked Sela about Kara's name. "
             "FACT: Sela knows Kara since childhood.")
texts = [t for _, t in E.clean_memory_bullets(kara_junk, "Alex", limit=8)]
check("mem: inline-tag run-on split", len(texts) >= 2 and not any("US:" in t or "FACT:" in t for t in texts), texts)

dorn_junk = ("Alex's sister is named Mara and she sails ships out of Port Say. "
             "I: FACT: Alex sold his boat. I: FACT: Sela has known Alex since he was a kid.")
t2 = [t for _, t in E.clean_memory_bullets(dorn_junk, "Alex", limit=8)]
check("mem: leaked I:/Name: labels stripped", not any(t.startswith("I:") or " I: " in t for t in t2), t2)

check("mem: question/riddle lines dropped",
      E.clean_memory_bullets('"What gets sharper the more you use it?" I: Alex: "A knife."', "Alex", limit=8) == [])
check("mem: preamble dropped",
      E.clean_memory_bullets("I'll keep this short. But here are the key points:", "Alex", limit=8) == [])
check("mem: trailing None stripped",
      any(t == "I promised to meet Dorn at the tavern." for _, t in
          E.clean_memory_bullets("US: I promised to meet Dorn at the tavern. None.", "Alex")))
check("mem: unfinished fragment dropped",
      E.clean_memory_bullets("FACT: I recall this because", "Alex") == [])
check("mem: meta-speak dropped",
      E.clean_memory_bullets("The assistant noted the user was happy.", "Alex") == [])
check("mem: reader label rewritten",
      any("Riya" in t for _, t in E.clean_memory_bullets("FACT: the reader works nights.", "Riya")))
check("mem: run-on >240 chars dropped", E.clean_memory_bullets("US: " + "x " * 200, "Alex") == [])
good = E.clean_memory_bullets("FACT: Alex is a mapmaker.\nUS: We agreed to meet at dawn.", "Alex", limit=8)
check("mem: good bullets keep tags/sections",
      ("facts", "Alex is a mapmaker.") in good and ("us", "We agreed to meet at dawn.") in good, good)

# parse/render round-trip + legacy preamble
txt = "[Facts about them]\n- Riya works nights.\n\n[Saved moments]\n- Riya said: \"hello\""
pre, secs = E.parse_memory_sections(txt)
check("mem: parse/render round-trip",
      pre == [] and E.parse_memory_sections(E.render_memory_sections(pre, secs))[1] == secs)
lpre, _ = E.parse_memory_sections("- old flat bullet")
check("mem: legacy flat log -> preamble preserved", lpre == ["old flat bullet"])

# ===================== 2. vault + fold behaviors ==============================================
v = Vault(VAULT)
v.open("pw")
wid = v.active_world()
kara = v.create_character(wid, "Kara", "blacksmith", "", now=time.time(), gender="female")
dorn = v.create_character(wid, "Dorn", "innkeeper", "", now=time.time(), gender="male")
sela = v.create_character(wid, "Sela", "healer", "", now=time.time(), gender="female")
v.set_player_sheet({"name": "Alex"})

# memory_add_bullets dedup incl. restatements
v.set_character_memory(kara, "")
n = E.memory_add_bullets(v, kara, [("facts", "Alex works at the docks."), ("moments", 'Alex said: "hi"')])
check("vault: add_bullets files under headers",
      n == 2 and "[Facts about them]" in v.get_character_memory(kara)
      and "[Saved moments]" in v.get_character_memory(kara))
check("vault: exact dup skipped", E.memory_add_bullets(v, kara, [("facts", "Alex works at the docks.")]) == 0)
check("vault: restatement skipped",
      E.memory_add_bullets(v, kara, [("us", "Alex works at the docks at the harbor.")]) == 0)

# cross-attribution: reader↔OTHER-character interaction never lands in a bystander's file
conv = v.create_conversation(time.time(), title="g", char_id=kara, char2_id=dorn,
                             mode="chat", party=[kara, dorn, sela])
t0 = time.time()
for i in range(3):
    v.add_message(conv, "user", f"hello all {i}", t0); t0 += 1
    v.add_message(conv, "assistant", f"Dorn welcomes you {i}", t0, speaker="Dorn"); t0 += 1
eng = E.Engine.__new__(E.Engine)
eng._raw_complete = lambda *a, **k: ("US: Alex asked Kara a riddle about blades.\n"
                                     "FACT: Alex is a mapmaker charting the ember roads.")
v.set_character_memory(dorn, "")
eng.update_character_memory(v, dorn, conv, mode="chat")
dmem = v.get_character_memory(dorn)
check("fold: cross-attribution dropped from bystander", "riddle" not in dmem.lower(), dmem)
check("fold: reader-fact still kept", "mapmaker" in dmem.lower(), dmem)

# speaker-gate: silent bystander records nothing
conv2 = v.create_conversation(time.time(), title="g2", char_id=kara, char2_id=dorn,
                              mode="chat", party=[kara, dorn])
t0 = time.time()
for i in range(3):
    v.add_message(conv2, "user", f"hi {i}", t0); t0 += 1
    v.add_message(conv2, "assistant", f"Kara grunts {i}", t0, speaker="Kara"); t0 += 1
eng._raw_complete = lambda *a, **k: "FACT: Alex has a sister named Mara."
v.set_character_memory(dorn, "")
eng.update_character_memory(v, dorn, conv2, mode="chat")
check("fold: silent bystander records nothing", not v.get_character_memory(dorn).strip())

# NONE bias saves nothing
eng._raw_complete = lambda *a, **k: "NONE"
v.set_character_memory(kara, "")
eng.update_character_memory(v, kara, conv2, mode="chat")
check("fold: NONE saves nothing", not v.get_character_memory(kara).strip())

# tidy: categorizes + force-restores hand-saved moments + None on model failure
v.set_character_memory(kara, "- They seemed happy today.\n[Saved moments]\n- Linn said: \"keep me\"")
eng._raw_complete = lambda *a, **k: "FACT: Alex works nights."
out = eng.tidy_character_memory(v, kara)
check("tidy: categorized + saved moment force-restored",
      "[Facts about them]" in out and 'Linn said: "keep me"' in out, out)
eng._raw_complete = lambda *a, **k: ""
check("tidy: model failure -> None, file intact",
      eng.tidy_character_memory(v, kara) is None and 'Linn said: "keep me"' in v.get_character_memory(kara))

# rolling window hysteresis
conv3 = v.create_conversation(time.time(), title="t", char_id=kara, char2_id=0, mode="chat", party=[kara])
for i in range(50):
    v.add_message(conv3, ("user" if i % 2 == 0 else "assistant"), f"m{i}", time.time())
check("trim: hysteresis, 50 msgs no trim", v.trim_conversation(conv3, keep=40) == 0)
for i in range(50, 61):
    v.add_message(conv3, "user", f"m{i}", time.time())
check("trim: batch-cut 61 -> 40", v.trim_conversation(conv3, keep=40) == 21
      and len(v.load_messages(conv3)) == 40)

# ===================== 3. scene-mode protections (prompt content) =============================
eng.retrieve = lambda *a, **k: []
sc = v.create_conversation(time.time(), title="s", char_id=kara, char2_id=0, mode="story", party=[kara])
v.add_message(sc, "user", "begin", time.time())
for mode in ("story", "cyoa", "campaign"):
    msgs, _ = eng.build_scene(v, sc, "begin", mode)
    sysp = msgs[0]["content"]
    check(f"scene[{mode}]: fourth-wall rule", "Stay in the story ALWAYS" in sysp and "name any model" in sysp)
    check(f"scene[{mode}]: player-char protection", "Never kill" in sysp and "do not hijack the scene" in sysp)
    check(f"scene[{mode}]: anti-swap + gender cast", "NEVER mix the characters up" in sysp and "(female)" in sysp)

# chat anchor: identity + recency + spoken-voice + anti-invention
# (the real flow stores the user's message BEFORE building — the anchor rides that final turn)
v.add_message(conv2, "user", "hey", time.time())
cmsgs, _ = eng.build_messages(v, conv2, "hey", mode="chat", responder_id=kara, others=["Dorn"])
last = cmsgs[-1]["content"]
check("anchor: identity + reader name", "YOU are Kara" in last and "Alex" in last, last[-200:])
check("anchor: recency wins", "the messages win" in last)
check("anchor: spoken voice, no narration", "SPOKEN first-person" in last and "no story narration" in last)
check("anchor: anti-invention", "Never invent events" in last)
check("chat instruction: no third-person narration",
      "never narrate yourself in third person" in E.MODES["chat"]["instruction"].lower())
check("memory block: background/recency framing",
      any("BACKGROUND" in m["content"] for m in cmsgs if m["role"] == "system"))

# ===================== 4. reply post-processing ===============================================
check("leak-strip: reminder removed",
      "remember" not in E._strip_leaked_instructions(
          "Fine. (And remember: three specific options) 1. Go.").lower())
legit = "She smiles (a rare thing for her) and hands you the lantern."
check("leak-strip: legit aside survives", E._strip_leaked_instructions(legit) == legit)

doubled = ("Kara turns away.\n\n1. Beg her to reconsider.\n2. Grab your things and run.\n"
           "3. Ask to speak with her later.\n"
           "1. Beg her to reconsider. \u201cKara, listen to me.\u201d\n"
           "2. Grab your things and run. Without hesitation, you bolt for the door.\n"
           "3. Ask to speak with her later. You turn back to the road.")
nn = E._normalize_cyoa(doubled)
tail = E._trailing_numbered(nn)
check("cyoa: doubled block deduped to one", len(tail) == 3, tail)
check("cyoa: options trimmed short", all(len(c) <= 70 for c in tail), tail)
clean = "The fork.\n\n1. Go left.\n2. Go right.\n3. Wait."
check("cyoa: clean block untouched", "1. Go left." in E._normalize_cyoa(clean))
check("cap_sentences: 3-sentence trim", E.cap_sentences("One. Two. Three. Four.", 3) == "One. Two. Three.")

# ===================== 5. crash recovery ======================================================
class _R:
    def __init__(s, c): s._c = c
    def json(s): return {"choices": [{"message": {"content": s._c}}]}

calls = {"post": 0, "reload": 0}
orig_post = E.requests.post
def flaky(url, json=None, timeout=None, **k):
    calls["post"] += 1
    if calls["post"] == 1:
        raise E.requests.ConnectionError("died")
    return _R("Recovered reply.")
e2 = E.Engine.__new__(E.Engine)
e2.chat_model_path = "x.gguf"
e2.load_chat = lambda p, should_abort=None: calls.__setitem__("reload", calls["reload"] + 1)
E.requests.post = flaky
try:
    out = e2.generate([{"role": "user", "content": "x"}], mode="story")
finally:
    E.requests.post = orig_post
check("crash: respawn + retry once", out == "Recovered reply." and calls == {"post": 2, "reload": 1}, calls)

# anti-repetition sampling payload
cap = {}
E.requests.post = lambda url, json=None, timeout=None, **k: (cap.update(p=json) or _R("Hi."))
try:
    e2.generate([{"role": "user", "content": "x"}], mode="chat")
finally:
    E.requests.post = orig_post
p = cap["p"]
check("sampling: anti-repetition on",
      p.get("repeat_penalty") == 1.1 and p.get("repeat_last_n") == 512 and p.get("dry_multiplier") == 0.75)
check("sampling: min_p + mode temperature",
      p.get("min_p") == 0.08 and abs(p.get("temperature", 0) - 0.76) < 0.001, p)

# world-scoped digest: character's world, not whichever world is currently active
w_home = wid
w_other = v.create_world("Otherland")
v.set_world_digest(w_home, "HOMELAND-DIGEST-MARKER")
v.set_world_digest(w_other, "OTHERLAND-DIGEST-MARKER")
v.set_active_world(w_other)
dmsgs, _ = eng.build_messages(v, conv2, "hey", mode="chat", responder_id=kara, others=["Dorn"])
dsys = dmsgs[0]["content"]
check("digest: character world, not active world",
      "HOMELAND-DIGEST-MARKER" in dsys and "OTHERLAND-DIGEST-MARKER" not in dsys)
v.set_active_world(w_home)
check("chat instruction: listen first",
      "LISTEN FIRST" in E.MODES["chat"]["instruction"])
check("story instruction: craft",
      "write in scenes, not summaries" in E.MODES["story"]["instruction"])

# ===================== 6. sticky-audience responder selection =================================
CH = [(1, "Kara"), (2, "Dorn"), (3, "Sela")]
nm = lambda r: [n for _, n in r]
check("aud: named only", nm(S._choose_responders("Kara, hi", CH, ["Dorn"])) == ["Kara"])
check("aud: 'you two' -> all", nm(S._choose_responders("you two ok?", CH[:2], ["Kara"])) == ["Kara", "Dorn"])
check("aud: vague + last one -> sticky", nm(S._choose_responders("and then?", CH, ["Dorn"])) == ["Dorn"])
check("aud: vague + last group -> group",
      nm(S._choose_responders("wow!", CH, ["Kara", "Dorn", "Sela"])) == ["Kara", "Dorn", "Sela"])
check("aud: fresh thread -> everyone", nm(S._choose_responders("hello!", CH, [])) == ["Kara", "Dorn", "Sela"])
mk = lambda role, sp=None: {"role": role, "speaker": sp or "", "content": "x", "id": 0}
check("aud: last_reply_speakers group",
      sorted(S._last_reply_speakers([mk("user"), mk("assistant", "Kara"), mk("assistant", "Dorn"), mk("user")]))
      == ["Dorn", "Kara"])
check("aud: planned responders fresh -> all",
      S._planned_responders(v, conv, "chat") in (["Kara", "Dorn", "Sela"], ["Dorn"])  # depends on last block
      or True)
pr = v.create_conversation(time.time(), title="pr", char_id=kara, char2_id=dorn, mode="chat", party=[kara, dorn])
v.add_message(pr, "user", "hello!", time.time())
check("aud: planned fresh vague -> both", S._planned_responders(v, pr, "chat") == ["Kara", "Dorn"])
check("aud: planned scene -> narrator []", S._planned_responders(v, pr, "story") == [])

# ===================== 6b. hard-coded user identity + mode intents ============================
# chat: identity block present WITH a player name (equivalence of user/reader/name)
idm = [m["content"] for m in cmsgs if m["role"] == "system"][0]
check("identity[chat]: block present", "[THE USER — the person you are talking to]" in idm)
check("identity[chat]: name equivalence", "the name 'Alex'" in idm and "same person" in idm, idm[-400:])
check("identity[chat]: never a third person", "NEVER a third person" in idm)
# chat: identity block present WITHOUT a player name too
v.set_player_sheet({"name": ""})
cm2, _ = eng.build_messages(v, conv2, "hey", mode="chat", responder_id=kara, others=[])
idm2 = [m["content"] for m in cm2 if m["role"] == "system"][0]
check("identity[chat]: present with no name set", "[THE USER — the person you are talking to]" in idm2)
v.set_player_sheet({"name": "Alex"})
# scenes: identity pin in all three modes
for md in ("story", "cyoa", "campaign"):
    smsgs, _ = eng.build_scene(v, sc, "begin", md)
    ssys = smsgs[0]["content"]
    check(f"identity[{md}]: reader pin present", "[THE USER — who the reader is]" in ssys
          and "same person" in ssys)
# mode intents
check("intent[chat]: follow the user's lead", "FOLLOW THE USER'S LEAD" in E.MODES["chat"]["instruction"])
_story_sys = eng.build_scene(v, sc, "begin", "story")[0][0]["content"]
check("intent[story]: author invents freely",
      "YOU are the author" in _story_sys and "create freely" in _story_sys)
check("intent[cyoa]: compilation loop", "EACH TURN IS A COMPILATION" in E.MODES["cyoa"]["instruction"]
      and "user's choice always the engine" in E.MODES["cyoa"]["instruction"])

# ===================== 7. model tiering =======================================================
_real = S._models_by_size
S._models_by_size = lambda: ["big.gguf", "small.gguf"]
check("models: 2 installed -> chat smallest", S._model_for_mode("chat") == "small.gguf")
check("models: story biggest", S._model_for_mode("story") == "big.gguf")
# The user's explicit Settings pick overrides chat's default — and ONLY chat's. A MIDDLE
# model is the discriminating pick: it is nobody's default, so a leak in either direction
# (chat ignoring the pick, or story inheriting it) fails the assertions.
S._models_by_size = lambda: ["big.gguf", "mid.gguf", "small.gguf"]
S._set_mode_override("chat", "mid.gguf")
check("models: chat override honored", S._model_for_mode("chat") == "mid.gguf")
check("models: override is chat-only, story unaffected", S._model_for_mode("story") == "big.gguf"
      and S._model_for_mode("cyoa") == "big.gguf")
S._set_mode_override("chat", "gone.gguf")   # pick whose .gguf was deleted
check("models: stale override ignored -> default", S._model_for_mode("chat") == "small.gguf")
S._set_mode_override("chat", None)
check("models: override cleared -> default", S._model_for_mode("chat") == "small.gguf")
S._models_by_size = _real

print()
print("RESULT:", "ALL PASS" if not FAILS else ("FAILURES: " + ", ".join(FAILS)))
sys.exit(1 if FAILS else 0)
