"""Benchmark Kokoro on this CPU: synthesize character-length lines, report real-time factor."""
import time
import soundfile as sf
from kokoro_onnx import Kokoro

LINE = ("Ridge iron? Show me. If it's got the old temper marks, that's Ember War steel. "
        "Careful now, the last fellow who dug at that shrine left town at a dead run.")
SHORT = "Well met, traveler. The fire's warm and the cider is hot."

k = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")
print("voices:", len(k.get_voices()), "->", ", ".join(sorted(k.get_voices())[:12]), "...")

# warmup (first run pays graph-init cost)
t0 = time.time(); k.create(SHORT, voice="af_heart", speed=1.0); warm = time.time() - t0
print(f"warmup: {warm:.2f}s")

for name, voice, text in [("short/af_heart", "af_heart", SHORT),
                          ("long/af_heart", "af_heart", LINE),
                          ("long/am_michael", "am_michael", LINE),
                          ("long/bf_emma", "bf_emma", LINE)]:
    t0 = time.time()
    samples, sr = k.create(text, voice=voice, speed=1.0)
    dt = time.time() - t0
    dur = len(samples) / sr
    print(f"{name}: {dt:.2f}s to make {dur:.1f}s audio  (RTF {dt/dur:.2f}, first-audio-if-streamed ~{dt:.1f}s)")

# save listenable samples: one per Lorekeeper voice persona candidate
CAST = {"ember_af_heart": "af_heart", "wisp_af_bella": "af_bella", "ash_am_fenrir": "am_fenrir",
        "rune_am_michael": "am_michael", "tide_bm_george": "bm_george", "vesper_bf_emma": "bf_emma"}
for fname, v in CAST.items():
    try:
        s, sr = k.create(SHORT, voice=v, speed=1.0)
        sf.write(f"sample_{fname}.wav", s, sr)
        print("wrote sample_%s.wav" % fname)
    except Exception as e:
        print("voice", v, "failed:", e)
