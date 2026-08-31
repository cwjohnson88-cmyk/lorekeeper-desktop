# Lorekeeper — Phone-First UI Redesign Brief

## Read me first
I need you to design a **beautiful, intuitive, fully phone-first user interface** for an app called **Lorekeeper**. Deliver it as a **single self-contained, responsive web page (HTML + inline CSS + inline JavaScript)** — dark themed, works fully offline, no external fonts/CDNs/images (inline or use system fonts + emoji + inline SVG only). It must look and feel like a polished native mobile app on a phone, and scale up gracefully to a desktop window. **Design for the phone first; the desktop should conform to the phone's look**, not the other way around.

You are redesigning the *interface only*. I will wire your UI to the existing backend afterward (the API is described at the end). So build it functional-feeling with realistic placeholder data and all the interactions/navigation working; I'll connect the real data.

---

## 1. What Lorekeeper is
Lorekeeper is a **private, offline, uncensored AI roleplay & companion app**. The user:
- Builds **Worlds** — think of them as *folders/settings*. Each World holds a body of **lore** (whole novels/audiobooks/transcripts the user imports) and a set of **Characters** who live in that world.
- Creates **Characters** with a real personality (name, gender, a tunable personality "chart," a persona, and behavior rules). Each character has their **own persistent memory** that accumulates across every conversation.
- **Chats** with one or two characters at a time, in three modes: **Chat** (quick back-and-forth), **Story** (long immersive prose), and **Adventure** (choose-your-own-adventure — the scene ends by asking the reader what they do next).
- The characters draw on: (a) the world's compressed lore, (b) their own personality, and (c) their own remembered history with the user — so they feel like genuine, consistent people in a living world.

Tone/positioning: intimate, immersive, a little mysterious. It is **private and encrypted** (a passphrase-locked vault) and **runs entirely offline** on the user's own hardware. No accounts, no cloud.

## 2. THE CRITICAL ARCHITECTURE — the phone mirrors the PC
This is the single most important thing to understand:

- The **PC runs the actual AI model** (it's a big local model that needs a real computer) plus a small local web server that serves this web UI and an API.
- The **phone does not run the model.** Instead, the phone opens **this exact web page inside a WebView over Wi-Fi**, pointed at the PC. So the phone is literally showing the PC's screen. One brain (the PC), one UI (this page), always in sync.
- Therefore **there is only ONE interface to design** — this responsive web page. It runs on the phone (primary, ~390px wide) and on the PC (a wide desktop window). **Most real use happens on the phone**, so the phone experience is the priority and the desktop should adopt the same design language.

Practical implication: everything must be **touch-first** (big tap targets, thumb reach, swipe/tap navigation), and the same components should simply relax into a roomier layout on desktop.

## 3. Design mission
Make it **gorgeous, calm, and dead-simple to use on a phone.** Specifically:
- **Reading the conversation must be effortless** — clear, generously spaced chat bubbles; when two characters reply, each reply is its own clearly-labeled bubble (character name on it) so you can easily tell who said what. (Right now users can't comfortably read the replies — fix this.)
- **Navigation must be obvious** — a clear, intuitive way to move between the chat and the management screens (Worlds, Characters, Lore, etc.). (The current cramped slide-out menu "doesn't make sense" — replace it with something clean and self-evident, e.g. a bottom tab bar and/or well-organized sheets.)
- **Managing "folders" (Worlds) must be easy and pleasant** — switching worlds, creating/renaming/deleting them, and seeing what's inside (lore + characters).
- Feel premium: smooth transitions, thoughtful spacing, a cohesive dark palette, delightful but not noisy.

## 4. Brand & visual language (current — evolve it, keep the spirit)
- **Dark theme.** Current palette (feel free to refine into something more beautiful, keep it dark + purple):
  - background `#14121a`, panels `#1d1a26` / `#26222f`, hairlines `#332e40`
  - text `#ece7f5`, muted text `#a79fb8`
  - **accent / brand purple `#9d7bff`**, user-message purple `#6b4bd6`
- Voice: "private · offline · encrypted". Slightly mystical, cozy, for immersive fiction.
- System fonts + emoji are fine; you may use inline SVG for icons/illustration. No external assets.

## 5. Complete feature & screen inventory (everything the UI must contain)
Design all of these. Group/navigate them however is most intuitive for a phone.

**A. Unlock / Create vault** — passphrase entry. First run: set a new passphrase (with confirm). Returning: enter passphrase. Clear "there is no recovery" warning on first run.

**B. Chat (the home screen)** — the heart of the app:
- The message stream: user messages on one side, character replies on the other, each character reply labeled with the character's name (essential for two-character chats).
- A clear header showing **who you're talking to** ("Talking to Nadine", or "Nadine & Bram").
- A **mode switch: Chat / Story / Adventure** (easy to reach, clearly shows the current mode).
- A **composer**: a multi-line text box (you can see everything you type) + a Send button. Also room for a future **voice/mic** button.
- Quick access to: this conversation's actions (new conversation, delete/clear this chat), and the navigation to everything else.

**C. Worlds (the "folders")** — list of worlds; select one; create / rename / delete; each shows how much lore & how many characters it holds.

**D. Characters** — within the selected world:
- See the characters as a set you can **tap to add to the conversation (1 or 2 at once)** — one selected = talk to one, two selected = talk to both, tap to remove.
- Per character: open their **Character card** (edit), open their **Memory**, or **delete** them.
- **Create Character screen** (make this special — like a light "character sheet"): pick the World, a **Name**, a **Gender** (Female / Male / Other), and a **Personality chart** = ~12 sliders between opposite traits (Cold↔Warm, Timid↔Bold, Serious↔Playful, Even-tempered↔Hot-headed, Harsh↔Kind, Cunning↔Honest, Plain-spoken↔Sharp-witted, Guarded↔Open, Submissive↔Dominant, Laid-back↔Energetic, Rough↔Refined, Reserved↔Flirtatious) with a **live one-sentence preview** of the personality as you drag; plus optional **background** text and editable **behavior rules**.
- **Character card** (edit an existing one): same fields as create (name, gender, the personality chart pre-loaded to their saved settings, persona text, rules), plus "make this the default template for new characters."

**E. Character Memory** — a per-character, editable text panel: what this character remembers about the user across all their conversations. View / edit / clear.

**F. Conversations** — the list of past chat threads for the current character(s); open one, start a new one, delete one.

**G. Lore (per world)** — manage the world's source material:
- The list of imported "books" (stories) with a way to delete each.
- **Import** lore: paste text, upload text files, **transcribe a YouTube link**, or **transcribe an audio file** (audiobook) — with progress.
- The **compressed lore digest**: a compact always-in-context summary of the whole world; a "Compress lore → digest" action (with progress) and an editable digest box.
- **Archives**: saved Story/Adventure runs, each with "add back to lore" and delete.

**H. Settings / Connection** — model picker + context size; the **pairing screen** (shows the PC's IP + port + pairing code for connecting the phone); switch between "use this PC (mirror)" and other options.

## 6. The specific problems to fix (from real use, do not repeat these)
1. **You can't comfortably read the replies** — the chat/message layout was cramped and hard to read. Make the conversation the clear, beautiful centerpiece with easy reading, especially with two characters replying.
2. **The menu made no sense** — a tiny slide-out sidebar crammed with controls. Replace with an obvious, phone-native navigation (e.g. a bottom tab bar for the top-level areas, and clean bottom sheets/full-screen pages for details).
3. **It looked like a desktop app squeezed onto a phone.** It must be designed *as* a phone app.

## 7. Technical constraints (must follow, or it won't work in the real app)
- **One self-contained page**: raw HTML with a single inline `<style>` and inline `<script>`. No build step, no external files, no CDN, no web-fonts, no remote images. (It's served offline and loaded in a WebView.)
- **Fully offline & responsive**: phone-first (~360–430px), graceful up to ~1280px desktop. No horizontal page scroll ever.
- **Dark theme**, brand purple accent, high legibility.
- Keep interactions in vanilla JS (no framework needed). Use CSS transitions for the polish.
- Use realistic placeholder content (a couple of worlds, a few characters, a sample two-character conversation, some lore items) so the design reads as real. I'll swap in live data.

## 8. The backend API this UI wires to (so it can be made fully functional)
The page talks to a local server via `fetch`. Key endpoints (JSON unless noted). You don't have to implement these — just structure the UI so these map cleanly:
- `POST /api/unlock {passphrase}` → ok
- `GET /api/state` → `{unlocked, status, first_run, model_name, conversations[], worlds[], active_world, characters[], active_char, costar}`
- `POST /api/chat {text, conv_id, mode}` → `{conv_id, reply, replies:[{speaker, reply, assistant_id}], mode}` (multi-character returns one entry per speaker)
- Worlds: `GET /api/worlds`; `POST /api/world/new {name}` · `/api/world/select {world_id}` · `/api/world/rename` · `/api/world/delete`
- Characters: `POST /api/character/new {world_id,name,gender,traits,persona,rules}` · `/api/character/select {char_id}` · `/api/characters/active {primary,costar}` · `/api/character/delete {char_id}`
- Character card: `GET/POST /api/persona {name,world,persona,rules,gender,traits}`; default template: `GET/POST /api/default-template {persona,rules}`
- Memory: `GET /api/character/memory?char_id` · `POST /api/character/memory {char_id,memory}` · `/api/character/memory/clear`
- Conversations: `POST /api/conversation/new` · `/api/conversation/delete {conv_id}` · `GET /api/messages?conv_id` · `POST /api/message/delete {msg_id}`
- Lore: `GET /api/stories` · `POST /api/import {title,text}` · `/api/story/delete`; digest: `GET /api/world/digest` · `POST /api/world/digest/build` (poll `GET /api/world/digest/status`) · `POST /api/world/digest {world_id,digest}`; transcribe: `POST /api/transcribe/youtube {url}` · `/api/transcribe/audio` (multipart) · poll `GET /api/transcribe/status`
- Archives: `GET /api/archives` · `POST /api/archive/save {conv_id,kind,title}` · `/api/archive/to-lore {archive_id}` · `/api/archive/delete`
- Models: `GET /api/models` · `POST /api/model/select {model}`; connection info: `GET /api/connection` → `{ip,port,token}`

## 9. What to deliver
A single, complete, self-contained responsive HTML page (inline CSS + JS) that:
- Looks like a beautiful, modern, phone-first app (and scales to desktop).
- Implements all screens in section 5 with real, working navigation, transitions, and realistic placeholder data.
- Fixes the three problems in section 6.
- Is ready for me to wire to the API in section 8.

Make it something the user is genuinely excited to open. Prioritize the **reading/chatting experience** and **effortless, obvious navigation** above all.
