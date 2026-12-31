# Feature: Hats and cards (NFC accessory kit)

- Status: `in-progress`: hats in use; story and game cards built and tested, not yet tried on the robot
- Last updated: 2026-12-31
- Plan: [nfc-hats.md](../plans/nfc-hats.md)

## Overview

Pollen's NFC kit puts a tag reader in Reachy's head, and the accessory pack's hats (crown, chef hat, pirate hat)
carry NFC tags. With a hat on, Reachy plays the hat's character in its own voice; with it off he is himself again.
He stays himself underneath: the household's instructions, tools, language rules and memory all stay, and the hat's
character is added on top. Pollen's own app swaps the whole personality instead; that would drop the household
profile (Spanish, the kids, stories, end of conversation), which is why this app layers the character.

Story and game cards (Eduardo, 2026-12-31) work like a Yoto player: a laminated card with an NTAG215 sticker slides
into a slot in a 3D-printed book hat, over the same reader, and plays its story or game.

Out of scope for now: the "blank hat" conversation in which Reachy invents a character and writes it.

## User-facing behavior

- **Hat on:** Reachy does an amazed move and plays the hat's sting (a pirate "¡Arrr!", a sizzling kitchen, a
  royal fanfare) at once, any open conversation closes, and he wakes (even from sleep) and speaks
  first, greeting whoever put it on in the hat's character and voice; the conversation then goes on like any other.
  He does not wake during quiet hours or privacy, during a WhatsApp call, a game or a story, while still starting
  up, or within 5 s of greeting another hat; then the character just applies to his next conversation.
- **Hat off:** silent. After 2 s without a tag (a hat knocked askew and put straight is not a change) any open
  conversation closes and the next one is his own.
- **Swapping hats** changes character at once.
- **Blank hat, or one naming a profile this robot does not have:** treated as no hat.
- **A tag whose text did not read:** the same tag (same UID) keeps its character; a new tag counts as no hat until it
  reads.
- **Card in:** its story or game starts at once, waking him if he sleeps; the card is the yes. An open conversation
  closes after his reply. Another game under way ends. If the card's own game is paused, it plays on ("¡Seguimos!").
- **Card out:** after 2 s its game pauses. A touch on his head does not play on while the card is out (someone is
  fitting the next one); "seguimos" and the admin app do. 10 minutes paused ends it, as for any game.
- **Card limits:** nothing plays during privacy, quiet hours or a call. Whoever holds the card is unknown, so its
  story counts as the kids' (3 before noon, 3 after); past that he says so. A parent can start one from the app.
- **Not just put in:** a card already in the hat when the app starts, or one written where it lies, plays only once
  it is taken out (2 s) and put back.
- **No reader** (daemon older than 1.15, kit unplugged, daemon down): no hat; one log line, then a check every 5 s.
- **Admin app, Settings > Hats and cards:** shows what is on his head now (a character, a card, a blank tag, a tag from
  another robot, or nothing) or why the reader is not working. Tapping a personality, a story or a kids' game writes
  it on the tag (asking first if it is not blank), stories in the language picked there; "Clear it" makes it blank. Both go to the activity feed.

## Architecture

```mermaid
flowchart LR
  Tag[Hat tag] --> Daemon["Reachy Mini daemon /api/nfc"]
  Daemon -- "GET /tag every 0.5 s" --> Watcher[nfc_hats.HatWatcher]
  Watcher -- worn hat --> Prompts["prompts.get_session_instructions (adds ## WEARING A HAT)"]
  Watcher -- worn hat --> Voice["LocalStream.get_startup_voice (hat voice first)"]
  Watcher -- on_change --> Main["main.hat_changed: close the conversation, amazed move, greet if HatGreetings allows"]
  Watcher -- on_card --> Card["main.card_changed: wake him, close the conversation"] --> Host["GameHost.card_in / card_out"]
  Main -- "activate('hat', opening_note)" --> Runtime[HybridRuntime]
  Admin[reachy-admin /api/hats] -- "status, tag, write, erase" --> Daemon
```

- The daemon owns the serial link; the app and the admin app are HTTP clients of `/api/nfc`.
- `HatWatcher` is a daemon thread polling `/api/nfc/tag`. It keeps the worn hat in module state (`worn_hat()`), read
  wherever session instructions or the startup voice are built, so every provider (Gemini, GPT-Live, delegation)
  gets the same character.
- A change closes the open cloud conversation through `LocalStream.request_backend_restart("hat_changed")`, the same
  path as a personality change; the next activation builds a handler with the hat's instructions and voice. When a
  new hat may greet, `hat_changed` runs that close and then `HybridRuntime.activate("hat", opening_note=HAT_ON_NOTE)`
  in one coroutine on the runtime's loop, so the activation never races the close. Otherwise it calls
  `mark_restart_requested`. The opening note is sent as the first turn once the provider is ready (like a
  transcribed request), but never goes to local commands, quick commands or a wake-name check.
- The admin app reads `/api/nfc/status` and `/api/nfc/tag` and writes with `/api/nfc/write` and `/api/nfc/erase`
  directly; it does not go through the running app.

## Canonical files and contracts

| Area | File or interface | Contract |
|------|-------------------|----------|
| Tag format | `nfc_hats.hat_token`, `hat_profile` | `hf_<profile>` for a bundled profile, `usr_<name>` for `user_personalities/<name>`; same as Pollen's conversation app. Names must match `[A-Za-z0-9_-]+` and exist here. |
| Card format | `nfc_hats.Card(game, language)`, `card_token`, `tag_card` | `card:<GAMES key>:<language>`; only a game here, in a language it is played in. |
| Watcher | `nfc_hats.HatWatcher(daemon_url, on_change, on_card, fetch=, clock=)` | `on_change(profile or None)` on each hat change and `on_card(Card or None)` on each card, from the watcher thread; exceptions are logged. |
| Card playing | `GameHost.card_in(key, language)`, `card_out()` | Start or play on; pause only the card's own game. Starts through `GameHost.start` with `by_parent=False`. |
| Greeting | `nfc_hats.HatGreetings(may_wake)`, `HAT_ON_NOTE`, `HAT_GREETING_INTERVAL_S` (5 s) | `claim()` is true when he may wake and the last greeting is 5 s old; the note asks for one short greeting in character. |
| Sting | `nfc_hats.HatStings`, `STING_RATE`; `scripts/big_brain_sounds.py --set hats` | A 1.5 s sound per hat (`<GAME_DATA_DIR>/hats/sounds/<profile>/`, `chosen.json`), passed as `activate(opening_sound=)`: it plays while the provider connects, and the conversation opens when it ends, because opening flushes playback. A hat without one greets without it. |
| Opening turn | `HybridRuntime.activate(reason, opening_note=, opening_sound=)` | Sent as the first turn on readiness; not a request, never routed to commands or the activation pre-router. Microphone audio heard during the sound is dropped. |
| Worn hat | `nfc_hats.worn_hat()`, `hat_voice()` | Profile of the worn hat; its profile `voice`, or None. |
| Instructions | `prompts.get_session_instructions`, `prompts.HAT_FRAMING` | Appends `## WEARING A HAT`, the framing (the character replaces his usual VOICE and low-key personality in every reply; family facts, language, children's rules and tools stay) and the hat's instructions (admin-edited copy first), unless the hat is the active profile. |
| Voice | `LocalStream.get_startup_voice` | Hat voice, else the saved voice override. Providers normalize unknown names to their default. |
| Hat characters | `profiles/captain_circuit`, `chef_bot_appetit`, `queen_antennette` | All male (Eduardo, 2026-12-19; the crown's `queen_antennette` tag now plays King Antennón). Exaggerated cartoon clichés for small kids (Eduardo, 2026-12-19): a thick accent on every word, the classic catchphrases and props (eye patch, baguette, sceptre), running gags, games to play with them, and moves to act out. Voices by provider: Gemini Fenrir, Charon, Puck; GPT-Live stone, bossa, lino (lino is one of GPT-Live's two Spain voices; all picked by name, not yet heard). Accents (Eduardo, 2026-12-19): the pirate is Caribbean (Cuban with a splash of Jamaican), the king an old-Spain Castilian aristocrat; `HAT_FRAMING` lets the hat's accent replace the household's Latin American dialect. |
| Voice by provider | `voice = { gemini = "...", openai_live = "..." }` in a profile | `profile_store` reads the selected provider's name; a provider not named gets its default voice. A plain string still works. |
| Admin API | `GET /api/hats`, `POST /api/hats/link {profile}`, `POST /api/hats/card {game, language}`, `POST /api/hats/clear` | `{reader, problem, hat: {profile, card: {game, language} or null, blank, unknown} or null, choices, cards}`; `cards` are the stories and the kids' games; failures are 409 with a sentence. Choices are every visible personality except his everyday one and `default`. |
| Daemon | Reachy Mini daemon 1.15+ | `GET /api/nfc/tag` → `present, uid, content, blank, readable`; `POST /api/nfc/write {text}` waits for a tag. |

No new configuration: the daemon URL is the robot client's host and port (the admin app uses `REACHY_DAEMON_URL`).

## Extension guide

### Safe to extend

- New hat characters: a profile whose instructions are written as a character played over his own, with a `voice`.
  Link it to a hat from the admin app.
- What happens on a change: `hat_changed` in `main.py`.

### Do not change without updating this document and its tests

- The tag format: hats written by Pollen's app must keep working.
- Layering: the hat adds to the household instructions; it never replaces the profile or its tools.

## Constraints, privacy, and failure modes

- A tag's UID and text are not logged; only the profile or game it resolves to.
- Tag text comes from a tag anyone can write: it is only ever matched against existing profile and game names.
- Local quick replies (Gemini TTS in `GEMINI_VOICE`) keep his everyday voice.
- Putting a hat on mid-conversation ends that conversation and opens a new one in character (or, when he may not
  wake, the next one is in character).
- Each greeting opens a cloud session, like calling his name; the 5 s spacing bounds it when kids swap hats (it was 30 s, but a swap mid-conversation then ended the session and left him silent until his name).

## Tests

| File | Covers |
|------|--------|
| `tests/test_nfc_hats.py` | Tag format and rejects; hat on, removal grace, swaps, unreadable reads, blank and unknown tags, no reader, a failing reaction; instructions layering; card text and rejects, a card in, missed, out and swapped, one already in at start or written in place; the hat voice over a saved voice; when a new hat may wake him |
| `tests/test_profile_paths.py::test_a_voice_table_*` | A voice per provider, a provider not named, a broken table |
| `tests/test_hybrid_runtime.py::test_an_opening_note_has_reachy_speak_first_without_commands` | The opening note wakes him from sleep, is his first turn, and skips quick commands and the pre-router |
| `tests/test_hybrid_runtime.py::test_an_opening_sound_plays_while_the_provider_connects` | The sting overlaps the connection, and the conversation opens after it |
| `tests/games/test_host.py`, `tests/games/test_story_limit.py` | A card plays, pauses, plays on and replaces another; a touch with the card out; a card for a game not here; past the kids' limit |
| `tests/admin/test_hats.py` | Reading the hat or card and reader problems, making cards, linking and clearing, refused names, write errors |
| `tests/admin/test_server.py::test_hats_with_the_daemon_down_show_no_reader` | Routes with the daemon down; nothing audited |

Run on 2026-12-19 (with the hat greeting): `ruff check .` and `mypy --pretty --show-error-codes` clean;
`pytest tests/`: 3832 passed, 4 skipped, 5 failed. Four are `tests/test_console.py` hybrid capture tests (the test
handler lacks `supports_burst_audio_replay`, added in e73a82c6) that fail the same on `main`; the fifth,
`tests/test_phone_story.py::test_the_stream_places_lines_in_order_with_silence_between_and_stops_while_paused`, is
timing-dependent and passed on rerun. Not yet checked on hardware: the kit is not installed.
