# Feature: Hats (NFC accessory kit)

- Status: `in-progress`: built and tested; not yet tried with the kit installed
- Last updated: 2026-12-19
- Plan: [nfc-hats.md](../plans/nfc-hats.md)

## Overview

Pollen's NFC kit puts a tag reader in Reachy's head, and the accessory pack's hats (crown, chef hat, pirate hat)
carry NFC tags. With a hat on, Reachy plays the hat's character in its own voice; with it off he is himself again.
He stays himself underneath: the household's instructions, tools, language rules and memory all stay, and the hat's
character is added on top. Pollen's own app swaps the whole personality instead; that would drop the household
profile (Spanish, the kids, stories, end of conversation), which is why this app layers the character.

Out of scope for now: a spoken greeting in character when a hat goes on, the "blank hat" conversation in which
Reachy invents a character and writes it, and per-provider hat voices.

## User-facing behavior

- **Hat on:** Reachy does an amazed move, any open conversation closes, and his next conversation (wake word or
  antenna) is in the hat's character and voice. Asleep, the move is skipped; the character still applies.
- **Hat off:** after 2 s without a tag (a hat knocked askew and put straight is not a change) any open conversation
  closes and the next one is his own.
- **Swapping hats** changes character at once.
- **Blank hat, or one naming a profile this robot does not have:** treated as no hat.
- **A tag whose text did not read:** the same tag (same UID) keeps its character; a new tag counts as no hat until it
  reads.
- **No reader** (daemon older than 1.15, kit unplugged, daemon down): no hat; one log line, then a check every 5 s.
- **Admin app, Settings > Hats:** shows what is on his head now (a character, a blank hat, a hat from another robot,
  or nothing) or why the reader is not working. With a hat on, tapping a personality writes it on the hat (asking
  first if the hat already has one); "Clear this hat" makes it blank. Both go to the activity feed.

## Architecture

```mermaid
flowchart LR
  Tag[Hat tag] --> Daemon["Reachy Mini daemon /api/nfc"]
  Daemon -- "GET /tag every 0.5 s" --> Watcher[nfc_hats.HatWatcher]
  Watcher -- worn hat --> Prompts["prompts.get_session_instructions (adds ## WEARING A HAT)"]
  Watcher -- worn hat --> Voice["LocalStream.get_startup_voice (hat voice first)"]
  Watcher -- on_change --> Main["main.hat_changed: mark_restart_requested + amazed move"]
  Admin[reachy-admin /api/hats] -- "status, tag, write, erase" --> Daemon
```

- The daemon owns the serial link; the app and the admin app are HTTP clients of `/api/nfc`.
- `HatWatcher` is a daemon thread polling `/api/nfc/tag`. It keeps the worn hat in module state (`worn_hat()`), read
  wherever session instructions or the startup voice are built, so every provider (Gemini, GPT-Live, delegation)
  gets the same character.
- A change calls `LocalStream.mark_restart_requested("hat_changed")`, the same path as a personality change: in
  hybrid mode it closes the open cloud conversation; the next activation builds a handler with the hat's
  instructions and voice.
- The admin app reads `/api/nfc/status` and `/api/nfc/tag` and writes with `/api/nfc/write` and `/api/nfc/erase`
  directly; it does not go through the running app.

## Canonical files and contracts

| Area | File or interface | Contract |
|------|-------------------|----------|
| Tag format | `nfc_hats.hat_token`, `hat_profile` | `hf_<profile>` for a bundled profile, `usr_<name>` for `user_personalities/<name>`; same as Pollen's conversation app. Names must match `[A-Za-z0-9_-]+` and exist here. |
| Watcher | `nfc_hats.HatWatcher(daemon_url, on_change, fetch=, clock=)` | `on_change(profile or None)` on each change, from the watcher thread; exceptions are logged. |
| Worn hat | `nfc_hats.worn_hat()`, `hat_voice()` | Profile of the worn hat; its profile `voice`, or None. |
| Instructions | `prompts.get_session_instructions` | Appends `## WEARING A HAT` and the hat's instructions (admin-edited copy first) unless the hat is the active profile. |
| Voice | `LocalStream.get_startup_voice` | Hat voice, else the saved voice override. Providers normalize unknown names to their default. |
| Hat characters | `profiles/captain_circuit`, `chef_bot_appetit`, `queen_antennette` | Written as a character played over the household profile. Gemini voices Fenrir, Charon, Kore. |
| Admin API | `GET /api/hats`, `POST /api/hats/link {profile}`, `POST /api/hats/clear` | `{reader, problem, hat: {profile, blank, unknown} or null, choices}`; failures are 409 with a sentence. Choices are every visible personality except his everyday one and `default`. |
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

- A tag's UID and text are not logged; only the profile name it resolves to.
- Tag text comes from a tag anyone can write: it is only ever matched against existing profile names.
- One `voice` per profile: on GPT-Live, the Gemini names of the bundled hats fall back to the default voice, so the
  character changes but not the voice.
- Local quick replies (Gemini TTS in `GEMINI_VOICE`) keep his everyday voice.
- Putting a hat on mid-conversation ends that conversation; the next one is in character.

## Tests

| File | Covers |
|------|--------|
| `tests/test_nfc_hats.py` | Tag format and rejects; hat on, removal grace, swaps, unreadable reads, blank and unknown tags, no reader, a failing reaction; instructions layering; the hat voice over a saved voice |
| `tests/admin/test_hats.py` | Reading the hat and reader problems, linking and clearing, refused names, write errors |
| `tests/admin/test_server.py::test_hats_with_the_daemon_down_show_no_reader` | Routes with the daemon down; nothing audited |

Run on 2026-12-19: `ruff check .` and `mypy --pretty --show-error-codes` clean; `pytest tests/`: 3826 passed,
4 skipped, 4 failed. The 4 failures (`tests/test_console.py` hybrid capture tests: the test handler lacks
`supports_burst_audio_replay`, added in e73a82c6) fail the same on `main` without this change. Not yet checked on
hardware: the kit is not installed.
