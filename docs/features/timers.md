# Feature: Timers and alarms

- Status: `in-progress` (built and tested; not yet tried in the living room)
- Last updated: 2026-12-14
- Plan: [timers-and-alarms.md](../plans/timers-and-alarms.md)

## Overview

Anyone at home, kids included, can ask Reachy for a timer ("pon un temporizador de diez minutos para la pasta") or
an alarm at a clock time ("despiértame a las siete"), ask which are running, and cancel them. When one goes off,
Reachy rings a chime and says the sentence Gemini wrote for it when it was set ("¡Ya está la pasta!").

Out of scope for now: repeating alarms (every weekday), snooze, alarms on a given date, and showing timers on the
e-ink screen.

## User-facing behavior

- **Setting:** Gemini calls `timer` with `action: set` and `minutes` (a timer) or `at` (`HH:MM`, home time; an
  alarm the next time that clock time comes, so "a las siete" at 22:00 is tomorrow morning). It also gives a short
  `label` and `speak`, the sentence for when it goes off, in the person's language.
- **Going off with nobody talking to him:** the chime (three beeps), then the sentence, spoken with local speech as
  an announcement. Announcements wait while a game holds them and while a quick command runs; one still waiting after
  two minutes is dropped, as for every announcement. An announcement wakes him from sleep, which is what a morning
  alarm wants.
- **Going off during a conversation:** no chime; Gemini gets the note `[Your timer 'pasta' just went off. Tell them
  now, in your own words: ¡Ya está la pasta!]` and says it in the conversation. If the note cannot be sent (the
  conversation is still connecting or just closed), the chime and announcement are used instead.
- **Restart:** timers are kept on disk and survive a restart or deploy. One that went off more than ten minutes before
  Reachy came back is dropped rather than rung late.
- **Without the hybrid runtime** (`deps.timers` is unset), the tool answers with an error and Gemini says it cannot.

## Current architecture

```mermaid
flowchart LR
  Gemini -- "timer tool" --> TimerTool --> Timers
  Timers -- "file" --> timers.json
  Timers -- "due (1 s poll thread)" --> ring
  ring -- "conversation open" --> tell_conversation --> Gemini
  ring -- "otherwise" --> request_announcement --> LocalSpeech
```

`Timers` owns the list and a daemon thread that checks it every second. Each due timer is removed and saved before
`ring` runs, so it rings once even if ringing fails. `ring` (in `main.py`) first offers the note to
`HybridRuntime.tell_conversation`, which sends it through the open handler's `say` under the provider-call lock and
returns False when no conversation is ready; otherwise it queues two announcements: the chime as recorded audio, then
the sentence.

## Canonical files and contracts

| Area | File or interface | Responsibility / contract |
|------|-------------------|---------------------------|
| Store and ringing | `src/reachy_mini_conversation_app/timers.py` | `Timers.add/pending/cancel/check/start/stop`, `next_clock_time`, `ring_tone` |
| Tool | `src/reachy_mini_conversation_app/tools/timer.py` | `timer` tool: `action` (`set`/`list`/`cancel`), `minutes`, `at`, `label`, `speak` |
| Conversation note | `HybridRuntime.tell_conversation` | Sends text into the open cloud conversation; False when none is current |
| Wiring | `main.py` (hybrid runtime only) | Builds `Timers` at `<memory dir>/timers.json`, sets `deps.timers`, defines `ring` |
| Profile | `profiles/household_companion/profile.md` | Enables `timer`; tells Gemini anyone may use it |

`timers.json` is a list of `{id, kind, due, label, speak, language}`; `due` is Unix time, `language` is guessed from
`speak` (Spanish by default).

## Extension guide

### Safe to extend

- Repeating alarms: add a repeat rule to `Timer` and re-add the next occurrence in `Timers.check`.
- Showing running timers on the e-ink screen from `Timers.pending()`.

### Do not change without updating this document and its tests

- A due timer is removed before it rings (rings once, never twice).
- Missed-by-more-than-ten-minutes timers are dropped on load.
- During a conversation the note goes to Gemini; the chime is only for announcements.

## Constraints, privacy, and failure modes

- Labels and sentences are household content: logs carry only kinds, counts and seconds, never labels or sentences.
- The file lives next to household memory on the Mac mini and is never sent anywhere.
- An unreadable file is logged and treated as empty; a failed save is logged and the timers stay in memory.
- A failure ringing one timer is logged and the others still ring.

## Tests

| Test | What it covers |
|------|----------------|
| `tests/test_timers.py` | rings once at its time; survives a restart; drops a long-missed one; cancel by label or all; a failed ring does not stop others; next clock time; malformed times; the chime |
| `tests/tools/test_timer.py` | set, list and cancel a timer; set an alarm; errors for no time, a bad time or an unknown action; no timers available |
| `tests/test_hybrid_runtime.py::test_a_note_reaches_the_open_conversation_only` | the note is sent only to an open conversation |
| `tests/test_profile_paths.py` | the household profile enables `timer` |

Run 2026-12-14 on the Mac mini: `nice .venv/bin/python -m pytest tests/test_timers.py tests/tools/test_timer.py
tests/test_profile_paths.py "tests/test_hybrid_runtime.py::test_a_note_reaches_the_open_conversation_only"` (36
passed); `ruff check .`, `ruff format --check .`, `mypy` clean; full suite `nice .venv/bin/python -m pytest tests/` 3712 passed, 4 skipped. Not yet tried on the robot.

## Changelog

- 2026-12-14: timers and alarms added (Eduardo asked Reachy by voice).
