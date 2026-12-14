# Plan: Timers and alarms

- Status: `in-progress`
- Last updated: 2026-12-14
- Feature doc: [timers.md](../features/timers.md)

## Scope

Eduardo asked Reachy by voice (2026-12-13): "me gustaría que tuviese una funcionalidad de poner timers y alarmas".
Milestone 1: one-off timers and alarms at a clock time, set, listed and cancelled by voice through Gemini; a chime and
a spoken sentence when one goes off, or a note to Gemini during a conversation; kept across restarts.

## Assumptions

- Gemini can turn "diez minutos", "a las siete" or "mañana a las siete" into `minutes` or `at`; the next occurrence of
  a clock time covers "tomorrow at seven".
- The existing announcement path (local speech, waits until Reachy is free) is good enough for ringing.
- No new dependency: the store is a JSON file and a polling thread, like the rest timer.

## Implementation order

1. `timers.py` store with persistence and a 1 s polling thread. Done.
2. `timer` tool and `ToolDependencies.timers`. Done.
3. `HybridRuntime.tell_conversation` and the `ring` wiring in `main.py`. Done.
4. Household profile: enable the tool and say anyone may use it. Done.
5. Keep ringing until "para", a pat on the head or an antenna touch (`Ringing`). Done.
6. Try it in the living room after deploy: a 1-minute timer with and without a conversation open, stopped by "para"
   and by a pat, and an alarm.

## Acceptance criteria

- A timer rings at its time, with the chime and the sentence, again every few seconds until "para", a pat on the
  head or an antenna touch, and is gone afterwards.
- During a conversation Reachy says it within a few seconds of its time.
- Timers survive a deploy; one missed by more than ten minutes is not rung late.

## Risks

- A ring still waiting after two minutes is dropped; the next check rings again, and the alarm gives up after 5
  minutes.
- A false head touch or a stray "para" in the room stops an alarm early; a real one missed means it rings 5 minutes.
- Gemini could set the wrong time from an ambiguous request; it reads back the time it set.

## Test strategy

Unit tests for the store and tool, a runtime test for the conversation note; see the feature doc's test inventory.

## Deferred

Repeating alarms, snooze, dated alarms, timers on the e-ink screen, and a louder or longer alarm sound; add them if the
household asks after using milestone 1.

## Progress log

- 2026-12-14: milestone 1 built with tests; awaiting deploy and a try in the living room.
- 2026-12-14: Eduardo asked for an alarm that keeps ringing until "para" or a bump on the head; built with tests
  (antenna touch stops it too; gives up after 5 minutes). Snooze still deferred.
