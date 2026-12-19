# Plan: Hats (NFC accessory kit)

- Status: `in-progress`
- Last updated: 2026-12-19
- Feature doc: [nfc-hats.md](../features/nfc-hats.md)

## Scope

Eduardo got Pollen's NFC kit for the Lite (2026-12-19) and asked for hats to change Reachy's voice and personality
first. Milestone 1: a hat on his head makes him play its character in its voice from his next conversation until it
comes off; the pack's three hats work as they come; the admin app gives a hat another character or clears it.

## Assumptions

- The Mac mini's daemon is updated to 1.15 or later (Reachy Mini Control) before the kit is plugged in. Older
  daemons can take the kit's board, which shares the Lite motor controller's USB IDs, for the motors.
- The pack's hats carry `hf_captain_circuit`, `hf_chef_bot_appetit` and `hf_queen_antennette` (Pollen's docs: each
  hat "comes linked to a personality of the conversation app").
- The app does not need SDK 1.15: it only calls the daemon's HTTP routes. The `<1.13` pin moves separately
  (`goto_target` raises `MoveBusyError` from 1.14).
- No new dependency (urllib in the app, httpx already in the admin app).

## Decisions

- **Layer, don't swap.** Pollen's app replaces the personality; here the hat's character is added to the household
  profile so Spanish, the kids, stories, tools and memory stay. Chosen for a family robot; revisit if a hat should
  ever fully replace him.
- **Apply on the next conversation**, closing any open one, through the existing personality-change restart path,
  instead of switching voices mid-session.
- **Gemini voices** for the bundled hats (Fenrir, Charon, Kore), the default provider; one voice per profile.

## Implementation order

1. `nfc_hats.py`: tag format, watcher, worn hat. Done.
2. Instructions and voice: `prompts.py`, `LocalStream.get_startup_voice`. Done.
3. `main.py`: start/stop the watcher, restart and amazed move on a change. Done.
4. Hat characters rewritten for the household: `captain_circuit`, new `chef_bot_appetit` and `queen_antennette`.
   Done.
5. Admin app: `/api/hats` routes and the Hats sheet. Done.
6. Install the kit, update the daemon, deploy, and try the three hats with the kids.

## Acceptance criteria

- With the crown on, the next "Richie" is answered by Queen Antennette in Kore's voice, in Spanish, and lights,
  timers and stories still work; with it off, the next is his own voice and character.
- A hat knocked askew does not end a conversation.
- The admin app shows the hat on his head and can give it another character or clear it.
- With no reader the app runs as before.

## Risks

- Ending a conversation when a hat goes on may surprise the kids; a spoken greeting in character is the next step if
  so.
- On GPT-Live the bundled hats keep his voice (Gemini names).
- The amazed move may be too much if hats go on and off often; drop it if it is.

## Test strategy

Unit tests for the tag format and every watcher transition with a fake reader and clock; instruction layering and
the voice precedence on a real `LocalStream`; admin hat logic against a fake daemon; the admin routes with the
daemon down. Hardware check after install (step 6).

## Documentation updates

Feature doc `docs/features/nfc-hats.md`, README "Hats" section, plans and features indexes.

## Progress log

| Date | Step | Notes |
|------|------|-------|
| 2026-12-19 | 1–5 | Built on branch `feat/nfc-hats`. Daemon 1.16 source read: tags via `GET /api/nfc/tag`, no push events, absence declared after 3 missed 0.2 s polls. Lint and types clean; 3826 tests pass, 4 hybrid capture tests in `test_console.py` fail the same on `main`. Not tried on hardware: kit not installed yet. |
