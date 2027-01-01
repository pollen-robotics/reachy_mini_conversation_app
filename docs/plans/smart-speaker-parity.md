# Plan: Make Richie as dependable as a smart speaker

- Status: `in-progress` (steps 0, 1 and 1b built and tested, not deployed)
- Owner: Eduardo
- Created: 2027-01-01
- Last updated: 2027-01-01
- Builds on: [Wake word scoreboard](wake-word-scoreboard.md), [Faster local commands](local-command-speed.md)

## Goal

Everyday commands (lights first) work on the first try, about a second after the person stops talking. Conversation
stays with the cloud model. Two independent consultations (GPT-6.3 Astra, Gemini 4 Neon) and a read-only measurement
on the Mac mini on 2027-01-01 feed this plan.

## Measured (2026-12-26 to 2027-01-01, small samples)

| What | Today | Target |
|------|-------|--------|
| Calls answered first time | 86% on the scoreboard, about 82% if empty wakes count as false | 95% |
| False wakes a day | 0.3 on the scoreboard; perhaps 4.5 per occupied day (estimate) | at most 1 |
| Simple commands handled locally | 17 of 27 | 97% correct, at least 90% covered |
| Wake to action finished, local | median 6.5 s, p90 8.8 s (n=17) | |
| Wake to action finished, via the cloud | median 28 s (n=9) | |
| End of speech to action finished | 3.4 s on clips ended by silence (n=4); roughly 5 s on capped clips (estimate) | median 1 s, p95 2 s |
| Microphone dropouts | about 4.5 h in 7 days, ended only by a restart | noticed and recovered within 1 min |

- 27 of the 30 simple commands since 2026-12-20 were about the lights.
- The request clip ran to its 3.5 s cap in 55 of 83 wakes: the fixed loudness threshold rarely sees silence.
- `_activate` awaits `_settle_local_transcript` (3 s bound) and may await `_wait_for_wake_followup` (5 s) before
  it reads the finished request clip. Measured extra wait: median 0.75 s, p90 3.06 s (n=83).
- Long-run misses: detector never fired 45%, name check rejected 40%.
- No recorded room days, replay harness or sealed test set exist. Full audio of simple commands is not kept.

## Root causes

1. Recognizing the name and a few commands is done as free dictation in any language, then matched as text.
2. Changes are judged on single incidents. The score counts waking, not the right thing happening.
3. Plumbing: silent microphone dropouts, and waits that do no work.

## Steps

Each step ships alone, and stops if it misses its number.

| # | Step | Number that decides it |
|---|------|------------------------|
| 0 | Microphone health: alert and recover when captured audio falls below real time; find the cause of the dropouts | A simulated dropout recovers within 60 s; no unnoticed dropout in 7 days |
| 1 | Remove waits: read the request clip first, use a speech detector instead of a loudness threshold, catch a command that ended before the wake fired, send lights without rereading the hub first | At least 1.5 s off the median, with no more wrong actions |
| 1b | Second opinion: when a confirmed wake's request matches no command, ask Gemini Decision 2 which command the transcript most likely was, before opening the conversation. Text first; the request audio only if it wins on real clips | On real fallen-through requests, at least half rescued with no wrong action; adds at most 0.3 s |
| 2 | The exam: keep full request clips, record 7 room days (with consent), a guided family session, and a replay of the whole path from call to action. Part of it is sealed from the agents | Replay agrees with at least 95% of known live decisions on 100 real episodes |
| 3 | Microphone chip's speech-recognition output (`AEC_ASROUTONOFF`) against today's output, same calls | At least 5 points more calls caught at equal false wakes |
| 4 | Command ear: a small local recognizer for about 12 intents with an "unknown" answer, lights first | At least 97% correct when it acts, at least 90% coverage, on 200 real commands |
| 5 | Name ear: an audio classifier replaces the transcript name check; then a new detector | At least 96% of calls kept with at most 0.2% of non-calls passed |

After 4 and 5 win in shadow mode, delete what they replace (second look, language retries, misheard-word lists,
missed-answer workaround). Not before.

## The loop

Every night on the mini: gather failures, generate variations, train or change several candidates, replay all of them
through the exam, and put the best in shadow mode. A person approves each live switch.

- Synthetic speech is for training only, never for passing. Earlier synthetic scores of 400/400 became 19/30 on
  real calls.
- Agents never see sealed clips or per-clip errors, only totals. The set rotates monthly.
- Agents may change anything offline. Live switches, chip settings and recording need a person.
- No new rules added for one bad interaction; the failure becomes an exam question.

## Experiments on the side

- **Night rig:** a speaker replays real calls at Richie in an empty room, so agents test the real microphone.
  Good for regressions and timing, weak evidence for children's voices.
- **Sofa microphone:** a cheap USB microphone near the sofa feeding the same path. Keep if it catches 10 points more.
- **"Oye Richie" as an extra phrase:** a longer name is easier to detect. Plain "Richie" keeps working.

## Risks

- Recorded room days are sensitive: local only, visible switch, deleted once cut.
- Samples are small; report intervals and do not tune on the sealed set.
- The chip test changes a hardware setting: read and restore the current values, and do not save them to the chip.
  The XMOS manual could not be opened on 2027-01-01, so firmware behaviour is unconfirmed.
- Distant children with a loud TV will probably stay worse than a commercial speaker.

## Test strategy and documentation

Regression tests for steps 0 and 1 in `tests/test_hybrid_runtime.py` and the audio tests, then the full gate. Update
`hybrid-runtime.md`, `wake-word.md`, `wake-learning.md` and `quick-commands.md` with each step.

## Progress log

| Date | Update |
|------|--------|
| 2027-01-01 | Built steps 0, 1 and 1b on `feat/dependable-commands`: [microphone recovery](../features/microphone-health.md), [fewer waits](../features/quick-commands.md), and the second opinion, which only logs. The lamps are still read, only earlier. The dropouts come from USB audio restarts that leave the SDK's pipeline stuck. mypy and ruff clean, 3,966 tests passed. Astra's review found five problems, all fixed: speech during a pipeline restart, a guess running a sleep routine, two stale lamp readings and an unread error. A speech end judged against the caller's own level was dropped: on 207 saved clips it saved 0.18 s and lost words in 13. The hub's connections are now opened while the request is spoken: seven requests in 0.09–0.19 s against 1.5–1.7 s, measured on the hub. Live numbers need a deployment. |
| 2027-01-01 | Consultations and measurement done; plan drafted. At 22:45 the microphone had been dropping about 94% of audio since 20:32; not restarted. |
| 2027-01-01 | Eduardo restarted Richie. Probed decision models with synthetic data only, one prompt, not tuned. Text (20 transcripts, 8 of them garbled or unsupported commands): Gemini Decision 2 18/20 right at a median 110 ms, OpenAI Decisions (`gpt-6-luna`, no audio input) 14/20 at 169 ms; on those 8, 8 and 5. Gemini's two errors were harmless-sounding sentences taken as commands, one at 0.89 confidence. Audio (210 clips, macOS voices, median 288 ms, p90 454 ms): right command at 0.5 confidence 36/38 quiet, 30/38 with TV speech 10 dB below, 19/38 at 3 dB; it acted on some negated commands. Name heard 40/50, 36/50 and 14/50, no false names in 60. Not suitable as the name check, which would also send rejected room audio to the cloud about 970 times a day. |
