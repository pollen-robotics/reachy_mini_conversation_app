# Plan: Measure the wake word, then improve it every night

- Status: `in-progress` (build steps 1–4 live on the Mac mini since 2026-10-31 17:58; first night 2026-11-01 02:15)
- Last updated: 2026-12-29
- Feature docs: [Wake learning](../features/wake-learning.md), [Wake word](../features/wake-word.md),
  [Hybrid runtime](../features/hybrid-runtime.md),
  [Wake clip capture](../features/wake-clip-capture.md), [Phone admin app](../features/phone-admin-app.md)
- Related: [Catch "Ri-chi" calls](missed-calls-spanish-richi.md), [Wake clip capture](wake-clip-capture.md),
  [Name check](wake-name-check.md), [Qwen speech engine](qwen-speech-engine.md), [Phone admin app](phone-admin-app.md)

## Problem

Each fix for missed calls has raised false wakes, and each fix for false wakes has brought misses back:

- the threshold went from 0.97 to 0.3;
- name checks were added, then a "trusted wake" shortcut, then that shortcut was narrowed;
- the Richi head and open-segment checks came next, then TV strict mode.

Every change was judged on one day's anecdotes, with no fixed measurement, so each one moved along the trade-off
between misses and false wakes instead of improving both.

What the logs and clips show (2026-10-29 to 10-31):

- **The first stage is weak for this household.**
  - On 10-30/31 the wake heads fired 732 times and the name check passed 47 (6%).
  - The Richi head fired 369 times on 10-30, against official33's 84.
  - official33 scored 0.00 on 10 of 14 Spanish "Ri-chi" calls.
  - On 10-30 the transcript caught 52 calls the wake heads never fired on.
- **The name check limits recall too.** In the 2026-10-29 benchmark, Qwen heard the name in 19 of 28 real calls
  (0.6B) and 15 of 28 (1.7B).
  - Recall multiplies across the two stages, so 19 of 20 needs about 97–98% at each stage.
  - False wakes are non-call fires times the check's false-pass rate. At about 400 non-call fires a day, 1 false
    wake a day needs a false-pass rate of 0.25% or less.
  - Neither stage alone can reach the targets.
- **Misses are invisible.** Clips are saved only when something fires or the transcript catches the name. A call
  nothing caught leaves no trace, and we learn of it only from complaints.
- **The paths block each other.** After every fire, the wake head stops scoring while the name is checked, resets
  (about 1.3 s blind) and clears the clip buffer (`hybrid_runtime.py` `_observe_acoustic_frame`, `activate`). The
  open room segment is closed at the wake, so the transcript wake probably cannot rescue a call the check
  rejected (to confirm with a test). A repeated call can land in that gap.
- **Clips are hard to label.** Nothing ties a fire's clip, head, name check and request together. Clip names carry
  only the highest scaled score, and the Richi head's scaled maximum is 0.33, so the heads cannot be told apart.
  Wake clips end at the fire, so audio after it is missing.

## Targets and decisions (agreed 2026-10-31)

| Question | Choice |
|----------|--------|
| Calls | At least 19 of 20 call episodes answered the first time, counted per speaker group and condition (TV, music, kitchen, quiet), not only overall |
| False wakes | At most 1 a day |
| Consent | Capture keeps running; labelled clips are kept past the 14-day purge. Eduardo decides for the household |
| Enrolment | Each person records about 2 minutes of calls around the room |
| Cadence | A new model is trained every night and runs in shadow mode; Eduardo approves every swap |
| Eduardo's part | Everything he or Adriana needs to do happens in the phone admin app: fast, a minute or less, with a push reminder |
| Patch freeze | No threshold, alias or rule tweaks until the scoreboard exists |
| Privacy | Audio stays on the Mac mini (clips play on the two admin phones over Tailscale and are never stored there); no transcripts are stored or logged |

A "call episode" merges the repeats of one call ("Ricci! Ricci! Ricci!") and every clip of the same moment.

## The nightly loop

Quiet hours (21:30–07:00) are when Reachy doesn't listen, so the GPU is free. A LaunchAgent runs the loop at
02:00, on the mini, with nothing leaving it.

```mermaid
flowchart LR
  Day["Day: live model wakes Reachy<br/>shadow model only logs"] --> Night
  People["Phone: missed me, clip answers,<br/>voice recordings"] --> Night
  Night["02:00: label, train challenger,<br/>score champion vs shadow"] --> Ready{"Shadow better on calls,<br/>no more false fires?"}
  Ready -- yes --> Ask["Push: new model ready"] --> Approve{"Eduardo: Switch?"}
  Approve -- Switch --> Live["Becomes the live model<br/>(Undo for 7 days)"]
  Ready -- no --> Day
  Approve -- "Not now" --> Day
  Live --> Day
```

Each night:

1. **Label.**
   - Merge the day's clips into episodes by time.
   - Add the people's answers (clip checks, "missed me", recordings).
   - Run Qwen on the rest as a feature (never as the label).
   - Pick tomorrow's clips to check: the ones where the signals disagree, plus a few random ones, at most 10.
2. **Score yesterday's shadow model against the live model on the same live audio:**
   - its fires on everything heard, by condition;
   - the calls it caught among the day's labelled episodes;
   - how many of its extra fires the name check would have passed (replayed on its clips).
3. **Ask for a swap** if the shadow model has run at least one full day and:
   - it catches more calls, beyond a margin set in advance;
   - it doesn't fire more on non-calls, within its margin.
   One push a day at most, with the plain-language numbers.
4. **Train a challenger** on all labels so far: fine-tuned from the live model, plus the same shape from scratch.
   Train on all days except the dev days; the better on the dev days becomes tomorrow's shadow model if it beats
   the current shadow model there.
5. **Write the scoreboard** for the app's card: this week's calls answered the first time, false wakes a day, by
   person group and condition.

**Shadow mode** is a third head on the same feature stream as the live heads:

- It never wakes Reachy.
- When it crosses its threshold, it logs `Shadow wake` with its score and saves a clip (kind `shadow`, with
  post-roll).
- When a live head fires and the shadow model stays under, the record shows that too.
- It costs one tiny MLP per 80 ms.
- This measures its false fires on every hour of real audio, which saved clips alone cannot.

**Swapping** copies the model into place, keeps the last five, and restarts Reachy the next time he is asleep or
idle. Undo stays on the card for 7 days.

## In the admin app

Everything Eduardo or Adriana does for this happens on the phone, in under a minute, with the fewest taps.

### Home: the "Wake word" card

- **What it shows.** This week's score in one line ("47 of 49 calls answered first time · 0.6 false wakes a day ·
  goal 95% and 1"), a sparkline, and a badge for what's waiting ("6 clips · new model").
- **Where it leads.** Tapping it opens the Wake word sheet: the things to do first, then the score by person and
  condition, the model history with Undo, and the recording switch.
- **No new tab.**

### "He missed me": three ways, all a second or two

- **Phone.** A big "He missed me" button on Home, and the same as an Android home-screen shortcut (long-press the
  Reachy icon). It marks the last 60 s. The answer: "Got it, he'll learn from it tonight."
- **Voice, for everyone including the kids.** After he finally wakes, say "you didn't hear me" / "no me
  escuchaste". A local command marks the 60 s before the wake. Reachy answers "Sorry, I'll learn that one" and
  carries on.
- **Antenna.** An antenna wake within 10 s of speech is marked as a likely miss automatically.

A marked miss is looked for in that 60 s at night. Unless it is certain, it goes into the clip check as "Is this the
call?" with the 3 s around the best guess.

### Check clips: about 1 minute a day

- **How it works.** A stack of cards, one clip each, 2–6 s. The clip plays on its own, with a waveform. Answer with
  two big buttons or a swipe:
  - "Called Reachy" (right);
  - "Didn't" (left);
  - "Not sure" (down) skips.
- **Size.** 10 at most a day, in priority order. The last card says "Done: 8 checked. Reachy learns from these
  tonight."
- **Who.** Either admin can answer. Adriana is best placed for Spanish calls, and each answer records who gave it.
- **Push.** At the reminder time (default 19:30, never in quiet hours), only when there are clips: "6 clips to
  check, about a minute". Android buttons: "Check now" / "Tomorrow".

### New model ready: one tap

- **Push.** "A better wake model is ready: it caught 5 more of yesterday's 41 calls, with no more false wakes.
  Switch?" Android buttons: "Switch" / "Not now". "Switch" works straight from the notification.
- **Card.** It shows the same numbers, before and after, per person group, and the false fires a day, with "Switch"
  and "Keep current".
- **Undo.** It stays on the card for 7 days.
- **Not now.** The model stays in shadow and asks again only when its numbers change.

### Teach Reachy your voice: 2 minutes per person

- **Starting it.** From the Wake word sheet, or a person's card ("Record their call"). Pick who; kids are recorded
  with a parent holding the phone.
- **The prompts.** The phone shows big prompts one at a time: "Stand by the sofa. Call him like you normally do."
  Then "from the kitchen", "louder", "quietly", "in a sentence: 'Richi, apaga la luz'", "from the hallway",
  "with the TV on".
- **Recording.** Reachy records on his own microphones, never the phone's, and doesn't answer while recording.
- **Feedback.** A level meter shows he heard it, a tick and a count follow ("7 of 20"), and a quiet one gets
  "Again, a bit louder?".
- **Monthly push.** "2-minute voice refresh? Lucía hasn't recorded yet."

### Record the room for 7 days

- **The switch.** One switch with an end date. While it's on, Home shows "Recording the room: 4 days left" with a
  stop button.
- **What happens to it.** The audio stays on the mini and is deleted once the test set is cut.

### Notifications policy

- At most one wake-word push a day, bundled ("New model ready, and 6 clips to check"), at the reminder time.
- Nothing during quiet hours.
- A setting turns them off or moves the time.
- iPhone shows the same notifications without the buttons; tapping opens the right card.

### Wake sensitivity slider

The Settings slider (`LOCAL_ACOUSTIC_WAKE_THRESHOLD`) is a hand dial of the kind that caused the swinging.

- While the loop runs, it is replaced by the scoreboard and the model history. The operating point is chosen from
  measured curves and offered as a swap.
- Changing it by hand is still possible from `.env`, and every change is noted on the scoreboard.

## Phases

### 1. Measure what happens (code, no behaviour change beyond blind spots)

- **One record per fire.** Each acoustic fire gets an id. It is logged with every head's raw score, the head that
  fired, which name-check models ran and what they decided, trusted or not, the request (length only), and the
  context: TV on, Reachy's own music playing, the direction-of-arrival reading, and loudness. Clip file names carry
  the id and the head.
- **Better clips.**
  - Fire clips include 1.5 s after the fire (the write is delayed).
  - Every successful wake saves the 10 s before it, so a call that had to be repeated shows up.
  - A rejected fire no longer clears the clip buffer.
- **No blind time.**
  - The wake head keeps its stream state across a rejected fire instead of resetting.
  - A test confirms whether the transcript wake sees a rejected call's segment. If it doesn't, fix that.
- **Lost audio.** Log the spans when listening stopped (dropped frames, the detector disabled, dropped STT
  segments), and log the hours listened each day.
- **Shadow head.** Support for it in the detector.

### 2. Ground truth from people (admin app)

"He missed me" (phone, voice, antenna), the clip check, enrolment and the reminder push, as designed above.

- **The name check is never a label.** Its verdict is only a feature.
- **Automatic labels come only from:**
  - a request that was followed and answered (a call);
  - a "missed me" mark (a miss);
  - the clip check (both).

### 3. Nightly loop with shadow mode and approved swaps

As designed above. Until the recorded days exist, promotions rest on two numbers: shadow fires on live audio, and
calls caught on labelled episodes.

### 4. Recorded days and the scoreboard

- **Recorded days.**
  - Record 7 full days of the room as FLAC on the mini (about 1–1.5 GB a day), using the app's switch.
  - Keep a continuous log of the wake head's input features (not audio) as cheap ongoing telemetry.
- **Replay harness.** It runs the whole path offline: heads, name check, trusted rule, transcript wake, and how they
  interact, including blind time. It replays:
  - the recorded days, to count false wakes a day by condition;
  - the labelled call episodes, to count calls answered the first time by speaker × condition.
- **Comparisons.**
  - Paired comparisons on the same audio, with the "no worse" margins set in advance.
  - Confidence intervals: 57 of 60 is somewhere between 86% and 98%.
  - A dev set for nightly work; a sealed test set used monthly and rotated.

### 5. A better name check

- **First,** measure the leftover hint-echo rate. Also compare Qwen with and without the hint, and a name-likelihood
  score in place of the transcript regex, on the scoreboard.
- **Then a learned verifier that runs only on fires.**
  - A pretrained multilingual audio encoder (for example a Whisper-base encoder or WavLM-base+) with a small head,
    fine-tuned on household calls.
  - It scores the audio from 2 s before the fire to 0.5 s after it.
  - It aims for about 10–50 ms per fire on the M1, with a calibrated score and no hint echo.
- **Rollout.** It joins the nightly loop and goes through the same shadow mode and approved swaps.

### 6. One wake head with a fire budget

- **Goal.** One head with a budget of about 30 non-call fires a day at 97–98% call recall, evaluated
  leave-one-day-out.
- **Decision point.** If heads on the frozen openWakeWord features cannot reach that, change the front end.
- **Trusted shortcut.** Recalibrate it whenever the live head changes, until phase 7 replaces it.

### 7. One fitted decision

- **Inputs.** One calibrated decision over:
  - the head score and the verifier score;
  - TV on, and Reachy's own music playing;
  - direction of arrival compared with the TV's bearing (a feature, not a gate);
  - loudness.
- **Operating point.** Chosen from the curve to meet both targets.
- **What it replaces.** The trusted shortcut, TV mode and the separate thresholds.

## Build order

1. **Measurement.** Phase 1 (one record per fire, clips with post-roll and pre-roll, no blind time, lost-audio log,
   shadow head support), plus:
   - a continuous log of the wake head's input features, about 200 MB a day, kept 30 days;
   - "missed me" by voice and phone.

   The feature log supplies every hour of room sound as non-calls and measures any head's fires on full days.
   Round 2 showed both are missing. Step 1 is small, and it starts collecting the right data at once.
2. **Clip check.** The Home card, the clip check and the reminder push, with nightly labelling.
3. **Enrolment.** The guided recording; then each person records once.
4. **Nightly training.** Training, shadow mode, and the approval push and card, with Undo.
5. **Recorded days and the replay scoreboard.**
6. **Later.** The verifier, then the fitted decision.

## Considered, not chosen now

- **Always-on streaming keyword spotting with an ASR.** The open-segment checks already do this, and it has the same
  name-recall weakness. The sherpa checkpoint scored 0 of 30.
- **Camera / face presence as a prior.** Calls often come from other rooms.
- **Speaker verification.** It is weak on a 0.5 s word and rejects guests. At most a TV-mode feature in phase 7.
- **Echo cancellation of Reachy's own Spotify.** The Mac has the exact reference, but it does nothing for the TV or
  the Echo. Count fires during playback first.
- **"Oye/Hey Reachy" as the phrase.** This is the biggest acoustic lever against false wakes, but it's a household
  decision. It could be added as an extra phrase later.

## Round 2 training (2026-10-31, before the scoreboard)

The household asked for one training round now with the five days of clips. **Result: not switched in.** It
catches calls today's heads miss, but it fires far more often on ordinary room sound.

- **Labels.** From the app log, checked with Qwen 1.7B. A "not a call" clip within 20 s before a heard name or a
  transcript catch is left out, since Qwen misses many real calls.
- **Split.**
  - Clips from 2026-10-30 17:00 on are the test set, fixed before any score was seen.
  - Validation uses whole hours of the earlier days.
- **Variants.** official33 fine-tuned at two learning rates, plus the same shape and a wider head trained from
  scratch.
  - Each variant's threshold is the lowest one whose false fires on validation stay within the live pair's.
  - Training data adds macOS voices in en/es/it/pt, some pitched up like children, over room audio from the training
    days.
- **Limits.**
  - Clips were chosen by the live heads, so a new head's false fires on unrecorded audio cannot be seen. This round
    cannot estimate false wakes a day.
  - Holdout-30 is a weak check that English isn't forgotten: a Mac mic, one adult, and already used once.
- **Deploying.** If it is clearly better, it replaces only the Richi head, as the extra head. The name check still
  gates every wake it causes, and its scaled score cannot reach the trusted shortcut.

### Data

- 4,251 clips labelled.
- Fit: 3,729 clips, 357 real call windows, 128,896 non-call windows.
- Validation: 14 of 74 hours.
- Test: 966 clips.
- "Not a call" clips left out because a call came within 20 s: 54 in training, 61 in the test period.

### Validation

Every variant fit the false-fire budget at its lowest threshold (0.2), so the budget did not discriminate:

| Variant | Calls (16) | False fires |
|---------|------------|-------------|
| Fine-tuned official33, 1e-4 for 15 epochs (chosen) | 15 | 157 |
| Fine-tuned, 3e-4 for 30 epochs | 11 | 45 |
| From scratch, width 32 | 12 | 102 |
| From scratch, width 128 | 6 | 32 |

### Test (2026-10-30 17:00 → 10-31 15:30)

| Clips | Live pair | official33 alone | New @0.5 | New @0.9 | New @0.95 |
|-------|-----------|------------------|----------|----------|-----------|
| Calls a live head caught (19) | 19 | 9 | 17 | 11 | 10 |
| Calls only the transcript caught (36) | 0 | 0 | 23 | 15 | 11 |
| Random room samples (107) | 0 | 0 | 16 | 3 | 2 |
| Labelled near misses, no name (482 of 6,995 saved) | 0 | 0 | 239 | 76 | 40 |
| Live fires the name check rejected (322) | 320 | 179 | 113 | 44 | 24 |

### Reading

- **Biases.** The first row favours the live pair: those clips exist because it fired, and they end at its fire. The
  second row is the opposite. Only the random room samples are unbiased.
- **What it means.** At a setting that catches noticeably more calls, the new head fires on 3–15% of random 4-second
  room samples, where the live pair fired on none. Counting the near misses it would turn into fires, it would fire
  roughly twice as often as today's heads, or more, at any setting that gains calls.
- **What it shows.** The Spanish calls are learnable from household audio: 23 of 36 calls only the transcript
  caught. But the training set has too little ordinary room sound: one 4 s sample every 10 minutes. The validation
  budget, counted on clips the live heads chose, could not see the problem.
- **What needs to change.** Two things:
  - all-day non-call data, so a continuous feature log moves into build step 1;
  - fire counts measured on full days (shadow mode), before any head is trusted.
- **Not done.** Holdout-30 was not run, since the head is not being switched in.

## Acceptance criteria

- [ ] Phase 1 shipped; one fire's records can be joined by id; blind time after a rejected fire is gone.
      (Built and unit-tested 2026-10-31; live check pending.)
- [ ] "Missed me" works by voice, button, shortcut and antenna; the clip check takes a minute or less for 10
      clips on a phone; the reminder push arrives once a day at most and never in quiet hours. (Built; phone
      check pending.)
- [ ] Each person has recorded once.
- [ ] The nightly loop runs unattended; a shadow model's daily fires and caught calls appear on the card; a swap
      happens only on Eduardo's "Switch", and Undo restores the previous model. (Built; first nights pending.)
- [ ] Seven recorded days and the sealed test set cut; the replay harness reproduces the live counts for a
      recorded day within a stated margin; today's setup measured as the baseline.
- [ ] Both targets met on the sealed set and in live counts for two consecutive weeks.

## Risks

- **Privacy.**
  - The recorded days are continuous audio. They stay on the mini, are deleted once cut, and are started and
    stopped by a visible switch.
  - Clips play on the admin phones and are never cached there.
- **Selection bias.** Clips only exist where the live path reacted. Shadow mode, the recorded days, "missed me" and
  enrolment are the counterweight.
- **Small numbers.** A few dozen calls a day gives wide intervals. Count episodes, compare paired, set margins in
  advance, and only ask for a swap when the gain is clear.
- **Chasing noise.** A nightly loop learns from fresh, noisy labels. Human answers outrank automatic ones; nothing
  goes live without Eduardo's tap; Undo is one tap.
- **Kids.** Children's voices are probably the weakest for both the English-trained front end and the ASR.
  Report them as their own group.
- **Reminder fatigue.** One bundled push a day at most, only when there is something to do, and it can be turned
  off.
- **Shared GPU.** Heavy jobs run during quiet hours.

## Progress log

| Date | Update |
|------|--------|
| 2026-10-31 | Targets, consent, enrolment and patch freeze agreed. An independent review moved the name check and labels to the front: the check misses many real calls, so it cannot label clips, and each rejected fire leaves about 2 s of blind time. Round 2 training started. |
| 2026-10-31 | Cadence set to nightly training with shadow mode and swaps Eduardo approves. Everything people do (missed me, clip check, enrolment, approving swaps) is designed into the admin app with one daily reminder push. |
| 2026-10-31 | Round 2: an official33 fine-tune catches 23 of 36 calls only the transcript caught (at 0.5), but fires on 3–15% of random room samples where the live pair fired on none; not switched in. The continuous feature log moves into build step 1. |
| 2026-10-31 | Built steps 1–4 on their own branch (another session was editing `hybrid_runtime.py` in the main checkout): one record per fire (`events.jsonl`) with clips of 10 s before and 1.5 s after, no deafness after a rejected wake (`rearm`), the feature log, shadow heads, "missed me" (voice, phone, antenna), recordings of the name (`/wake/take`), the nightly job (`reachy-wake-nightly`) with the trainer script, and the admin app's card, clip check, switch/undo and daily reminder. See [wake-learning.md](../features/wake-learning.md). |
| 2026-10-31 | Deployed (`3a6795d`, then `9db7b37` for owner-only folders) after merging main's game host: all 2,853 tests, ruff and mypy green. On the mini: `WAKE_LEARNING_ENABLED=1`, `WAKE_TRAINER_PYTHON` set to the retrain venv, `WAKE_REMINDER_TIME=19:30`, LaunchAgent `com.eduardo.reachy-wake-nightly` at 02:15. A manual night seeded the live head (`reachy-richi`, 0.9). After the restart the log shows "Wake learning enabled: live head reachy-richi, shadow head none", feature files are written (`0700` folders), events are recorded, and the control API (`in_call`, `/wake/take`, `/wake/missed`) and the admin app's `/api/wake` answer. Not yet seen: a real night with labelled days, training (needs two days of the feature log), a clip check or push on a phone. |
| 2026-10-31 | Fixed (`a6c93d3`, deployed 20:09): openWakeWord's float32 scores could not be written to the JSON event log, so the first near miss after each start raised a TypeError and the runtime switched the acoustic wake off (17:58–20:09; only the transcript route woke him, and the feature log stopped with it). Scores become plain floats at the model, and a record that cannot be written is skipped. |
| 2026-10-31 | False wakes marked by the household: "no estábamos hablando contigo" (and variants, en/es/it/pt) as a silent quick command, `end_conversation(not_for_me=true)` in a conversation, and "Woke for nothing" in the phone app note `said: "not_called"` on the latest wake; a sleep within a minute of a wake notes `slept_after_s` and, with no name in its clip, counts as false. Until now every wake that woke him was a call for training and scoring, so a false wake taught the next head the noise and hid its own fire. A wake where nothing was asked and no name was found is now unknown until answered, not a call. |
| 2026-11-01 | The first real night did nothing. It labelled 243 clips by 02:20, then stopped on a macOS prompt to read `~/Documents`, where the main model was. Reachy starts through Terminal, which already had access; the LaunchAgent's Python did not, and earlier manual runs over SSH did. The models were copied to `~/.local/share/reachy_mini_conversation_app/wake-models/` and `.env` repointed; the night now refuses to start with models in Documents, Desktop or Downloads. Its name check also took only "Reachy", without the live check's spellings ("richi", "ricci"…), and found the name in 0 of 243 clips; with them it found it in 6 of the 14 clips where the live check heard it (1 without). Each night now logs the count. Training was not due yet (it needs two days of the feature log). |
| 2026-11-01 | Two layers, Eduardo's call: he wakes whenever he hears his name, to him or about him, and decides afterwards whether to answer. The clip check asks "Did someone say his name?" and, after a yes, "To him or about him?" (`mention`). Both are his name for training and for scoring heads; only "No" teaches "no". "Not for me" over his name is now a mention (it was a negative on his name), and with no name found it is asked about instead of guessed, like a sent-away or empty wake. False wakes count only wakes where nobody said his name; the scoreboard adds `mentions` and `spoke_about`. A clip written into a newer list is asked again, which re-opened the 6 clips already answered. The "decide whether to answer" layer is next. |
| 2026-11-02 | The first real training ran (02:15–02:58): a challenger trained on 2026-10-31 caught 18 of 76 names on 2026-11-01 against the live pair's 29, at every threshold fewer, and was discarded. The scoreboard showed 34 false wakes on 2026-11-01, all but one from "Woke for nothing" taps; 24 came through the room transcript. Replays traced those to the room model's name hint (see wake-word.md); its hint drops "Richie" and the transcript is ignored while Spotify plays. Known gaps: 14 transcript wakes with nobody talking to him afterwards still count as calls answered, and 7 real transcript wakes saved clips under 3 s (their segments ran 8–50 s), too short to learn from. |
| 2026-11-03 | The second challenger (trained on 2026-10-31 and 11-01) caught 10 of 58 names on 11-02 against the live pair's 19. Cause: a transcript wake's time, when its sentence ends, was taken as his name, so about half the names training and scoring used (38 of 89 on 11-01, 31 of 66 on 11-02) were the wrong second. Now only a name located in the clip counts, and with none the sentence is unknown. The scoreboard also counted a name inside the wake's own sentence as an earlier missed call. On 11-02 after the room-hint change, 12 names went unanswered; replayed, the old hint would have heard 8 and the new one 6. |
| 2026-11-03 | Base sets, judged on 2026-11-02's 34 names (live pair: 20 caught, about 410 fires a day): the house alone, 14 at about 410; plus the Richie head's set (`WAKE_BASE_SET`), 16 at about 350 or 21 at about 750; plus 250,000 ACAV100M windows from openWakeWord's negative features, worse (18 at about 610 at best), the house's own hard sounds being outnumbered; plus 50,000 instead, 18 at about 340, the best so far and kept as the mini's base set. No challenger has yet caught more without firing more. |
| 2026-11-04 | Added 150 of the 155 September Mac-microphone calls (Eduardo 100, Adriana 50; 80 had trained official33's line, 75 never trained anything) as household recordings; with them the challenger did worse on 2026-11-03's 39 calls (live pair 22 at about 416 fires a day; challenger 15 at about 358, or 20 at about 1,020). The main head peaks a median 0.4 s after the name end the name check finds (97 of 140 recordings within 0.3–0.6 s), so training had labelled calls before the head could tell. Shifting the labels 0.4 s later: 23 at about 618 at 0.95 instead of 15 at 358; at stricter thresholds 23 at about 430 (0.97), 22 at about 332 (0.98), 22 at about 288 (0.985). The first challenger to match the live pair's calls on fewer fires. Nightly now tries thresholds up to 0.99, labels 0.4 s later, and keeps a challenger that catches as many calls on clearly fewer fires (shadow 90%, switch offer 80%). |
| 2026-11-05 | "Richi, lights" (0.9 s) was dropped: the live head fired 0.6 s in and the name check heard half a word; the transcript backup woke him without the command. Replaying the 490 rejected wakes of 2026-11-04/05, the name check found the name in 3 cut at the fire and 5 with 0.3 s more. A missed name with a voice still going after the fire is now checked again with 0.4 s more. |
| 2026-11-05 | The shadow house-20261104 (tuned on 2026-11-03) caught 15 of 2026-11-04's 37 calls at about 146 fires a day; the live pair caught 24 at about 258. The night's challenger, tuned on 2026-11-04 alone, also caught 15. Challengers are now tuned on the newest two days and trained on the rest. |
| 2026-11-05 | Trained on 2026-10-31 to 11-02 and scored on 2026-11-03/04 (76 calls): started from the live head's weights, 44 calls at about 307 fires a day; from the main head's, 35 at about 216 (live 46 at about 352, shadow 37 at about 231). Challengers now start from the live head, and one replaces a shadow that is behind the live pair when it catches more calls than that shadow within the live pair's fires. |
| 2026-11-06 | Of 2026-11-05's 10 false wakes, one was a call (the name said twice and nothing after; the night's name check missed it), four came through the acoustic route and five through the room transcript (TV or radio 2, noise 1, conversation 2). In the four, the wake head fired on talk and the name check turned a word or two in its 2.5 s window into the name; with 0.4 s more audio three of them lost it. None of the ten was offered for checking: the ten-clip queue fills with rejected wakes first. |
| 2026-11-06 | Replayed the name check on 2026-10-31 to 11-05 (1,063 acoustic wakes: every wake that woke him or held a name, plus 150 others a day; a second speech server with the same models): 85 named wakes (49 confirmed by a person), 78 wakes without a name. Today's check passes 77 named and 45 without, the antennas moving a median 0.41 s after the fire (p75 0.87 s; timings inflated by the shared GPU). A second look, requiring the name again in the window plus 0.4 s (or 4 s before to 0.8 s after), passes 75–76 named (all 49 confirmed) and 25–27 without, and run while he listens it adds no delay. The accurate model alone passes 74 named (38 of 49 confirmed) and 27 without at a median 0.55 s (p75 0.74 s): slower for most calls, so not taken. The remaining delay is the head firing about 0.4 s after the name and the accurate fallback for the half of calls the fast model misses. |
| 2026-11-06 | Built the second look from the replay: once the name check passes and he reacts, both models listen again with 0.4 s more after the fire, then 4 s before and 0.8 s after; if neither hears the name, the wake is dropped before a command runs or the conversation opens. The cue is not delayed. Expected about 3 fewer false wakes a day through the acoustic route; the room-transcript route is unchanged. Deployed on the Mac mini; the next nights' scoreboard shows whether calls are lost. |
| 2026-11-06 | First hour live (14:34–15:42): 3 acoustic wakes passed the name check; the second look kept 2 and dropped 1 that looks like room talk (no name in the room transcript, nobody called again). The dropped one kept the antennas up 5.6 s until the speaker stopped; at Eduardo's request a failed look now stops the request clip at once. |
| 2026-11-09 | Room-transcript wakes, 2026-10-31 to 11-08: 318 woke him (about 35 a day). The scoreboard counts 72 as false wakes (22 answered, 50 told off with no name overnight) and 39 as calls (13 answered, 26 with a name overnight); 204 had no name overnight and nobody told him off, and count as calls. The room transcript is made from speech frames only, pauses cut out (`AmbientContextProcessor._append_speech_frame`); the same audio unspliced makes the fast model hear the name in only 8-10 of 60 sampled wakes. Replayed on a second speech server, the accurate model on the sentence or its whole clip keeps all 13 answered calls and 24 of 26 named ones, lets 4 of 72 false wakes through, and drops 192 of the 204 unsure ones (median 0.56 s). Of 78 unsure ones with a conversation record (since 11-05), nobody spoke in 30, one turn in 16; read by hand, about 8 of the other 32 were real calls (a recipe, the lights, the weather, a voice message) whose name neither the night nor the accurate model found. So the check would cut most of the room-transcript wakes and lose a call or two a day; the unsure ones need answers before it is switched on. The scoreboard undercounts false wakes by counting them as calls. |
| 2026-11-09 | At Eduardo's request, the accurate check of room-transcript wakes runs on trial first: each one's verdict is recorded (`transcript_check`) and nothing changes; up to four a day of the wakes it doubted go into the clip check (`TRANSCRIPT_CHECK_QUESTIONS`). After a few days, compare its verdicts with the answers and the conversations, then decide whether to switch it on. |
| 2026-11-09 | Eduardo offered to check up to 30 clips a day, a few at a time: the clip check now holds 30 (`QUEUE_SIZE`), 15 of them transcript wakes the trial check doubted (`TRANSCRIPT_CHECK_QUESTIONS`), and the reminder and card say how long it takes (about 10 s a clip). |
| 2026-11-11 | Trial results (2026-11-09 to 11-11, 98 room-transcript wakes): the check heard the name in 9 (6 calls, 1 false, 2 unknown) and doubted 89 (37 false, 1 call, 51 unknown; 43 of those unknown ended with nobody really talking to him). The one doubted call got through 23 s later by the wake model; the 7 doubted wakes followed by a real exchange were children playing along with a wake nobody asked for, or someone asking something once he was up. 55 of 94 of these wakes came right after a household name the room transcript had just heard. At Eduardo's request the check is switched on: a doubted room-transcript wake is dropped before any command or conversation, and up to 15 a day of the dropped ones stay in the clip check. Expect about 30 fewer false wakes a day; watch the dropped ones' answers for calls. |
| 2026-11-12 | The live head is now `house-20261108` at 0.9 (was `reachy-richi` at 0.9), switched by hand at Eduardo's request. On its unseen days (2026-11-08 to 11-11, 111 names) the shadow at 0.9 caught 77 against live's 66 at 303 fires a day against 330; call by call 22 only it caught, 11 only live (exact McNemar p = 0.08). 0.9 picked on two days and tested on the other two beat live both ways. The nightly never offered it: it compares the shadow only at the threshold it was made with (0.85, 450 fires a day). `reachy-richi` runs as the shadow, its `created` set to the switch so it is scored only on days after it; a switch back is offered if it wins. Undo from the phone app; the records before the switch are kept on the mini. |
| 2026-11-14 | Why the wake name check turned calls away (2026-11-07 to 11-13: 37 rejected wakes whose clip held the name overnight). By the household's answers, the 13 with the name 2.4-8.6 s before the fire were all not calls or mentions (the night's labels were wrong there; the scoreboard already follows the answers), 2 were asleep with the name mid-sentence, and of the 22 near the fire 11 were calls, 10 not calls, 1 a mention. Replaying them through Qwen showed short noisy windows decoded as Chinese, Hindi, Russian, Malay or German, and the room model writing "Maribel" for "Richie" (its hint leaves "Richie" out). Simulating the first check and the second look on those 22, 51 calls that got through and 300 nameless rejected wakes: a Spanish-forced retry when the accurate model's language is outside the household's let 1 more of the 11 calls through, 1 of the answered non-calls and 2 more of the 300 nameless (about 5 more false wakes a day at 700 nameless fires); always retrying in Spanish, adding English, or dropping "Maribel" from the hints did worse. No change: each call recovered would cost several false wakes. |
| 2026-11-16 | What the missed first calls have in common (2026-11-09 to 11-15, 88% first time, 22 misses). 17 were the wake model not firing at the first call, but of the 14 with a clip only 2 had been answered as calls; the rest rested on the night's speech model, which on replay heard no name around 10 of them (4 of 47 for first calls that worked), and the clip check never asked about this kind. The ones that look real were quieter (median 20 dB over the room against 26) and more often a child's voice (5 of 12 against 11 of 47). A lower live threshold barely reaches them (4 of 16 at 0.8 on 715 fires a day, 12 at 0.5 on 2686). So the clip check now asks about his name seconds before a wake that answered, right after missed calls; once a few days are answered, the real first-time rate and the real misses decide the next change (more recordings of the kids calling from across the room, or a bigger wake model). |
| 2026-12-01 | The loop had plateaued. Since `house-20261108` went live on 11-12, six shadows in 19 nights and no switch offered; the last week answered 166 of 210 calls the first time (79%) with 3.0 false wakes a day. An independent review (Fable) found: the nightly numbers were not comparable (live on 14 days, shadow since it started, challenger on the newest two, a window where live alone swung 61–90%); a challenger only had to beat the old shadow, not live; training restarted each night from the same 12 days because the clips went after 14; and the speech model's names, which the household rejected 97 times in 237 asked, trained as calls. Built: an archive that keeps each day's events, answered clips and features past 14 days (Nov 17–30 saved by hand that afternoon, before Nov 17 went); fixed test days (Nov 17, 19, 21, 23, 25, 27, 29); weekly training (Monday) on every kept day but those, on vouched names only; a challenger kept only if it beats live on the test days without losing a confirmed call; a switch offered only after 7 days beside live; and `reachy-wake-benchmark`. On the test days at fires matched to live (about 388 a day), every kept head lost to live: live 158 of 214 names, `house-20261122` 121, `house-20261128` 124, `house-20261119` 121, `house-20261114` 121, `house-20261113` 114. Live's lead is in the wakes it answered (105 of 124, against 61–68), which favour it; on the other 41 names `house-20261122` caught 19 against live's 15. Not switched. Phase 5 (the name check) analysed in parallel. |
| 2026-12-01 | Name check (phase 5), from the logs of 11-17 to 11-30 (scoreboard rules: 81% first time, 2.6 false wakes a day). About 930 fires a day reach the check. Missed names in the last week: 59 the acoustic heads never fired on, 73 fired but were turned away (62 by the name check, 9 by the second look). Letting every turned-away fire that held a name through would only reach 87% first time (84% on household-confirmed names), so the check alone can't reach 95%. All 37 false wakes passed the second stage (34 the name check); 28 scored just over the household head's threshold and nothing was asked after. Weak spot: a fire within 2.5 s of a rejected one passes without a name 46 times in 61 (117 in 276 for a fresh fire), and many live checks got under 1.5 s of audio. Likely cause, read in the code: while a check runs the runtime is out of ambient mode, so the wake window stops filling, and it is cleared after a rejection unless the next fire comes within the resume time (`hybrid_runtime.py` `_observe_acoustic_frame`). Candidates: require the accurate model or a full window for a re-fire (about 2.6 to 1.8 false wakes a day, at most about 1 named wake a day at risk); no fast-model pass on under 1.5 s; drop the trusted shortcut (-0.14 a day). Score-based acceptance ruled out (the acoustic score doesn't separate calls from noise). Re-running recognition on saved clips did not reproduce the live verdicts, so window changes need the app to log its window length and a shadow verdict first. Not changed yet; Eduardo to decide. |
| 2026-12-01 | Deployed the test days, archive and weekly training (17:28). At Eduardo's request, built the re-fire rule: a fire within 2.5 s of a rejected acoustic wake needs the accurate model to hear the name. Each acoustic wake's record now holds `window_s`, `heard_by` and `after_rejected_s`. Judge it on the scoreboard over the next week (expected about 1.8 false wakes a day, first-time rate unchanged within a call or so a day); the records then show whether a short-window rule is worth adding. |
| 2026-12-01 | Re-fire rule deployed (17:58). On the mini `WAKE_TRAIN_WEEKDAY=2`: the first weekly training runs that night (Wednesday 2026-12-02, 02:15) on 7 kept days, then every Wednesday. |
| 2026-12-20 | The second look dropped a real request (09:39, "¿cuál es la frase del día?") whose name and words the room transcript held. At Eduardo's request, a failed look no longer drops a wake when that transcript has the name and at least four words after it. Of 29 drops since 12-14 it would have kept 1 or 2 (one real, one probably false). Check the `second_look_overruled` records around 2026-12-27: were they real calls? |
| 2026-12-20 | Asleep, "Richie" said alone twice (22:23) woke him and was then dropped by the second look: left to pick the language the models heard Chinese or nothing; told English, the accurate model heard "Richie." both times. At Eduardo's request each second-look window now gets that English listen. Replaying the 71 drops from 12-06 to 12-20 it kept 11 (5 sound like calls, 1 room talk, 5 unclear). Check `model=accurate_en` second looks around 2026-12-27 for false wakes. |

## 2026-12-29

Seven rejected detections in three seconds prompted a change to rearming. Keep the stream warm, suppress the same sustained score, and test that a second call after a gap still works. A real repeated call with no score drop on the same head may wait for the cooldown.

### Verification on 2026-12-29

The sustained wake and offline message regressions failed before the fixes.
`pytest tests/test_acoustic_wake_word.py tests/test_quick_commands.py tests/test_whatsapp.py tests/test_openai_live.py -q`
passed 369 tests. The console and rejected-wake integration checks passed 107 tests after the console fake
declared its replay support. `ruff check . --fix && ruff format . && mypy --pretty --show-error-codes && pytest tests/ -v`
passed with 3,878 tests and four optional simulator/native checks skipped. Live household acceptance is pending.
