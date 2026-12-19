# Feature: AI usage and cost tracking

- Status: `in-progress` (built and unit-tested; first live sessions pending)
- Last updated: 2026-12-19

## Overview

Every Gemini Live connection and every OpenAI call writes one line to
`usage.jsonl`, next to the household memory file
(`~/.local/share/reachy_mini_conversation_app/`). Each line holds the token
counts the provider reported, split by kind (`input_text`, `input_audio`,
`input_image`/`input_video`, `input_cached`, `output_text`, `output_audio`,
`thinking`), and an estimated cost.

The OpenAI calls are memory capture, the daily memory tidy-up, the addressee
check and, on GPT Live, `delegation`: each `gpt-5.6-luna` Responses call that runs tools
for GPT-Live, with its tokens. A GPT-Live session records one `conversation` entry with
active seconds instead of tokens: `session_audio_s` and, with live video, `session_video_s`.
The e-ink display adds `display_drawing` (Gemini image tokens), `display_picture_search`
(one Brave Image Search request, `{"request": 1}`) and `display_picture_check` (Jev's reported
tokens); see [eink-display.md](eink-display.md).

Costs are estimates: tokens times list prices. The provider bills (Google AI
Studio or Cloud Billing, and the OpenAI usage dashboard) are authoritative.

## How Gemini Live reports usage

Gemini Live sends one `usage_metadata` per turn. Its prompt count covers the whole
conversation so far, and Google bills every turn's full context, so a connection
costs the sum of its turns. Measured on 2026-10-18 with
`gemini-3.8-live-extended-thinking`: two text turns reported prompts of 2,951 and
then 3,030 tokens, and each reply was split into audio and thinking tokens.
`gemini_turn_tokens` splits each report by modality, separates `cache_tokens_details` /
`cached_content_token_count` into `input_cached_<modality>` (subtracting them from
`prompt_tokens_details`, which includes cached tokens), and counts prompt tokens it
cannot attribute as text. `GeminiLiveHandler._record_usage` writes one record per
connection when it ends. A rotated long conversation therefore writes one record
per connection. The log line is `Gemini session usage est_cost=$… turns=… <tokens>`.

## What drove cost (ledger, 2026-10-18 to 2026-10-19)

50 Extended Thinking conversations (332 turns, 46 minutes) were estimated at $11.32,
about 3.4 cents a turn. Shares: re-billed text context 44% (about 20k text tokens a
turn), thinking 35% (about 1,000 tokens a turn at `low`), live-video frames 11%, input
audio 7%, spoken output 2%. OpenAI memory calls and quick-reply speech were under $0.10.
The context was never trimmed because Google's default compression trigger is about
105k tokens; `GEMINI_CONTEXT_TRIGGER_TOKENS` now caps it (see the
[Gemini feature](gemini-live-provider.md#plain-gemini-38-live-and-the-context-cap)).
A short probe turn reported a prompt about 2.5k tokens larger on Extended Thinking than
on plain `gemini-3.8-live` with the same setup.

## Prices

`usage_costs.DEFAULT_PRICES` holds USD per 1M tokens.

- **Gemini 3.8 Live:** text in 0.75, audio in 3.00, image/video in 1.00, text out
  4.50, audio out and thinking 12.00. These come from third-party reports of
  Google's paid tier; no official rate card was found on 2026-10-18.
- **Gemini 4 Live:** the same prices, from Google's model page (2026-12-02).
- **Gemini Live 1:** the same uncached prices, plus 95% implicit context caching on input
  modalities (cached text 0.0375, cached audio 0.15, cached image/video 0.05), from
  Google's model page (2026-12-16). Note: Google's caching docs state that starting
  2027-01-12, Gemini 4 cache writes will bill at 1.25× base input in exchange for a
  minimum 5-minute TTL on 95%-off reads.
- **gpt-6-luna:** Fast/priority tier (`service_tier="priority"`, default for tool delegation):
  in 0.20, cached in 0.02, out and reasoning 1.00 (2026-12-19; standard tier is half this rate).
- **gpt-5.6-luna:** in 0.20, cached in 0.02, out and reasoning 1.20 (retained for older ledger
  entries).
- **gpt-live-1.2:** per second, as `session_audio_s` at $0.05/min (15-second minimum per WebRTC
  session, matching OpenAI's initialization charge) and `session_video_s` at $0.02/min on top from
  the first real frame until session close (about $0.07/min in all); stored per 1M seconds
  (50,000/60 and 20,000/60).
- **gpt-live-1:** `session_audio_s` at $0.05/min. The longest matching model prefix wins,
  so `gpt-live-1.2` never takes `gpt-live-1`'s rates.
- **gemini-3.1-flash-lite-image** (e-ink drawings): output image 30.00 ($0.0336 per drawing).
- **jev** (TypeSafe, picture checks): input 0.042, output free (TypeSafe's published rate,
  2026-10-25). A check of two small images is a fraction of a cent.
- **brave-image-search:** priced per request as `request` at 5,000 per 1M, i.e. $5 per 1,000
  searches. Brave's $5 monthly credit (about 1,000 searches) is not deducted.
- **Overrides:** set `USAGE_PRICES_FILE` to a JSON file shaped
  `{"model-prefix": {"rate": price}}` to change or add prices.
- **Unknown models:** they record tokens with a `null` cost and count as
  `unpriced_records`.

## Where to see it

- **Logs:** one `Gemini session usage` line per conversation.
- **Settings → AI costs:** today, last 7 and 30 days, cost by feature, and the
  latest conversations with length, turns and cost. Backed by `GET /api/usage`,
  which only answers this computer.
- **Phone Admin App → Activity → AI costs** (`admin/costs.py`): `delegation` shows as
  "Tool brain (Luna)"; inside a conversation, `session_audio_s` and `session_video_s`
  show as "Live voice" and "Live video", splitting the session's cost by their rates.

## Constraints

- Tracking never breaks a feature: errors are logged at debug level and dropped.
- The ledger records counts and costs only, never transcripts.
- Tests redirect the process ledger to a temporary file (an autouse fixture in
  `tests/conftest.py`).

## Tests

- `tests/test_usage_costs.py`: Gemini and OpenAI token splitting, pricing, price
  overrides, ledger summary by period and feature, the `/api/usage` route, and
  test isolation.
- `test_turn_usage_is_summed_into_one_cost_record_per_connection` in
  `tests/test_gemini_live.py`.
- `tests/admin/test_costs.py`: the admin breakdown, including a `gpt-live-1.2` session
  split into live voice and video and a separate `delegation` feature.
