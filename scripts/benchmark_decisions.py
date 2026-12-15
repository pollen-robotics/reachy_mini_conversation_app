"""Side-by-side benchmark: TypeSafe Jev vs. Google Gemini Decision 2.

Runs persistent-connection comparisons for latency, token usage, cost, and probability calibration across:
- ``big-brain``: Big Brain spoken-answer judging (built-in bilingual ASR edge cases, plus optional raw audio clips)
- ``images``: Web picture safety/clarity checks (web_pictures.py) and Color Hunt checks on local image files
- ``video``: Gemini Decision 2 on local video clips (e.g. Simón Dice actions or Freeze Dance)
- ``audio``: Gemini Decision 2 on local audio clips (e.g. spoken answers or animal sounds)

Examples:
    .venv/bin/python scripts/benchmark_decisions.py
    .venv/bin/python scripts/benchmark_decisions.py --suite images photo1.jpg photo2.png --subject "a dinosaur"
    .venv/bin/python scripts/benchmark_decisions.py --suite video jump.mp4 --question "Is a person jumping?"
    .venv/bin/python scripts/benchmark_decisions.py --suite audio answer.wav --question "Did they say Tiffany's?"

"""

import os
import json
import time
import base64
import asyncio
import argparse
import mimetypes
import statistics
from typing import Any
from pathlib import Path
from dataclasses import dataclass

import httpx
from PIL import Image
from dotenv import load_dotenv

from reachy_mini_conversation_app import jev
from reachy_mini_conversation_app.games import color_hunt, big_brain_judge
from reachy_mini_conversation_app.web_pictures import _AUDIENCE as WEB_AUDIENCE
from reachy_mini_conversation_app.web_pictures import _QUESTIONS as WEB_QUESTIONS


GEMINI_DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
GEMINI_DECISION_MODEL = "gemini-decision-2"
JEV_MODEL = "jev-latest"

# Published input rates ($ / 1M input tokens; output is $0 for both).
PRICE_PER_M_INPUT = {
    JEV_MODEL: 0.042,
    GEMINI_DECISION_MODEL: 0.10,
}

# Built-in synthetic Big Brain cases mirroring real Spanish/English ASR slips documented in big_brain_judge.py.
BIG_BRAIN_CASES: list[dict[str, Any]] = [
    {
        "label": "phonetic_es_en_tiffanys",
        "clue": "In the 1961 film, Audrey Hepburn has breakfast at this New York jeweler.",
        "accepted_answers": ["Tiffany's", "Tiffany & Co."],
        "player_answer": "Téphanis",
        "expected": "right",
    },
    {
        "label": "phonetic_fr_chateaubriand",
        "clue": "This thick center-cut beef tenderloin steak is named after a French writer and diplomat.",
        "accepted_answers": ["Chateaubriand"],
        "player_answer": "Shato brian",
        "expected": "right",
    },
    {
        "label": "too_broad_titanic",
        "clue": "This British passenger liner sank on its maiden voyage in April 1912.",
        "accepted_answers": ["Titanic", "RMS Titanic"],
        "player_answer": "un barco",
        "expected": "too_broad",
    },
    {
        "label": "wrong_close_sound",
        "clue": "The capital city of Australia.",
        "accepted_answers": ["Canberra"],
        "player_answer": "Camara",
        "expected": "wrong",
    },
    {
        "label": "surname_only_kahlo",
        "clue": "Mexican painter famous for her self-portraits and unibrow.",
        "accepted_answers": ["Frida Kahlo"],
        "player_answer": "Kahlo",
        "expected": "right",
    },
    {
        "label": "spanish_translation",
        "clue": "The largest planet in our solar system.",
        "accepted_answers": ["Jupiter"],
        "player_answer": "Júpiter",
        "expected": "right",
    },
]


@dataclass(frozen=True)
class CallResult:
    """One decision API call outcome."""

    provider: str
    answers: dict[str, dict[str, Any]]
    latency_ms: float
    input_tokens: int
    modality_tokens: dict[str, int]
    error: str = ""


async def call_jev(
    client: httpx.AsyncClient,
    *,
    api_key: str,
    state: dict[str, Any],
    questions: dict[str, dict[str, Any]],
    images: dict[str, bytes] | None = None,
) -> CallResult:
    """Call TypeSafe Jev directly and return answers, latency, and token counts."""
    payload_state = dict(state)
    assets: dict[str, dict[str, str]] = {}
    for key, jpeg in (images or {}).items():
        placeholder = f"img_{key}"
        payload_state[key] = placeholder
        assets[placeholder] = {"type": "image", "format": "jpg", "data_base64": base64.b64encode(jpeg).decode()}
    t0 = time.perf_counter()
    try:
        response = await client.post(
            jev.TYPESAFE_URL,
            headers={"Authorization": f"Bearer {api_key}", "TypeSafe-Danger-Zone-Images": "true"},
            json={
                "model": JEV_MODEL,
                "state": payload_state,
                "questions": questions,
                **({"assets": assets} if assets else {}),
            },
        )
        response.raise_for_status()
        body = response.json()
        usage = body.get("usage") or {}
        tokens = int(usage.get("input_tokens") or 0)
        return CallResult(
            provider="jev",
            answers=body["answers"],
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            input_tokens=tokens,
            modality_tokens={"input": tokens},
        )
    except Exception as error:
        return CallResult(
            provider="jev",
            answers={},
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            input_tokens=0,
            modality_tokens={},
            error=f"{type(error).__name__}: {error}",
        )


async def call_gemini_decision(
    client: httpx.AsyncClient,
    *,
    api_key: str,
    parts: list[dict[str, Any]],
    questions: dict[str, dict[str, Any]],
) -> CallResult:
    """Call Google Gemini Decision 2 REST API and return answers, latency, and modality token counts."""
    t0 = time.perf_counter()
    try:
        response = await client.post(
            GEMINI_DECISIONS_URL,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json={"model": GEMINI_DECISION_MODEL, "input": parts, "questions": questions},
        )
        response.raise_for_status()
        body = response.json()
        usage = body.get("usage") or {}
        by_mod = {
            str(entry["modality"]): int(entry["tokens"])
            for entry in (usage.get("input_tokens_by_modality") or [])
            if isinstance(entry, dict) and "modality" in entry and "tokens" in entry
        }
        return CallResult(
            provider="gemini-decision-2",
            answers=body["answers"],
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            input_tokens=int(usage.get("total_input_tokens") or 0),
            modality_tokens=by_mod,
        )
    except Exception as error:
        return CallResult(
            provider="gemini-decision-2",
            answers={},
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            input_tokens=0,
            modality_tokens={},
            error=f"{type(error).__name__}: {error}",
        )


def _media_part(kind: str, raw: bytes, mime_type: str, resolution: str | None = None) -> dict[str, Any]:
    part: dict[str, Any] = {
        "type": kind,
        "data": base64.b64encode(raw).decode(),
        "mime_type": mime_type,
    }
    if resolution is not None:
        part["resolution"] = resolution
    return part


def _format_answer(answer: dict[str, Any]) -> str:
    if "noul" in answer:
        return f"{float(answer['noul']):.2f}"
    if "choice" in answer:
        chosen = str(answer["choice"])
        prob = float((answer.get("probabilities") or {}).get(chosen, 0.0))
        return f"{chosen}({prob:.2f})"
    if "score" in answer:
        return f"score={float(answer['score']):.2f}"
    return str(answer)


def _summarize_latency(name: str, results: list[CallResult], model: str) -> None:
    ok = [r for r in results if not r.error]
    if not ok:
        print(f"  {name}: 0/{len(results)} succeeded")
        return
    lats = [r.latency_ms for r in ok]
    total_toks = sum(r.input_tokens for r in ok)
    cost = total_toks / 1_000_000 * PRICE_PER_M_INPUT[model]
    p95 = sorted(lats)[max(0, int(len(lats) * 0.95) - 1)]
    print(
        f"  {name:<18} ok={len(ok)}/{len(results)}  median={statistics.median(lats):5.0f}ms  "
        f"p95={p95:5.0f}ms  tokens={total_toks}  est=${cost:.6f}"
    )


async def run_big_brain(client: httpx.AsyncClient, jev_key: str, gemini_key: str) -> None:
    """Compare Jev vs. Gemini Decision 2 on Big Brain spoken-answer judging."""
    print("\n=== Big Brain spoken-answer judging (text) ===")
    jev_results: list[CallResult] = []
    gem_results: list[CallResult] = []
    questions = big_brain_judge._QUESTIONS

    for case in BIG_BRAIN_CASES:
        state = {
            "clue": case["clue"],
            "accepted_answers": case["accepted_answers"],
            "player_answer": case["player_answer"],
        }
        gem_parts = [{"type": "text", "text": json.dumps(state, ensure_ascii=False)}]
        r_jev, r_gem = await asyncio.gather(
            call_jev(client, api_key=jev_key, state=state, questions=questions),
            call_gemini_decision(client, api_key=gemini_key, parts=gem_parts, questions=questions),
        )
        jev_results.append(r_jev)
        gem_results.append(r_gem)
        jev_summary = r_jev.error or " ".join(f"{k}={_format_answer(v)}" for k, v in r_jev.answers.items())
        gem_summary = r_gem.error or " ".join(f"{k}={_format_answer(v)}" for k, v in r_gem.answers.items())
        print(f"- {case['label']} (expected={case['expected']}):")
        print(f"    jev    [{r_jev.latency_ms:4.0f}ms]: {jev_summary}")
        print(f"    gemini [{r_gem.latency_ms:4.0f}ms]: {gem_summary}")

    _summarize_latency("jev-latest", jev_results, JEV_MODEL)
    _summarize_latency("gemini-decision-2", gem_results, GEMINI_DECISION_MODEL)


async def run_synthetic_color(client: httpx.AsyncClient, jev_key: str, gemini_key: str, resolution: str) -> None:
    """Compare Jev vs. Gemini Decision 2 on Color Hunt synthetic swatches."""
    print(f"\n=== Color Hunt synthetic swatches (image, resolution={resolution}) ===")
    swatches = [
        ("red", (220, 35, 35)),
        ("blue", (35, 90, 220)),
        ("green", (40, 175, 65)),
        ("yellow", (240, 215, 40)),
    ]
    jev_results: list[CallResult] = []
    gem_results: list[CallResult] = []
    questions = color_hunt._QUESTIONS

    for expected, rgb in swatches:
        jpeg = jev.sized_jpeg(Image.new("RGB", (320, 320), rgb))
        gem_parts = [
            {"type": "text", "text": "The following image is `frame`."},
            _media_part("image", jpeg, "image/jpeg", resolution=resolution),
        ]
        r_jev, r_gem = await asyncio.gather(
            call_jev(client, api_key=jev_key, state={}, questions=questions, images={"frame": jpeg}),
            call_gemini_decision(client, api_key=gemini_key, parts=gem_parts, questions=questions),
        )
        jev_results.append(r_jev)
        gem_results.append(r_gem)
        jev_summary = r_jev.error or " ".join(f"{k}={_format_answer(v)}" for k, v in r_jev.answers.items())
        gem_summary = r_gem.error or " ".join(f"{k}={_format_answer(v)}" for k, v in r_gem.answers.items())
        print(f"- swatch={expected}:")
        print(f"    jev    [{r_jev.latency_ms:4.0f}ms]: {jev_summary}")
        print(f"    gemini [{r_gem.latency_ms:4.0f}ms]: {gem_summary}")

    _summarize_latency("jev-latest", jev_results, JEV_MODEL)
    _summarize_latency("gemini-decision-2", gem_results, GEMINI_DECISION_MODEL)


async def run_images(
    client: httpx.AsyncClient,
    jev_key: str,
    gemini_key: str,
    paths: list[Path],
    subject: str,
    resolution: str,
) -> None:
    """Compare Jev vs. Gemini Decision 2 on web_pictures.py safety & clarity checks for local images."""
    print(f"\n=== Web picture checks (subject={subject!r}, resolution={resolution}) ===")
    jev_results: list[CallResult] = []
    gem_results: list[CallResult] = []
    questions: dict[str, dict[str, Any]] = {k: dict(v) for k, v in WEB_QUESTIONS.items()}

    for path in paths:
        with Image.open(path) as opened:
            rgb = opened.convert("RGB")
            main_jpeg = jev.sized_jpeg(rgb)
            # 4-level grayscale preview approximating the e-ink screen check.
            gray = rgb.convert("L").quantize(colors=4).convert("L")
            screen_jpeg = jev.sized_jpeg(gray, quality=90, grayscale=True)

        state = {"subject": subject, "audience": WEB_AUDIENCE}
        gem_parts = [
            {"type": "text", "text": json.dumps(state, ensure_ascii=False) + "\nFirst image is `image`:"},
            _media_part("image", main_jpeg, "image/jpeg", resolution=resolution),
            {"type": "text", "text": "Second image is `screen`:"},
            _media_part("image", screen_jpeg, "image/jpeg", resolution=resolution),
        ]
        r_jev, r_gem = await asyncio.gather(
            call_jev(
                client,
                api_key=jev_key,
                state=state,
                questions=questions,
                images={"image": main_jpeg, "screen": screen_jpeg},
            ),
            call_gemini_decision(client, api_key=gemini_key, parts=gem_parts, questions=questions),
        )
        jev_results.append(r_jev)
        gem_results.append(r_gem)
        print(f"\n- {path.name}:")
        print(f"    jev    [{r_jev.latency_ms:4.0f}ms, {r_jev.input_tokens} tok]: {r_jev.error or 'ok'}")
        print(f"    gemini [{r_gem.latency_ms:4.0f}ms, {r_gem.input_tokens} tok]: {r_gem.error or 'ok'}")
        if not r_jev.error and not r_gem.error:
            for qname in sorted(questions):
                jv = _format_answer(r_jev.answers[qname])
                gv = _format_answer(r_gem.answers[qname])
                print(f"      {qname:<16} jev={jv:<8} gemini={gv}")

    _summarize_latency("jev-latest", jev_results, JEV_MODEL)
    _summarize_latency("gemini-decision-2", gem_results, GEMINI_DECISION_MODEL)


async def run_media(
    client: httpx.AsyncClient,
    gemini_key: str,
    kind: str,
    paths: list[Path],
    questions_text: list[str],
    resolution: str | None,
) -> None:
    """Evaluate local audio or video clips with Gemini Decision 2."""
    print(f"\n=== Gemini Decision 2 ({kind}) ===")
    questions = {f"q{i + 1}": {"type": "noul", "instructions": text} for i, text in enumerate(questions_text)}
    results: list[CallResult] = []
    for path in paths:
        mime, _ = mimetypes.guess_type(path.name)
        default_mime = "video/mp4" if kind == "video" else "audio/wav"
        part = _media_part(
            kind, path.read_bytes(), mime or default_mime, resolution=resolution if kind == "video" else None
        )
        res = await call_gemini_decision(client, api_key=gemini_key, parts=[part], questions=questions)
        results.append(res)
        summary = res.error or " ".join(f"{k}={_format_answer(v)}" for k, v in res.answers.items())
        print(f"- {path.name} [{res.latency_ms:4.0f}ms, tokens={res.modality_tokens}]: {summary}")
    _summarize_latency("gemini-decision-2", results, GEMINI_DECISION_MODEL)


async def _warm_connections(client: httpx.AsyncClient, jev_key: str, gemini_key: str) -> None:
    """Open TLS connections once so benchmark timings reflect steady-state latency."""
    q = {"ok": {"type": "noul", "instructions": "Is this a greeting?"}}
    tasks = []
    if jev_key:
        tasks.append(call_jev(client, api_key=jev_key, state={"text": "hello"}, questions=q))
    if gemini_key:
        tasks.append(
            call_gemini_decision(client, api_key=gemini_key, parts=[{"type": "text", "text": "hello"}], questions=q)
        )
    if tasks:
        await asyncio.gather(*tasks)


async def main_async(args: argparse.Namespace) -> None:
    """Run the selected benchmark suite."""
    load_dotenv(".env")

    jev_key = os.getenv("TYPESAFE_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not gemini_key:
        raise SystemExit("GEMINI_API_KEY is required in environment or .env")
    if args.suite in ("all", "big-brain", "images") and not jev_key:
        raise SystemExit("TYPESAFE_API_KEY is required for side-by-side Jev comparison")

    async with httpx.AsyncClient(timeout=25.0) as client:
        await _warm_connections(client, jev_key, gemini_key)
        if args.suite == "all":
            await run_big_brain(client, jev_key, gemini_key)
            await run_synthetic_color(client, jev_key, gemini_key, args.resolution)
        elif args.suite == "big-brain":
            await run_big_brain(client, jev_key, gemini_key)
        elif args.suite == "images":
            if not args.files:
                raise SystemExit("Pass one or more image paths for --suite images")
            await run_images(client, jev_key, gemini_key, [Path(p) for p in args.files], args.subject, args.resolution)
        elif args.suite in ("video", "audio"):
            if not args.files:
                raise SystemExit(f"Pass one or more {args.suite} paths for --suite {args.suite}")
            if not args.question:
                raise SystemExit("Pass at least one --question for audio/video evaluation")
            await run_media(
                client, gemini_key, args.suite, [Path(p) for p in args.files], args.question, args.resolution
            )


def main() -> None:
    """Parse CLI args and run the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--suite",
        choices=("all", "big-brain", "images", "video", "audio"),
        default="all",
        help="Which benchmark suite to run (default: all synthetic text+image suites).",
    )
    parser.add_argument("files", nargs="*", help="Local image, audio, or video files for images/video/audio suites.")
    parser.add_argument("--subject", default="an animal", help="Subject string for --suite images.")
    parser.add_argument(
        "--question", action="append", default=[], help="Yes/no question for --suite video/audio (repeatable)."
    )
    parser.add_argument(
        "--resolution",
        choices=("low", "medium", "high"),
        default="low",
        help="Gemini Decision 2 media resolution for images/video (default: low).",
    )
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
