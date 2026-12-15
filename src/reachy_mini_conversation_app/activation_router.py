"""Multimodal activation pre-router using Gemini Decision 2.

Runs once when a cloud conversation opens (never in local ambient mode) over the user's request text and
recent room audio to:
1. Pre-load a matching skill's instructions and argument schema into ``initial_context`` so Gemini Live skips
   the extra ``skill_help`` round-trip (1-2 s saved on first use).
2. Detect when the speaker wants Reachy to look at something right away (``needs_camera``), so Gemini Live
   sends a fresh camera frame immediately on connect instead of waiting for the periodic video tick.
3. Detect when a young child (ages 2-5) is speaking (``young_child``) so Reachy keeps the answer short, warm,
   and toddler-friendly.
"""

import json
import asyncio
import logging
from typing import Any, Final, Callable
from dataclasses import dataclass

import httpx

from reachy_mini_conversation_app import decisions
from reachy_mini_conversation_app.decisions import DecisionError, text_part, audio_part
from reachy_mini_conversation_app.tools.skills import SKILL_SUMMARIES, skill_help
from reachy_mini_conversation_app.tools.core_tools import Tool, get_tools


logger = logging.getLogger(__name__)

ROUTER_TIMEOUT_S: Final[float] = 0.8
ROUTER_AUDIO_S: Final[float] = 4.0
MIN_SKILL_P: Final[float] = 0.70
MIN_CAMERA_P: Final[float] = 0.70
MIN_CHILD_P: Final[float] = 0.75
_MAX_TEXT_CHARS: Final[int] = 500


@dataclass(frozen=True)
class ActivationDecision:
    """Pre-routing hints for a newly opened cloud conversation."""

    skill: str | None = None
    needs_camera: bool = False
    young_child: bool = False


def build_questions(enabled_skills: list[str]) -> dict[str, dict[str, Any]]:
    """Build the parallel Gemini Decision 2 questions for the currently enabled skills."""
    questions: dict[str, dict[str, Any]] = {
        "needs_camera": {
            "type": "noul",
            "instructions": (
                "Does the person want Reachy (a small desktop robot with a camera) to look at something right now, "
                "such as showing an object or drawing, asking what Reachy sees, asking who is here, or asking about "
                "something visible in the room?"
            ),
        },
        "young_child": {
            "type": "noul",
            "instructions": (
                "Based on the voice in the audio clip (if provided) and the phrasing, is a young child (roughly "
                "ages 2 to 5) speaking this request?"
            ),
        },
    }
    if enabled_skills:
        criteria = {name: SKILL_SUMMARIES[name] for name in enabled_skills if name in SKILL_SUMMARIES}
        criteria["none"] = "No listed skill is needed; ordinary chat or a direct tool handles it."
        questions["skill"] = {
            "type": "choice",
            "instructions": (
                "Which of these skills, if any, will Reachy need to fulfill the user's request? Pick 'none' unless "
                "a specific listed skill is clearly requested."
            ),
            "criteria": criteria,
        }
    return questions


def format_routing_note(decision: ActivationDecision, tools: dict[str, Tool] | None = None) -> str:
    """Format pre-routing hints (including pre-loaded skill help) for ``initial_context``."""
    lines: list[str] = []
    if decision.skill:
        registry = tools if tools is not None else get_tools()
        if decision.skill in registry and decision.skill in SKILL_SUMMARIES:
            info = skill_help(registry, {"skill": decision.skill})
            if "instructions" in info:
                schema = json.dumps(info.get("arguments") or {}, ensure_ascii=False)
                lines.append(
                    f"Pre-loaded skill `{decision.skill}` (you may call `use_skill` directly without `skill_help`): "
                    f"{info['instructions']} Arguments schema: {schema}"
                )
    if decision.needs_camera:
        lines.append(
            "Camera note: the speaker appears to want you to look at something — use what you see in the camera right away."
        )
    if decision.young_child:
        lines.append("Audience note: a young child appears to be speaking — keep your reply short, warm, and simple.")
    return "\n".join(lines)


class ActivationRouter:
    """Fast multimodal pre-router called once when a cloud session activates."""

    def __init__(
        self,
        *,
        api_key: str,
        recent_audio: Callable[[float], bytes | None] | None = None,
        enabled_skills: Callable[[], list[str]] | None = None,
        client: httpx.AsyncClient | None = None,
        timeout_s: float = ROUTER_TIMEOUT_S,
    ) -> None:
        """Keep the Gemini API key and optional audio/skill providers."""
        self._api_key = api_key
        self._recent_audio = recent_audio
        self._enabled_skills = enabled_skills
        self._client = client if client is not None else httpx.AsyncClient(timeout=timeout_s + 0.5)
        self._timeout_s = timeout_s

    async def route(self, addressed_text: str) -> ActivationDecision:
        """Return pre-routing hints for ``addressed_text`` + recent room audio; empty on timeout or error."""
        parts: list[dict[str, Any]] = []
        cleaned = (addressed_text or "").strip()[-_MAX_TEXT_CHARS:]
        if cleaned:
            parts.append(text_part(json.dumps({"user_request": cleaned}, ensure_ascii=False)))
        if self._recent_audio is not None:
            try:
                wav = await asyncio.to_thread(self._recent_audio, ROUTER_AUDIO_S)
            except Exception as error:
                logger.debug("Activation router audio skipped: %s", type(error).__name__)
                wav = None
            if wav:
                parts.append(audio_part(wav))
        if not parts:
            return ActivationDecision()

        skills = (
            self._enabled_skills()
            if self._enabled_skills is not None
            else [name for name in SKILL_SUMMARIES if name in get_tools()]
        )
        questions = build_questions(skills)
        try:
            answers = await asyncio.wait_for(
                decisions.ask(
                    self._client,
                    api_key=self._api_key,
                    parts=parts,
                    questions=questions,
                    feature="activation_router",
                ),
                timeout=self._timeout_s,
            )
            needs_camera = float(answers["needs_camera"]["noul"]) >= MIN_CAMERA_P
            young_child = float(answers["young_child"]["noul"]) >= MIN_CHILD_P
            chosen_skill: str | None = None
            if "skill" in answers:
                skill_ans = answers["skill"]
                pick = str(skill_ans["choice"])
                prob = float((skill_ans.get("probabilities") or {}).get(pick, 0.0))
                if pick != "none" and pick in skills and prob >= MIN_SKILL_P:
                    chosen_skill = pick
        except asyncio.CancelledError:
            raise
        except (DecisionError, KeyError, TypeError, ValueError, asyncio.TimeoutError) as error:
            logger.debug("Activation router skipped: %s", type(error).__name__)
            return ActivationDecision()

        decision = ActivationDecision(skill=chosen_skill, needs_camera=needs_camera, young_child=young_child)
        if decision.skill or decision.needs_camera or decision.young_child:
            logger.info(
                "Activation router: skill=%s needs_camera=%s young_child=%s",
                decision.skill or "none",
                decision.needs_camera,
                decision.young_child,
            )
        return decision
