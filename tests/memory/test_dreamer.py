"""Tests for the Dreamer — uses a scripted fake OpenAI client."""

from __future__ import annotations
import json
from typing import Any, Callable
from pathlib import Path
from dataclasses import field, dataclass

import pytest

from reachy_mini_conversation_app.memory.dreamer import (
    DEFAULT_DREAMER_MODEL,
    Dreamer,
    run_dream_pass,
)
from reachy_mini_conversation_app.memory.memory_manager import MemoryManager


@dataclass
class _FakeResponses:
    """Scripted stand-in for ``client.responses``.

    ``on_create`` is a function called with the current ``input`` list; it
    returns the next response's ``output`` list (items as dicts). That keeps
    the fake tiny and lets each test describe exactly the tool-call pattern
    it wants to exercise.
    """

    on_create: Callable[[list[dict[str, Any]]], list[dict[str, Any]]]
    calls: list[dict[str, Any]] = field(default_factory=list)

    def create(self, **kwargs: Any) -> Any:
        """Fake ``client.responses.create`` implementation."""
        self.calls.append(kwargs)
        output = self.on_create(kwargs["input"])

        class _Resp:
            pass

        resp = _Resp()
        resp.output = output
        return resp


@dataclass
class _FakeClient:
    responses: _FakeResponses


def _msg_item(text: str) -> dict[str, Any]:
    return {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    }


def _call_item(name: str, args: dict[str, Any], call_id: str = "c1") -> dict[str, Any]:
    import json as _json

    return {
        "type": "function_call",
        "name": name,
        "call_id": call_id,
        "arguments": _json.dumps(args),
    }


def _reasoning_item(rs_id: str = "rs_1") -> dict[str, Any]:
    """Build a reasoning output item as emitted by reasoning models (gpt-5.x)."""
    return {"type": "reasoning", "id": rs_id, "summary": [], "status": "completed"}


@pytest.fixture
def manager(tmp_path: Path) -> MemoryManager:
    """Create a fresh MemoryManager and queue one non-live log to dream on."""
    mgr = MemoryManager(tmp_path / "data")
    # Put a closed log into pending/ (the live session log is excluded automatically).
    (mgr.pending_logs_dir / "2026-04-14_09-15.log").write_text(
        "--- session 2026-04-14 09:15 UTC ---\n\n"
        "09:15:12 user: Hey Reachy, my name is Rémi.\n"
        "09:15:14 assistant: Nice to meet you, Rémi!\n"
        "09:15:20 user: I love chess.\n"
        "09:15:22 assistant: Got it.\n",
        encoding="utf-8",
    )
    return mgr


class TestDreamerSingleLog:
    """Verify the dreamer loop end-to-end with a scripted LLM."""

    def test_write_memory_flow(self, manager: MemoryManager) -> None:
        """Scripted LLM: write one memory, then stop."""
        steps: list[list[dict[str, Any]]] = [
            [
                _call_item(
                    "write_memory",
                    {
                        "id": "2026-04-14_user-name_a01",
                        "body": "User's name is Rémi.",
                        "kind": "fact",
                        "tags": ["identity"],
                        "sources": ["2026-04-14_09-15.log"],
                        "pinned": True,
                    },
                    call_id="c1",
                )
            ],
            [_msg_item("Wrote one identity memory.")],
        ]
        fake = _FakeClient(responses=_FakeResponses(on_create=lambda _i: steps.pop(0)))
        dreamer = Dreamer(manager, model="fake-model", client=fake)
        stats_list = dreamer.run()

        [stats] = stats_list
        assert stats.created == 1
        assert stats.tool_calls_count.get("write_memory") == 1
        assert len(stats.llm_durations_s) >= 1
        assert stats.tool_total_s >= 0.0
        assert stats.errors == []
        assert not (manager.pending_logs_dir / "2026-04-14_09-15.log").exists()
        assert (manager._processed_logs_dir / "2026-04-14_09-15.log").is_file()
        memory_file = manager.memories_dir / "2026-04-14_user-name_a01.md"
        assert memory_file.is_file()
        assert manager.active_memory_path.read_text(encoding="utf-8").count("[2026-04-14_user-name_a01]") == 1

    def test_reasoning_items_are_replayed_without_status(self, manager: MemoryManager) -> None:
        """Reasoning items are replayed in the next turn's input without `status`.

        Reasoning models require the `reasoning` item to be echoed back alongside its
        `function_call`; the output-only `status` field must be stripped on input.
        """
        steps: list[list[dict[str, Any]]] = [
            [
                _reasoning_item("rs_abc"),
                _call_item(
                    "write_memory",
                    {
                        "id": "2026-04-14_user-name_a01",
                        "body": "User's name is Rémi.",
                        "kind": "fact",
                        "tags": ["identity"],
                        "sources": ["2026-04-14_09-15.log"],
                    },
                    call_id="c1",
                ),
            ],
            [_msg_item("Done.")],
        ]
        fake = _FakeClient(responses=_FakeResponses(on_create=lambda _i: steps.pop(0)))
        Dreamer(manager, model="fake-model", client=fake).run()

        # The second LLM call's input must include the reasoning item, before its
        # function_call, with no `status` key.
        second_input = fake.responses.calls[1]["input"]
        reasoning = [it for it in second_input if it.get("type") == "reasoning"]
        assert len(reasoning) == 1
        assert reasoning[0]["id"] == "rs_abc"
        assert "status" not in reasoning[0]
        types = [it.get("type") for it in second_input]
        assert types.index("reasoning") < types.index("function_call")

    def test_overlap_update_flow(self, manager: MemoryManager) -> None:
        """Scripted LLM: consult existing, then update instead of create."""
        manager.write_memory(
            "2026-04-10_chess_aaa",
            "User plays chess.",
            kind="preference",
            tags=["chess"],
        )
        steps: list[list[dict[str, Any]]] = [
            [_call_item("list_existing_memories", {"tag": "chess"}, call_id="c1")],
            [
                _call_item(
                    "update_memory",
                    {
                        "id": "2026-04-10_chess_aaa",
                        "body": "User plays chess and prefers the Queen's Gambit.",
                        "sources": ["2026-04-14_09-15.log"],
                    },
                    call_id="c2",
                )
            ],
            [_msg_item("Enriched existing memory.")],
        ]
        fake = _FakeClient(responses=_FakeResponses(on_create=lambda _i: steps.pop(0)))
        Dreamer(manager, model="fake-model", client=fake).run()

        mem = manager.read_memory("2026-04-10_chess_aaa")
        assert "Queen's Gambit" in mem["body"]
        assert "2026-04-14_09-15.log" in mem["frontmatter"].get("sources", [])

    def test_tool_errors_are_feedback_not_a_failed_log(self, manager: MemoryManager) -> None:
        """A bad tool call goes back to the model; the log is done, or the next dream would duplicate it."""
        steps: list[list[dict[str, Any]]] = [
            [
                _call_item(
                    "write_memory",
                    {
                        "id": "invalid id!",
                        "body": "bad",
                        "kind": "fact",
                        "tags": ["t"],
                    },
                    call_id="c1",
                )
            ],
            [_msg_item("Giving up.")],
        ]
        fake = _FakeClient(responses=_FakeResponses(on_create=lambda _i: steps.pop(0)))
        [stats] = Dreamer(manager, model="fake-model", client=fake).run()

        assert stats.errors == []
        assert stats.tool_errors
        assert "invalid memory id" in json.dumps(fake.responses.calls[-1]["input"][-2])
        assert manager.list_pending_logs(exclude_session=True) == []

    def test_failed_llm_calls_retire_a_log_after_three_attempts(self, manager: MemoryManager) -> None:
        """A log the endpoint keeps failing on is retried twice, then moved to logs/failed/."""

        class _Broken:
            def create(self, **kwargs: Any) -> Any:
                raise RuntimeError("context length exceeded")

        for attempt in (1, 2):
            [stats] = Dreamer(manager, model="m", client=_FakeClient(responses=_Broken())).run()  # type: ignore[arg-type]
            assert stats.errors
            assert manager.list_pending_logs(exclude_session=True) == ["2026-04-14_09-15.log"], attempt

        Dreamer(manager, model="m", client=_FakeClient(responses=_Broken())).run()  # type: ignore[arg-type]
        assert manager.list_pending_logs(exclude_session=True) == []
        assert (manager.pending_logs_dir.parent / "failed" / "2026-04-14_09-15.log").is_file()

    def test_empty_pending_skips_llm(self, tmp_path: Path) -> None:
        """No pending logs → no LLM calls."""
        mgr = MemoryManager(tmp_path / "data")
        fake = _FakeClient(responses=_FakeResponses(on_create=lambda _i: []))
        stats_list = Dreamer(mgr, model="fake-model", client=fake).run()
        assert stats_list == []
        assert fake.responses.calls == []

    def test_auth_error_aborts_whole_pass(self, manager: MemoryManager) -> None:
        """A 401/auth failure aborts the pass after the first log, never re-tries each log."""
        import httpx
        from openai import AuthenticationError

        # Second pending log, to prove the pass stops early rather than retrying all logs.
        (manager.pending_logs_dir / "2026-04-15_10-00.log").write_text(
            "--- session ---\n10:00:00 user: hi\n", encoding="utf-8"
        )

        def boom(_inp: Any) -> Any:
            resp = httpx.Response(401, request=httpx.Request("POST", "https://api.openai.com/v1/responses"))
            raise AuthenticationError("Missing scopes: api.responses.write", response=resp, body=None)

        fake = _FakeClient(responses=_FakeResponses(on_create=boom))
        # Must not raise: the dreamer swallows the auth failure and aborts cleanly.
        Dreamer(manager, model="fake-model", client=fake).run()

        # Only one LLM attempt, then abort (not one failed call per pending log).
        assert len(fake.responses.calls) == 1
        # Both logs remain in pending for a later pass with a valid key.
        assert (manager.pending_logs_dir / "2026-04-14_09-15.log").is_file()
        assert (manager.pending_logs_dir / "2026-04-15_10-00.log").is_file()


class TestRunDreamPass:
    """Verify the convenience runner's model-selection behaviour."""

    def test_defaults_to_dreamer_model_not_realtime_alias(
        self,
        manager: MemoryManager,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """With no model arg/env, fall back to DEFAULT_DREAMER_MODEL and ignore OPENAI_MODEL_NAME."""
        monkeypatch.delenv("MEMORY_DREAMER_MODEL", raising=False)
        monkeypatch.setenv("OPENAI_MODEL_NAME", "gpt-realtime")  # realtime alias must be ignored
        fake = _FakeClient(responses=_FakeResponses(on_create=lambda _i: [_msg_item("done")]))
        run_dream_pass(manager, client=fake)
        assert fake.responses.calls[0]["model"] == DEFAULT_DREAMER_MODEL

    def test_uses_memory_dreamer_model_env(
        self,
        manager: MemoryManager,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """MEMORY_DREAMER_MODEL is used when set."""
        monkeypatch.setenv("MEMORY_DREAMER_MODEL", "custom-model")
        fake = _FakeClient(responses=_FakeResponses(on_create=lambda _i: [_msg_item("done")]))
        run_dream_pass(manager, client=fake)
        assert fake.responses.calls[0]["model"] == "custom-model"


def _status_error(status: int, message: str) -> Exception:
    """Build the OpenAI SDK error a real endpoint raises for ``status``."""
    import httpx
    from openai import APIStatusError, BadRequestError

    request = httpx.Request("POST", "http://127.0.0.1:8765/v1/responses")
    response = httpx.Response(status, request=request, json={"error": {"message": message}})
    cls = BadRequestError if status == 400 else APIStatusError
    return cls(message, response=response, body={"error": {"message": message}})


def test_stateless_dreamer_sends_store_false_and_encrypted_reasoning(manager: MemoryManager) -> None:
    """Through the speech server's proxy (store forced off) each turn must carry its reasoning."""
    fake = _FakeResponses(on_create=lambda _input: [_msg_item("Nothing to keep.")])
    dreamer = Dreamer(manager, model="m", client=_FakeClient(responses=fake), stateless=True)  # type: ignore[arg-type]

    dreamer.run()

    assert fake.calls, "the dreamer made no LLM call"
    assert all(call["store"] is False for call in fake.calls)
    assert all(call["include"] == ["reasoning.encrypted_content"] for call in fake.calls)


def test_stateless_dreamer_drops_encrypted_reasoning_for_non_reasoning_models(manager: MemoryManager) -> None:
    """A model without reasoning rejects the include; retry once without it and keep going."""
    calls: list[dict[str, Any]] = []

    class _Responses:
        def create(self, **kwargs: Any) -> Any:
            calls.append(dict(kwargs))
            if "include" in kwargs:
                raise _status_error(400, "Encrypted content is not supported with this model.")

            class _Resp:
                output = [_msg_item("Nothing to keep.")]

            return _Resp()

    dreamer = Dreamer(manager, model="m", client=_FakeClient(responses=_Responses()), stateless=True)  # type: ignore[arg-type]

    stats = dreamer.run()

    assert [("include" in c) for c in calls] == [True, False]
    assert stats and not stats[0].errors
    assert manager.list_pending_logs(exclude_session=True) == []


def test_endpoint_without_responses_route_keeps_logs_pending(manager: MemoryManager) -> None:
    """A speech server without the LLM proxy (501) must not lose the transcripts."""

    class _Responses:
        def create(self, **kwargs: Any) -> Any:
            raise _status_error(501, "The LLM proxy is disabled.")

    dreamer = Dreamer(manager, model="m", client=_FakeClient(responses=_Responses()))  # type: ignore[arg-type]

    assert dreamer.run() == []
    assert manager.list_pending_logs(exclude_session=True) == ["2026-04-14_09-15.log"]


def test_erase_during_a_dream_stops_it_before_the_next_write(manager: MemoryManager) -> None:
    """The user erases memory while the dreamer is thinking: nothing it planned may land afterwards."""

    def on_create(_input: list[dict[str, Any]]) -> list[dict[str, Any]]:
        manager.clear()  # the user taps "erase" in the mobile app mid-dream
        return [
            _call_item(
                "write_memory",
                {
                    "id": "2026-04-14_name_abc",
                    "body": "The user's name is Rémi.",
                    "kind": "fact",
                    "tags": ["identity"],
                },
            )
        ]

    fake = _FakeClient(responses=_FakeResponses(on_create=on_create))

    assert Dreamer(manager, model="m", client=fake).run() == []  # type: ignore[arg-type]
    assert manager.list_memories() == []
    assert manager.get_memory_block() == ""


def test_a_topic_discussed_again_gets_the_new_conversation_date(manager: MemoryManager) -> None:
    """The live failure of 16 Dec: a repeated conversation left dates_discussed stale."""
    manager.write_memory(
        "2026-04-10_chess-openings_a3f",
        "Plays the Queen's Gambit.",
        kind="preference",
        tags=["chess"],
        sources=["2026-04-10_08-00.log"],
    )
    manager.write_memory(
        "2026-04-10_tea_b4c", "Drinks green tea.", kind="preference", tags=["food"], sources=["2026-04-10_08-00.log"]
    )
    steps: list[list[dict[str, Any]]] = [
        [
            _call_item("mark_discussed", {"ids": ["2026-04-10_chess-openings_a3f"]}, call_id="c1"),
            _call_item(
                "update_memory",
                {"id": "2026-04-10_tea_b4c", "body": "Drinks green tea, now without sugar.", "sources": []},
                call_id="c2",
            ),
        ],
        [_msg_item("Done.")],
    ]
    fake = _FakeClient(responses=_FakeResponses(on_create=lambda _i: steps.pop(0)))

    [stats] = Dreamer(manager, model="m", client=fake).run()  # type: ignore[arg-type]

    assert stats.discussed == 1 and stats.updated == 1
    for memory_id in ("2026-04-10_chess-openings_a3f", "2026-04-10_tea_b4c"):
        sources = manager.read_memory(memory_id)["frontmatter"]["sources"]
        assert sources == ["2026-04-10_08-00.log", "2026-04-14_09-15.log"], memory_id
