"""The app's loopback control API for the admin app: token, privacy, camera stream, head, sleep and wake."""

import io
import sys
import json
import asyncio
import threading
from types import SimpleNamespace
from typing import Any
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient

from reachy_mini_conversation_app import control_api, camera_frames
from reachy_mini_conversation_app.privacy import PrivacySwitch
from reachy_mini_conversation_app.games.base import Game, GameContext
from reachy_mini_conversation_app.control_api import PEEK_YAW_STEP, PEEK_PITCH_STEP, ControlApi, load_or_create_token
from reachy_mini_conversation_app.phone_story import PhoneStories
from reachy_mini_conversation_app.games.catalog import GameInfo
from reachy_mini_conversation_app.wake_learning.store import WakeLearningStore
from reachy_mini_conversation_app.games.big_brain_audio import RATE


TOKEN = "secret-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _jpeg(width: int = 1280, height: int = 720) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (90, 120, 150)).save(buffer, "JPEG")
    return buffer.getvalue()


@pytest.fixture
def switch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PrivacySwitch:
    """Give the control API and the camera a fresh privacy switch, off."""
    privacy = PrivacySwitch(tmp_path / "privacy.json")
    monkeypatch.setattr(control_api, "PRIVACY", privacy)
    monkeypatch.setattr(camera_frames, "PRIVACY", privacy)
    return privacy


def _api(*, sleeping: bool = False, media: Any = None, faces: Any = None) -> tuple[ControlApi, Any, Any]:
    movement = MagicMock()
    movement.sleeping = sleeping
    runtime = MagicMock()
    runtime.mode.value = "local_ambient"
    deps = SimpleNamespace(
        reachy_mini=SimpleNamespace(media=media),
        movement_manager=movement,
        face_recognition=faces,
        calls=SimpleNamespace(linked=True),
        instance_path=None,
        camera_enabled=True,
    )
    return ControlApi(deps, runtime, TOKEN), movement, runtime  # type: ignore[arg-type]


def _client(api: ControlApi, host: str = "127.0.0.1") -> TestClient:
    return TestClient(api.app, base_url="http://127.0.0.1:7861", client=(host, 50000))


@pytest.mark.parametrize(
    ("headers", "host"),
    [
        ({}, "127.0.0.1"),
        ({"Authorization": "Bearer wrong"}, "127.0.0.1"),
        ({"Authorization": "Bearer \u00e9".encode("latin-1")}, "127.0.0.1"),
        (AUTH, "192.168.1.20"),
    ],
)
def test_requests_need_this_computer_and_the_token(switch: PrivacySwitch, headers: dict[str, Any], host: str) -> None:
    """Requests need this computer and the token."""
    api, movement, _ = _api()
    client = _client(api, host)
    assert client.get("/status", headers=headers).status_code == 403
    assert client.post("/privacy", json={"on": True}, headers=headers).status_code == 403
    assert client.get("/camera", headers=headers).status_code == 403
    assert switch.on is False
    movement.go_to_sleep.assert_not_called()


def test_status_reports_mode_sleep_privacy_and_calls(switch: PrivacySwitch) -> None:
    """Status reports mode sleep privacy and calls."""
    api, _, _ = _api(sleeping=True)
    status = _client(api).get("/status", headers=AUTH).json()
    assert status["mode"] == "local_ambient"
    assert status["sleeping"] is True
    assert status["privacy"] == {"on": False, "since": None}
    assert status["calls_linked"] is True
    assert status["in_call"] is False


def test_privacy_switches_and_the_camera_is_refused_while_it_is_on(switch: PrivacySwitch) -> None:
    """Privacy switches and the camera is refused while it is on."""
    api, _, _ = _api(media=SimpleNamespace(get_frame_jpeg=MagicMock(return_value=_jpeg())))
    client = _client(api)
    assert client.post("/privacy", json={"on": "yes"}, headers=AUTH).status_code == 400
    response = client.post("/privacy", json={"on": True}, headers=AUTH)
    assert response.status_code == 200 and response.json()["privacy"]["on"] is True
    assert switch.on is True
    assert client.get("/camera", headers=AUTH).status_code == 409
    assert camera_frames.capture_jpeg(api._deps.reachy_mini.media) is None


def test_the_camera_streams_small_jpeg_frames_and_stops_when_privacy_comes_on(
    switch: PrivacySwitch, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The camera streams small jpeg frames and stops when privacy comes on."""
    monkeypatch.setattr(control_api, "STREAM_FRAME_S", 0.0)
    calls = 0

    def get_frame_jpeg() -> bytes:
        nonlocal calls
        calls += 1
        if calls == 3:
            switch.set(True)
        return _jpeg()

    api, _, _ = _api(media=SimpleNamespace(get_frame_jpeg=get_frame_jpeg))
    with _client(api).stream("GET", "/camera", headers=AUTH) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("multipart/x-mixed-replace")
        body = response.read()
    frames = body.split(b"--frame\r\n")[1:]
    assert 1 <= len(frames) <= 3
    jpeg = frames[0].split(b"\r\n\r\n", 1)[1].rstrip(b"\r\n")
    with Image.open(io.BytesIO(jpeg)) as image:
        assert max(image.size) == control_api.STREAM_MAX_SIDE


def test_while_asleep_the_head_lifts_and_turns_in_steps_without_waking(switch: PrivacySwitch) -> None:
    """While asleep the head lifts and turns in steps without waking."""
    api, movement, _ = _api(sleeping=True)
    client = _client(api)
    assert client.post("/look-up", headers=AUTH).status_code == 200
    movement.peek.assert_called_with(0.0, 0.0, control_api.PEEK_HOLD_S)
    client.post("/head", json={"direction": "left"}, headers=AUTH)
    client.post("/head", json={"direction": "up"}, headers=AUTH)
    movement.peek.assert_called_with(PEEK_YAW_STEP, -PEEK_PITCH_STEP, control_api.PEEK_HOLD_S)
    for _ in range(10):
        client.post("/head", json={"direction": "right"}, headers=AUTH)
    assert movement.peek.call_args.args[0] == -60.0
    client.post("/head", json={"direction": "center"}, headers=AUTH)
    movement.peek.assert_called_with(0.0, 0.0, control_api.PEEK_HOLD_S)
    movement.wake_up.assert_not_called()
    assert client.post("/head", json={"direction": "spin"}, headers=AUTH).status_code == 400


def test_while_awake_the_head_turns_like_the_move_head_tool(
    switch: PrivacySwitch, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While awake the head turns like the move head tool."""
    turns: list[str] = []

    class FakeMoveHead:
        async def __call__(self, deps: Any, **kwargs: Any) -> dict[str, Any]:
            turns.append(kwargs["direction"])
            return {"status": f"looking {kwargs['direction']}"}

    monkeypatch.setattr(control_api, "MoveHead", FakeMoveHead)
    api, movement, _ = _api(sleeping=False)
    client = _client(api)
    assert client.post("/head", json={"direction": "left"}, headers=AUTH).status_code == 200
    client.post("/head", json={"direction": "center"}, headers=AUTH)
    assert turns == ["left", "front"]
    movement.peek.assert_not_called()
    assert client.post("/look-up", headers=AUTH).status_code == 409


def test_sleep_and_wake(switch: PrivacySwitch) -> None:
    """Sleep and wake."""
    api, movement, runtime = _api()
    client = _client(api)
    assert client.post("/sleep", headers=AUTH).status_code == 200
    movement.go_to_sleep.assert_called_once()
    runtime.request_close.assert_called_once_with("go_to_sleep")
    runtime.set_asleep.assert_called_with(True)
    assert client.post("/wake", headers=AUTH).status_code == 200
    movement.wake_up.assert_called_once()
    runtime.set_asleep.assert_called_with(False)


def test_waking_is_refused_while_privacy_is_on(switch: PrivacySwitch) -> None:
    """Waking is refused while privacy is on."""
    switch.set(True)
    api, movement, _ = _api(sleeping=True)
    assert _client(api).post("/wake", headers=AUTH).status_code == 409
    movement.wake_up.assert_not_called()


def test_face_routes_need_face_recognition_and_the_token(switch: PrivacySwitch) -> None:
    """Face routes need face recognition and the token."""
    api, _, _ = _api(faces=None)
    assert _client(api).get("/api/faces", headers=AUTH).status_code == 404
    registry = MagicMock()
    registry.people.return_value = []
    api, _, _ = _api(faces=SimpleNamespace(registry=registry))
    client = _client(api)
    assert client.get("/api/faces").status_code == 403
    assert client.get("/api/faces", headers=AUTH).json() == {"people": []}


def test_the_token_is_created_once_owner_only(tmp_path: Path) -> None:
    """The token is created once owner only."""
    path = tmp_path / "share" / "control-token"
    token = load_or_create_token(path)
    assert len(token) >= 32
    assert load_or_create_token(path) == token
    if sys.platform != "win32":
        assert path.stat().st_mode & 0o777 == 0o600


def test_a_missed_call_is_marked_for_whoever_tapped_it_unless_privacy_is_on(switch: PrivacySwitch) -> None:
    """The phone's "He missed me" keeps the minute before now; with the microphone off there is nothing to keep."""
    api, _, runtime = _api()
    runtime.mark_missed.return_value = True
    client = _client(api)

    response = client.post("/wake/missed", json={"who": "adriana@example.com"}, headers=AUTH)
    assert response.status_code == 200 and response.json() == {"ok": True}
    runtime.mark_missed.assert_called_once_with(by="app", who="adriana@example.com")

    switch.set(True)
    assert client.post("/wake/missed", json={"who": ""}, headers=AUTH).status_code == 409
    assert runtime.mark_missed.call_count == 1


def test_a_false_wake_is_marked_and_ends_its_conversation() -> None:
    """The phone's "Woke for nothing" marks the latest wake and closes it; with no recent wake it says so."""
    api, _, runtime = _api()
    runtime.mark_false_wake.return_value = True
    client = _client(api)

    response = client.post("/wake/false", headers=AUTH)
    assert response.status_code == 200 and response.json() == {"ok": True}
    runtime.mark_false_wake.assert_called_once_with(by="app", close=True)

    runtime.mark_false_wake.return_value = False
    assert client.post("/wake/false", headers=AUTH).status_code == 409


@pytest.mark.parametrize(
    ("samples", "expected"),
    [
        (np.concatenate([np.full(8000, 2), np.full(8000, 3000), np.full(16000, 2)]), {"ok": True, "reason": None}),
        (np.full(32000, 2), {"ok": False, "reason": "quiet"}),
        (np.concatenate([np.full(8000, 2), np.full(128000, 3000)]), {"ok": False, "reason": "too_long"}),
    ],
)
def test_a_recording_of_the_name_keeps_only_the_voice(
    switch: PrivacySwitch, tmp_path: Path, samples: Any, expected: dict[str, Any]
) -> None:
    """A take is cut to the voice and kept for the person; silence or a long speech is not kept."""
    api, _, runtime = _api()
    store = WakeLearningStore(tmp_path / "learning", clips=tmp_path / "clips")
    api._wake_store = store

    async def record_name() -> tuple[int, Any]:
        return 16000, samples.astype(np.int16)

    runtime.record_name = record_name
    response = _client(api).post("/wake/take", json={"person": "Lucía", "prompt": "from the kitchen"}, headers=AUTH)

    assert response.status_code == 200
    assert {key: response.json()[key] for key in expected} == expected
    kept = store.all_recordings()
    assert len(kept) == int(expected["ok"])
    if kept:
        assert kept[0]["person"] == "Lucía" and kept[0]["prompt"] == "from the kitchen"
        assert 0.5 < kept[0]["seconds"] <= 1.05  # the voice and a quarter second either side


def test_a_recording_is_refused_when_he_cannot_listen(switch: PrivacySwitch, tmp_path: Path) -> None:
    """In a conversation (or without wake learning) there is no take; a bad request is refused before trying."""
    api, _, runtime = _api()
    api._wake_store = WakeLearningStore(tmp_path / "learning", clips=tmp_path / "clips")

    async def record_name() -> None:
        return None

    runtime.record_name = record_name
    client = _client(api)

    assert client.post("/wake/take", json={"person": "Lucía", "prompt": ""}, headers=AUTH).status_code == 409
    assert client.post("/wake/take", json={"person": " ", "prompt": ""}, headers=AUTH).status_code == 400


class _Games:
    """A stand-in game host that records what the phone asked."""

    def __init__(self) -> None:
        self.actions: list[tuple[str, ...]] = []

    def status(self) -> dict[str, Any]:
        return {"state": "idle", "game": None, "progress": "", "games": [{"key": "colors", "title": {}}]}

    def start(self, key: str, language: str, kids: bool = False, *, by_parent: bool = False) -> str | None:
        assert by_parent  # a tap in the app is a parent's: not counted against the kids' stories
        self.actions.append(("start", key, language, *(["kids"] if kids else [])))
        return None if key == "colors" else f"There is no game {key!r}."

    def pause(self) -> None:
        self.actions.append(("pause",))

    def resume(self, *, say: bool = False) -> None:
        self.actions.append(("resume",))

    def end(self, reason: str) -> None:
        self.actions.append(("end",))


@pytest.fixture
def runtime_loop() -> Any:
    """Run the runtime's event loop in its own thread, as in the app."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=2)
    loop.close()


def test_games_start_pause_and_end_from_the_phone(switch: PrivacySwitch, runtime_loop: Any) -> None:
    """A tap starts a game (waking him first), and pauses or ends it; status shows the games."""
    api, movement, runtime = _api(sleeping=True)
    games = _Games()
    api._deps.games = games  # type: ignore[attr-defined]
    runtime.loop = runtime_loop
    client = _client(api)
    assert client.get("/status", headers=AUTH).json()["game"]["games"][0]["key"] == "colors"
    assert client.post("/game", json={"action": "start", "game": "colors"}, headers=AUTH).status_code == 200
    movement.wake_up.assert_called_once()
    assert client.post("/game", json={"action": "pause"}, headers=AUTH).status_code == 200
    assert client.post("/game", json={"action": "end"}, headers=AUTH).status_code == 200
    kids = {"action": "start", "game": "colors", "language": "en", "kids": True}
    assert client.post("/game", json=kids, headers=AUTH).status_code == 200
    refused = client.post("/game", json={"action": "start", "game": "chess"}, headers=AUTH)
    assert refused.status_code == 400 and "chess" in refused.json()["error"]
    assert games.actions == [
        ("start", "colors", "es"),
        ("pause",),
        ("end",),
        ("start", "colors", "en", "kids"),
        ("start", "chess", "es"),
    ]
    switch.set(True)
    assert client.post("/game", json={"action": "start", "game": "colors"}, headers=AUTH).status_code == 409


def test_games_are_refused_when_not_set_up(switch: PrivacySwitch) -> None:
    """Without the game host (no hybrid runtime or no TypeSafe key) the phone is told so."""
    api, _, _ = _api()
    client = _client(api)
    assert client.get("/status", headers=AUTH).json()["game"] is None
    assert client.post("/game", json={"action": "pause"}, headers=AUTH).status_code == 404


def test_be_reachy_streams_smaller_frames_more_often(switch: PrivacySwitch, monkeypatch: pytest.MonkeyPatch) -> None:
    """``?fast=1`` (the full-screen view) sends frames no larger than FAST_STREAM_MAX_SIDE."""
    monkeypatch.setattr(control_api, "FAST_STREAM_FRAME_S", 0.0)
    calls = 0

    def get_frame_jpeg() -> bytes:
        nonlocal calls
        calls += 1
        if calls == 2:
            switch.set(True)
        return _jpeg()

    api, _, _ = _api(media=SimpleNamespace(get_frame_jpeg=get_frame_jpeg))
    with _client(api).stream("GET", "/camera?fast=1", headers=AUTH) as response:
        body = response.read()
    jpeg = body.split(b"--frame\r\n")[1].split(b"\r\n\r\n", 1)[1].rstrip(b"\r\n")
    with Image.open(io.BytesIO(jpeg)) as image:
        assert max(image.size) == control_api.FAST_STREAM_MAX_SIDE


class _IntercomRuntime:
    """The runtime's intercom side, on its own loop: the tap it was given and the voice it played."""

    def __init__(self, loop: asyncio.AbstractEventLoop, refusal: str = "") -> None:
        self.loop = loop
        self.refusal = refusal
        self.tap: Any = None
        self.closed: list[Any] = []
        self.played: list[np.ndarray] = []
        self.talks = 0

    async def open_intercom(self, tap: Any) -> str:
        if not self.refusal:
            self.tap = tap
        return self.refusal

    def close_intercom(self, tap: Any) -> None:
        self.closed.append(tap)

    async def play_intercom(self, tap: Any, voice: Any) -> None:
        assert tap == self.tap
        self.talks += 1
        async for piece in voice:
            self.played.append(piece)


def _intercom_api(runtime: _IntercomRuntime) -> ControlApi:
    api, _, _ = _api()
    api._runtime = runtime  # type: ignore[assignment]
    return api


def test_the_intercom_carries_the_room_to_the_phone_and_its_voice_to_reachy(
    switch: PrivacySwitch, runtime_loop: Any
) -> None:
    """The phone hears 16 kHz PCM from the mic; what it sends while holding to talk is played; leaving closes it."""
    runtime = _IntercomRuntime(runtime_loop)
    with _client(_intercom_api(runtime)).websocket_connect("/intercom", headers=AUTH) as socket:
        assert socket.receive_json() == {"ready": True}
        runtime_loop.call_soon_threadsafe(runtime.tap, (48_000, np.full(4_800, 0.25, dtype=np.float32)))
        heard = socket.receive_bytes()
        assert len(heard) == 1_600 * 2, "100 ms of the room at 16 kHz, 16-bit"

        socket.send_bytes(np.ones(160, dtype="<i2").tobytes())  # not talking: dropped
        socket.send_json({"talk": True})
        socket.send_bytes(np.full(160, 7, dtype="<i2").tobytes())
        socket.send_bytes(b"\x01")  # malformed: dropped
        socket.send_bytes(np.full(320, 9, dtype="<i2").tobytes())
        socket.send_json({"talk": False})
        assert _eventually(lambda: [len(piece) for piece in runtime.played] == [160, 320])
    assert _eventually(lambda: runtime.closed == [runtime.tap])
    assert runtime.talks == 1 and int(runtime.played[0][0]) == 7


def test_the_phone_chooses_the_voice_reachy_talks_in(switch: PrivacySwitch, runtime_loop: Any) -> None:
    """A talk carries the fun voice picked on the phone; the next talk can pick another."""
    runtime = _IntercomRuntime(runtime_loop)
    hum = (np.sin(2 * np.pi * 200 * np.arange(1600) / 16_000) * 8000).astype("<i2")
    with _client(_intercom_api(runtime)).websocket_connect("/intercom", headers=AUTH) as socket:
        assert socket.receive_json() == {"ready": True}
        socket.send_json({"talk": True, "voice": "robot"})
        socket.send_bytes(hum.tobytes())
        socket.send_json({"talk": False})
        assert _eventually(lambda: len(runtime.played) == 2)  # the voice, then the robot's short tail
        socket.send_json({"talk": True, "voice": 3})  # not a name: his own voice
        socket.send_bytes(hum.tobytes())
        socket.send_json({"talk": False})
        assert _eventually(lambda: len(runtime.played) == 3)
    assert not np.array_equal(runtime.played[0], hum)
    assert np.array_equal(runtime.played[2], hum)


@pytest.mark.parametrize("why", ["token", "privacy", "busy", "game"])
def test_the_intercom_is_refused(switch: PrivacySwitch, runtime_loop: Any, why: str) -> None:
    """No token, privacy on, Reachy busy or a game on: the phone is told why and nothing opens."""
    from starlette.websockets import WebSocketDisconnect

    runtime = _IntercomRuntime(runtime_loop, refusal="Reachy is busy. Try again in a moment." if why == "busy" else "")
    api = _intercom_api(runtime)
    if why == "privacy":
        switch.set(True)
    if why == "game":
        api._deps.games = SimpleNamespace(active=True)  # type: ignore[attr-defined]
    client = _client(api)
    if why == "token":
        with pytest.raises(WebSocketDisconnect) as refused:
            with client.websocket_connect("/intercom") as socket:
                socket.receive_json()
        assert refused.value.code == 1008
        return
    with client.websocket_connect("/intercom", headers=AUTH) as socket:
        error = socket.receive_json()["error"]
    expected = {"privacy": "Privacy is on.", "busy": "Reachy is busy", "game": "A game is on."}[why]
    assert error.startswith(expected)
    assert runtime.tap is None and not runtime.closed


def test_be_reachy_turns_the_head_where_the_phone_points_until_it_leaves(switch: PrivacySwitch) -> None:
    """Each angle pair turns the head; anything else is ignored; closing the view lets the head go."""
    api, movement, _ = _api()
    with _client(api).websocket_connect("/look", headers=AUTH) as socket:
        socket.send_json({"yaw": 12.5, "pitch": -4})
        socket.send_json({"yaw": True, "pitch": 0})
        socket.send_json({"yaw": "left"})
        socket.send_json([1, 2])
        socket.send_json({"yaw": -30, "pitch": 10})
    assert _eventually(lambda: movement.stop_looking_remotely.called)
    assert [c.args for c in movement.look_remotely.call_args_list] == [(12.5, -4.0), (-30.0, 10.0)]


class _PhoneStory(Game):
    """A story that plays one line on the phone and ends."""

    info = GameInfo(
        key="cuento", names=frozenset(), title={"es": "El cuento", "it": "La storia"}, pitch={}, rules="", kind="story"
    )

    async def play(self, context: GameContext) -> None:
        assert context.services.say_audio is not None
        await context.services.say_audio(RATE, np.zeros(240, dtype=np.int16), "Había una vez", context.language, None)


def test_a_story_plays_on_the_phone_until_it_ends(switch: PrivacySwitch, passthrough_encoder: tuple[str, ...]) -> None:
    """The phone gets the story's stream and a mark, says it played, and the story ends; privacy does not stop it."""
    switch.set(True)
    api, _, _ = _api()
    stories = PhoneStories({"cuento": _PhoneStory}, encoder=passthrough_encoder)
    api._phone_stories = stories
    with _client(api).websocket_connect("/phone-story?key=cuento&language=it", headers=AUTH) as socket:
        texts: list[dict[str, Any]] = []
        streamed = 0
        while not any("clip" in text for text in texts):
            message = socket.receive()
            if message.get("bytes"):
                streamed += len(message["bytes"])
            else:
                texts.append(json.loads(message["text"]))
        assert texts[:2] == [{"ready": True, "audio": "audio/mpeg"}, {"story": "cuento", "title": "La storia"}]
        assert texts[2]["clip"] == 1 and texts[2]["listen"] == 0.0 and texts[2]["at"] > 0
        assert stories.busy
        while not streamed:  # the stream reaches the phone before anything has played
            streamed += len(socket.receive_bytes())
        socket.send_json({"played": 1})
        while (message := socket.receive()).get("text") is None or "end" not in message["text"]:
            pass
    assert _eventually(lambda: not stories.busy)


@pytest.mark.parametrize(
    ("query", "busy", "error"),
    [
        ("key=nope", False, "That story isn't here."),
        ("key=cuento", True, "A story is already playing on a phone."),
        ("key=cuento&none=1", False, "Stories aren't available."),
    ],
)
def test_a_story_on_the_phone_is_refused(switch: PrivacySwitch, query: str, busy: bool, error: str) -> None:
    """An unknown story, a second phone or no stories at all: the phone is told why."""
    api, _, _ = _api()
    if "none" not in query:
        api._phone_stories = PhoneStories({"cuento": _PhoneStory})
        api._phone_stories.busy = busy
    with _client(api).websocket_connect(f"/phone-story?{query}", headers=AUTH) as socket:
        assert socket.receive_json() == {"error": error}


def _eventually(check: Any, timeout: float = 2.0) -> bool:
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.01)
    return False


class _Home:
    """The home controls, answering as told and noting which loop each call ran on."""

    def __init__(self, answer: dict[str, Any] | None = None) -> None:
        self.answer = answer or {"ok": True}
        self.calls: list[tuple[str, Any]] = []
        self.loops: list[Any] = []

    async def _note(self, name: str, payload: Any) -> dict[str, Any]:
        self.calls.append((name, payload))
        self.loops.append(asyncio.get_running_loop())
        return dict(self.answer)

    async def status(self) -> dict[str, Any]:
        return await self._note("status", None)

    async def light(self, payload: Any) -> dict[str, Any]:
        return await self._note("light", payload)

    async def all_off(self) -> dict[str, Any]:
        return await self._note("all-off", None)

    async def routine(self, name: Any) -> dict[str, Any]:
        return await self._note("routine", name)

    async def tv(self, payload: Any) -> dict[str, Any]:
        return await self._note("tv", payload)

    async def music(self, payload: Any) -> dict[str, Any]:
        return await self._note("music", payload)

    async def routines(self) -> dict[str, Any]:
        return await self._note("routines", None)

    async def save_routines(self, payload: Any) -> dict[str, Any]:
        return await self._note("save_routines", payload)


def test_home_controls_run_on_the_runtimes_loop(switch: PrivacySwitch, runtime_loop: Any) -> None:
    """Status and each change run where the TV and hub connections live; a refusal is a 409 with its reason."""
    api, movement, runtime = _api()
    runtime.loop = runtime_loop
    home = _Home({"lights": None, "tv": None, "music": None})
    api._home = home  # type: ignore[assignment]
    client = _client(api)
    assert client.get("/home", headers=AUTH).json() == {"lights": None, "tv": None, "music": None}
    home.answer = {"ok": True}
    assert client.post("/home/light", json={"target": "Dining", "on": True}, headers=AUTH).status_code == 200
    assert client.post("/home/all-off", headers=AUTH).status_code == 200
    assert client.post("/home/tv", json={"action": "power", "on": False}, headers=AUTH).status_code == 200
    assert client.post("/home/music", json={"action": "pause"}, headers=AUTH).status_code == 200
    assert client.post("/home/sofa", json={}, headers=AUTH).status_code == 404
    home.answer = {"error": "A game is on"}
    refused = client.post("/home/routine", json={"name": "movie mode"}, headers=AUTH)
    assert refused.status_code == 409 and refused.json() == {"error": "A game is on"}
    assert [name for name, _ in home.calls] == ["status", "light", "all-off", "tv", "music", "routine"]
    assert home.calls[1][1] == {"target": "Dining", "on": True} and home.calls[5][1] == "movie mode"
    assert set(home.loops) == {runtime_loop}
    assert client.post("/home/light", json={"target": "x", "on": True}).status_code == 403
    movement.go_to_sleep.assert_not_called()


def test_a_bedtime_routine_from_the_phone_puts_him_to_sleep(switch: PrivacySwitch, runtime_loop: Any) -> None:
    """A routine that says sleep closes the conversation and lowers his head, as the spoken one does."""
    api, movement, runtime = _api()
    runtime.loop = runtime_loop
    api._home = _Home({"ok": True, "sleep": True})  # type: ignore[assignment]
    assert _client(api).post("/home/routine", json={"name": "good night"}, headers=AUTH).status_code == 200
    movement.go_to_sleep.assert_called_once()
    runtime.request_close.assert_called_once_with("go_to_sleep")


def test_home_controls_need_the_runtime(switch: PrivacySwitch) -> None:
    """Without the hybrid runtime there is no loop to run them on."""
    api, _, _ = _api()
    api._runtime = None
    assert _client(api).get("/home", headers=AUTH).status_code == 503


def test_routines_are_read_and_saved_on_the_runtimes_loop(switch: PrivacySwitch, runtime_loop: Any) -> None:
    """Every routine fits in one save (larger than other bodies); a refusal is a 409 with its reason."""
    api, _, runtime = _api()
    runtime.loop = runtime_loop
    home = _Home({"routines": [], "version": "v1"})
    api._home = home  # type: ignore[assignment]
    client = _client(api)
    assert client.get("/home/routines", headers=AUTH).json() == {"routines": [], "version": "v1"}
    many = {"version": "v1", "routines": [{"say": [f"routine {n}"], "on": ["all"] * 30} for n in range(30)]}
    home.answer = {"ok": True, "version": "v2"}
    assert client.put("/home/routines", json=many, headers=AUTH).json() == {"ok": True, "version": "v2"}
    assert home.calls[-1] == ("save_routines", many)
    home.answer = {"error": "The routines changed since you opened them."}
    assert client.put("/home/routines", json=many, headers=AUTH).status_code == 409
    assert client.put("/home/routines", json=many).status_code == 403
    assert set(home.loops) == {runtime_loop}
