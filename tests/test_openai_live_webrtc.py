"""Offline signaling and media tests using real PyAV frames and a fake peer."""

import json
import asyncio
import threading
from fractions import Fraction
from unittest.mock import AsyncMock, MagicMock

import av
import httpx
import numpy as np
import pytest
from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError

from reachy_mini_conversation_app import openai_live_webrtc as rtc
from reachy_mini_conversation_app.privacy import PRIVACY


@pytest.mark.asyncio
async def test_microphone_frames_pad_and_discard_private_backlog(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve split input, pad to 20 ms, and discard queued audio on privacy."""
    track = rtc.MicrophoneTrack(lambda: True)
    source = np.arange(600, dtype=np.int16)
    assert track.push_audio(source[:18])
    assert track.push_audio(source[18:])
    first, second, idle = await track.recv(), await track.recv(), await track.recv()
    assert first.sample_rate == 24000 and first.time_base == Fraction(1, 24000)
    assert first.format.name == "s16" and first.layout.name == "mono"
    assert (first.pts, second.pts, idle.pts) == (0, 480, 960)
    np.testing.assert_array_equal(first.to_ndarray()[0], source[:480])
    np.testing.assert_array_equal(second.to_ndarray()[0], np.pad(source[480:], (0, 360)))
    assert not idle.to_ndarray().any()
    # Keep backlog bounded to 60 ms (3 packets) so stalls do not leave stale lag behind.
    long_source = np.arange(480 * 6, dtype=np.int16)
    assert track.push_audio(long_source)
    newest = await track.recv()
    np.testing.assert_array_equal(newest.to_ndarray()[0], long_source[480 * 3 : 480 * 4])
    assert track.push_audio(source)
    monkeypatch.setattr(PRIVACY, "_on", True)
    assert not track.push_audio(source)
    assert not (await track.recv()).to_ndarray().any()
    monkeypatch.setattr(PRIVACY, "_on", False)
    assert not (await track.recv()).to_ndarray().any()
    track.stop()
    with pytest.raises(MediaStreamError):
        await track.recv()


@pytest.mark.asyncio
async def test_camera_off_loop_even_size_and_private_idle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only real, boosted frames count, even if privacy changes during capture."""
    monkeypatch.setattr(rtc, "_VIDEO_INTERVAL_S", 0)
    media = MagicMock()
    pixels = np.full((511, 1025, 3), 20, dtype=np.uint8)
    pixels[:, 512:] = 80
    loop_thread = threading.get_ident()
    captures = []

    def capture() -> np.ndarray:
        captures.append(threading.get_ident())
        return pixels

    media.get_frame.side_effect = capture
    traffic: list[int] = []
    active = False
    track = rtc.CameraTrack(media, lambda: active, traffic.append)
    assert not (await track.recv()).to_ndarray(format="bgr24").any()
    assert not captures
    active = True
    frame = await track.recv()
    assert (frame.width, frame.height) == (768, 382)
    assert frame.format.name == "yuv420p"
    assert frame.to_ndarray(format="bgr24")[:, -10:].mean() > 200
    assert len(captures) == 1 and captures[0] != loop_thread
    assert traffic == [768 * 382 * 3 // 2]
    monkeypatch.setattr(PRIVACY, "_on", True)
    private_frame = await track.recv()
    assert (private_frame.width, private_frame.height) == (768, 382)
    assert private_frame.format.name == "yuv420p"
    assert not private_frame.to_ndarray(format="bgr24").any()
    assert len(captures) == 1
    monkeypatch.setattr(PRIVACY, "_on", False)

    def private_capture() -> np.ndarray:
        monkeypatch.setattr(PRIVACY, "_on", True)
        return pixels

    media.get_frame.side_effect = private_capture
    assert not (await track.recv()).to_ndarray(format="bgr24").any()
    assert len(traffic) == 1
    track.stop()


class _Gateway:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.peer = MagicMock(spec=RTCPeerConnection)
        self.peer.iceGatheringState = "complete"
        self.peer.localDescription = RTCSessionDescription(sdp="local-sdp", type="offer")
        self.peer.createOffer.return_value = RTCSessionDescription(sdp="before-ice", type="offer")
        self.channel = self.peer.createDataChannel.return_value
        self.events = {}
        self.channel.on.side_effect = self.events.__setitem__
        self.peer.on.side_effect = self.events.__setitem__
        self.peer.setRemoteDescription.side_effect = lambda answer: self.events["open"]()
        monkeypatch.setattr(rtc, "RTCPeerConnection", MagicMock(return_value=self.peer))
        self.answer = httpx.Response(
            200, json={"session": {"id": "test"}, "transport": {"type": "webrtc", "sdp": "remote-sdp"}}
        )
        self.requests = []

        async def post(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            return self.answer

        client = httpx.AsyncClient(transport=httpx.MockTransport(post))
        monkeypatch.setattr(rtc.httpx, "AsyncClient", lambda **kwargs: client)
        self.on_audio = MagicMock(return_value=None)

    async def connect(self, *, video: bool = False) -> rtc.WebRTCTransport:
        return await rtc.WebRTCTransport.connect(
            api_key="private-key",
            session={"model": "gpt-live-1.2"},
            media=MagicMock() if video else None,
            media_allowed=lambda: True,
            on_audio=self.on_audio,
            on_video_frame=MagicMock(),
        )


@pytest.mark.asyncio
async def test_offer_answer_and_event_channel(monkeypatch: pytest.MonkeyPatch) -> None:
    """POST the gathered offer and exchange ordered JSON over oai-events."""
    gateway = _Gateway(monkeypatch)
    transport = await gateway.connect(video=True)
    peer = gateway.peer
    calls = [call[0] for call in peer.method_calls]
    assert calls.index("createDataChannel") < calls.index("createOffer")
    peer.createDataChannel.assert_called_once_with("oai-events")
    peer.setLocalDescription.assert_awaited_once_with(peer.createOffer.return_value)
    (request,) = gateway.requests
    assert request.method == "POST" and str(request.url) == "https://api.openai.com/v1/live/sessions"
    assert request.headers["authorization"] == "Bearer private-key"
    assert request.headers["content-type"] == "application/json"
    assert json.loads(request.content) == {
        "session": {"model": "gpt-live-1.2"},
        "transport": {"type": "webrtc", "sdp": "local-sdp"},
    }
    peer.setRemoteDescription.assert_awaited_once_with(RTCSessionDescription(sdp="remote-sdp", type="answer"))
    assert peer.addTransceiver.call_args.kwargs == {"direction": "sendonly"}
    codecs = peer.addTransceiver.return_value.setCodecPreferences.call_args.args[0]
    assert codecs[0].mimeType == "video/H264"
    assert transport.push_audio(np.ones(480, dtype=np.int16))
    await transport.send('{"type":"session.close"}')
    gateway.channel.send.assert_called_once_with('{"type":"session.close"}')
    gateway.events["message"]('{"type":"session.closed"}')
    assert await transport.recv() == '{"type":"session.closed"}'
    await transport.close()
    await transport.close()
    peer.close.assert_awaited_once()
    gateway.channel.close.assert_called_once()
    assert peer.addTrack.call_args.args[0].readyState == "ended"
    assert peer.addTransceiver.call_args.args[0].readyState == "ended"


@pytest.mark.asyncio
async def test_remote_audio_and_peer_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resample stereo into mono and cancel the blocked reader after connection loss."""
    gateway = _Gateway(monkeypatch)
    received = asyncio.Event()
    cancelled = asyncio.Event()
    remote = MagicMock(kind="audio")
    packet = av.AudioFrame.from_ndarray(np.full((1, 1920), 800, dtype=np.int16), format="s16", layout="stereo")
    packet.sample_rate = 48_000

    async def read() -> av.AudioFrame:
        if not received.is_set():
            return packet
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    gateway.on_audio = AsyncMock(side_effect=lambda pcm: received.set())
    remote.recv = read
    transport = await gateway.connect()
    gateway.peer.addTransceiver.assert_not_called()
    gateway.events["track"](remote)
    await asyncio.wait_for(received.wait(), 1)
    (pcm,) = gateway.on_audio.await_args.args
    assert pcm.ndim == 1 and pcm.dtype == np.int16
    assert 450 <= pcm.size <= 480 and np.all(pcm == 800)
    gateway.peer.connectionState = "failed"
    gateway.events["connectionstatechange"]()
    with pytest.raises(ConnectionError):
        await asyncio.wait_for(transport.recv(), 1)
    await transport.close()
    assert cancelled.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["http", "invalid", "ice_timeout", "timeout", "cancelled", "early_close"])
async def test_failed_handshake_releases_peer(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, failure: str
) -> None:
    """All failed negotiations release media without exposing the request or answer."""
    gateway = _Gateway(monkeypatch)
    expected = RuntimeError
    if failure == "http":
        gateway.answer = httpx.Response(401, json={"error": {"code": "invalid_api_key", "message": "private-body"}})
    elif failure == "invalid":
        gateway.answer = httpx.Response(200, json={"transport": {"sdp": None}})
    elif failure == "ice_timeout":

        async def _hang(_offer: object) -> None:
            await asyncio.Event().wait()

        gateway.peer.setLocalDescription.side_effect = _hang
        monkeypatch.setattr(rtc, "_ICE_TIMEOUT_S", 0.001)
        expected = asyncio.TimeoutError
    elif failure == "timeout":
        gateway.peer.setRemoteDescription.side_effect = None
        monkeypatch.setattr(rtc, "_OPEN_TIMEOUT_S", 0.001)
        expected = asyncio.TimeoutError
    elif failure == "cancelled":
        gateway.peer.createOffer.side_effect = asyncio.CancelledError
        expected = asyncio.CancelledError
    else:
        gateway.peer.setRemoteDescription.side_effect = lambda answer: gateway.events["close"]()
    with pytest.raises(expected):
        await gateway.connect()
    gateway.peer.close.assert_awaited_once()
    gateway.channel.close.assert_called_once()
    assert gateway.peer.addTrack.call_args.args[0].readyState == "ended"
    if failure == "ice_timeout":
        assert not gateway.requests
    if failure == "http":
        assert "invalid_api_key" in caplog.text
    assert not any(token in caplog.text for token in ("private-key", "private-body", "local-sdp", "remote-sdp"))


@pytest.mark.asyncio
async def test_stalled_peer_close_fences_media_and_readers(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stuck peer cannot block shutdown or leave the camera and microphone active."""
    gateway = _Gateway(monkeypatch)
    transport = await gateway.connect(video=True)
    reader = asyncio.create_task(transport.recv())
    gateway.peer.close.side_effect = asyncio.Event().wait
    monkeypatch.setattr(rtc, "_CLOSE_TIMEOUT_S", 0.01)
    with pytest.raises(TimeoutError, match="close timed out"):
        await transport.close()
    with pytest.raises(ConnectionError):
        await asyncio.wait_for(reader, 1)
    assert not transport.push_audio(np.ones(480, dtype=np.int16))
    assert gateway.peer.addTransceiver.call_args.args[0].readyState == "ended"
    await transport.close()
