"""GPT Live WebRTC signaling, ordered session events and duplex media."""

import time
import asyncio
import logging
from typing import TYPE_CHECKING
from fractions import Fraction
from collections.abc import Callable, Awaitable

import av
import httpx
import numpy as np
from aiortc import RTCRtpSender, MediaStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from numpy.typing import NDArray
from aiortc.mediastreams import MediaStreamError

from reachy_mini_conversation_app import camera_frames
from reachy_mini_conversation_app.privacy import PRIVACY


if TYPE_CHECKING:
    from reachy_mini.media.media_manager import MediaManager


logger = logging.getLogger(__name__)
# aiortc's debug messages include full SDP and ICE credentials.
logging.getLogger("aiortc.rtcpeerconnection").setLevel(logging.INFO)

OPENAI_LIVE_WEBRTC_ENDPOINT = "https://api.openai.com/v1/live/sessions"
SAMPLE_RATE = 24_000
_PACKET_SAMPLES = SAMPLE_RATE // 50
# Keep at most 3 packets (60 ms) buffered so an event-loop stall never leaves half a second of lag.
_MAX_MIC_BUFFER_BYTES = _PACKET_SAMPLES * 2 * 3
_VIDEO_INTERVAL_S = 0.5
_ICE_TIMEOUT_S = 5.0
_OPEN_TIMEOUT_S = 10.0
_CLOSE_TIMEOUT_S = 5.0
AudioCallback = Callable[[NDArray[np.int16]], Awaitable[None] | None]


class MicrophoneTrack(MediaStreamTrack):
    """Clock 20 ms of PCM into Opus at a time, padding missing samples with silence."""

    kind = "audio"

    def __init__(self, media_allowed: Callable[[], bool]) -> None:
        """Start with an empty microphone queue."""
        super().__init__()
        self._media_allowed = media_allowed
        self._buffer = bytearray()
        self._pts = 0
        self._next_packet = 0.0

    def push_audio(self, pcm: NDArray[np.int16]) -> bool:
        """Queue microphone samples while keeping latency bounded to 60 ms."""
        if self.readyState != "live" or PRIVACY.on or not self._media_allowed():
            return False
        self._buffer.extend(pcm.tobytes())
        del self._buffer[:-_MAX_MIC_BUFFER_BYTES]
        return True

    async def recv(self) -> av.AudioFrame:
        """Return the next mono PCM16 packet on the audio clock."""
        await asyncio.sleep(max(0.0, self._next_packet - time.monotonic()))
        if self.readyState != "live":
            raise MediaStreamError
        now = time.monotonic()
        self._next_packet = max((self._next_packet or now) + 0.02, now)
        if PRIVACY.on or not self._media_allowed():
            self._buffer.clear()
        size = _PACKET_SAMPLES * 2
        packet = self._buffer[:size]
        del self._buffer[:size]
        frame = av.AudioFrame(format="s16", layout="mono", samples=_PACKET_SAMPLES)
        frame.planes[0].update(packet.ljust(size, b"\0"))
        frame.sample_rate = SAMPLE_RATE
        frame.time_base = Fraction(1, SAMPLE_RATE)
        frame.pts = self._pts
        self._pts += _PACKET_SAMPLES
        return frame


class CameraTrack(MediaStreamTrack):
    """Offer low-rate Reachy video only during an active, non-private session."""

    kind = "video"

    def __init__(
        self, media: "MediaManager", media_allowed: Callable[[], bool], on_frame: Callable[[int], None]
    ) -> None:
        """Bind the camera and session privacy gate."""
        super().__init__()
        self._media = media
        self._media_allowed = media_allowed
        self._on_frame = on_frame
        self._next_frame = 0.0
        self._failed = False
        self._last_size: tuple[int, int] = (320, 240)

    def _capture(self) -> av.VideoFrame | None:
        pixels = camera_frames.capture_frame(self._media)
        if pixels is None or PRIVACY.on:
            return None
        frame = av.VideoFrame.from_ndarray(camera_frames.boost_dim_frame(pixels), format="bgr24")
        width, height = camera_frames.fit_size(frame.width, frame.height, camera_frames.MODEL_FRAME_MAX_SIDE)
        self._last_size = (width, height)
        return frame.reformat(width=width, height=height, format="yuv420p")

    def _black_frame(self) -> av.VideoFrame:
        width, height = self._last_size
        return av.VideoFrame.from_ndarray(np.zeros((height, width, 3), dtype=np.uint8), format="bgr24").reformat(
            format="yuv420p"
        )

    async def recv(self) -> av.VideoFrame:
        """Substitute black for unavailable frames, including a privacy change during capture."""
        await asyncio.sleep(max(0.0, self._next_frame - time.monotonic()))
        if self.readyState != "live":
            raise MediaStreamError
        now = time.monotonic()
        self._next_frame = now + _VIDEO_INTERVAL_S
        frame = None
        if self._media_allowed() and not PRIVACY.on:
            try:
                frame = await asyncio.to_thread(self._capture)
                self._failed = False
            except Exception as exc:
                if not self._failed:
                    logger.warning("OpenAI Live video capture failed error=%s", type(exc).__name__)
                self._failed = True
        if self.readyState != "live":
            raise MediaStreamError
        if frame is None or PRIVACY.on or not self._media_allowed():
            frame = self._black_frame()
        else:
            self._on_frame(frame.width * frame.height * 3 // 2)
        frame.time_base = Fraction(1, 90_000)
        frame.pts = int(now * 90_000)
        return frame


class WebRTCTransport:
    """Exchange JSON over oai-events and RTP audio/video over one peer connection."""

    def __init__(self, on_audio: AudioCallback, media_allowed: Callable[[], bool]) -> None:
        """Prepare the peer and event handlers before negotiation."""
        # The public gateway supplies reachable ICE candidates. Avoid third-party STUN traffic.
        self._pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self._audio = MicrophoneTrack(media_allowed)
        self._video: CameraTrack | None = None
        self._on_audio = on_audio
        self._remote_audio: asyncio.Task[None] | None = None
        self._events: asyncio.Queue[str | bytes | None] = asyncio.Queue()
        self._opened = asyncio.Event()
        self._ended = False
        self._closed = False
        self._channel = self._pc.createDataChannel("oai-events")
        self._channel.on("message", self._events.put_nowait)
        self._channel.on("open", self._opened.set)
        self._channel.on("close", self._end)
        self._pc.on("track", self._on_track)
        self._pc.on("connectionstatechange", self._state_changed)

    @classmethod
    async def connect(
        cls,
        *,
        api_key: str,
        session: dict[str, object],
        media: "MediaManager | None",
        on_audio: AudioCallback,
        on_video_frame: Callable[[int], None],
        media_allowed: Callable[[], bool],
    ) -> "WebRTCTransport":
        """Negotiate an audio session with optional send-only camera video."""
        transport = cls(on_audio, media_allowed)
        pc = transport._pc
        try:
            pc.addTrack(transport._audio)
            if media is not None:
                transport._video = CameraTrack(media, media_allowed, on_video_frame)
                sender = pc.addTransceiver(transport._video, direction="sendonly")
                codecs = RTCRtpSender.getCapabilities("video").codecs
                sender.setCodecPreferences(sorted(codecs, key=lambda codec: codec.mimeType.lower() != "video/h264"))
            offer = await pc.createOffer()
            # aiortc gathers ICE candidates inside setLocalDescription; fail cleanly on timeout rather than
            # posting a candidate-less offer that bills a minimum session without connecting.
            await asyncio.wait_for(pc.setLocalDescription(offer), timeout=_ICE_TIMEOUT_S)
            if pc.localDescription is None:
                raise RuntimeError("Missing local WebRTC offer")
            async with httpx.AsyncClient(timeout=_OPEN_TIMEOUT_S) as client:
                response = await client.post(
                    OPENAI_LIVE_WEBRTC_ENDPOINT,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={"session": session, "transport": {"type": "webrtc", "sdp": pc.localDescription.sdp}},
                )
            if not response.is_success:
                error_code = "unknown"
                try:
                    payload = response.json()
                    if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
                        raw_code = payload["error"].get("code") or payload["error"].get("type")
                        if isinstance(raw_code, str) and raw_code:
                            error_code = raw_code
                except ValueError:
                    pass
                logger.warning("OpenAI Live signaling failed HTTP %d code=%s", response.status_code, error_code)
                raise RuntimeError("OpenAI Live signaling failed")
            answer = response.json()["transport"]["sdp"]
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Missing WebRTC answer")
            await pc.setRemoteDescription(RTCSessionDescription(sdp=answer, type="answer"))
            await asyncio.wait_for(transport._opened.wait(), timeout=_OPEN_TIMEOUT_S)
            if transport._ended:
                raise ConnectionError("WebRTC channel closed during startup")
            return transport
        except (asyncio.CancelledError, asyncio.TimeoutError):
            await transport.close()
            raise
        except Exception as exc:
            await transport.close()
            logger.warning("OpenAI Live WebRTC negotiation failed error=%s", type(exc).__name__)
            raise RuntimeError("OpenAI Live WebRTC negotiation failed") from None

    def _state_changed(self) -> None:
        if self._pc.connectionState in ("failed", "closed"):
            self._end()

    def _end(self) -> None:
        if not self._ended:
            self._ended = True
            self._opened.set()
            self._events.put_nowait(None)
            self._audio.stop()
            if self._video is not None:
                self._video.stop()

    def _on_track(self, track: MediaStreamTrack) -> None:
        if track.kind == "audio" and self._remote_audio is None and not self._ended:
            self._remote_audio = asyncio.create_task(self._read_audio(track), name="openai-live-remote-audio")

    async def _read_audio(self, track: MediaStreamTrack) -> None:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        try:
            while not self._ended:
                frame = await track.recv()
                if isinstance(frame, av.AudioFrame):
                    for chunk in resampler.resample(frame):
                        pending = self._on_audio(np.asarray(chunk.to_ndarray(), dtype=np.int16).reshape(-1))
                        if pending is not None:
                            await pending
        except MediaStreamError:
            logger.debug("OpenAI Live remote audio ended")
        except Exception as exc:
            logger.warning("OpenAI Live remote audio failed error=%s", type(exc).__name__)
        self._end()

    def push_audio(self, pcm: NDArray[np.int16]) -> bool:
        """Accept microphone PCM while the channel is live."""
        return self._audio.push_audio(pcm)

    async def send(self, message: str) -> None:
        """Send a JSON control event."""
        if self._ended:
            raise ConnectionError("OpenAI Live WebRTC channel closed")
        self._channel.send(message)

    async def recv(self) -> str | bytes:
        """Return the next control event, waking blocked readers on disconnect."""
        if self._ended and self._events.empty():
            raise ConnectionError("OpenAI Live WebRTC channel closed")
        event = await self._events.get()
        if event is None:
            raise ConnectionError("OpenAI Live WebRTC channel closed")
        return event

    async def close(self) -> None:
        """Stop all producers and release the peer once."""
        if self._closed:
            return
        self._closed = True
        self._end()
        if self._remote_audio is not None:
            self._remote_audio.cancel()
        try:
            self._channel.close()
        finally:
            tasks = [asyncio.create_task(self._pc.close())]
            if self._remote_audio is not None:
                tasks.append(self._remote_audio)
            done, pending = await asyncio.wait(tasks, timeout=_CLOSE_TIMEOUT_S)
            for task in pending:
                task.cancel()
            for task in done:
                if not task.cancelled():
                    task.result()
            if pending:
                raise TimeoutError("OpenAI Live WebRTC close timed out")
