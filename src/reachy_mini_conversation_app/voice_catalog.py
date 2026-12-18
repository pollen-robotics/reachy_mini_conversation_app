"""Cache the public voice catalog independently of realtime sessions."""

import re
import json
import asyncio
import logging
import threading
from time import monotonic
from pathlib import Path
from dataclasses import asdict, dataclass
from urllib.parse import urljoin
from concurrent.futures import Future, ThreadPoolExecutor

import httpx


logger = logging.getLogger(__name__)
_REFRESH_SECONDS = 15 * 60
_RETRY_SECONDS = 60
REACHY_VOICE = re.compile(r"[a-z]{2}-reachy_r", re.IGNORECASE)


@dataclass(frozen=True)
class VoiceCatalog:
    """A complete set of session voice IDs with the backend's preferred spelling."""

    default: str
    voices: tuple[str, ...]

    @classmethod
    def parse(cls, raw: bytes) -> "VoiceCatalog":
        """Validate a response or disk snapshot before replacing the last good catalog."""
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("Expected a voice catalog object")
        default = payload.get("default")
        voices = payload.get("voices")
        if (
            not isinstance(voices, list)
            or not isinstance(default, str)
            or default not in voices
            or not all(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in voices)
            or len({name.lower() for name in voices}) != len(voices)
        ):
            raise ValueError("Invalid voice IDs or default")
        return cls(default, tuple(voices))


class VoiceCatalogCache:
    """Share one snapshot between the settings server and the conversation loop."""

    def __init__(self, path: Path) -> None:
        """Store the last valid response at the supplied instance path."""
        self._path = path
        self._lock = threading.Lock()
        self._next_refresh = 0.0
        self.current: VoiceCatalog | None = None

        # Status and voice saves can precede both session allocation and the first picker.
        try:
            if path.is_file():
                self.current = VoiceCatalog.parse(path.read_bytes())
        except (OSError, ValueError) as exc:
            logger.warning("Could not load cached voices: %s", exc)
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice-catalog")
        self._pending: Future[None] | None = None

    async def refresh(self, session_url: str) -> None:
        """Share one request across event loops even if a caller times out."""
        with self._lock:
            if self._pending is None or self._pending.done():
                if monotonic() < self._next_refresh:
                    return
                self._pending = self._worker.submit(self._fetch, session_url)
            pending = self._pending
        await asyncio.shield(asyncio.wrap_future(pending))

    def _fetch(self, session_url: str) -> None:
        retry = _RETRY_SECONDS
        try:
            response = httpx.get(urljoin(session_url.rstrip("/"), "voices"), timeout=2.0)
            delay = response.headers.get("Retry-After", "").strip()
            if response.status_code in (429, 503) and delay.isdecimal() and len(delay) <= 6:
                retry = min(_REFRESH_SECONDS, max(1, int(delay)))
            response.raise_for_status()
            catalog = VoiceCatalog.parse(response.content)
        except (httpx.HTTPError, httpx.InvalidURL, OSError, ValueError) as exc:
            self._next_refresh = monotonic() + retry
            logger.warning("Could not refresh hosted voices: %s", exc)
            return

        self._next_refresh = monotonic() + _REFRESH_SECONDS
        if catalog == self.current:
            return
        self.current = catalog
        temporary = self._path.with_suffix(".tmp")
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps(asdict(catalog)), encoding="utf-8")
            temporary.replace(self._path)
        except OSError as exc:
            logger.warning("Could not cache hosted voices: %s", exc)
