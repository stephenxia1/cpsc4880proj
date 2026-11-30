"""Cross-process arXiv pacing and bounded, content-checked successful-response replay."""
from contextlib import contextmanager
import base64
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from defusedxml import ElementTree
import httpx

MAX_BODY_BYTES = 20 * 1024 * 1024
TRANSIENT_SERVER_ERRORS = frozenset({500, 502, 503, 504})


class CooldownActive(RuntimeError):
    def __init__(self, seconds):
        self.seconds = seconds
        super().__init__("Shared arXiv cooldown is active")


class SharedArxiv:
    def __init__(self, directory, *, interval=5.0, ttl=86400, clock=time.time, sleep=time.sleep):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.interval, self.ttl, self.clock, self.sleep = interval, ttl, clock, sleep

    @contextmanager
    def _lock(self):
        descriptor = os.open(self.directory / "transport.lock", os.O_CREAT | os.O_RDWR, 0o600)
        with os.fdopen(descriptor, "r+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _write(self, path, value):
        """Atomically publish state/cache files while holding the shared lock."""
        with tempfile.NamedTemporaryFile(mode="w", dir=self.directory, delete=False) as file:
            temporary = Path(file.name)
            json.dump(value, file)
        try:
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def _cached(self, path, request_id, request):
        try:
            if path.stat().st_size > 30 * 1024 * 1024:
                return None
            record = json.loads(path.read_text())
            age = self.clock() - record["fetched_at"]
            body = base64.b64decode(record["body"], validate=True)
            if (record["request_id"] != request_id or not 0 <= age <= self.ttl
                    or len(body) > MAX_BODY_BYTES
                    or hashlib.sha256(body).hexdigest() != record["body_sha256"]):
                return None
            return httpx.Response(200, content=body, headers=record["headers"], request=request), {
                "cache_hit": True, "request_sha256": request_id,
                "response_sha256": record["body_sha256"],
                "fetched_at": record["fetched_at"], "age_seconds": round(age, 3),
            }
        except (OSError, ValueError, KeyError, TypeError):
            return None

    @staticmethod
    def _retry_after(response):
        value = response.headers.get("retry-after", "")
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                return max(0.0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
            except (ValueError, TypeError, OverflowError):
                return None

    def request(self, url, params, dispatch, *, rate_limit_floor=60.0):
        """Replay a fresh response or serialize, pace, and record one physical request."""
        request = httpx.Request("GET", url, params=sorted(httpx.QueryParams(params or {}).multi_items()))
        request_id = hashlib.sha256(str(request.url).encode()).hexdigest()
        path = self.directory / f"{request_id}.json"
        with self._lock():
            hit = self._cached(path, request_id, request)
            if hit:
                return hit
            state_path = self.directory / "state.json"
            if state_path.exists():
                state = json.loads(state_path.read_text())
            else:
                state = {}
            now = self.clock()
            delay = max(0.0, state.get("last_end", now - self.interval) + self.interval - now,
                        state.get("not_before", now) - now)
            if delay > 60:
                raise CooldownActive(delay)
            if delay:
                self.sleep(delay)
            response = None
            try:
                response = dispatch()
            finally:
                state["last_end"] = self.clock()
                if response is not None and (
                    response.status_code == 429 or response.status_code in TRANSIENT_SERVER_ERRORS
                ):
                    state["not_before"] = self.clock() + max(
                        rate_limit_floor, self._retry_after(response) or 0.0)
                self._write(state_path, state)
            metadata = {"cache_hit": False, "request_sha256": request_id}
            if response.status_code == 200 and len(response.content) <= MAX_BODY_BYTES:
                cacheable = True
                if request.url.path == "/api/query":
                    try:
                        cacheable = ElementTree.fromstring(response.content).tag == "{http://www.w3.org/2005/Atom}feed"
                    except ElementTree.ParseError:
                        cacheable = False
                if cacheable:
                    digest = hashlib.sha256(response.content).hexdigest()
                    self._write(path, {
                        "request_id": request_id, "fetched_at": self.clock(),
                        "body": base64.b64encode(response.content).decode(),
                        "body_sha256": digest,
                        "headers": {k: v for k, v in response.headers.items()
                                    if k.lower() in {"content-type", "etag", "last-modified"}},
                    })
                    metadata["response_sha256"] = digest
            return response, metadata
