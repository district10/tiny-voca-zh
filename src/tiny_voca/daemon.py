"""A local JSONL daemon for reusing one loaded tiny-voca model.

The transport is deliberately small. Each newline-delimited request receives
one newline-delimited JSON response on the same Unix stream. A client may keep
the stream open for many turns, so checkpoint loading and process startup are
paid only once.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import socket
import socketserver
import threading
import signal
from typing import Any

from .runtime import InferenceEngine

MAX_REQUEST_BYTES = 1 << 20
PROTOCOL_VERSION = 1


@dataclass
class _Session:
    """Defaults retained for a logical client session."""

    voice: str | None = None
    speed: float = 1.0
    pitch_shift: float = 0.0
    pitch_range: float = 1.0
    seed: int = 0
    peak: float | None = 0.99


@dataclass
class InferenceDaemon:
    """Request dispatcher shared by all connections of one Unix daemon."""

    engine: InferenceEngine
    sessions: dict[str, _Session] = field(default_factory=dict)
    _sessions_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _synthesis_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def dispatch(self, request: Any) -> dict[str, Any]:
        """Handle one decoded JSON request and return a JSON-safe response."""
        request_id = request.get("id") if isinstance(request, dict) else None
        try:
            if not isinstance(request, dict):
                raise ValueError("request must be a JSON object")
            action = request.get("action", request.get("type", "speak"))
            if action == "ping":
                return self._ok(request_id, status="ok", protocol=PROTOCOL_VERSION)
            if action == "info":
                return self._ok(request_id, **self.engine.info(), protocol=PROTOCOL_VERSION)
            if action == "set":
                session_id = self._session_id(request)
                if session_id is None:
                    raise ValueError("set requires a session")
                with self._sessions_lock:
                    session = self.sessions.setdefault(session_id, _Session())
                    self._update_session(session, request)
                    options = self._options(session)
                return self._ok(request_id, session=session_id, options=options)
            if action == "speak":
                return self._speak(request, request_id)
            if action == "close":
                return self._ok(request_id, closing=True)
            raise ValueError(f"unknown action {action!r}; use speak, info, ping, set, or close")
        except Exception as error:
            return self._error(request_id, error)

    def _speak(self, request: dict[str, Any], request_id: Any) -> dict[str, Any]:
        text = request.get("text")
        if not isinstance(text, str):
            raise ValueError("speak requires a string field named 'text'")
        session_id = self._session_id(request)
        # Explicit options become the defaults for the next turn of this
        # session. Without a session, the request remains completely stateless.
        with self._sessions_lock:
            session = self.sessions.setdefault(session_id, _Session()) if session_id is not None else _Session()
            self._update_session(session, request)
            options = self._options(session)
        with self._synthesis_lock:
            result = self.engine.speak(text, **options)
        return self._ok(
            request_id,
            session=session_id,
            audio=base64.b64encode(result.wav_bytes()).decode("ascii"),
            audio_format="wav-f32",
            sample_rate=result.sample_rate,
            duration=result.duration,
            utterances=len(result.phonemes),
            phonemes=list(result.phonemes),
        )

    @staticmethod
    def _session_id(request: dict[str, Any]) -> str | None:
        session_id = request.get("session")
        if session_id is None:
            return None
        if not isinstance(session_id, str) or not session_id or len(session_id) > 256:
            raise ValueError("session must be a non-empty string of at most 256 characters")
        return session_id

    @staticmethod
    def _update_session(session: _Session, request: dict[str, Any]) -> None:
        if "voice" in request:
            voice = request["voice"]
            if voice is not None and not isinstance(voice, str):
                raise ValueError("voice must be a string")
            session.voice = voice
        for name in ("speed", "pitch_shift", "pitch_range", "peak"):
            if name not in request:
                continue
            value = request[name]
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
                raise ValueError(f"{name} must be a number or null")
            if value is not None and not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
            setattr(session, name, None if value is None else float(value))
        if "seed" in request:
            value = request["seed"]
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError("seed must be an integer")
            session.seed = value

    @staticmethod
    def _options(session: _Session) -> dict[str, Any]:
        return {"voice": session.voice, "speed": session.speed, "pitch_shift": session.pitch_shift,
                "pitch_range": session.pitch_range, "seed": session.seed, "peak": session.peak}

    @staticmethod
    def _ok(request_id: Any, **payload: Any) -> dict[str, Any]:
        return {"id": request_id, "ok": True, **payload}

    @staticmethod
    def _error(request_id: Any, error: Exception) -> dict[str, Any]:
        return {"id": request_id, "ok": False,
                "error": {"type": type(error).__name__, "message": str(error)}}


class _RequestHandler(socketserver.StreamRequestHandler):
    daemon: "UnixDaemonServer"

    def handle(self) -> None:
        while True:
            raw = self.rfile.readline(MAX_REQUEST_BYTES + 1)
            if not raw:
                return
            if len(raw) > MAX_REQUEST_BYTES:
                self._write({"id": None, "ok": False,
                             "error": {"type": "ValueError", "message": "request line is too large"}})
                return
            try:
                request = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                self._write({"id": None, "ok": False,
                             "error": {"type": type(error).__name__, "message": "invalid JSON request"}})
                continue
            response = self.server.dispatcher.dispatch(request)
            self._write(response)
            if isinstance(request, dict) and request.get("action", request.get("type")) == "close":
                return

    def _write(self, response: dict[str, Any]) -> None:
        self.wfile.write(json.dumps(response, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n")
        self.wfile.flush()


class UnixDaemonServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    """Threaded Unix socket server with one dispatcher and one model."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, socket_path: str | os.PathLike[str], dispatcher: InferenceDaemon):
        self.socket_path = Path(socket_path)
        self.dispatcher = dispatcher
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        self._remove_stale_socket()
        super().__init__(str(self.socket_path), _RequestHandler)
        os.chmod(self.socket_path, 0o600)

    def _remove_stale_socket(self) -> None:
        if not self.socket_path.exists():
            return
        if not self.socket_path.is_socket():
            raise FileExistsError(f"socket path exists and is not a socket: {self.socket_path}")
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.settimeout(0.2)
            probe.connect(str(self.socket_path))
        except OSError:
            self.socket_path.unlink()
        else:
            raise RuntimeError(f"a daemon is already listening on {self.socket_path}")
        finally:
            probe.close()

    def server_close(self) -> None:
        try:
            super().server_close()
        finally:
            try:
                self.socket_path.unlink()
            except FileNotFoundError:
                pass


class RemoteError(RuntimeError):
    """A daemon returned an ``ok: false`` response."""


class UnixClient:
    """Persistent client for multiple JSONL requests on one Unix socket."""

    def __init__(self, socket_path: str | os.PathLike[str], *, timeout: float = 120.0):
        self.socket_path = str(socket_path)
        self.timeout = timeout
        self._socket: socket.socket | None = None
        self._reader = None
        self._writer = None
        self._next_id = 1

    def __enter__(self) -> "UnixClient":
        self.connect()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def connect(self) -> None:
        if self._socket is not None:
            return
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self.socket_path)
        self._socket = sock
        self._reader = sock.makefile("rb")
        self._writer = sock.makefile("wb")

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        self.connect()
        if not isinstance(request, dict):
            raise TypeError("request must be a dictionary")
        payload = dict(request)
        payload.setdefault("id", self._next_id)
        self._next_id += 1
        assert self._writer is not None and self._reader is not None
        self._writer.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n")
        self._writer.flush()
        line = self._reader.readline(MAX_REQUEST_BYTES * 16)
        if not line:
            raise ConnectionError("daemon closed the socket without a response")
        response = json.loads(line.decode("utf-8"))
        if not response.get("ok", False):
            error = response.get("error", {})
            raise RemoteError(f"{error.get('type', 'Error')}: {error.get('message', 'daemon request failed')}")
        return response

    def speak(self, text: str, **options: Any) -> bytes:
        """Speak one turn and return WAV bytes. The connection stays open."""
        response = self.call({"action": "speak", "text": text, **options})
        return base64.b64decode(response["audio"])

    def info(self) -> dict[str, Any]:
        return self.call({"action": "info"})

    def close(self) -> None:
        if self._socket is None:
            return
        try:
            self.call({"action": "close"})
        except (OSError, RemoteError, ConnectionError):
            pass
        for stream in (self._reader, self._writer):
            if stream is not None:
                stream.close()
        self._socket.close()
        self._socket = self._reader = self._writer = None


def serve(engine: InferenceEngine, socket_path: str | os.PathLike[str]) -> None:
    """Run a daemon until interrupted, removing the socket on exit."""
    server = UnixDaemonServer(socket_path, InferenceDaemon(engine))
    handlers = {}
    if threading.current_thread() is threading.main_thread():
        def stop(_signum: int, _frame: Any) -> None:
            # ``shutdown`` waits for serve_forever's loop to observe the flag,
            # so it must run outside the signal-handler thread.
            threading.Thread(target=server.shutdown, name="tiny-voca-shutdown", daemon=True).start()

        for name in ("SIGINT", "SIGTERM"):
            signal_name = getattr(signal, name, None)
            if signal_name is not None:
                handlers[signal_name] = signal.getsignal(signal_name)
                signal.signal(signal_name, stop)
    try:
        server.serve_forever()
    finally:
        for signal_name, handler in handlers.items():
            signal.signal(signal_name, handler)
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Keep tiny-voca loaded behind a local Unix socket")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True, help="Unix socket path")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--frontend", help="Optional front end override")
    parser.add_argument("--allow-frontend-mismatch", action="store_true")
    args = parser.parse_args()
    engine = InferenceEngine(args.checkpoint, device=args.device, frontend=args.frontend,
                              allow_frontend_mismatch=args.allow_frontend_mismatch)
    print(f"tiny-voca daemon listening on {args.socket}", flush=True)
    serve(engine, args.socket)


if __name__ == "__main__":
    main()
