"""Local-only HTTP server for the Test Lab. Uses the standard library."""

from __future__ import annotations

import json
import mimetypes
import re
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np

from proctor.testlab.results import aggregate, load_records
from proctor.testlab.scenarios import public_config
from proctor.testlab.session import LabError, LabSession, Perception

STATIC_DIR = Path(__file__).parent / "static"
MAX_FRAME_BYTES = 2 * 1024 * 1024
MAX_JSON_BYTES = 64 * 1024
SESSION_ID = re.compile(r"^[a-f0-9]{12}$")
PARTICIPANT_ID = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
CHOICES = {
    "device": {"laptop_webcam", "external_webcam", "other"},
    "lighting": {"bright", "normal", "dim", "backlit"},
    "glasses": {"yes", "no"},
}


class Lab:
    def __init__(self, perception: Perception, data_dir: Path) -> None:
        self.perception = perception
        self.data_dir = data_dir
        self.active: LabSession | None = None
        self.lock = threading.RLock()

    def create(self, body: dict) -> dict:
        participant = str(body.get("participant_id", "")).strip()
        if not PARTICIPANT_ID.match(participant):
            raise LabError("Use an anonymous participant ID with letters, numbers, - or _. Do not use a real name.")
        if body.get("consent") is not True or body.get("adult_or_guardian") is not True:
            raise LabError("Consent is required before recording.")
        metadata = {"participant_id": participant, "consent": True, "adult_or_guardian": True}
        for key, allowed in CHOICES.items():
            if body.get(key) not in allowed:
                raise LabError(f"Choose a value for {key}.")
            metadata[key] = body[key]
        if self.active is not None and self.active.status == "active":
            self.active.save()
        self.active = LabSession(metadata, self.perception, self.data_dir)
        self.active.save()
        return self.active.summary()

    def require(self) -> LabSession:
        if self.active is None or self.active.status != "active":
            raise LabError("No session is active.")
        return self.active

    def act(self, action: str, body: dict) -> dict | None:
        session = self.require()
        actions = {
            "camera": lambda: session.set_camera(body),
            "event": lambda: session.browser_event(body),
            "calibration/start": lambda: session.start_calibration(body.get("target", "")),
            "calibration/finish": session.finish_calibration,
            "enrollment/start": lambda: session.start_enrollment(body.get("pose", "")),
            "enrollment/finish": session.finish_enrollment,
            "trial/start": lambda: session.start_trial(body.get("scenario", "")),
            "trial/finish": session.finish_trial,
            "trial/valid": lambda: session.set_trial_valid(str(body.get("id", "")), body.get("valid") is True),
            "exam/start": session.start_exam,
            "exam/question": lambda: session.start_question(body.get("id")),
            "exam/finish": session.finish_exam,
            "note": lambda: session.add_note(str(body.get("text", ""))),
            "finish": session.finish,
        }
        if action not in actions:
            raise KeyError(action)
        return actions[action]()

    def session_path(self, session_id: str) -> Path:
        if not SESSION_ID.match(session_id):
            raise KeyError(session_id)
        return self.data_dir / f"{session_id}.json"

    def delete(self, session_id: str) -> None:
        path = self.session_path(session_id)
        if self.active is not None and self.active.id == session_id:
            self.active = None
        path.unlink(missing_ok=False)


def make_handler(lab: Lab, port: int):
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    allowed_origins = {f"http://{host}" for host in allowed_hosts}

    class Handler(BaseHTTPRequestHandler):
        server_version = "PMTestLab"
        sys_version = ""

        def log_message(self, *_args) -> None:
            pass

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; media-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, value: object, status: int = 200) -> None:
            self._send(status, json.dumps(value).encode(), "application/json")

        def _error(self, status: int, message: str) -> None:
            self._json({"error": message}, status)

        def _allowed(self, write: bool) -> bool:
            if self.headers.get("Host") not in allowed_hosts:
                self._error(403, "This server only accepts local requests.")
                return False
            if write and self.headers.get("Origin") not in allowed_origins:
                self._error(403, "Request origin is not allowed.")
                return False
            return True

        def _read(self, limit: int) -> bytes | None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length < 0 or length > limit:
                self.close_connection = True
                self._error(413, "Request is too large.")
                return None
            return self.rfile.read(length)

        def do_GET(self) -> None:
            if not self._allowed(False):
                return
            path = urlparse(self.path).path
            try:
                if path == "/api/config":
                    return self._json(public_config())
                if path == "/api/results":
                    with lab.lock:
                        return self._json(aggregate(load_records(lab.data_dir)))
                if path == "/api/sessions":
                    with lab.lock:
                        records = load_records(lab.data_dir)
                    keys = ("id", "status", "created_at", "metadata", "trials", "review_count")
                    return self._json(sorted(({k: r.get(k) for k in keys} for r in records), key=lambda r: r["created_at"], reverse=True))
                if path.startswith("/api/sessions/"):
                    return self._send(200, lab.session_path(path.rsplit("/", 1)[1]).read_bytes(), "application/json")
                name = "index.html" if path == "/" else path.removeprefix("/static/")
                if path != "/" and not path.startswith("/static/"):
                    raise KeyError(path)
                file = (STATIC_DIR / name).resolve()
                if file.parent != STATIC_DIR.resolve() or not file.is_file():
                    raise KeyError(path)
                self._send(200, file.read_bytes(), f"{mimetypes.guess_type(file.name)[0] or 'application/octet-stream'}; charset=utf-8")
            except (KeyError, FileNotFoundError):
                self._error(404, "Not found.")

        def do_POST(self) -> None:
            if not self._allowed(True):
                return
            path = urlparse(self.path).path
            content_type = self.headers.get("Content-Type", "").split(";")[0]
            try:
                if path == "/api/active/frame":
                    if content_type != "image/jpeg":
                        return self._error(415, "Send a JPEG frame.")
                    raw = self._read(MAX_FRAME_BYTES)
                    if raw is None:
                        return
                    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                    if frame is None:
                        return self._error(400, "Could not read the camera frame.")
                    with lab.lock:
                        return self._json(lab.require().process_frame(frame))
                if content_type != "application/json":
                    return self._error(415, "Send JSON.")
                raw = self._read(MAX_JSON_BYTES)
                if raw is None:
                    return
                body = json.loads(raw or b"{}")
                if not isinstance(body, dict):
                    raise LabError("Send a JSON object.")
                with lab.lock:
                    if path == "/api/sessions":
                        return self._json(lab.create(body), 201)
                    if path.startswith("/api/active/"):
                        return self._json(lab.act(path.removeprefix("/api/active/"), body) or {"ok": True})
                self._error(404, "Not found.")
            except json.JSONDecodeError:
                self._error(400, "Invalid JSON.")
            except LabError as exc:
                self._error(400, str(exc))
            except KeyError:
                self._error(404, "Not found.")

        def do_DELETE(self) -> None:
            if not self._allowed(True):
                return
            path = urlparse(self.path).path
            try:
                if not path.startswith("/api/sessions/"):
                    raise KeyError(path)
                with lab.lock:
                    lab.delete(path.rsplit("/", 1)[1])
                self._json({"ok": True})
            except (KeyError, FileNotFoundError):
                self._error(404, "Not found.")

    return Handler


def create_server(lab: Lab, port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(lab, port))
