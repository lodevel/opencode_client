"""OpenCodeBackend: the refactored server-address seam, verified against a mock
opencode HTTP server.

Only the seam changed vs the proven desktop client (server_url -> lifecycle;
start/stop/is_available delegate spawning to the ServerLifecycle). The send/parse
/streaming logic is byte-identical to proven, so these tests target the seam:
start() opens a session via the lifecycle URL, is_available reflects reachability,
the model rides the message body, and context resolves from /config/providers.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from opencode_client.client import (
    OpenCodeBackend,
    OpenCodeConfig,
    resolve_context_window,
)
from opencode_client.backend_base import LLMRequest, LLMTask
from opencode_client.lifecycle import RemoteServerLifecycle


class _MockOpenCode(BaseHTTPRequestHandler):
    """Minimal opencode server: /config, /config/providers, POST /session."""

    sessions_created = 0
    # Body a test wants POST /session/<id>/message to answer with (always 200).
    message_reply = None

    def log_message(self, *a):  # silence
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/config":
            self._json(200, {"model": "anthropic/claude-3-5-sonnet"})
        elif self.path == "/config/providers":
            self._json(200, {
                "providers": [
                    {"id": "anthropic", "models": {
                        "claude-3-5-sonnet": {"limit": {"context": 200000}}}}
                ]
            })
        else:
            self._json(404, {"name": "NotFoundError"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        _ = self.rfile.read(length)
        if self.path == "/session":
            type(self).sessions_created += 1
            self._json(200, {"id": f"sess-{type(self).sessions_created}"})
        elif self.path.endswith("/message") and type(self).message_reply is not None:
            # OpenCode answers 200 even when the model/provider refused; the
            # failure rides in info.error, not in the HTTP status.
            self._json(200, type(self).message_reply)
        else:
            self._json(404, {"name": "NotFoundError"})


@pytest.fixture()
def mock_server():
    _MockOpenCode.sessions_created = 0
    _MockOpenCode.message_reply = None
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenCode)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    host, port = srv.server_address
    try:
        yield f"http://{host}:{port}"
    finally:
        srv.shutdown()


def _backend(url, model=None):
    return OpenCodeBackend(
        OpenCodeConfig(model=model), lifecycle=RemoteServerLifecycle(url)
    )


class TestSeam:
    def test_is_available_true_when_reachable(self, mock_server):
        assert _backend(mock_server).is_available() is True

    def test_is_available_false_when_down(self):
        # Nothing listening on this port.
        b = _backend("http://127.0.0.1:1")
        assert b.is_available() is False

    def test_start_opens_session_via_lifecycle(self, mock_server):
        b = _backend(mock_server)
        assert b.start() is True
        assert b.is_running is True
        assert b._session_id == "sess-1"

    def test_start_fails_when_server_down(self):
        b = _backend("http://127.0.0.1:1")
        assert b.start() is False
        assert b.is_running is False

    def test_new_session_mints_without_restart(self, mock_server):
        b = _backend(mock_server)
        b.start()
        first = b._session_id
        b.new_session()
        assert b._session_id != first  # a fresh session id, same server

    def test_model_rides_the_message_body(self, mock_server):
        b = _backend(mock_server, model="openai/gpt-5.5")
        from opencode_client.backend_base import LLMRequest, LLMTask

        body = b._build_message_body("hello", LLMRequest(task=LLMTask.AD_HOC_CHAT))
        assert body["model"] == {"providerID": "openai", "modelID": "gpt-5.5"}

    def test_no_model_override_omits_body_model(self, mock_server):
        b = _backend(mock_server, model=None)
        from opencode_client.backend_base import LLMRequest, LLMTask

        body = b._build_message_body("hi", LLMRequest(task=LLMTask.AD_HOC_CHAT))
        assert "model" not in body  # blank -> opencode auto-picks

    def test_get_context_window_from_server(self, mock_server):
        b = _backend(mock_server, model="anthropic/claude-3-5-sonnet")
        assert b.get_context_window() == 200000


class TestResolveContextWindow:
    def test_first_slash_splits_provider(self):
        doc = {"providers": [
            {"id": "openai", "models": {"gpt/5.5": {"limit": {"context": 400000}}}}
        ]}
        assert resolve_context_window("openai/gpt/5.5", doc) == 400000

    def test_unknown_model_returns_none(self):
        assert resolve_context_window("x/y", {"providers": []}) is None

    def test_malformed_returns_none(self):
        assert resolve_context_window(None, None) is None
        assert resolve_context_window("noslash", {}) is None


_ERROR_ENVELOPE = {
    "info": {
        "error": {
            "name": "APIError",
            "data": {
                "message": (
                    "The 'gpt-5.4' model is not supported when using Codex "
                    "with a ChatGPT account."
                ),
                "statusCode": 400,
            },
        },
    },
    "parts": [],
}

_TEXT_REPLY = {
    "info": {"error": None},
    "parts": [{"type": "text", "text": "hello from the model"}],
}


class TestErrorEnvelope:
    """OpenCode answers HTTP 200 and carries a model/provider failure in
    ``info.error``. The plain-text (skill-chat) parse path sets success=True
    unconditionally and the text fallback returns the WHOLE envelope, so an
    uncaught error is rendered to the user as the assistant's own reply."""

    def _send(self, url, reply):
        _MockOpenCode.message_reply = reply
        backend = _backend(url)
        assert backend.start() is True
        return backend.send_request(
            LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="classify this IC")
        )

    def test_error_envelope_at_http_200_is_a_failure(self, mock_server):
        resp = self._send(mock_server, _ERROR_ENVELOPE)
        assert resp.success is False
        assert "not supported" in resp.error_message
        # The envelope must never reach the chat pane as the model's answer.
        assert "parts" not in resp.assistant_message
        assert "statusCode" not in resp.assistant_message

    def test_null_error_with_a_text_part_still_succeeds(self, mock_server):
        # The guard is on a TRUTHY error: "error": null is a normal reply.
        resp = self._send(mock_server, _TEXT_REPLY)
        assert resp.success is True
        assert resp.assistant_message.strip() == "hello from the model"
