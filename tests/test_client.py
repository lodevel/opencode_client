"""OpenCodeBackend: the refactored server-address seam, verified against a mock
opencode HTTP server.

Only the seam changed vs the proven desktop client (server_url -> lifecycle;
start/stop/is_available delegate spawning to the ServerLifecycle). The send/parse
/streaming logic is byte-identical to proven, so these tests target the seam:
start() opens a session via the lifecycle URL, is_available reflects reachability,
the model rides the message body, and context resolves from /config/providers.
"""

from __future__ import annotations

from copy import deepcopy
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from opencode_client.client import (
    OpenCodeBackend,
    OpenCodeConfig,
    resolve_context_window,
)
from opencode_client.backend_base import LLMRequest, LLMTask
from opencode_client.lifecycle import RemoteServerLifecycle
from opencode_client.response_parser import ResponseParser


class _MockOpenCode(BaseHTTPRequestHandler):
    """Minimal opencode server: /config, /config/providers, POST /session."""

    sessions_created = 0
    # Body a test wants POST /session/<id>/message to answer with (always 200).
    message_reply = None
    event_error = None
    # Seconds GET /event waits before its event (a server silent on the reply's stream).
    event_stall = 0.0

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
        elif self.path == "/event":
            session = f"sess-{type(self).sessions_created}"
            data = json.dumps(
                {
                    "type": "session.error",
                    "properties": {"sessionID": session, "error": type(self).event_error},
                }
            )
            event = f"data: {data}\n\n".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(event)))
            self.end_headers()
            time.sleep(type(self).event_stall)
            self.wfile.write(event)
        elif self.path.partition("?")[0].endswith("/message"):
            reply = type(self).message_reply
            self._json(200, [reply] if reply is not None else [])
        else:
            self._json(404, {"name": "NotFoundError"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        _ = self.rfile.read(length)
        if self.path == "/session":
            type(self).sessions_created += 1
            self._json(200, {"id": f"sess-{type(self).sessions_created}"})
        elif self.path.endswith("/prompt_async"):
            self.send_response(204)
            self.end_headers()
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
    _MockOpenCode.event_error = None
    _MockOpenCode.event_stall = 0.0
    srv =ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenCode)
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

    def test_each_line_of_a_reply_s_stream_tells_the_lifecycle_the_server_was_heard(
        self, mock_server
    ):
        heard = []

        class _Heard(RemoteServerLifecycle):
            def heard(self):
                heard.append(True)

        b = OpenCodeBackend(OpenCodeConfig(), lifecycle=_Heard(mock_server))
        assert b.start()
        b.send_request_streaming(LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="hi"))
        assert heard  # the mock's one event: its data line and the blank line ending it

    def test_a_reply_with_no_answer_in_time_is_flagged_timed_out(self, mock_server):
        _MockOpenCode.event_stall = 1.5
        b = OpenCodeBackend(
            OpenCodeConfig(request_timeout=0.3), lifecycle=RemoteServerLifecycle(mock_server)
        )
        assert b.start()
        response = b.send_request_streaming(LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="hi"))
        assert not response.success and response.timed_out
        assert not _backend(mock_server).send_request_streaming(
            LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="hi")
        ).timed_out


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

    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize("prompt", [None, "classify this IC"])
    def test_retired_model_is_a_provider_failure(self, mock_server, streaming, prompt):
        reply = deepcopy(_ERROR_ENVELOPE)
        info = reply["info"]
        info.update(role="assistant", modelID="GLM-5.2", providerID="t-system")
        info["error"]["data"].update(
            statusCode=404,
            message='Not Found: {"detail":"This model has been discontinued."}',
            responseHeaders={"set-cookie": "source-metadata"},
        )
        _MockOpenCode.message_reply = reply
        backend = _backend(mock_server)
        assert backend.start()
        send = backend.send_request_streaming if streaming else backend.send_request
        response = send(LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt=prompt))
        assert not response.success
        assert not response.contract_broken
        assert response.model_discontinued
        assert response.error_message == "GLM-5.2 is no longer available from t-system."
        assert not response.raw_response
        assert not response.assistant_message

    @pytest.mark.parametrize("has_previous_reply", [False, True])
    def test_terminal_error_survives_delayed_history(self, mock_server, has_previous_reply):
        _MockOpenCode.event_error = {
            "name": "APIError",
            "data": {"statusCode": 404, "message": "This model has been discontinued."},
        }
        if has_previous_reply:
            _MockOpenCode.message_reply = {
                "info": {"role": "assistant"},
                "parts": [{"type": "text", "text": "An earlier reply"}],
            }
        backend = _backend(mock_server, model="t-system/GLM-5.2")
        assert backend.start()
        response = backend.send_request_streaming(
            LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="new turn")
        )
        assert not response.success
        assert response.model_discontinued
        assert response.error_message == "GLM-5.2 is no longer available from t-system."
        assert not response.assistant_message

    def test_context_error_can_recover_in_the_final_reply(self, mock_server):
        _MockOpenCode.event_error = {
            "name": "APIError",
            "data": {"message": "context_length_exceeded"},
        }
        _MockOpenCode.message_reply = {
            "info": {"role": "assistant", "error": None},
            "parts": [{"type": "text", "text": "A reply after compaction"}],
        }
        backend = _backend(mock_server)
        assert backend.start()
        response = backend.send_request_streaming(
            LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="new turn")
        )
        assert response.success
        assert not response.context_exceeded
        assert response.assistant_message == "A reply after compaction"


class TestProseInsteadOfContractJson:
    """A reply carrying no contract JSON is still a failure, but the model's own
    words are what debug it — a generic parse complaint throws them away, and the
    host prefers ``error_message`` over ``assistant_message`` when it reports."""

    def _parse(self, raw):
        return ResponseParser().parse(raw, None)

    def test_the_models_own_words_are_surfaced_not_a_generic_complaint(self):
        resp = self._parse("I cannot classify U12 without the BOM's FUNCTION column.")
        assert resp.success is False
        assert "FUNCTION column" in resp.error_message
        assert "No valid JSON" not in resp.error_message

    def test_a_long_reply_is_not_truncated(self):
        """The old 500-char cap cut off the one thing worth reading."""
        resp = self._parse("because " * 200)
        assert len(resp.error_message) > 500
        assert resp.error_message.strip().endswith("because")

    def test_an_empty_reply_still_says_something(self):
        resp = self._parse("")
        assert resp.success is False
        assert resp.error_message == "The model returned an empty response."

    def test_json_that_ignores_the_contract_is_an_error_not_a_blank_success(self):
        """Every field is read with a .get() default, so an unrecognised shape
        used to arrive as a success with empty fields and nothing to debug."""
        resp = self._parse('{"unexpected": "shape", "note": "I answered my own way"}')
        assert resp.success is False
        assert "does not follow the response contract" in resp.error_message
        assert "I answered my own way" in resp.error_message

    @pytest.mark.parametrize("raw", ["[1, 2, 3]", '"just a string"'])
    def test_json_that_is_not_even_an_object_is_an_error(self, raw):
        """A list or a bare string parses as JSON but is not the contract, and
        `data.get()` would have raised on it. Which branch rejects it is an
        implementation detail — what must hold is that it fails and that the
        payload is shown, so the assertion pins the outcome, not the route."""
        resp = self._parse(raw)
        assert resp.success is False
        assert raw in resp.error_message

    def test_a_partial_but_genuine_reply_still_succeeds(self):
        """One recognised key is enough — the check must not reject real replies."""
        resp = self._parse('{"assistant_message": "done"}')
        assert resp.success is True
        assert resp.assistant_message == "done"
