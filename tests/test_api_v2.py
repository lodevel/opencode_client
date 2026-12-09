"""OpenCodeBackend on an OpenCode 2 server (``api_version`` 2, ``api_v2``), against a mock v2
server: the v1 message body a turn builds becomes the session's model, permissions and skill
entry, the reply is read back in the v1 shape, and every call carries the server's password.
The shapes are the ones measured on 2.4.4-aie (notes/opencode_v2/studio_design.md §1)."""

from __future__ import annotations

import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from opencode_client import api_v2
from opencode_client.backend_base import LLMRequest, LLMTask
from opencode_client.client import OpenCodeBackend, OpenCodeConfig
from opencode_client.lifecycle import RemoteServerLifecycle

_PASSWORD = "pw-123"
_AUTH = "Basic " + base64.b64encode(f"opencode:{_PASSWORD}".encode()).decode()


def _assistant(text, tokens=None):
    return {
        "type": "assistant",
        "model": {"id": "m", "providerID": "fake"},
        "content": [{"type": "reasoning", "text": "thought"}, {"type": "text", "text": text}],
        "tokens": tokens or {"input": 10, "output": 2, "reasoning": 0, "cache": {"read": 0, "write": 0}},
    }


# A finished turn as the server lists it: newest first, the turn's idle item on top.
_GOOD_TURN = [
    {"type": "idle", "outcome": "succeeded"},
    _assistant("hello from v2", {"input": 50, "output": 3, "reasoning": 0, "cache": {"read": 0, "write": 0}}),
    _assistant("", {"input": 900, "output": 1, "reasoning": 0, "cache": {"read": 0, "write": 0}}),
    {"type": "user", "text": "hi"},
]


class _MockV2(BaseHTTPRequestHandler):
    """A v2 server: ``/api/*`` behind Basic auth, every request recorded. The event stream
    is chunked, as the real server's (a reader gets each chunk as it is sent)."""

    protocol_version = "HTTP/1.1"

    calls: list = []
    messages: list = []
    events: list = []
    event_stall = 0.0
    heartbeats = 0  # ": heartbeat" lines sent 0.2 s apart before the events
    config: list = []  # GET /api/config: the loaded configuration's sources
    sessions = 0
    gone = set()  # session ids the server no longer knows

    def log_message(self, *a):
        pass

    def _json(self, code, obj=None):
        body = json.dumps(obj).encode() if obj is not None else b""
        self.send_response(code)
        if obj is not None:
            self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle(self, method):
        path = self.path.partition("?")[0]
        if path == "/config":  # the lifecycle's health poll: the web UI answers it
            return self._json(200, {})
        if self.headers.get("Authorization") != _AUTH:
            return self._json(401, {"_tag": "UnauthorizedError", "message": "Authentication required"})
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length)) if length else None
        cls = type(self)
        cls.calls.append((method, path, body))
        parts = path.split("/")
        sid = parts[3] if len(parts) > 3 and parts[2] == "session" else parts[4] if len(parts) > 4 else ""
        if sid in cls.gone:
            return self._json(404, {"_tag": "SessionNotFoundError", "sessionID": sid})
        if (method, path) == ("POST", "/api/session"):
            cls.sessions += 1
            return self._json(200, {"data": {"id": f"ses_{cls.sessions}"}})
        if path == "/api/event":
            return self._events()
        if path == "/api/config":
            return self._json(500, {}) if cls.config is None else self._json(200, cls.config)
        if path.endswith("/message"):
            return self._json(200, {"data": cls.messages, "cursor": {}})
        if path.endswith("/prompt"):
            return self._json(200, {"data": {"type": "user"}})
        if path.endswith("/interrupt"):
            return self._json(200, {"interrupted": True})
        if path.endswith("/compact"):
            return self._json(200 if body == {} else 400, {"data": {}})
        if path == "/api/model":
            return self._json(200, {"data": [{"id": "m", "providerID": "fake", "limit": {"context": 64000}}]})
        if path == "/api/model/default":
            return self._json(200, {"data": {"id": "d", "providerID": "fake", "limit": {"context": 8000}}})
        return self._json(204)

    def _chunk(self, data: bytes):
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()

    def _events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        time.sleep(type(self).event_stall)
        try:
            for _ in range(type(self).heartbeats):
                self._chunk(b": heartbeat\n\n")
                time.sleep(0.2)
            for event in type(self).events:
                self._chunk(b"data: " + json.dumps(event).encode() + b"\n\n")
            self._chunk(b"")
        except OSError:
            pass  # the client stopped reading
        self.close_connection = True

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")

    def do_PUT(self):
        self._handle("PUT")

    def do_PATCH(self):
        self._handle("PATCH")

    def do_DELETE(self):
        self._handle("DELETE")


@pytest.fixture()
def server():
    _MockV2.calls = []
    _MockV2.messages = list(_GOOD_TURN)
    _MockV2.events = []
    _MockV2.event_stall = 0.0
    _MockV2.heartbeats = 0
    _MockV2.config = []
    _MockV2.sessions = 0
    _MockV2.gone = set()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockV2)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    host, port = srv.server_address
    try:
        yield f"http://{host}:{port}"
    finally:
        srv.shutdown()


def _backend(url, model="fake/m", password=_PASSWORD, **config):
    backend = OpenCodeBackend(
        OpenCodeConfig(model=model, api_version=2, server_password=password, **config),
        lifecycle=RemoteServerLifecycle(url),
    )
    assert backend.start() is (password == _PASSWORD)
    return backend


def _calls(method, ending):
    return [body for m, path, body in _MockV2.calls if m == method and path.endswith(ending)]


def _event(kind, sid="ses_1", **data):
    return {"type": kind, "data": {"sessionID": sid, **data}}


class TestPureMaps:
    @pytest.mark.parametrize(
        "printed, api",
        [("1.19.5", 1), ("opencode v2.4.4-aie", 2), ("bashrc noise 3.1.0\n1.19.5\n", 1), ("", 1)],
    )
    def test_the_version_printed_says_the_api(self, printed, api):
        assert api_v2.api_version(printed) == api

    def test_tools_become_rules_denying_all_but_those_switched_on(self):
        rules = api_v2.permissions({"bash": False, "pdf_tools_read_rule": True, "webfetch": False})
        assert rules == [
            {"action": "*", "resource": "*", "effect": "deny"},
            {"action": "pdf_tools_read_rule", "resource": "*", "effect": "allow"},
        ]

    def test_mcp_blocks_take_the_v2_form_with_code_mode_off(self):
        block = {"type": "local", "command": ["py", "s.py"], "enabled": True, "environment": {"K": "v"}}
        assert api_v2.mcp_servers({"pdf_tools": block}) == {
            "servers": {
                "pdf_tools": {"type": "local", "command": ["py", "s.py"], "environment": {"K": "v"}, "codemode": False}
            }
        }


class TestTurn:
    def test_every_call_needs_the_server_s_password(self, server):
        _backend(server, password="wrong")  # start() fails: the session cannot be created
        assert not _MockV2.calls

    def test_a_turn_gives_the_session_its_model_tools_and_skill(self, server):
        backend = _backend(server)
        request = LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="hi", system_prompt="SKILL BODY")
        response = backend.send_request(request)
        assert response.success and response.assistant_message == "hello from v2"
        assert _calls("POST", "/ses_1/model") == [{"model": {"id": "m", "providerID": "fake"}}]
        rules = _calls("PATCH", "/ses_1")[0]["permissions"]
        assert rules[0] == {"action": "*", "resource": "*", "effect": "deny"}
        allowed = {r["action"] for r in rules[1:]}
        assert "pdf_tools_read_rule" in allowed and "webfetch" not in allowed and "bash" not in allowed
        # v1 keeps an unlisted tool on; v2 denies it, so these are listed
        assert {"pdf_tools_list_functions", "pdf_tools_read_function", "pdf_tools_search_document"} <= allowed
        assert _calls("PUT", "/instructions/entries/skill") == [{"value": "SKILL BODY"}]
        assert _calls("POST", "/ses_1/prompt") == [{"text": "hi"}]
        assert _calls("POST", "/ses_1/wait") == [None]

    def test_a_turn_without_skill_text_removes_the_entry(self, server):
        backend = _backend(server, model=None)
        backend.send_request(LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="hi"))
        assert [m for m, path, _ in _MockV2.calls if path.endswith("/entries/skill")] == ["DELETE"]
        assert not _calls("POST", "/model")  # no model set: the session keeps the server's

    def test_files_go_as_data_uris(self, server, tmp_path):
        rules = tmp_path / "rules.txt"
        rules.write_text("RULES")
        backend = _backend(server)
        backend.send_request(LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="hi", attachments=[rules]))
        (prompt,) = _calls("POST", "/prompt")
        assert prompt["files"] == [{"uri": "data:text/plain;base64,UlVMRVM=", "name": "rules.txt"}]

    def test_the_reply_s_tokens_peak_over_the_turn(self, server):
        response = _backend(server).send_request(LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="hi"))
        assert (response.prompt_tokens, response.completion_tokens) == (900, 1)
        assert response.thinking_content == "thought"

    @pytest.mark.parametrize("streaming", [False, True])
    def test_a_failed_turn_never_returns_the_previous_reply(self, server, streaming):
        _MockV2.messages = [  # as measured: the failed run, then an empty one the prompt woke
            {"type": "idle", "outcome": "succeeded"},
            {"type": "idle", "outcome": "failed", "error": {"type": "provider.no-route", "message": "Model unavailable: fake/nope"}},
            {"type": "user", "text": "again"},
        ] + _GOOD_TURN
        _MockV2.events = [_event("session.execution.failed")]
        backend = _backend(server)
        send = backend.send_request_streaming if streaming else backend.send_request
        response = send(LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="again"))
        assert not response.success
        assert response.error_message == "Model unavailable: fake/nope"

    def test_an_interrupted_turn_is_an_aborted_request(self, server):
        _MockV2.messages = [{"type": "idle", "outcome": "interrupted"}, {"type": "user", "text": "x"}] + _GOOD_TURN
        response = _backend(server).send_request(LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="x"))
        assert response.error_message == "Request was aborted"

    def test_a_turn_with_no_reply_of_its_own_never_shows_the_previous_one(self, server):
        _MockV2.messages = [{"type": "idle", "outcome": "succeeded"}, {"type": "user", "text": "x"}] + _GOOD_TURN
        response = _backend(server).send_request(LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="x"))
        assert "hello from v2" not in (response.assistant_message or "")
        assert api_v2.reply_text(_MockV2.messages) == ""

    def test_a_lost_session_is_minted_again_once_with_the_conversation(self, server):
        backend = _backend(server)
        _MockV2.gone = {"ses_1"}
        request = LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="next", conversation_preamble="SO FAR")
        response = backend.send_request(request)
        assert response.success and response.session_rehydrated
        assert backend._session_id == "ses_2"
        assert _calls("POST", "/ses_2/prompt") == [{"text": "SO FAR\n\nnext"}]

    def test_a_lost_session_s_replay_sends_the_rules_again(self, server, tmp_path):
        pdf = tmp_path / "board.pdf"
        pdf.write_bytes(b"PDF")
        backend = _backend(server)
        _MockV2.gone = {"ses_1"}
        request = LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="next", conversation_preamble="SO FAR",
                             replay_rules="RULES", replay_attachments=[pdf])
        assert backend.send_request(request).session_rehydrated
        assert _calls("POST", "/ses_2/prompt") == [{
            "text": "SO FAR\n\n# Rules\nRULES\n\nnext",
            "files": [{"uri": "data:application/pdf;base64,UERG", "name": "board.pdf"}],
        }]


class TestStreaming:
    def test_deltas_of_our_session_reach_the_callbacks_until_its_run_ends(self, server):
        _MockV2.events = [
            _event("session.text.delta", sid="ses_other", delta="NOT OURS"),
            _event("session.reasoning.delta", delta="thinking"),
            _event("session.text.delta", delta="hello"),
            _event("session.text.delta", delta=" from v2"),
            _event("session.execution.succeeded"),
            _event("session.text.delta", delta="AFTER THE END"),
        ]
        text, thinking = [], []
        response = _backend(server).send_request_streaming(
            LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="hi"),
            thinking_callback=thinking.append,
            text_callback=text.append,
        )
        assert text == ["hello", " from v2"] and thinking == ["thinking"]
        assert response.success and response.assistant_message == "hello from v2"
        assert _calls("POST", "/ses_1/prompt") == [{"text": "hi"}]
        assert _calls("POST", "/ses_1/wait") == [None]  # its idle item is written after the run's end

    def test_a_silent_stream_is_flagged_timed_out(self, server):
        _MockV2.event_stall = 1.5
        backend = _backend(server, request_timeout=0.3)
        response = backend.send_request_streaming(LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="hi"))
        assert not response.success and response.timed_out


class TestSessionCalls:
    def test_cancel_interrupts_the_session(self, server):
        _backend(server).cancel()
        assert _calls("POST", "/ses_1/interrupt") == [None]

    def test_compact_sends_the_body_v2_requires(self, server):
        assert _backend(server).compact() is True

    @pytest.mark.parametrize("model, window", [("fake/m", 64000), (None, 8000), ("fake/unknown", None)])
    def test_the_context_window_comes_from_the_model_list(self, server, model, window):
        assert _backend(server, model=model).get_context_window() == window

    def test_unchanged_rules_are_written_once_per_session(self, server):
        backend = _backend(server)
        for _ in range(2):
            backend.send_request(LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="hi"))
        assert len(_calls("PATCH", "/ses_1")) == 1
        backend.send_request(LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="hi", web_enabled=True))
        assert len(_calls("PATCH", "/ses_1")) == 2


class TestServerConfig:
    @pytest.mark.parametrize(
        "source",
        [
            {"permissions": [{"action": "websearch", "resource": "*", "effect": "deny"}]},
            {"permission": {"websearch": "deny"}},  # the v1 form
            {"permissions": [{"action": "web*", "resource": "*", "effect": "deny"}]},
            {"permission": {"*": "deny"}},  # v2's wildcards
        ],
    )
    def test_web_search_the_configuration_denies_is_never_allowed(self, server, source):
        _MockV2.config = [{"type": "wellknown", "info": source}]
        backend = _backend(server)
        backend.send_request(LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="hi", web_enabled=True))
        allowed = {r["action"] for r in _calls("PATCH", "/ses_1")[0]["permissions"][1:]}
        assert "webfetch" in allowed and "websearch" not in allowed

    def test_web_search_stays_off_when_the_configuration_cannot_be_read(self, server):
        _MockV2.config = None  # the server answers 500
        backend = _backend(server)
        backend.send_request(LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="hi", web_enabled=True))
        allowed = {r["action"] for r in _calls("PATCH", "/ses_1")[0]["permissions"][1:]}
        assert "webfetch" in allowed and "websearch" not in allowed

    def test_a_rule_for_other_tools_denies_nothing_here(self, server):
        _MockV2.config = [{"info": {"permission": {"read": {"*": "deny"}, "webfetch": "deny"}}}]
        backend = _backend(server)
        backend.send_request(LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="hi", web_enabled=True))
        allowed = {r["action"] for r in _calls("PATCH", "/ses_1")[0]["permissions"][1:]}
        assert "websearch" in allowed

    def test_web_search_is_allowed_when_nothing_denies_it(self, server):
        _MockV2.config = [{"type": "document", "info": {"websearch": {"provider": "random"}}}]
        backend = _backend(server)
        backend.send_request(LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="hi", web_enabled=True))
        allowed = {r["action"] for r in _calls("PATCH", "/ses_1")[0]["permissions"][1:]}
        assert {"webfetch", "websearch"} <= allowed


class TestStopsAndDeadlines:
    def test_a_turn_heard_only_by_heartbeats_ends_at_its_deadline(self, server):
        _MockV2.heartbeats = 15  # 3 s of heartbeats, no event: each one resets the socket timeout
        backend = _backend(server, request_timeout=0.6)
        started = time.monotonic()
        response = backend.send_request_streaming(LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="hi"))
        assert not response.success and response.timed_out
        assert time.monotonic() - started < 2.5
        assert _calls("POST", "/ses_1/interrupt") == [None]

    @pytest.mark.parametrize("streaming", [False, True])
    def test_a_stop_before_the_prompt_sends_none(self, server, monkeypatch, streaming):
        backend = _backend(server)
        prepare = api_v2.V2Server.prepare
        monkeypatch.setattr(api_v2.V2Server, "prepare", lambda *a: (prepare(*a), backend.cancel()))
        send = backend.send_request_streaming if streaming else backend.send_request
        response = send(LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="hi"))
        assert response.error_message == "Request cancelled"
        assert not _calls("POST", "/prompt")

    @pytest.mark.parametrize("streaming", [False, True])
    def test_a_stop_while_the_prompt_is_admitted_interrupts_and_waits_out_the_turn(
        self, server, monkeypatch, streaming
    ):
        backend = _backend(server)
        prompt = api_v2.V2Server.prompt
        # the stop's own interrupt lands first, before the turn exists
        monkeypatch.setattr(api_v2.V2Server, "prompt", lambda *a: (backend.cancel(), prompt(*a)))
        send = backend.send_request_streaming if streaming else backend.send_request
        response = send(LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="hi"))
        assert response.error_message == "Request cancelled"
        after = [(m, p) for m, p, _ in _MockV2.calls][-3:]
        assert after == [
            ("POST", "/api/session/ses_1/prompt"),
            ("POST", "/api/session/ses_1/interrupt"),
            ("POST", "/api/experimental/session/ses_1/wait"),
        ]

    def test_a_session_lost_while_streaming_is_rebuilt_once_by_the_blocking_send(self, server):
        backend = _backend(server)
        _MockV2.gone = {"ses_1"}
        request = LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="next", conversation_preamble="SO FAR")
        response = backend.send_request_streaming(request)
        assert response.success and response.session_rehydrated
        assert _calls("POST", "/ses_2/prompt") == [{"text": "SO FAR\n\nnext"}]

    def test_a_stop_during_a_lost_session_s_prepare_replays_nothing(self, server, monkeypatch):
        backend = _backend(server)
        _MockV2.gone = {"ses_1"}
        prepare = api_v2.V2Server.prepare
        monkeypatch.setattr(api_v2.V2Server, "prepare", lambda *a: (backend.cancel(), prepare(*a)))
        request = LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="next", conversation_preamble="SO FAR")
        response = backend.send_request_streaming(request)
        assert response.error_message == "Request cancelled"
        assert _MockV2.sessions == 1 and not _calls("POST", "/prompt")  # none minted, none posted

    @pytest.mark.parametrize("streaming", [False, True])
    def test_a_deadline_passed_before_the_prompt_posts_none(self, server, monkeypatch, streaming):
        backend = _backend(server, request_timeout=0.3)
        prepare = api_v2.V2Server.prepare
        monkeypatch.setattr(api_v2.V2Server, "prepare", lambda *a: (prepare(*a), time.sleep(0.5)))
        send = backend.send_request_streaming if streaming else backend.send_request
        response = send(LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="hi"))
        assert not response.success and response.timed_out
        assert not _calls("POST", "/prompt")

    def test_a_lost_session_s_replay_gets_what_is_left_of_the_turn_s_deadline(self, server, monkeypatch):
        backend = _backend(server, request_timeout=0.4)
        _MockV2.gone = {"ses_1"}
        prepare = api_v2.V2Server.prepare
        # the first try spends the whole budget before the session turns out lost
        monkeypatch.setattr(
            api_v2.V2Server, "prepare", lambda self, sid, body: (time.sleep(0.5) if sid == "ses_1" else None, prepare(self, sid, body))
        )
        request = LLMRequest(task=LLMTask.AD_HOC_CHAT, raw_prompt="next", conversation_preamble="SO FAR")
        response = backend.send_request_streaming(request)
        assert response.timed_out and not _calls("POST", "/ses_2/prompt")
