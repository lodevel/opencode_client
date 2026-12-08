"""OpenCode's v2 server API (OpenCode 2.x: everything under ``/api``) behind the v1 client.

The client builds each turn as a v1 message body (``OpenCodeBackend._build_message_body``: the
text and file parts, the ``model``, the ``tools`` on/off dict, the ``system`` skill text) and
reads each reply in v1's ``{"info", "parts"}`` shape. A v2 message carries only its text and
files: the model, the tools and the instructions live on the session. This module maps one onto
the other, so which tools a turn gets is still decided in ONE place and the parser reads both
versions alike:

* the model goes on the session (``POST /api/session/:id/model``);
* ``tools`` becomes the session's ``permissions``: everything denied, each tool switched on
  allowed (:func:`permissions`);
* ``system`` becomes the session's ``skill`` instruction entry, which v2 appends to its system
  prompt;
* a v2 message is read in the v1 shape (:func:`as_v1_message`).

Every ``/api`` call needs HTTP Basic auth: ``opencode`` and the password the server was
launched with (``OPENCODE_PASSWORD``, which wins over ``OPENCODE_SERVER_PASSWORD``; without
either ``opencode serve`` picks a random one).
Measured on 2.4.4-aie.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Callable, Iterator, Optional

import requests

log = logging.getLogger(__name__)

USER = "opencode"  # the Basic-auth user name of every v2 server
SKILL_ENTRY = "skill"  # the session instruction entry holding the turn's ``system`` text

_VERSION = re.compile(r"(\d+)\.\d+\.\d+")


def api_version(version_text: str) -> int:
    """The server API (1 or 2) of the OpenCode whose ``opencode --version`` printed
    *version_text* (``1.19.5``, ``opencode v2.4.4-aie``). Its last version counts: a login
    shell may print something first."""
    found = _VERSION.findall(version_text or "")
    return 2 if found and int(found[-1]) >= 2 else 1


def permissions(tools: dict) -> list:
    """The session rules for a v1 ``tools`` on/off dict: everything denied, then each tool
    switched on allowed (v2 applies the last matching rule). An MCP tool's action is
    ``<server>_<tool>``, the v1 name; ``webfetch`` and ``websearch`` keep theirs."""
    return [{"action": "*", "resource": "*", "effect": "deny"}] + [
        {"action": name, "resource": "*", "effect": "allow"} for name, on in tools.items() if on
    ]


def matches(name: str, pattern: str) -> bool:
    """Whether a permission rule's *pattern* covers *name*, as v2 matches them
    (``util/wildcard.ts``): ``*`` any run of characters, ``?`` one, and a trailing ``" *"``
    also matches nothing."""
    regex = re.escape(pattern.replace("\\", "/")).replace(r"\*", ".*").replace(r"\?", ".")
    if regex.endswith(r"\ .*"):
        regex = regex[: -len(r"\ .*")] + "( .*)?"
    return re.fullmatch(regex, name.replace("\\", "/"), re.S) is not None


def denies(config, action: str) -> bool:
    """Whether the server's loaded configuration (``GET /api/config``: its sources, a
    provider's well-known document among them) has a rule denying *action* anywhere: a v2
    rule ``{"action": <pattern>, "effect": "deny"}`` or a v1 ``permission: {<pattern>:
    "deny"}``, the pattern matched as v2 does (:func:`matches`: ``web*`` and ``*`` count). A
    session rule allowing it would win (the session's rules come last), so Studio must not
    write one (measured)."""
    if isinstance(config, dict):
        pattern = config.get("action")
        if isinstance(pattern, str) and config.get("effect") == "deny" and matches(action, pattern):
            return True
        v1 = config.get("permission")
        if isinstance(v1, dict) and any(
            effect == "deny" and matches(action, name) for name, effect in v1.items()
        ):
            return True
        return any(denies(value, action) for value in config.values())
    if isinstance(config, list):
        return any(denies(value, action) for value in config)
    return False


def mcp_servers(blocks: dict) -> dict:
    """The v1 ``mcp`` blocks of ``mcp_config`` in v2's form, ``{"servers": {...}}``, each
    with ``codemode: false``: by default v2 hides MCP tools behind its JavaScript ``execute``
    tool instead of offering them to the model. (v2 reads the v1 form too, but drops
    ``codemode`` from it.)"""
    return {
        "servers": {
            name: {**{k: v for k, v in block.items() if k != "enabled"}, "codemode": False}
            for name, block in blocks.items()
        }
    }


def as_v1_message(message: dict) -> dict:
    """A v2 session message in v1's ``{"info": {...}, "parts": [...]}`` shape, the one the
    response parser and the token readout read: an assistant's ``content`` (``text``,
    ``reasoning``, ``tool`` items) is its parts; its ``tokens`` (the v1 shape) and its model
    are its info. The other items (``idle``, ``model-switched``…) keep their type as role."""
    kind = message.get("type")
    if kind == "assistant":
        model = message.get("model") or {}
        info = {
            "role": "assistant",
            "tokens": message.get("tokens") or {},
            "providerID": model.get("providerID"),
            "modelID": model.get("id"),
        }
        return {"info": info, "parts": list(message.get("content") or [])}
    if kind == "user":
        return {"info": {"role": "user"}, "parts": [{"type": "text", "text": message.get("text", "")}]}
    return {"info": {"role": kind}, "parts": []}


def last_turn(messages: list) -> list:
    """The items of the last turn: those newer than the last ``user`` item (*messages* newest
    first). An older reply is never this turn's, and a run can end in more than one ``idle``
    item (a failed run, then an empty one woken by the same prompt: measured)."""
    users = [i for i, m in enumerate(messages) if m.get("type") == "user"]
    return messages[: users[0]] if users else messages


def turn_failure(messages: list, model: Optional[dict]) -> Optional[dict]:
    """How the last turn ended when it did not succeed, as the v1 assistant ``info`` with its
    ``error`` (``client._assistant_failure`` reads it), else ``None``. *messages* is newest
    first; a turn's runs end with ``idle`` items (``succeeded``, ``failed`` with the
    provider's error, ``interrupted``). *model* is the v1 body's ``{providerID, modelID}``."""
    ends = [m for m in last_turn(messages) if m.get("type") == "idle"]
    idle = next((m for m in ends if m.get("outcome") != "succeeded"), None)
    if idle is None:
        return None
    error = idle.get("error") or {}
    if idle.get("outcome") == "interrupted":
        named = {"name": "MessageAbortedError"}
    else:
        data = {"message": error.get("message", "")}
        if error.get("status"):
            data["statusCode"] = error["status"]
        named = {"name": error.get("type") or "Error", "data": data}
    return {**(model or {}), "error": named}


def read_events(response) -> Iterator[Optional[dict]]:
    """The events of an open ``GET /api/event`` stream (``data: {json}`` lines), each as it
    arrives, and ``None`` for any other line (the server's ``: heartbeat`` every 15 s, the
    blank line ending an event): the reader gets control back even when no event comes.
    Lines are read as raw bytes and decoded as UTF-8 (requests would guess ISO-8859-1 for a
    text/* body without a charset)."""
    for line in response.iter_lines(decode_unicode=False):
        if not (line and line.startswith(b"data:")):
            yield None
        else:
            try:
                yield json.loads(line[5:].decode("utf-8", errors="replace"))
            except ValueError:
                log.debug("v2 event: not JSON: %r", line[:100])


def reply_text(messages: list) -> str:
    """The text of the reply that ended the last turn (*messages* newest first); raises
    ``RuntimeError`` with the provider's words when that turn failed."""
    failure = turn_failure(messages, None)
    if failure is not None:
        error = failure["error"]
        raise RuntimeError((error.get("data") or {}).get("message") or error["name"])
    for message in last_turn(messages):
        if message.get("type") == "assistant":
            texts = [c.get("text", "") for c in message.get("content") or [] if c.get("type") == "text"]
            return "\n".join(t for t in texts if t).strip()
    return ""


class V2Server:
    """One v2 server, reached at ``url()`` (asked at each call: a relaunched server has a new
    port) with its *password*."""

    def __init__(self, url: Callable[[], str], password: Optional[str]) -> None:
        self._url = url
        self._auth = (USER, password or "")
        self.denied: set = set()  # tools the server's configuration denies: never allowed here
        self._applied: dict = {}  # session id -> the permission rules last written to it

    def call(self, method: str, path: str, timeout=10, **kwargs) -> requests.Response:
        """One request to the server; an answer that is not 2xx raises ``requests.HTTPError``
        (its ``response`` says why: a lost session is a 404 ``SessionNotFoundError``)."""
        response = requests.request(
            method, self._url() + path, auth=self._auth, timeout=timeout, **kwargs
        )
        response.raise_for_status()
        return response

    def create_session(self, title: str) -> str:
        """A new session's id."""
        return self.call("POST", "/api/session", json={"title": title}).json()["data"]["id"]

    def delete_session(self, sid: str) -> None:
        self._applied.pop(sid, None)
        self.call("DELETE", f"/api/session/{sid}")

    def config_denies(self, action: str) -> bool:
        """Whether the server's loaded configuration denies *action* (:func:`denies`)."""
        return denies(self.call("GET", "/api/config").json(), action)

    def prepare(self, sid: str, body: dict) -> None:
        """Give session *sid* the model, the tools and the skill text of the v1 message *body*
        (they apply to the whole session, so they are set between turns). Sent at every turn:
        the server ignores a model, an entry or a removal that changes nothing; the rules are
        written only when they changed for *sid*. A tool in :attr:`denied` is never allowed.
        No model in *body*: the session keeps its own (a new session: the server's default)."""
        model = body.get("model")
        if model:
            ref = {"id": model["modelID"], "providerID": model["providerID"]}
            self.call("POST", f"/api/session/{sid}/model", json={"model": ref})
        tools = {name: on for name, on in (body.get("tools") or {}).items() if name not in self.denied}
        rules = permissions(tools)
        if self._applied.get(sid) != rules:
            self.call("PATCH", f"/api/session/{sid}", json={"permissions": rules})
            self._applied[sid] = rules
        path = f"/api/experimental/session/{sid}/instructions/entries/{SKILL_ENTRY}"
        if body.get("system"):
            self.call("PUT", path, json={"value": body["system"]})
        else:
            self.call("DELETE", path)

    def prompt(self, sid: str, body: dict) -> None:
        """Queue the text and the files of the v1 message *body* in session *sid*; the agent
        starts at once."""
        parts = body.get("parts") or []
        payload: dict = {"text": "\n\n".join(p["text"] for p in parts if p.get("type") == "text")}
        files = [
            {"uri": p["url"], "name": p.get("filename")} for p in parts if p.get("type") == "file"
        ]
        if files:
            payload["files"] = files
        self.call("POST", f"/api/session/{sid}/prompt", json=payload)

    def turn(self, sid: str, body: dict, timeout: float) -> None:
        """Run the v1 message *body* as one turn of session *sid* and return once it ended
        (:func:`turn_failure` and :meth:`messages` then say how)."""
        self.prepare(sid, body)
        self.prompt(sid, body)
        self.wait(sid, timeout)

    def wait(self, sid: str, timeout: float) -> None:
        """Return once session *sid* is idle: its turn's ``idle`` item is then written (the
        end of its run on the event stream comes before that)."""
        self.call("POST", f"/api/experimental/session/{sid}/wait", timeout=timeout)

    def messages(self, sid: str) -> list:
        """Session *sid*'s last 20 messages, newest first (a tool turn is several
        assistant steps)."""
        return self.call("GET", f"/api/session/{sid}/message", params={"limit": 20}).json()["data"]

    def interrupt(self, sid: str) -> None:
        self.call("POST", f"/api/session/{sid}/interrupt", timeout=3)

    def compact(self, sid: str, timeout: float) -> None:
        """Queue a summary of session *sid*'s history (it runs before the next model call)."""
        self.call("POST", f"/api/session/{sid}/compact", json={}, timeout=timeout)

    def events(self, timeout) -> requests.Response:
        """The open event stream (:func:`read_events`); the caller closes it."""
        return self.call("GET", "/api/event", stream=True, timeout=timeout,
                         headers={"Accept": "text/event-stream"})

    def models(self) -> list:
        """The models the server offers: ``{"id", "providerID", "limit": {"context"}…}``. Empty
        for about a second after the server starts (its catalogue loads then)."""
        return self.call("GET", "/api/model", timeout=5).json()["data"]

    def context_window(self, model: Optional[str]) -> Optional[int]:
        """The context window of *model* (``provider/model``), or of the server's default model
        when *model* is blank; ``None`` when it is unknown."""
        if model and "/" in model:
            provider, model_id = model.split("/", 1)
            info = next(
                (m for m in self.models() if m.get("providerID") == provider and m.get("id") == model_id),
                None,
            )
        else:
            info = self.call("GET", "/api/model/default", timeout=5).json()["data"]
        context = ((info or {}).get("limit") or {}).get("context")
        return int(context) if isinstance(context, (int, float)) and context > 0 else None
