"""OpenCode server lifecycle — the seam that lets the desktop and the web share
one LLM client while owning their own server management.

The reusable :class:`~opencode_client.client.OpenCodeBackend` only ever talks to
a *URL*; it never spawns anything. HOW an ``opencode serve`` process comes to
exist behind that URL is a :class:`ServerLifecycle`:

* :class:`SubprocessServerLifecycle` spawns it as a child process (a native
  ``opencode serve …``, e.g. on a Linux web server). Its ``stop`` ends that child,
  so the child must BE the server: through a relay such as ``wsl.exe`` the server
  can outlive it. The Windows desktop runs ``opencode`` inside WSL and so spawns
  and stops it with its own server manager (by the server's Linux pid) instead.
* :class:`RemoteServerLifecycle` is a server someone else runs.

A web server that hosts many projects uses :class:`ServerPool` to keep ONE server
per project (the model is chosen per request, so one server serves every model).

Qt-free, stdlib-only: importable by any host.
"""

from __future__ import annotations

import abc
import subprocess
import threading
import time
import urllib.error
import urllib.request
from typing import Callable, Dict, List, Optional


class ServerLifecycle(abc.ABC):
    """A handle to a running ``opencode serve`` — the client depends only on this.

    Implementations own how the server is started/stopped; the client only reads
    :meth:`ensure_running` (the base URL) and treats the server as opaque.
    """

    @abc.abstractmethod
    def ensure_running(self, timeout: float = 30.0) -> str:
        """Return the server base URL (``http://host:port``), starting it if
        needed. Raises :class:`ServerUnavailable` when it cannot be reached."""

    @abc.abstractmethod
    def is_alive(self) -> bool:
        """True when the server currently answers its health endpoint."""

    @abc.abstractmethod
    def stop(self) -> None:
        """Stop the server (best-effort; idempotent)."""

    @property
    @abc.abstractmethod
    def url(self) -> Optional[str]:
        """The last-known base URL, or ``None`` if never started."""


class ServerUnavailable(RuntimeError):
    """The opencode server could not be started or reached."""


class RemoteServerLifecycle(ServerLifecycle):
    """A server this process does NOT manage — it is already running at *url*
    (e.g. a shared/externally-orchestrated opencode server). ``stop`` is a
    no-op; ``ensure_running`` just health-checks it."""

    def __init__(self, url: str, health_path: str = "/config") -> None:
        self._url = url.rstrip("/")
        self._health_path = health_path

    def ensure_running(self, timeout: float = 30.0) -> str:
        if not _health_ok(self._url + self._health_path, timeout=min(timeout, 5.0)):
            raise ServerUnavailable(f"opencode server not reachable at {self._url}")
        return self._url

    def is_alive(self) -> bool:
        return _health_ok(self._url + self._health_path, timeout=3.0)

    def stop(self) -> None:  # not ours to stop
        return None

    @property
    def url(self) -> Optional[str]:
        return self._url


class SubprocessServerLifecycle(ServerLifecycle):
    """Spawn ``opencode serve`` as a child process; ``stop`` ends that child (never a
    relay's grandchild: see the module docstring).

    Args:
        project_cwd: Working dir the server runs in (selects that project's
            ``opencode.json`` providers/models). On Windows this is a Windows
            path that ``wsl.exe`` translates.
        host: Bind/host used to reach the server.
        port: TCP port (``0`` lets a real impl pick; a fixed port is typical).
        command_prefix: Argv prefix before the ``opencode`` invocation —
            ``[]`` (default) on a native host. A prefix makes the child a relay
            (e.g. ``["wsl", "bash", "-ic"]`` with ``shell_wrap=True``), which
            ``stop`` does not see through.
        opencode_bin: The ``opencode`` executable name/path.
        extra_args: Extra ``opencode serve`` args (beyond ``--port``/``--hostname``).
        health_path: Endpoint polled to confirm readiness (``/config``; the
            desktop historically polled ``/health`` — pass that here to match).
        shell_wrap: Collapse the ``opencode serve …`` invocation into ONE argv
            element (space-joined) instead of separate items — required when the
            prefix ends in a shell that takes its command as a single string
            (``bash -ic "<cmd>"``). Native spawns leave this ``False``.
        env_inline: Env assignments prepended INLINE to the command string
            (e.g. ``{"OPENCODE_ENABLE_EXA": "1"}``) — used with ``shell_wrap``
            because ``wsl.exe`` will not forward the parent's environment.
    """

    def __init__(
        self,
        project_cwd: Optional[str] = None,
        host: str = "127.0.0.1",
        port: int = 4096,
        command_prefix: Optional[List[str]] = None,
        opencode_bin: str = "opencode",
        extra_args: Optional[List[str]] = None,
        health_path: str = "/config",
        shell_wrap: bool = False,
        env_inline: Optional[dict] = None,
    ) -> None:
        self._cwd = project_cwd
        self._host = host
        self._port = port
        self._prefix = list(command_prefix or [])
        self._bin = opencode_bin
        self._extra = list(extra_args or [])
        self._health_path = health_path
        self._shell_wrap = shell_wrap
        self._env_inline = dict(env_inline or {})
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()

    @property
    def url(self) -> Optional[str]:
        return f"http://{self._host}:{self._port}"

    def _opencode_argv(self) -> List[str]:
        """The ``opencode serve …`` invocation itself (no host prefix)."""
        return [
            self._bin,
            "serve",
            "--port",
            str(self._port),
            "--hostname",
            self._host,
            *self._extra,
        ]

    def _command(self) -> List[str]:
        argv = self._opencode_argv()
        if not self._shell_wrap:
            # Native/flat: prefix + argv as separate items (``wsl opencode …``
            # or bare ``opencode …``).
            return [*self._prefix, *argv]
        # Shell-wrapped: inline env + the whole invocation as ONE string, the
        # single argument ``bash -ic`` expects (``wsl bash -ic "ENV opencode …"``).
        env = " ".join(f"{k}={v}" for k, v in self._env_inline.items())
        command_string = (env + " " if env else "") + " ".join(argv)
        return [*self._prefix, command_string]

    def is_alive(self) -> bool:
        base = self.url
        if base is None:
            return False
        # A live server answers its health endpoint even if we did not spawn it
        # (shared/prewarmed). Process liveness alone is not sufficient.
        return _health_ok(base + self._health_path, timeout=3.0)

    def ensure_running(self, timeout: float = 30.0) -> str:
        base = self.url or ""
        with self._lock:
            if _health_ok(base + self._health_path, timeout=2.0):
                return base
            if self._proc is None or self._proc.poll() is not None:
                try:
                    self._proc = subprocess.Popen(
                        self._command(),
                        cwd=self._cwd,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                except OSError as exc:
                    raise ServerUnavailable(
                        f"could not launch opencode serve: {exc}"
                    ) from exc
        # Poll for readiness OUTSIDE the lock (the daemon comes up async).
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if _health_ok(base + self._health_path, timeout=2.0):
                return base
            if self._proc is not None and self._proc.poll() is not None:
                raise ServerUnavailable("opencode serve exited before answering")
            time.sleep(0.3)
        raise ServerUnavailable(
            f"opencode serve did not answer {base}{self._health_path} in {timeout}s"
        )

    def stop(self) -> None:
        with self._lock:
            proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except (OSError, subprocess.SubprocessError):
                try:
                    proc.kill()
                except OSError:
                    pass


class ServerPool:
    """Keep ONE :class:`ServerLifecycle` per project key — the web multiplexes
    many projects over their own servers, reusing each across requests (the
    model is chosen per message, so a project needs only one server).

    Args:
        factory: ``project_key -> ServerLifecycle`` — the host supplies this so
            the pool stays platform-agnostic (the web passes a
            :class:`SubprocessServerLifecycle` with the right cwd/port).
    """

    def __init__(self, factory: Callable[[str], ServerLifecycle]) -> None:
        self._factory = factory
        self._servers: Dict[str, ServerLifecycle] = {}
        self._lock = threading.Lock()

    def get(self, project_key: str) -> ServerLifecycle:
        with self._lock:
            server = self._servers.get(project_key)
            if server is None:
                server = self._factory(project_key)
                self._servers[project_key] = server
            return server

    def stop(self, project_key: str) -> None:
        with self._lock:
            server = self._servers.pop(project_key, None)
        if server is not None:
            server.stop()

    def stop_all(self) -> None:
        with self._lock:
            servers = list(self._servers.values())
            self._servers.clear()
        for server in servers:
            server.stop()


def _health_ok(url: str, timeout: float = 3.0) -> bool:
    """True when *url* answers with a 2xx within *timeout* (never raises)."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310
            return 200 <= getattr(resp, "status", 200) < 300
    except (urllib.error.URLError, OSError, ValueError):
        return False
