"""ServerLifecycle: the desktop/web-shared server seam (no real opencode needed)."""

from __future__ import annotations

import opencode_client.lifecycle as lc


class _FakeProc:
    def __init__(self):
        self._alive = True

    def poll(self):
        return None if self._alive else 0

    def terminate(self):
        self._alive = False

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self._alive = False


class TestSubprocessLifecycle:
    def test_command_prefix_unifies_wsl_and_native(self):
        wsl = lc.SubprocessServerLifecycle(command_prefix=["wsl"], port=4096)
        native = lc.SubprocessServerLifecycle(command_prefix=[], port=4096)
        assert wsl._command()[:3] == ["wsl", "opencode", "serve"]
        assert native._command()[:2] == ["opencode", "serve"]
        # Only the prefix differs — one implementation, two hosts.
        assert wsl._command()[1:] == native._command()

    def test_desktop_shell_wrapped_command(self):
        # The Windows/WSL desktop spawns `wsl bash -ic "<one string>"`: the whole
        # opencode invocation (plus inline env, since wsl.exe won't forward it)
        # must collapse into a SINGLE argv element.
        desk = lc.SubprocessServerLifecycle(
            command_prefix=["wsl", "bash", "-ic"],
            shell_wrap=True,
            env_inline={"OPENCODE_ENABLE_EXA": "1"},
            port=4096,
            host="127.0.0.1",
        )
        cmd = desk._command()
        assert cmd[:3] == ["wsl", "bash", "-ic"]
        assert len(cmd) == 4  # the command is one string, not split
        assert cmd[3] == (
            "OPENCODE_ENABLE_EXA=1 opencode serve --port 4096 --hostname 127.0.0.1"
        )

    def test_ensure_running_spawns_then_returns_url(self, monkeypatch):
        spawned = {}

        def fake_popen(cmd, **kw):
            spawned["cmd"] = cmd
            spawned["cwd"] = kw.get("cwd")
            return _FakeProc()

        # Health: down before spawn, up after.
        states = iter([False, True])
        monkeypatch.setattr(lc, "_health_ok", lambda *a, **k: next(states, True))
        monkeypatch.setattr(lc.subprocess, "Popen", fake_popen)

        server = lc.SubprocessServerLifecycle(
            project_cwd="/proj", command_prefix=[], port=4096
        )
        url = server.ensure_running(timeout=5)
        assert url == "http://127.0.0.1:4096"
        assert spawned["cmd"][0] == "opencode"
        assert spawned["cwd"] == "/proj"

    def test_ensure_running_skips_spawn_when_already_up(self, monkeypatch):
        monkeypatch.setattr(lc, "_health_ok", lambda *a, **k: True)
        called = {"popen": False}
        monkeypatch.setattr(
            lc.subprocess, "Popen",
            lambda *a, **k: called.__setitem__("popen", True) or _FakeProc(),
        )
        server = lc.SubprocessServerLifecycle(command_prefix=[], port=4096)
        assert server.ensure_running() == "http://127.0.0.1:4096"
        assert called["popen"] is False  # a live server is reused, not respawned

    def test_stop_is_idempotent(self, monkeypatch):
        monkeypatch.setattr(lc, "_health_ok", lambda *a, **k: False)
        monkeypatch.setattr(lc.subprocess, "Popen", lambda *a, **k: _FakeProc())
        server = lc.SubprocessServerLifecycle(command_prefix=[], port=4096)
        try:
            server.ensure_running(timeout=0.5)
        except lc.ServerUnavailable:
            pass
        server.stop()
        server.stop()  # no raise


class TestRemoteLifecycle:
    def test_reachable(self, monkeypatch):
        monkeypatch.setattr(lc, "_health_ok", lambda *a, **k: True)
        s = lc.RemoteServerLifecycle("http://host:4096")
        assert s.ensure_running() == "http://host:4096"
        assert s.is_alive() is True

    def test_unreachable_raises(self, monkeypatch):
        monkeypatch.setattr(lc, "_health_ok", lambda *a, **k: False)
        s = lc.RemoteServerLifecycle("http://host:4096")
        try:
            s.ensure_running(timeout=1)
            assert False, "should raise"
        except lc.ServerUnavailable:
            pass


class TestServerPool:
    def test_one_server_per_project_reused(self):
        made = []

        def factory(key):
            made.append(key)
            return lc.RemoteServerLifecycle(f"http://s/{key}")

        pool = lc.ServerPool(factory)
        a1 = pool.get("projA")
        a2 = pool.get("projA")
        b1 = pool.get("projB")
        assert a1 is a2  # reused
        assert b1 is not a1
        assert made == ["projA", "projB"]  # factory called once per project

    def test_stop_all(self):
        stopped = []

        class _S(lc.RemoteServerLifecycle):
            def stop(self):
                stopped.append(self.url)

        pool = lc.ServerPool(lambda k: _S(f"http://s/{k}"))
        pool.get("a")
        pool.get("b")
        pool.stop_all()
        assert sorted(stopped) == ["http://s/a", "http://s/b"]
