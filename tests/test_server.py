"""Tests for the ClickMCP wrapper and its escape hatches."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys

import click
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from click2mcp.server import ClickMCP, _excluded_path, _group_prefixes, _transport_security


class Recorder:
    """A fake ``invoke`` that records argv and returns a canned process result.

    :param returncode: exit status to report.
    :param stdout: stdout to report.
    :param stderr: stderr to report.
    """

    def __init__(self, returncode: int = 0, stdout: str = "ok", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.calls: list[list[str]] = []

    def __call__(self, tokens: list[str]) -> subprocess.CompletedProcess[str]:
        """Record ``tokens`` and return the canned result.

        :param tokens: the CLI arguments.
        :returns: a completed process.
        """
        self.calls.append(list(tokens))
        return subprocess.CompletedProcess(tokens, self.returncode, self.stdout, self.stderr)


class FakeServer:
    """A stand-in for ``MCPServer`` that only records ``run`` calls."""

    def __init__(self) -> None:
        self.transports: list[str] = []
        self.options: list[dict[str, object]] = []

    def run(self, transport: str = "stdio", **kwargs: object) -> None:
        """Record the transport and its options.

        :param transport: the transport name.
        :param kwargs: transport-specific options.
        """
        self.transports.append(transport)
        self.options.append(kwargs)


def _tools(server) -> dict[str, object]:
    """Map tool names to tools for a built server.

    :param server: the ``MCPServer``.
    :returns: tool name -> tool.
    """
    return {tool.name: tool for tool in server._tool_manager.list_tools()}


@pytest.fixture
def cli() -> click.Group:
    """A small CLI with a plain command and a nested group.

    :returns: the root group.
    """

    @click.group()
    def cli() -> None:
        """Fixture root."""

    @cli.command()
    @click.argument("name")
    def greet(name) -> None:
        """Greet someone."""

    @cli.group()
    def admin() -> None:
        """Admin commands."""

    @admin.command()
    def secret() -> None:
        """Secret command."""

    return cli


def test_escape_hatches_toggle(cli: click.Group) -> None:
    """Both escape hatches are present by default and absent when disabled."""
    enabled = ClickMCP(app="mycli", cli=cli, invoke=Recorder())
    assert set(_tools(enabled.server)) == {"admin_secret", "greet", "mycli_help", "mycli_run"}
    assert "mycli_run" in enabled.server.instructions

    disabled = ClickMCP(app="mycli", cli=cli, invoke=Recorder(), escape_hatches=False)
    assert set(_tools(disabled.server)) == {"admin_secret", "greet"}
    assert "mycli_run" not in disabled.server.instructions
    assert "mycli_help" not in disabled.server.instructions


def test_run_refuses_excluded_paths_and_empty_commands(cli: click.Group) -> None:
    """A blocked path never reaches ``invoke``; an empty command is rejected."""
    recorder = Recorder()
    bridge = ClickMCP(
        app="mycli",
        cli=cli,
        exclude=frozenset({("admin", "secret")}),
        invoke=recorder,
    )
    tools = _tools(bridge.server)
    # The excluded leaf is absent from the typed tools, too.
    assert "admin_secret" not in tools

    run_tool = tools["mycli_run"]
    with pytest.raises(ToolError, match="full-screen"):
        run_tool.fn(args="admin secret")
    assert recorder.calls == []

    with pytest.raises(ToolError, match="No command given"):
        run_tool.fn(args="   ")
    assert recorder.calls == []


def test_excluded_path_matching_semantics() -> None:
    """A trailing option still matches; a leading option does not."""
    exclude = frozenset({("admin", "secret")})
    assert _excluded_path(["admin", "secret", "--force"], exclude) == ("admin", "secret")
    assert _excluded_path(["--profile", "x", "admin", "secret"], exclude) is None
    assert _excluded_path(["admin"], exclude) is None


def test_explicit_launcher_is_used_verbatim(monkeypatch: pytest.MonkeyPatch) -> None:
    """A given launcher replaces executable discovery and reaches subprocess.run."""
    calls: list[tuple[list[str], dict[str, object]]] = []

    def fake_run(argv, **kwargs):
        calls.append((list(argv), kwargs))
        return subprocess.CompletedProcess(argv, 0, "out", "")

    monkeypatch.setattr("click2mcp.server.subprocess.run", fake_run)
    bridge = ClickMCP(
        app="mycli",
        cli=None,
        launcher=["custom-cli", "--flag"],
        env={"NO_COLOR": "0", "MY_VAR": "1"},
    )
    _tools(bridge.server)["mycli_help"].fn(path="admin")

    assert calls[0][0] == ["custom-cli", "--flag", "admin", "--help"]
    assert calls[0][1]["stdin"] == subprocess.DEVNULL
    assert calls[0][1]["capture_output"] is True
    assert calls[0][1]["text"] is True
    env = calls[0][1]["env"]
    assert env["NO_COLOR"] == "0"
    assert env["TERM"] == "dumb"
    assert env["PYTHONIOENCODING"] == "utf-8"
    assert env["MY_VAR"] == "1"


def test_module_is_the_launcher_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no installed executable, ``python -m module`` is used."""
    monkeypatch.setattr("click2mcp.server.shutil.which", lambda app: None)
    calls: list[list[str]] = []

    def fake_run(argv, **kwargs):
        calls.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, "out", "")

    monkeypatch.setattr("click2mcp.server.subprocess.run", fake_run)
    bridge = ClickMCP(app="click2mcpnotinstalled", cli=None, module="mycli.main")
    _tools(bridge.server)["click2mcpnotinstalled_help"].fn()

    assert calls[-1] == [sys.executable, "-m", "mycli.main", "--help"]


def test_missing_launcher_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Neither an executable nor a module is a clear construction-time failure."""
    monkeypatch.setattr("click2mcp.server.shutil.which", lambda app: None)
    with pytest.raises(RuntimeError, match="no module was given"):
        ClickMCP(app="click2mcpnotinstalled", cli=None)


def test_group_prefix_parser() -> None:
    """Dotted and spaced paths parse; empty entries are refused."""
    assert _group_prefixes("browse,tools.creator") == (("browse",), ("tools", "creator"))
    assert _group_prefixes("tools creator") == (("tools", "creator"),)
    assert _group_prefixes(" a . b ") == (("a", "b"),)
    with pytest.raises(argparse.ArgumentTypeError, match="empty command path"):
        _group_prefixes("a,,b")
    with pytest.raises(argparse.ArgumentTypeError, match="empty command path"):
        _group_prefixes("")


def test_run_parses_groups(cli: click.Group) -> None:
    """``--groups`` rebuilds the server; no argument keeps the eager one."""
    bridge = ClickMCP(app="mycli", cli=cli, invoke=Recorder())

    built: list[object] = []
    narrowed = FakeServer()

    def fake_build(include=None, *, include_hidden=None):
        built.append(include)
        return narrowed

    bridge.build_server = fake_build
    bridge.run(["--groups", "admin.secret"])
    assert built == [(("admin", "secret"),)]
    assert narrowed.transports == ["stdio"]

    default = FakeServer()
    bridge.server = default
    bridge.run([])
    assert default.transports == ["stdio"]


def test_run_include_hidden_rebuilds_only_when_it_changes(cli: click.Group) -> None:
    """``--include-hidden`` rebuilds through ``build_server``; an unchanged value does not."""
    bridge = ClickMCP(app="mycli", cli=cli, invoke=Recorder())
    built: list[tuple[object, object]] = []
    rebuilt = FakeServer()

    def fake_build(include=None, *, include_hidden=None):
        built.append((include, include_hidden))
        return rebuilt

    bridge.build_server = fake_build
    bridge.run(["--include-hidden"])
    assert built == [(None, True)]
    assert rebuilt.transports == ["stdio"]

    # Explicitly repeating the constructor's value needs no rebuild.
    existing = FakeServer()
    bridge.server = existing
    bridge.run([])
    assert built == [(None, True)]
    assert existing.transports == ["stdio"]

    # A constructor default of True can be turned off on the command line.
    included = ClickMCP(app="mycli", cli=cli, invoke=Recorder(), include_hidden=True)
    included.build_server = fake_build
    included.run(["--no-include-hidden"])
    assert built[-1] == (None, False)


def test_include_hidden_exposes_hidden_tools() -> None:
    """The constructor flag and ``build_server(include_hidden=...)`` both opt in."""

    @click.group()
    def cli() -> None:
        """Root."""

    @cli.command()
    def visible() -> None:
        """Visible."""

    @cli.command(hidden=True)
    def secret() -> None:
        """Secret."""

    default = ClickMCP(app="mycli", cli=cli, invoke=Recorder(), escape_hatches=False)
    assert set(_tools(default.server)) == {"visible"}

    exposed = ClickMCP(app="mycli", cli=cli, invoke=Recorder(), escape_hatches=False, include_hidden=True)
    assert set(_tools(exposed.server)) == {"visible", "secret"}

    rebuilt = default.build_server(include_hidden=True)
    assert set(_tools(rebuilt)) == {"visible", "secret"}


def test_plain_root_command_is_not_called_as_a_loader() -> None:
    """A ``click.Command`` is callable, but it must be stored, not invoked, at construction."""

    @click.command()
    def mycli() -> None:
        """Do it."""

    bridge = ClickMCP(app="mycli", cli=mycli, invoke=Recorder(), escape_hatches=False)
    assert "mycli" in _tools(bridge.server)


def test_run_streamable_http_passes_options(cli: click.Group) -> None:
    """Every HTTP option reaches ``MCPServer.run`` with its transport spelling."""
    bridge = ClickMCP(app="mycli", cli=cli, invoke=Recorder())
    server = FakeServer()
    bridge.server = server

    bridge.run(
        [
            "--transport",
            "streamable-http",
            "--host",
            "0.0.0.0",
            "--port",
            "9000",
            "--path",
            "rpc",
            "--stateless",
            "--json-response",
            "--allow-host",
            "example.com",
            "--allow-host",
            "10.0.0.5:9000",
        ]
    )

    assert server.transports == ["streamable-http"]
    options = server.options[0]
    assert options["host"] == "0.0.0.0"
    assert options["port"] == 9000
    assert options["streamable_http_path"] == "/rpc"
    assert options["stateless_http"] is True
    assert options["json_response"] is True
    security = options["transport_security"]
    assert security.enable_dns_rebinding_protection is True
    assert security.allowed_hosts == [
        "127.0.0.1:*",
        "localhost:*",
        "[::1]:*",
        "example.com",
        "example.com:*",
        "10.0.0.5:9000",
    ]


def test_run_uses_constructor_transport_defaults(cli: click.Group) -> None:
    """A console script can bake in HTTP settings; an empty argv keeps them."""
    bridge = ClickMCP(
        app="mycli",
        cli=cli,
        invoke=Recorder(),
        transport="streamable-http",
        host="127.0.0.1",
        port=9123,
        path="rpc",
        stateless=True,
        json_response=True,
    )
    server = FakeServer()
    bridge.server = server

    bridge.run([])

    assert server.transports == ["streamable-http"]
    options = server.options[0]
    assert options["host"] == "127.0.0.1"
    assert options["port"] == 9123
    assert options["streamable_http_path"] == "/rpc"
    assert options["stateless_http"] is True
    assert options["json_response"] is True
    # A loopback bind keeps the SDK's own allowlist.
    assert options["transport_security"] is None


def test_run_flags_override_constructor_transport_defaults(cli: click.Group) -> None:
    """Command-line flags win, and ``--no-*`` turns a baked-in default off."""
    bridge = ClickMCP(
        app="mycli",
        cli=cli,
        invoke=Recorder(),
        transport="streamable-http",
        stateless=True,
        json_response=True,
    )
    server = FakeServer()
    bridge.server = server

    bridge.run(["--no-stateless", "--no-json-response", "--port", "7777"])

    options = server.options[0]
    assert options["port"] == 7777
    assert options["stateless_http"] is False
    assert options["json_response"] is False

    stdio = FakeServer()
    bridge.server = stdio
    bridge.run(["--transport", "stdio"])
    assert stdio.transports == ["stdio"]
    assert stdio.options == [{}]


def test_non_loopback_bind_requires_allow_host(cli: click.Group, capsys) -> None:
    """An open bind without an allowlist is refused before the server runs."""
    bridge = ClickMCP(app="mycli", cli=cli, invoke=Recorder())
    server = FakeServer()
    bridge.server = server

    with pytest.raises(SystemExit) as excinfo:
        bridge.run(["--transport", "streamable-http", "--host", "0.0.0.0"])

    assert excinfo.value.code == 2
    assert "refusing to bind 0.0.0.0" in capsys.readouterr().err
    assert server.transports == []


def test_transport_security_settings() -> None:
    """Loopback keeps SDK defaults; anything else needs an explicit allowlist."""
    assert _transport_security("127.0.0.1", None) is None
    assert _transport_security("localhost", None) is None
    assert _transport_security("::1", None) is None

    with pytest.raises(ValueError, match="refusing to bind 0.0.0.0"):
        _transport_security("0.0.0.0", None)
    with pytest.raises(ValueError, match="cannot be empty"):
        _transport_security("0.0.0.0", ["  "])

    settings = _transport_security("0.0.0.0", ["example.com", "example.com:7000", "localhost"])
    assert settings is not None
    assert settings.enable_dns_rebinding_protection is True
    assert settings.allowed_hosts == [
        "127.0.0.1:*",
        "localhost:*",
        "[::1]:*",
        "example.com",
        "example.com:*",
        "example.com:7000",
        "localhost",
    ]


def test_unknown_transport_is_rejected_at_construction(cli: click.Group) -> None:
    """Only the transports this bridge serves are accepted."""
    with pytest.raises(ValueError, match="transport must be one of"):
        ClickMCP(app="mycli", cli=cli, invoke=Recorder(), transport="sse")


def test_build_server_include_narrows_tools(cli: click.Group) -> None:
    """``build_server(include=...)`` overrides the constructor's include."""
    bridge = ClickMCP(app="mycli", cli=cli, invoke=Recorder())
    assert set(_tools(bridge.build_server())) == {
        "admin_secret",
        "greet",
        "mycli_help",
        "mycli_run",
    }

    narrowed = bridge.build_server(include=(("admin",),))
    assert set(_tools(narrowed)) == {"admin_secret", "mycli_help", "mycli_run"}

    constructor_narrowed = ClickMCP(app="mycli", cli=cli, include=(("greet",),), invoke=Recorder())
    assert set(_tools(constructor_narrowed.server)) == {"greet", "mycli_help", "mycli_run"}


def test_custom_invoke_is_shared_by_tools_and_hatches(cli: click.Group) -> None:
    """The injected runner serves generated tools, help, and run alike."""
    recorder = Recorder(stdout="result")
    bridge = ClickMCP(app="mycli", cli=cli, invoke=recorder)
    tools = _tools(bridge.server)

    assert tools["greet"].fn(name="n") == "result"
    assert tools["mycli_run"].fn(args="greet n") == "result"
    assert tools["mycli_help"].fn(path="admin") == "result"

    assert recorder.calls == [["greet", "--", "n"], ["greet", "n"], ["admin", "--help"]]


def test_escape_hatch_errors_are_tool_errors(cli: click.Group) -> None:
    """Non-zero exits from either entry point reach the client as ToolError."""
    recorder = Recorder(returncode=1, stdout="", stderr="bad\n")
    bridge = ClickMCP(app="mycli", cli=cli, invoke=recorder)
    tools = _tools(bridge.server)

    with pytest.raises(ToolError, match="exited with code 1"):
        tools["mycli_help"].fn(path="admin")
    with pytest.raises(ToolError, match="exited with code 1"):
        tools["mycli_run"].fn(args="admin secret")


def test_unmatched_quote_in_run_is_a_tool_error(cli: click.Group) -> None:
    """A shlex failure is reported as ToolError with the original text."""
    bridge = ClickMCP(app="mycli", cli=cli, invoke=Recorder())
    run_tool = _tools(bridge.server)["mycli_run"]

    with pytest.raises(ToolError) as excinfo:
        run_tool.fn(args="greet 'oops")

    message = str(excinfo.value)
    assert "No closing quotation" in message
    assert "ValueError" in message


def test_unmatched_quote_in_help_is_a_tool_error(cli: click.Group) -> None:
    """The help escape hatch converts a shlex failure too."""
    bridge = ClickMCP(app="mycli", cli=cli, invoke=Recorder())
    help_tool = _tools(bridge.server)["mycli_help"]

    with pytest.raises(ToolError) as excinfo:
        help_tool.fn(path="'")

    message = str(excinfo.value)
    assert "No closing quotation" in message
    assert "ValueError" in message


def test_invoke_replaces_undecodable_output() -> None:
    """Invalid bytes from a non-Python CLI are replaced, not raised as a decode error."""
    bridge = ClickMCP(
        app="mycli",
        cli=None,
        launcher=[sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'\\xff')"],
    )

    proc = bridge._invoke([])

    assert proc.returncode == 0
    assert "�" in proc.stdout


def test_callable_cli_is_resolved_once(cli: click.Group) -> None:
    """A loader is called exactly once during construction."""
    calls: list[int] = []

    def load() -> click.Group:
        calls.append(1)
        return cli

    bridge = ClickMCP(app="mycli", cli=load, invoke=Recorder())
    assert calls == [1]
    assert "greet" in _tools(bridge.server)


def test_failed_cli_loader_serves_escape_hatches(caplog: pytest.LogCaptureFixture) -> None:
    """A loader that raises costs the typed tools, not the server."""

    def load() -> click.Group:
        raise RuntimeError("extension blew up")

    with caplog.at_level(logging.WARNING, logger="click2mcp.server"):
        bridge = ClickMCP(app="mycli", cli=load, invoke=Recorder())

    assert set(_tools(bridge.server)) == {"mycli_help", "mycli_run"}
    assert any("could not load the CLI" in record.message for record in caplog.records)


def test_empty_tool_prefix_keeps_escape_hatches_prefixed(cli: click.Group) -> None:
    """``tool_prefix=""`` drops the prefix from typed tools but not from help/run."""
    bridge = ClickMCP(app="mycli", cli=cli, invoke=Recorder(), tool_prefix="")
    assert set(_tools(bridge.server)) == {"admin_secret", "greet", "mycli_help", "mycli_run"}


def test_instructions_use_the_resolved_prefix(cli: click.Group) -> None:
    """The default instructions name tools the server actually exposes."""
    default = ClickMCP(app="mycli", cli=cli, invoke=Recorder())
    assert "`browse_following_users`" in default.server.instructions
    assert "mycli_browse_following_users" not in default.server.instructions
    # The escape hatches keep their app prefix even with no typed-tool prefix.
    assert "`mycli_help(path)`" in default.server.instructions
    assert "`mycli_run(args)`" in default.server.instructions

    legacy = ClickMCP(app="mycli", cli=cli, invoke=Recorder(), tool_prefix=None)
    assert "`mycli_browse_following_users`" in legacy.server.instructions

    custom = ClickMCP(app="mycli", cli=cli, invoke=Recorder(), tool_prefix="auto")
    assert "`auto_browse_following_users`" in custom.server.instructions


def test_invalid_tool_prefix_raises_from_constructor(cli: click.Group) -> None:
    """A bad prefix is a construction-time ``ValueError``, not a silent fallback."""
    with pytest.raises(ValueError, match="2fa"):
        ClickMCP(app="mycli", cli=cli, invoke=Recorder(), tool_prefix="2fa")
