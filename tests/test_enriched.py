"""Tests for the opt-in enriched result hook (images, audio, ...)."""

from __future__ import annotations

import asyncio
import json
import subprocess

import click
import pytest
from mcp.server.mcpserver.tools import Tool
from mcp.types import CallToolResult, ImageContent, TextContent

from click2mcp import ClickMCP, EnrichedResult
from click2mcp._output import Output, apply_result_hook

#: A stand-in image payload; it must never reach the text or structured content.
BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="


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


def _tools(server) -> dict[str, Tool]:
    """Map tool names to tools for a built server.

    :param server: the ``MCPServer``.
    :returns: tool name -> tool.
    """
    return {tool.name: tool for tool in server._tool_manager.list_tools()}


def _image(data: str = BASE64) -> ImageContent:
    """Build the image block an enriching hook returns.

    :param data: base64-encoded image bytes.
    :returns: the image content block.
    """
    return ImageContent(type="image", data=data, mime_type="image/png")


def _compact(value: object) -> str:
    """Serialize a value the way :func:`apply_result_hook` does.

    :param value: any JSON-serializable value.
    :returns: compact JSON text.
    """
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


@pytest.fixture
def cli() -> click.Group:
    """A CLI with one command that prints JSON.

    :returns: the root group.
    """
    output = {"name": "pic", "image": BASE64}

    @click.group()
    def cli() -> None:
        """Fixture root."""

    @cli.command()
    @click.argument("name")
    @click.option("--width", type=int)
    def render(name, width) -> None:
        """Render an image."""
        click.echo(json.dumps(output))

    return cli


def test_typed_tool_enriches_result_with_image(cli: click.Group) -> None:
    """An EnrichedResult becomes a text block, the image, and the wrapped schema value."""
    recorder = Recorder(stdout=json.dumps({"name": "pic", "image": BASE64}))
    seen: list[list[str]] = []

    def hook(tokens: list[str], output: Output) -> EnrichedResult:
        seen.append(list(tokens))
        assert isinstance(output, dict)
        cleaned = {"name": output["name"]}
        return EnrichedResult(value=cleaned, content=(_image(),))

    bridge = ClickMCP(app="mycli", cli=cli, invoke=recorder, result_hook=hook)
    tool = _tools(bridge.server)["render"]
    # The output schema is unchanged: the extra blocks live beside it, not inside.
    schema = tool.output_schema
    assert schema is not None
    assert "result" in schema["properties"]

    result = asyncio.run(bridge.server.call_tool("render", {"name": "pic", "width": 640}))

    assert isinstance(result, CallToolResult)
    assert [block.type for block in result.content] == ["text", "image"]
    assert isinstance(result.content[0], TextContent)
    assert result.content[0].text == _compact({"name": "pic"})
    assert isinstance(result.content[1], ImageContent)
    assert result.content[1].data == BASE64
    assert result.structured_content == {"result": {"name": "pic"}}
    # The base64 payload is stripped from value, so it never enters the text.
    assert BASE64 not in result.content[0].text
    # The hook sees the full argv: command path, options, and positionals.
    assert seen == [["render", "--width=640", "--", "pic"]]


def test_plain_hook_output_keeps_old_behavior(cli: click.Group) -> None:
    """A hook returning an ordinary Output adds no content block."""
    output = {"name": "pic", "image": BASE64}
    recorder = Recorder(stdout=json.dumps(output))

    def hook(tokens: list[str], value: Output) -> Output:
        return value

    bridge = ClickMCP(app="mycli", cli=cli, invoke=recorder, result_hook=hook)
    result = asyncio.run(bridge.server.call_tool("render", {"name": "pic"}))

    assert isinstance(result, CallToolResult)
    assert [block.type for block in result.content] == ["text"]
    assert result.structured_content == {"result": output}


def test_replaced_output_is_used_for_text_and_structured_content(cli: click.Group) -> None:
    """A replacement value feeds both the text block and structured_content."""
    output = {"name": "pic", "image": BASE64}
    recorder = Recorder(stdout=json.dumps(output))
    replacement = {"wrapped": output}

    def hook(tokens: list[str], value: Output) -> Output:
        return replacement

    bridge = ClickMCP(app="mycli", cli=cli, invoke=recorder, result_hook=hook)
    result = asyncio.run(bridge.server.call_tool("render", {"name": "pic"}))

    assert isinstance(result, CallToolResult)
    assert result.structured_content == {"result": replacement}
    text_block = result.content[0]
    assert isinstance(text_block, TextContent)
    # The SDK owns the text block for a plain (non-enriched) return value; what
    # matters is that it carries the replacement the hook produced.
    assert json.loads(text_block.text) == replacement
    assert [block.type for block in result.content] == ["text"]


def test_enriched_string_value_is_the_text_block() -> None:
    """A string value is used verbatim rather than JSON-encoded."""
    result = apply_result_hook(
        lambda tokens, output: EnrichedResult(value="plain text", content=(_image(),)),
        [],
        "ignored",
    )

    assert isinstance(result, CallToolResult)
    assert isinstance(result.content[0], TextContent)
    assert result.content[0].text == "plain text"
    assert result.structured_content == {"result": "plain text"}


def test_run_escape_hatch_runs_the_hook(cli: click.Group) -> None:
    """``{app}_run`` passes the parsed command line through the hook too."""
    recorder = Recorder(stdout=json.dumps({"name": "pic", "image": BASE64}))
    seen: list[list[str]] = []

    def hook(tokens: list[str], output: Output) -> EnrichedResult:
        seen.append(list(tokens))
        return EnrichedResult(value={"name": "pic"}, content=(_image(),))

    bridge = ClickMCP(app="mycli", cli=cli, invoke=recorder, result_hook=hook)
    run_tool = _tools(bridge.server)["mycli_run"]

    result = run_tool.fn(args="render --width=640 pic")

    assert isinstance(result, CallToolResult)
    assert [block.type for block in result.content] == ["text", "image"]
    assert result.structured_content == {"result": {"name": "pic"}}
    # The hook receives the full argv, not the raw ``args`` string.
    assert seen == [["render", "--width=640", "pic"]]


def test_help_escape_hatch_skips_the_hook(cli: click.Group) -> None:
    """``{app}_help`` returns its text directly and never consults the hook."""
    recorder = Recorder(stdout="help text")
    calls: list[list[str]] = []

    def hook(tokens: list[str], output: Output) -> EnrichedResult:
        calls.append(list(tokens))
        return EnrichedResult(value=output, content=(_image(),))

    bridge = ClickMCP(app="mycli", cli=cli, invoke=recorder, result_hook=hook)
    help_tool = _tools(bridge.server)["mycli_help"]

    assert help_tool.fn(path="render") == "help text"
    assert calls == []


def test_no_hook_leaves_existing_behavior_unchanged(cli: click.Group) -> None:
    """Without a hook the tool returns the shaped output, as before."""
    output = {"name": "pic", "image": BASE64}
    recorder = Recorder(stdout=json.dumps(output))
    bridge = ClickMCP(app="mycli", cli=cli, invoke=recorder)
    tool = _tools(bridge.server)["render"]

    # The generated function itself still returns a plain Output value.
    assert tool.fn(name="pic") == output

    result = asyncio.run(bridge.server.call_tool("render", {"name": "pic"}))
    assert isinstance(result, CallToolResult)
    assert [block.type for block in result.content] == ["text"]
    assert result.structured_content == {"result": output}
