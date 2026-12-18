"""Tests for zero-dependency MCP JSON-RPC 2.0 stdio server."""

import json

import pytest

import youtube_auto_dub.mcp_server as mcp


@pytest.mark.asyncio
async def test_mcp_initialize_and_tools_list():
    init_res = await mcp.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_res["id"] == 1
    assert init_res["result"]["serverInfo"]["name"] == "youtube-auto-dub"

    list_res = await mcp.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = {t["name"] for t in list_res["result"]["tools"]}
    assert {"check_environment", "list_runs", "get_run_report", "dub_video", "rewrite_segment"} <= names


@pytest.mark.asyncio
async def test_mcp_call_check_environment_and_list_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(mcp, "is_cuda_usable", lambda: (True, "RTX 5060 (sm_120)"))
    monkeypatch.setattr(mcp, "lip_sync_status", lambda: {"available": True, "engine": "wav2lip", "detail": "ready"})
    monkeypatch.setattr(mcp, "REPORTS_DIR", tmp_path)
    (tmp_path / "abc.json").write_text(json.dumps({"video_id": "abc", "total_s": 5.2}), encoding="utf-8")

    env_res = await mcp.handle_request(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "check_environment", "arguments": {}}}
    )
    payload = json.loads(env_res["result"]["content"][0]["text"])
    assert payload["gpu"]["usable"] is True
    assert payload["lipsync"]["engine"] == "wav2lip"

    runs_res = await mcp.handle_request(
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "list_runs", "arguments": {}}}
    )
    runs = json.loads(runs_res["result"]["content"][0]["text"])
    assert len(runs) == 1 and runs[0]["video_id"] == "abc"


@pytest.mark.asyncio
async def test_mcp_call_unknown_tool_returns_error():
    res = await mcp.handle_request(
        {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "nope", "arguments": {}}}
    )
    assert res["error"]["code"] == -32601
