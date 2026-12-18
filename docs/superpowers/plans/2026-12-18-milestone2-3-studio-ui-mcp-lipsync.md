# Milestones 2 & 3: Interactive Studio UI, MCP Server, & Isolated Lip-Sync Worker Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn `youtube-auto-dub` into a complete interactive product: persistent studio segment state + FastAPI job launcher & single-segment re-synthesis API, upgraded React Studio UI (URL launcher, preset toggles, live critic-rewrite feed, inline segment editor, A/B compare, system health), a zero-dependency stdio MCP server, and an isolated `.venv-lipsync` worker + setup script for RTX 50-series (`sm_120`) / Wav2Lip / MuseTalk.

**Architecture:**
- `pipeline.py` persists `studio_segments.json`, `dub_final.wav`, and `subtitles.srt` into `.cache/<video_id>/` so the Studio UI can inspect, A/B compare, and re-synthesize individual segments long after `temp/` is cleaned.
- `dashboard/server.py` adds `POST /api/runs`, `GET /api/system`, `GET /api/runs/{video_id}/segments`, and `PATCH /api/runs/{video_id}/segments/{index}` (re-synth 1 segment + re-assemble + re-render).
- `youtube_auto_dub/mcp_server.py` implements an MCP JSON-RPC 2.0 stdio server (`python -m youtube_auto_dub.mcp_server`) exposing `check_environment`, `list_runs`, `get_run_report`, `dub_video`, and `rewrite_segment`.
- `youtube_auto_dub/lip_sync.py` + `scripts/setup_lipsync.py` + `scripts/lipsync_worker.py` isolate conflicting Wav2Lip/MuseTalk dependencies in `.venv-lipsync` and support RTX 5060 `cu128` verification.

**Tech Stack:** FastAPI, Starlette TestClient, React 18 + Vite, JSON-RPC 2.0 stdio MCP, subprocess isolated `.venv-lipsync`, FFmpeg, pytest, ruff.

---

### Task 1: Persist Studio Artifacts & Add Segment Re-Synthesis / Job Runner API (`pipeline.py`, `dashboard/server.py`)

**Files:**
- Modify: `youtube_auto_dub/pipeline.py` (save `studio_segments.json`, `dub_final.wav`, `subtitles.srt` into `project.project_dir`)
- Modify: `dashboard/server.py` (add `/api/system`, `POST /api/runs`, `GET /api/runs/{id}/segments`, `PATCH /api/runs/{id}/segments/{idx}`, safe video-id validation)
- Test: `tests/test_dashboard_api.py`

### Task 2: Upgrade React Studio Frontend & Rebuild `dist/` (`dashboard/frontend/`)

**Files:**
- Modify: `dashboard/frontend/src/App.jsx`
- Modify: `dashboard/frontend/src/components/LiveRun.jsx` (URL launcher, mode/lang/quality/engine/bg-music/lip-sync controls, system GPU/LLM/lip-sync badges, live Critic rewrite cards)
- Modify: `dashboard/frontend/src/components/Compare.jsx` (side-by-side A/B player + inline Segment Editor with per-line save & re-render)
- Modify: `dashboard/frontend/src/components/Report.jsx` (render Isochrony Critic metrics card when present)
- Build: `npm run build` in `dashboard/frontend/`

### Task 3: Zero-Dependency Stdio MCP Server (`youtube_auto_dub/mcp_server.py`)

**Files:**
- Create: `youtube_auto_dub/mcp_server.py`
- Modify: `pyproject.toml` (add `youtube-auto-dub-mcp` script entry point)
- Test: `tests/test_mcp_server.py`

### Task 4: Isolated Lip-Sync Worker & Blackwell `cu128` Setup (`lip_sync.py`, `scripts/setup_lipsync.py`, `scripts/lipsync_worker.py`)

**Files:**
- Modify: `youtube_auto_dub/lip_sync.py` (add `lip_sync_status()`, isolated `.venv-lipsync` worker invocation alongside PATH `musetalk`/`wav2lip`)
- Create: `scripts/lipsync_worker.py` (subprocess entrypoint run inside `.venv-lipsync`)
- Create: `scripts/setup_lipsync.py` (automated installer for `.venv-lipsync` + optional `--upgrade-cu128` helper for RTX 50-series)
- Test: `tests/test_lip_sync.py`

### Task 5: Docs Sync, Full Verification, Commit & Push

**Files:**
- Modify: `PROJECT_OVERVIEW.md`
- Modify: `README.md`
- Verify: `ruff check .`, `pytest tests/ -v`, `npm run build`, push to `origin/feat/mesmerizer-v3`.
