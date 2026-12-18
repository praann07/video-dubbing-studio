"""Submission report — writes reports/<video_id>.json and .md after each run."""

import json
import time
from pathlib import Path
from typing import Optional

from youtube_auto_dub.settings import REPORTS_DIR


def write(
    *,
    video_id: str,
    url: str,
    mode: str,
    sub_lang: str,
    dub_lang: str,
    source_lang: Optional[str],
    stages: list[tuple[str, float]],
    n_segments: int,
    n_speakers: int,
    output_path: Path,
    run_id: str,
    critic_stats: Optional[dict] = None,
) -> Path:
    """Write reports/<video_id>.json and .md. Returns the JSON path."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    total_s = sum(d for _, d in stages)
    stage_dict = {name.lower(): round(dt, 2) for name, dt in stages}

    data = {
        "run_id": run_id,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "url": url,
        "video_id": video_id,
        "mode": mode,
        "langs": {"sub": sub_lang, "dub": dub_lang, "source": source_lang or "auto"},
        "stages": stage_dict,
        "total_s": round(total_s, 2),
        "n_segments": n_segments,
        "n_speakers": n_speakers,
        "output": str(output_path.resolve()),
    }
    if critic_stats is not None:
        data["critic"] = critic_stats

    json_path = REPORTS_DIR / f"{video_id}.json"
    json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        f"# Run Report — `{video_id}`",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| URL | {url} |",
        f"| Mode | {mode} |",
        f"| Sub lang | {sub_lang} |",
        f"| Dub lang | {dub_lang} |",
        f"| Source lang | {source_lang or 'auto'} |",
        f"| Segments | {n_segments} |",
        f"| Speakers | {n_speakers} |",
        f"| Output | `{output_path.name}` |",
        "",
        "## Stage timings",
        "",
        "| Stage | Seconds |",
        "|---|---|",
    ]
    for name, dt in stages:
        md_lines.append(f"| {name} | {dt:.1f}s |")
    md_lines += [
        f"| **TOTAL** | **{total_s:.1f}s** |",
    ]
    if critic_stats:
        md_lines += [
            "",
            "## Isochrony Critic",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Outliers (before -> after) | {critic_stats.get('outliers_initial', 0)} -> {critic_stats.get('outliers_final', 0)} |",
            f"| Rewritten / Improved | {critic_stats.get('rewritten', 0)} / {critic_stats.get('improved', 0)} |",
            f"| Mean abs timing error | {critic_stats.get('mean_abs_err_before', 0.0)} -> {critic_stats.get('mean_abs_err_after', 0.0)} |",
        ]
    md_lines += [
        "",
        f"Generated: {data['generated_at']}",
    ]

    md_path = REPORTS_DIR / f"{video_id}.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    return json_path
