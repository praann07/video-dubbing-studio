"""Core pipeline — orchestrates download → transcribe → translate → speak → assemble → render."""

import asyncio
import hashlib
import logging
import shutil
import time
from pathlib import Path

import torch
from rich.table import Table

from youtube_auto_dub import events, report
from youtube_auto_dub.audio_processing import (
    align_segments,
    build_align_info,
    finalize_audio,
    group_segments,
    overlay_dub,
    probe_duration,
    render_video,
    write_srt,
)
from youtube_auto_dub.console_ui import console
from youtube_auto_dub.downloader import download_project
from youtube_auto_dub.settings import (
    AUDIO_DEFAULT_AMBIENT_GAIN,
    DEFAULT_TTS_ENGINE,
    OUTPUT_DIR,
    TEMP_DIR,
    TTS_CONCURRENCY,
    VOICE_MIN_FILE_SIZE,
    WHISPER_DEFAULT_MODEL,
    SubtitleSegment,
)
from youtube_auto_dub.speech_synthesis import (
    auto_clone_voice,
    pick_voice,
    resolve_persona,
    speak_edge,
    speak_qwen,
    tts_cache_key,
)
from youtube_auto_dub.subtitles import read_srt
from youtube_auto_dub.transcription import build_hint, transcribe
from youtube_auto_dub.translator import GoogleTranslator

log = logging.getLogger(__name__)


async def run(args) -> None:
    base_lang = args.lang
    sub_lang = args.lang_sub or base_lang
    dub_lang = args.lang_dub or base_lang
    # Confine output to OUTPUT_DIR: reject any --output-dir that escapes it (CWE-22)
    if getattr(args, "output_dir", None):
        out_root = Path(args.output_dir).resolve()
        if not out_root.is_relative_to(OUTPUT_DIR):
            raise ValueError(f"--output-dir must be inside {OUTPUT_DIR} (got {out_root})")
    else:
        out_root = OUTPUT_DIR
    out_root.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    qwen_device = "cpu" if device == "cpu" else f"{device}:0"
    source_lang = getattr(args, "lang_src", None) or None
    model_name = args.whisper_model or WHISPER_DEFAULT_MODEL

    tts_engine = getattr(args, "tts_engine", DEFAULT_TTS_ENGINE)
    use_tempo = not getattr(args, "no_tempo", False)
    keep_bg = getattr(args, "preserve_bg", False)
    do_clone = getattr(args, "auto_clone", False)
    persona = getattr(args, "voice_theme", None)
    no_diarize = getattr(args, "no_diarize", False)
    n_speakers = getattr(args, "n_speakers", None)
    show_speaker_srt = not no_diarize  # show [Speaker N] in SRT when diarization is on

    # ── UI ────────────────────────────────────────────────────────────
    console.header("YouTube Auto Dub")
    console.header("Configuration", center=False)
    t = Table(show_header=False, box=None, padding=(0, 2))
    t.add_row("URL", f"[#e5e7eb]{args.url}[/#e5e7eb]")
    t.add_row("Mode", f"[#e5e7eb]{args.mode.upper()}[/#e5e7eb]")
    if args.mode in ("sub", "both"):
        t.add_row("Subs", f"[#e5e7eb]{sub_lang.upper()}[/#e5e7eb]")
    if args.mode in ("dub", "both"):
        t.add_row("Dub", f"[#e5e7eb]{dub_lang.upper()}[/#e5e7eb]")
        t.add_row("Gender", f"[#e5e7eb]{args.gender.title()}[/#e5e7eb]")
    t.add_row("ASR", f"[#e5e7eb]{model_name.upper()} ({device.upper()})[/#e5e7eb]")
    t.add_row("TTS", f"[#e5e7eb]{tts_engine.upper()}[/#e5e7eb]")
    if persona:
        t.add_row("Persona", f"[#e5e7eb]{persona}[/#e5e7eb]")
    if do_clone:
        t.add_row("Clone", "[#e5e7eb]ON[/#e5e7eb]")
    if keep_bg:
        t.add_row("Ambient", "[#e5e7eb]ON[/#e5e7eb]")
    if not no_diarize:
        t.add_row("Diarize", f"[#e5e7eb]ON (max {n_speakers or 'auto'} speakers)[/#e5e7eb]")
    console.print(t)
    console.print()

    stages = []
    with console.status("Processing..."):
        # ── 1. Download ──────────────────────────────────────────────
        console.info("Downloading media")
        t0 = time.perf_counter()
        events.emit("download", "start")
        project = download_project(args.url, args.browser)
        run_ts = int(time.time())
        events.init(project.video_id, run_ts)
        # Re-emit download done now that the sink is open
        events.emit("download", "done", detail=project.video_id)
        dt = time.perf_counter() - t0
        stages.append(("Download", dt))
        events.emit("download", "done", detail=f"{dt:.1f}s")

        # Per-run temp dir: concurrent runs for different videos can't collide
        run_tmp = TEMP_DIR / project.video_id
        run_tmp.mkdir(parents=True, exist_ok=True)

        # ── 2. Transcribe ────────────────────────────────────────────
        console.info(f"Transcribing ({model_name})")
        t0 = time.perf_counter()
        events.emit("transcribe", "start", detail=model_name)

        seg_cache_key = f"segments_{model_name}"
        cached = project.load_cache(seg_cache_key)
        if cached:
            console.step("Using cached transcription")
            project.segments = [
                SubtitleSegment(start=s["start"], end=s["end"], source_text=s["source_text"], index=i) for i, s in enumerate(cached)
            ]
            lang_detected = cached[0].get("lang")
        else:
            hint = build_hint(project.metadata)
            if hint:
                console.step("Prompting with video metadata")

            raw, lang_detected = transcribe(
                project.audio_path,
                model_name=model_name,
                device=device,
                language=source_lang,
                hint=hint,
                use_vad=not getattr(args, "no_vad", False),
            )
            console.success(f"Detected: {lang_detected}")

            console.info("Grouping segments")
            project.segments = group_segments(raw)

            cache_data = [
                {"index": i, "start": s.start, "end": s.end, "source_text": s.source_text, "lang": lang_detected}
                for i, s in enumerate(project.segments)
            ]
            project.save_cache(seg_cache_key, cache_data)

        texts = [seg.source_text for seg in project.segments]
        dt = time.perf_counter() - t0
        stages.append(("Transcribe", dt))
        events.emit("transcribe", "done", detail=f"{len(texts)} segments, lang={lang_detected}", progress_pct=100)

        # ── 2b. Diarize ──────────────────────────────────────────────
        n_detected_speakers = 1
        if not no_diarize and args.mode in ("dub", "both"):
            console.info("Diarizing speakers")
            t0 = time.perf_counter()
            events.emit("diarize", "start")
            try:
                from youtube_auto_dub.speakers import diarize
                diarize(project.segments, project.audio_path, n_speakers=n_speakers)
                n_detected_speakers = len({s.speaker for s in project.segments if s.speaker is not None})
                console.success(f"Detected {n_detected_speakers} speaker(s)")
                events.emit("diarize", "done", detail=f"{n_detected_speakers} speakers", n_speakers=n_detected_speakers)
            except ImportError:
                console.warning("resemblyzer not installed — skipping diarization (pip install resemblyzer)")
                events.emit("diarize", "error", detail="resemblyzer not installed", recoverable=True)
                no_diarize = True
            dt = time.perf_counter() - t0
            stages.append(("Diarize", dt))

        # ── 3. Translate ─────────────────────────────────────────────
        console.info("Translating")
        t0 = time.perf_counter()
        events.emit("translate", "start")

        async def translate_cached(target: str) -> list:
            """Reuse cached output: reruns must not re-translate the video."""
            src_hash = hashlib.sha256("|".join(texts).encode("utf-8")).hexdigest()[:8]
            key = f"trans_{model_name}_{lang_detected}_{src_hash}_{target}"
            hit = project.load_cache(key)
            if isinstance(hit, list) and len(hit) == len(texts):
                console.step(f"Using cached translation -> {target.upper()}")
                return hit
            console.step(f"Translating {len(texts)} segs -> {target.upper()}")
            xl = GoogleTranslator()
            try:
                out = await xl.translate_batch(texts, source=source_lang or lang_detected or "auto", target=target)
            finally:
                await xl.close()
            project.save_cache(key, out)
            return out

        sub_out = dub_out = texts
        sub_same = bool(lang_detected) and lang_detected == sub_lang
        dub_same = bool(lang_detected) and lang_detected == dub_lang
        dub_reuses_sub = args.mode == "both" and dub_lang == sub_lang

        need_sub = args.mode in ("sub", "both") and not sub_same
        need_dub = args.mode in ("dub", "both") and not dub_reuses_sub and not dub_same

        if need_sub and need_dub:
            sub_out, dub_out = await asyncio.gather(translate_cached(sub_lang), translate_cached(dub_lang))
        elif need_sub:
            sub_out = await translate_cached(sub_lang)
        elif need_dub:
            dub_out = await translate_cached(dub_lang)

        if args.mode in ("sub", "both"):
            if sub_same:
                console.step(f"Source == target ({sub_lang}), skipping")
            for i, seg in enumerate(project.segments):
                seg.translated_text_sub = sub_out[i].strip() or seg.source_text

        if args.mode in ("dub", "both"):
            if dub_reuses_sub:
                console.step("Reusing subtitle translation for dubbing")
                dub_out = sub_out
            elif dub_same:
                console.step(f"Source == target ({dub_lang}), skipping")
            for i, seg in enumerate(project.segments):
                seg.translated_text_dub = dub_out[i].strip() or seg.source_text

        console.success("Translation done")
        dt = time.perf_counter() - t0
        stages.append(("Translate", dt))
        events.emit("translate", "done", detail=f"{dt:.1f}s", progress_pct=100)

        # ── 4. Speech synthesis ───────────────────────────────────────
        if args.mode in ("dub", "both"):
            console.info(f"Synthesizing ({tts_engine})")
            t0 = time.perf_counter()
            events.emit("synthesize", "start", detail=tts_engine)

            # Resolve voice source
            sample = ref_txt = None

            if tts_engine == "qwen" and do_clone:
                srt_path = run_tmp / "ref.srt"
                write_srt(project.segments, srt_path)
                entries = read_srt(str(srt_path))
                sample = auto_clone_voice(project.audio_path, entries, project.project_dir / "clone")

            if tts_engine == "qwen" and persona and not sample:
                sample, ref_txt = resolve_persona(persona, dub_lang, device=qwen_device)
                console.step(f"Persona: {persona}")

            # Build per-speaker voice map (or single voice when no diarization)
            if not no_diarize and tts_engine != "qwen":
                from youtube_auto_dub.speakers import speaker_voices as _sv
                spk_voice_map = _sv(project.segments, dub_lang, args.gender)
                console.step(f"Speaker voices: {spk_voice_map}")
            else:
                base_voice = pick_voice(dub_lang, args.gender) if tts_engine != "qwen" else None
                spk_voice_map = {}

            sem = asyncio.Semaphore(TTS_CONCURRENCY)
            tts_cache_dir = project.project_dir / "tts"
            tts_cache_dir.mkdir(parents=True, exist_ok=True)
            n_total = len(project.segments)

            async def synth(i: int, seg: SubtitleSegment) -> None:
                # Pick voice: per-speaker if diarized, else single voice
                if spk_voice_map and seg.speaker is not None:
                    voice = spk_voice_map.get(seg.speaker, list(spk_voice_map.values())[0])
                else:
                    voice = base_voice

                seg.tts_audio_path = tts_cache_dir / tts_cache_key(
                    tts_engine, voice or "", str(sample or ""), seg.translated_text_dub
                )
                if seg.tts_audio_path.exists() and seg.tts_audio_path.stat().st_size >= VOICE_MIN_FILE_SIZE:
                    console.step(f"TTS cache hit seg {i}")
                    events.emit("synthesize", "progress", detail=f"seg {i} cached",
                                progress_pct=round((i + 1) / n_total * 100, 1),
                                segment=i, speaker=seg.speaker)
                    return
                dest = run_tmp / f"tts_{i}.wav"
                async with sem:
                    if tts_engine == "qwen":
                        await speak_qwen(
                            seg.translated_text_dub,
                            dest,
                            voice_sample=Path(sample) if sample else None,
                            ref_text=ref_txt,
                            language=dub_lang,
                            device=qwen_device,
                        )
                    else:
                        await speak_edge(seg.translated_text_dub, voice, dest)
                shutil.move(str(dest), str(seg.tts_audio_path))
                events.emit("synthesize", "progress", detail=f"seg {i} done",
                            progress_pct=round((i + 1) / n_total * 100, 1),
                            segment=i, speaker=seg.speaker)

            results = await asyncio.gather(
                *[synth(i, seg) for i, seg in enumerate(project.segments)],
                return_exceptions=True,
            )
            for i, seg in enumerate(project.segments):
                if isinstance(results[i], BaseException):
                    seg.tts_audio_path = None
            n_failed = sum(1 for r in results if isinstance(r, BaseException))
            if n_failed:
                console.warning(f"{n_failed} segment(s) failed TTS and were skipped")
            dt = time.perf_counter() - t0
            stages.append(("Synthesize", dt))
            events.emit("synthesize", "done", detail=f"{n_total - n_failed}/{n_total} segments", progress_pct=100)

            # ── 5. Assemble & finalise ────────────────────────────────
            project.dub_audio_path = run_tmp / "dub_final.wav"
            t0 = time.perf_counter()
            events.emit("assemble", "start")

            if use_tempo:
                src_dur = (
                    float(project.metadata.duration)
                    if project.metadata and project.metadata.duration
                    else probe_duration(project.video_path)
                )
                raw_mix = run_tmp / "dub_raw.wav"
                align_segments(build_align_info(project.segments), src_dur, raw_mix)
                finalize_audio(
                    raw_mix,
                    project.audio_path,
                    project.dub_audio_path,
                    match_loudness=True,
                    mix_ambient=keep_bg,
                    ambient_gain=AUDIO_DEFAULT_AMBIENT_GAIN if keep_bg else 0.0,
                )
            else:
                overlay_dub(project.audio_path, project.segments, project.dub_audio_path)

            console.success("Dubbing complete")
            dt = time.perf_counter() - t0
            stages.append(("Assemble", dt))
            events.emit("assemble", "done", detail=f"{dt:.1f}s")

        # ── 6. Subtitles ──────────────────────────────────────────────
        if args.mode in ("sub", "both"):
            console.info("Writing subtitles")
            t0 = time.perf_counter()
            events.emit("subtitles", "start")
            project.subtitle_path = run_tmp / "subtitles.srt"
            write_srt(project.segments, project.subtitle_path, show_speaker=show_speaker_srt)
            console.success("Subtitles saved")
            dt = time.perf_counter() - t0
            stages.append(("Subtitles", dt))
            events.emit("subtitles", "done")

        # ── 7. Render ─────────────────────────────────────────────────
        console.info("Rendering video")
        t0 = time.perf_counter()
        events.emit("render", "start")
        info = f"L-{base_lang}"
        if args.lang_sub:
            info += f"_S-{sub_lang}"
        if args.lang_dub:
            info += f"_D-{dub_lang}"
        out = out_root / f"Output_{args.mode}_{info}_{project.video_id}.mp4"

        render_video(
            video_path=project.video_path,
            subtitle_path=project.subtitle_path if args.mode in ("sub", "both") else None,
            dub_audio_path=project.dub_audio_path if args.mode in ("dub", "both") else None,
            output_path=out,
        )
        console.success("Video rendered")
        dt = time.perf_counter() - t0
        stages.append(("Render", dt))
        events.emit("render", "done", detail=str(out.name), output=str(out.resolve()))

    console.print()
    if stages:
        t = Table(show_header=False, box=None, padding=(0, 2))
        for name, dt in stages:
            t.add_row(name, f"[#e5e7eb]{dt:.1f}s[/#e5e7eb]")
        t.add_row("[bold]TOTAL[/bold]", f"[bold #38bdf8]{sum(d for _, d in stages):.1f}s[/bold #38bdf8]")
        console.print(t)
    console.print(f"[bold #38bdf8]Output: {out.resolve()}[/bold #38bdf8]")

    # ── Report ────────────────────────────────────────────────────────
    report.write(
        video_id=project.video_id,
        url=args.url,
        mode=args.mode,
        sub_lang=sub_lang,
        dub_lang=dub_lang,
        source_lang=source_lang,
        stages=stages,
        n_segments=len(project.segments),
        n_speakers=n_detected_speakers,
        output_path=out,
        run_id=events.current_run_id() or project.video_id,
    )
