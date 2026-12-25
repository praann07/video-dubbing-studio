"""Core pipeline — orchestrates download → transcribe → translate → speak → assemble → render."""

import asyncio
import hashlib
import logging
import shutil
import time
from pathlib import Path

from rich.table import Table

from youtube_auto_dub import events, report
from youtube_auto_dub.audio_processing import (
    align_segments,
    build_align_info,
    finalize_audio,
    group_segments,
    isolate_stems,
    overlay_dub,
    probe_duration,
    render_video,
    write_srt,
)
from youtube_auto_dub.console_ui import console
from youtube_auto_dub.critic import run_isochrony_critic
from youtube_auto_dub.downloader import download_project
from youtube_auto_dub.llm_client import LLMClient
from youtube_auto_dub.settings import (
    AUDIO_DEFAULT_AMBIENT_GAIN,
    DEFAULT_TTS_ENGINE,
    LLM_DEFAULT_BACKEND,
    OUTPUT_DIR,
    TEMP_DIR,
    TTS_CONCURRENCY,
    VOICE_MIN_FILE_SIZE,
    WHISPER_DEFAULT_MODEL,
    WHISPER_STUDIO_MODEL_CPU,
    WHISPER_STUDIO_MODEL_CUDA,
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
from youtube_auto_dub.vram import gpu_stage, select_device

log = logging.getLogger(__name__)


def _translation_plan(mode: str, lang_detected, sub_lang: str, dub_lang: str) -> dict:
    """Decide which translations are needed and which can be reused.

    Pure logic (no I/O) so the sub/dub reuse rules are unit-testable:
    - source == target for a track → skip that track (text passes through)
    - mode == both and sub_lang == dub_lang → dub reuses the sub translation
    """
    sub_same = bool(lang_detected) and lang_detected == sub_lang
    dub_same = bool(lang_detected) and lang_detected == dub_lang
    dub_reuses_sub = mode == "both" and dub_lang == sub_lang
    need_sub = mode in ("sub", "both") and not sub_same
    need_dub = mode in ("dub", "both") and not dub_reuses_sub and not dub_same
    return {
        "sub_same": sub_same,
        "dub_same": dub_same,
        "dub_reuses_sub": dub_reuses_sub,
        "need_sub": need_sub,
        "need_dub": need_dub,
    }


def _translation_cache_key(model_name: str, lang_detected, texts: list, target: str) -> str:
    """Stable cache key for a translation: model + detected lang + source hash + target."""
    src_hash = hashlib.sha256("|".join(texts).encode("utf-8")).hexdigest()[:8]
    return f"trans_{model_name}_{lang_detected}_{src_hash}_{target}"


async def _transcribe_cached(project, model_name: str, device: str, source_lang, use_vad: bool, audio_path: Path = None):
    """Return (segments, lang_detected), reusing the transcription cache when present."""
    seg_cache_key = f"segments_{model_name}"
    cached = project.load_cache(seg_cache_key)
    if cached:
        console.step("Using cached transcription")
        project.segments = [
            SubtitleSegment(start=s["start"], end=s["end"], source_text=s["source_text"], index=i) for i, s in enumerate(cached)
        ]
        return project.segments, cached[0].get("lang")

    hint = build_hint(project.metadata)
    if hint:
        console.step("Prompting with video metadata")

    raw, lang_detected = transcribe(
        audio_path or project.audio_path,
        model_name=model_name,
        device=device,
        language=source_lang,
        hint=hint,
        use_vad=use_vad,
    )
    console.success(f"Detected: {lang_detected}")

    console.info("Grouping segments")
    project.segments = group_segments(raw)

    cache_data = [
        {"index": i, "start": s.start, "end": s.end, "source_text": s.source_text, "lang": lang_detected}
        for i, s in enumerate(project.segments)
    ]
    project.save_cache(seg_cache_key, cache_data)
    return project.segments, lang_detected


async def _brief_cached(project, llm_client, texts: list, source_lang: str, target: str) -> dict:
    """Return cached or freshly extracted localization brief for (source_lang, target)."""
    key = f"brief_{source_lang or 'auto'}_{target}"
    hit = project.load_cache(key)
    if isinstance(hit, dict):
        return hit
    brief = await llm_client.build_translation_brief(project.metadata, texts, source_lang, target)
    project.save_cache(key, brief)
    return brief


async def _translate_cached(
    project,
    texts: list,
    model_name: str,
    lang_detected,
    source_lang,
    target: str,
    llm_client=None,
    brief_out: dict | None = None,
) -> list:
    """Translate `texts` to `target`, preferring LLM context translation with Google fallback."""
    backend = await llm_client.detect_backend() if llm_client is not None else None
    key_prefix = f"llm_{backend}_" if backend else ""
    key = f"{key_prefix}{_translation_cache_key(model_name, lang_detected, texts, target)}"
    hit = project.load_cache(key)
    if isinstance(hit, list) and len(hit) == len(texts):
        console.step(f"Using cached translation -> {target.upper()}")
        return hit

    if backend and llm_client is not None:
        console.step(f"Translating {len(texts)} segs -> {target.upper()} ({backend})")
        try:
            brief = await _brief_cached(project, llm_client, texts, source_lang or lang_detected or "auto", target)
            if brief_out is not None:
                brief_out.update(brief)
            out = await llm_client.translate_segments(
                project.segments, brief, source_lang or lang_detected or "auto", target
            )
            project.save_cache(key, out)
            return out
        except Exception as exc:
            console.warning(f"LLM translation failed ({exc}); falling back to Google Translate")

    fb_key = _translation_cache_key(model_name, lang_detected, texts, target)
    fb_hit = project.load_cache(fb_key)
    if isinstance(fb_hit, list) and len(fb_hit) == len(texts):
        console.step(f"Using cached translation -> {target.upper()}")
        return fb_hit

    console.step(f"Translating {len(texts)} segs -> {target.upper()}")
    xl = GoogleTranslator()
    try:
        out = await xl.translate_batch(texts, source=source_lang or lang_detected or "auto", target=target)
    finally:
        await xl.close()
    project.save_cache(fb_key, out)
    return out


def apply_quality_preset(args, cuda: bool) -> None:
    """Studio preset: better ASR, keep music, clone when Qwen is on. User --model wins."""
    if getattr(args, "quality", "fast") != "studio":
        return
    if not getattr(args, "whisper_model", None):
        args.whisper_model = WHISPER_STUDIO_MODEL_CUDA if cuda else WHISPER_STUDIO_MODEL_CPU
    args.preserve_bg = True
    if getattr(args, "tts_engine", DEFAULT_TTS_ENGINE) == "qwen":
        args.auto_clone = True


def _resolve_voices(
    no_diarize: bool,
    tts_engine: str,
    segments: list,
    dub_lang: str,
    gender: str,
    speaker_genders: dict | None = None,
):
    """Return (spk_voice_map, base_voice).

    - diarization on + edge → per-speaker map, base_voice None
    - otherwise → single base_voice (edge) or None (qwen handles its own voice)
    """
    if not no_diarize and tts_engine != "qwen":
        from youtube_auto_dub.speakers import speaker_voices as _sv

        spk_voice_map = _sv(segments, dub_lang, gender, speaker_genders=speaker_genders)
        console.step(f"Speaker voices: {spk_voice_map}")
        return spk_voice_map, None
    base_voice = pick_voice(dub_lang, gender) if tts_engine != "qwen" else None
    return {}, base_voice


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
    device = select_device(warn_fn=console.warning)
    apply_quality_preset(args, cuda=device == "cuda")
    qwen_device = "cpu" if device == "cpu" else f"{device}:0"
    source_lang = getattr(args, "lang_src", None) or None
    model_name = args.whisper_model or WHISPER_DEFAULT_MODEL
    quality = getattr(args, "quality", "fast")

    tts_engine = getattr(args, "tts_engine", DEFAULT_TTS_ENGINE)
    use_tempo = not getattr(args, "no_tempo", False)
    keep_bg = getattr(args, "preserve_bg", False)
    do_clone = getattr(args, "auto_clone", False)
    persona = getattr(args, "voice_theme", None)
    no_diarize = getattr(args, "no_diarize", False)
    n_speakers = getattr(args, "n_speakers", None)
    show_speaker_srt = not no_diarize  # show [Speaker N] in SRT when diarization is on
    llm_backend_pref = getattr(args, "llm_backend", LLM_DEFAULT_BACKEND)

    llm_client = LLMClient(llm_backend_pref)
    active_llm = await llm_client.detect_backend()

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
    t.add_row("Quality", f"[#e5e7eb]{quality.upper()}[/#e5e7eb]")
    t.add_row("TTS", f"[#e5e7eb]{tts_engine.upper()}[/#e5e7eb]")
    t.add_row("LLM", f"[#e5e7eb]{(active_llm or 'google fallback').upper()}[/#e5e7eb]")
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
    critic_stats = None
    try:
        with console.status("Processing..."):
            # ── 1. Download ──────────────────────────────────────────
            console.info("Downloading media")
            t0 = time.perf_counter()
            events.emit("download", "start")
            project = download_project(args.url, args.browser)
            run_ts = int(time.time())
            dl_start = time.time() - (time.perf_counter() - t0)
            events.init(project.video_id, run_ts, started=dl_start, url=args.url, dub_lang=dub_lang, sub_lang=sub_lang, mode=args.mode)
            events.emit("download", "start", ts=dl_start)
            events.set_meta(
                video_duration=(
                    float(project.metadata.duration)
                    if project.metadata and project.metadata.duration
                    else probe_duration(project.video_path)
                ),
                title=getattr(project.metadata, "title", None),
            )
            dt = time.perf_counter() - t0
            stages.append(("Download", dt))
            events.emit("download", "done", detail=f"{dt:.1f}s", video_id=project.video_id)

            # Per-run temp dir: concurrent runs for different videos can't collide
            run_tmp = TEMP_DIR / project.video_id
            run_tmp.mkdir(parents=True, exist_ok=True)

            # ── 1b. Pre-ASR Stem Split ───────────────────────────────
            speech_audio_path = project.audio_path
            ambient_path = None
            if keep_bg or quality == "studio":
                console.info("Isolating vocal & ambient stems")
                t0 = time.perf_counter()
                events.emit("stems", "start")
                speech_audio_path, ambient_path = isolate_stems(project.audio_path, project.project_dir, device=device)
                dt = time.perf_counter() - t0
                stages.append(("Stems", dt))
                events.emit("stems", "done", detail=f"{dt:.1f}s")

            # ── 2. Transcribe ────────────────────────────────────────
            console.info(f"Transcribing ({model_name})")
            t0 = time.perf_counter()
            events.emit("transcribe", "start", detail=model_name)

            with gpu_stage("transcribe", device):
                _, lang_detected = await _transcribe_cached(
                    project,
                    model_name,
                    device,
                    source_lang,
                    use_vad=not getattr(args, "no_vad", False),
                    audio_path=speech_audio_path,
                )

            texts = [seg.source_text for seg in project.segments]
            dt = time.perf_counter() - t0
            stages.append(("Transcribe", dt))
            events.emit("transcribe", "done", detail=f"{len(texts)} segments, lang={lang_detected}", progress_pct=100)

            # ── 2b. Diarize ──────────────────────────────────────────
            n_detected_speakers = 1
            speaker_genders: dict = {}
            if not no_diarize and args.mode in ("dub", "both"):
                console.info("Diarizing speakers")
                t0 = time.perf_counter()
                events.emit("diarize", "start")
                try:
                    from youtube_auto_dub.speakers import diarize, estimate_speaker_gender

                    diarize(project.segments, speech_audio_path, n_speakers=n_speakers)
                    speaker_genders = estimate_speaker_gender(speech_audio_path, project.segments)
                    n_detected_speakers = len({s.speaker for s in project.segments if s.speaker is not None}) or 1
                    console.success(f"Detected {n_detected_speakers} speaker(s)")
                    events.emit("diarize", "done", detail=f"{n_detected_speakers} speakers", n_speakers=n_detected_speakers)
                except ImportError:
                    console.warning("resemblyzer not installed — skipping diarization (pip install resemblyzer)")
                    events.emit("diarize", "error", detail="resemblyzer not installed", recoverable=True)
                    no_diarize = True
                dt = time.perf_counter() - t0
                stages.append(("Diarize", dt))

            # ── 3. Translate ─────────────────────────────────────────
            console.info("Translating")
            t0 = time.perf_counter()
            events.emit("translate", "start")

            dub_brief: dict = {}

            async def translate_cached(target: str, brief_out: dict | None = None) -> list:
                return await _translate_cached(
                    project,
                    texts,
                    model_name,
                    lang_detected,
                    source_lang,
                    target,
                    llm_client=llm_client,
                    brief_out=brief_out,
                )

            plan = _translation_plan(args.mode, lang_detected, sub_lang, dub_lang)

            sub_out = dub_out = texts
            if plan["need_sub"] and plan["need_dub"]:
                sub_out, dub_out = await asyncio.gather(
                    translate_cached(sub_lang),
                    translate_cached(dub_lang, brief_out=dub_brief),
                )
            elif plan["need_sub"]:
                sub_out = await translate_cached(sub_lang, brief_out=dub_brief if plan["dub_reuses_sub"] else None)
            elif plan["need_dub"]:
                dub_out = await translate_cached(dub_lang, brief_out=dub_brief)

            if args.mode in ("sub", "both"):
                if plan["sub_same"]:
                    console.step(f"Source == target ({sub_lang}), skipping")
                for i, seg in enumerate(project.segments):
                    seg.translated_text_sub = sub_out[i].strip() or seg.source_text

            if args.mode in ("dub", "both"):
                if plan["dub_reuses_sub"]:
                    console.step("Reusing subtitle translation for dubbing")
                    dub_out = sub_out
                elif plan["dub_same"]:
                    console.step(f"Source == target ({dub_lang}), skipping")
                for i, seg in enumerate(project.segments):
                    seg.translated_text_dub = dub_out[i].strip() or seg.source_text
                # Only fall back to hard truncation when no LLM is available for the Isochrony Critic
                if quality == "studio" and not active_llm:
                    from youtube_auto_dub.timing_fit import fit_dub_segments

                    n_fit = fit_dub_segments(project.segments, dub_lang)
                    if n_fit:
                        console.step(f"Shortened {n_fit} dub line(s) to fit source timing")

            console.success("Translation done")
            dt = time.perf_counter() - t0
            stages.append(("Translate", dt))
            events.emit("translate", "done", detail=f"{dt:.1f}s", progress_pct=100)

            # ── 4. Speech synthesis ───────────────────────────────────
            if args.mode in ("dub", "both"):
                console.info(f"Synthesizing ({tts_engine})")
                t0 = time.perf_counter()
                events.emit("synthesize", "start", detail=tts_engine)

                sample = ref_txt = None
                spk_refs: dict = {}

                if tts_engine == "qwen" and (do_clone or quality == "studio"):
                    from youtube_auto_dub.speakers import extract_speaker_refs

                    spk_refs = extract_speaker_refs(
                        project.segments, speech_audio_path, project.project_dir / "clone"
                    )
                    if spk_refs:
                        console.step(f"Speaker clones: {len(spk_refs)}")
                    srt_path = run_tmp / "ref.srt"
                    write_srt(project.segments, srt_path)
                    entries = read_srt(str(srt_path))
                    sample = auto_clone_voice(speech_audio_path, entries, project.project_dir / "clone")

                if tts_engine == "qwen" and persona and not sample:
                    sample, ref_txt = resolve_persona(persona, dub_lang, device=qwen_device)
                    console.step(f"Persona: {persona}")

                spk_voice_map, base_voice = _resolve_voices(
                    no_diarize, tts_engine, project.segments, dub_lang, args.gender, speaker_genders=speaker_genders
                )

                sem = asyncio.Semaphore(TTS_CONCURRENCY)
                tts_cache_dir = project.project_dir / "tts"
                tts_cache_dir.mkdir(parents=True, exist_ok=True)
                n_total = len(project.segments)

                async def synth_one(i: int, seg: SubtitleSegment, emit_progress: bool = True) -> Path:
                    if spk_voice_map and seg.speaker is not None:
                        voice = spk_voice_map.get(seg.speaker, list(spk_voice_map.values())[0])
                    else:
                        voice = base_voice

                    clone_ref = spk_refs.get(seg.speaker if seg.speaker is not None else 0) or sample
                    cache_path = tts_cache_dir / tts_cache_key(
                        tts_engine, voice or "", str(clone_ref or ""), seg.translated_text_dub
                    )
                    seg.tts_audio_path = cache_path
                    if cache_path.exists() and cache_path.stat().st_size >= VOICE_MIN_FILE_SIZE:
                        if emit_progress:
                            console.step(f"TTS cache hit seg {i}")
                            events.emit(
                                "synthesize",
                                "progress",
                                detail=f"seg {i} cached",
                                progress_pct=round((i + 1) / n_total * 100, 1),
                                segment=i,
                                speaker=seg.speaker,
                            )
                        return cache_path
                    dest = run_tmp / f"tts_{i}.wav"
                    async with sem:
                        if tts_engine == "qwen":
                            await speak_qwen(
                                seg.translated_text_dub,
                                dest,
                                voice_sample=Path(clone_ref) if clone_ref else None,
                                ref_text=ref_txt,
                                language=dub_lang,
                                device=qwen_device,
                            )
                        else:
                            await speak_edge(seg.translated_text_dub, voice, dest)
                    shutil.move(str(dest), str(cache_path))
                    if emit_progress:
                        events.emit(
                            "synthesize",
                            "progress",
                            detail=f"seg {i} done",
                            progress_pct=round((i + 1) / n_total * 100, 1),
                            segment=i,
                            speaker=seg.speaker,
                        )
                    return cache_path

                with gpu_stage("tts", qwen_device if tts_engine == "qwen" else "cpu"):
                    results = await asyncio.gather(
                        *[synth_one(i, seg) for i, seg in enumerate(project.segments)],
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

                    # ── 4b. Isochrony Critic Loop ─────────────────────
                    src_dur = (
                        float(project.metadata.duration)
                        if project.metadata and project.metadata.duration
                        else probe_duration(project.video_path)
                    )
                    if active_llm and use_tempo and not plan["dub_same"]:
                        console.info("Running Isochrony Critic")
                        t0 = time.perf_counter()
                        events.emit("critic", "start", detail=active_llm)
                        if not dub_brief:
                            dub_brief = await _brief_cached(
                                project, llm_client, texts, source_lang or lang_detected or "auto", dub_lang
                            )

                        async def _critic_synth(idx: int, seg: SubtitleSegment) -> Path | None:
                            return await synth_one(idx, seg, emit_progress=False)

                        critic_stats = await run_isochrony_critic(
                            project.segments,
                            source_duration=src_dur,
                            llm_client=llm_client,
                            brief=dub_brief,
                            target_lang=dub_lang,
                            synth_fn=_critic_synth,
                        )
                        dt = time.perf_counter() - t0
                        stages.append(("Critic", dt))
                        console.success(
                            f"Critic: {critic_stats.improved}/{critic_stats.outliers_initial} outlier(s) synced"
                        )
                        events.emit(
                            "critic",
                            "done",
                            detail=(
                                f"{critic_stats.improved} improved, "
                                f"err {critic_stats.mean_abs_err_before:.2f}->{critic_stats.mean_abs_err_after:.2f}"
                            ),
                        )

                # ── 5. Assemble & finalise ────────────────────────────
                project.dub_audio_path = run_tmp / "dub_final.wav"
                t0 = time.perf_counter()
                events.emit("assemble", "start")

                if use_tempo:
                    raw_mix = run_tmp / "dub_raw.wav"
                    align_segments(build_align_info(project.segments), src_dur, raw_mix)
                    finalize_audio(
                        raw_mix,
                        project.audio_path,
                        project.dub_audio_path,
                        match_loudness=True,
                        mix_ambient=keep_bg,
                        ambient_gain=AUDIO_DEFAULT_AMBIENT_GAIN if keep_bg else 0.0,
                        ambient_path=ambient_path,
                        device=device,
                    )
                else:
                    overlay_dub(project.audio_path, project.segments, project.dub_audio_path)

                console.success("Dubbing complete")
                dt = time.perf_counter() - t0
                stages.append(("Assemble", dt))
                events.emit("assemble", "done", detail=f"{dt:.1f}s")

            # ── 6. Subtitles ──────────────────────────────────────────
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

            # ── 7. Render ─────────────────────────────────────────────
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
            if getattr(args, "lip_sync", False) and project.dub_audio_path:
                from youtube_auto_dub.lip_sync import try_lip_sync

                lips = out.with_name(out.stem + "_lipsync.mp4")
                synced = try_lip_sync(project.video_path, project.dub_audio_path, lips)
                if synced:
                    out = synced
                    console.success("Lip-sync rendered")
            console.success("Video rendered")
            # Persist editable segment state & final media in project cache so dashboard Compare/Editor survive temp cleanup
            if project.dub_audio_path and project.dub_audio_path.exists():
                shutil.copy2(project.dub_audio_path, project.project_dir / "dub_final.wav")
            if project.subtitle_path and project.subtitle_path.exists():
                shutil.copy2(project.subtitle_path, project.project_dir / "subtitles.srt")
            project.save_cache(
                "studio_segments",
                {
                    "mode": args.mode,
                    "sub_lang": sub_lang,
                    "dub_lang": dub_lang,
                    "gender": args.gender,
                    "tts_engine": tts_engine,
                    "preserve_bg": keep_bg,
                    "use_tempo": use_tempo,
                    "output_name": out.name,
                    "segments": [
                        {
                            "index": i,
                            "start": round(seg.start, 3),
                            "end": round(seg.end, 3),
                            "speaker": seg.speaker,
                            "source_text": seg.source_text,
                            "translated_text_sub": seg.translated_text_sub,
                            "translated_text_dub": seg.translated_text_dub,
                            "tts_audio_path": str(seg.tts_audio_path) if seg.tts_audio_path else None,
                        }
                        for i, seg in enumerate(project.segments)
                    ],
                },
            )
            dt = time.perf_counter() - t0
            stages.append(("Render", dt))
            events.emit("render", "done", detail=str(out.name), output=str(out.resolve()))
    finally:
        await llm_client.close()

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
        critic_stats=critic_stats.to_dict() if critic_stats else None,
    )
