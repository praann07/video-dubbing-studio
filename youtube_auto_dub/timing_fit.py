"""Fit translated dub lines to the source time slot so TTS needs less atempo."""

from youtube_auto_dub.settings import SPEECH_BUDGET_SLACK, SPEECH_CHARS_PER_SEC

_CLAUSE_SEPS = (". ", "。", "! ", "? ", "！", "？", "; ", "；", ", ", "，", "、")


def speech_char_budget(duration: float, lang: str) -> int:
    """How many characters a neural voice can usually speak in `duration` seconds."""
    rate = SPEECH_CHARS_PER_SEC.get((lang or "en").lower(), SPEECH_CHARS_PER_SEC["en"])
    return max(8, int(max(duration, 0.0) * rate * SPEECH_BUDGET_SLACK))


def fit_text(text: str, budget: int) -> str:
    """Shorten `text` to `budget` characters, preferring clause then word cuts."""
    text = (text or "").strip()
    if budget <= 0 or len(text) <= budget:
        return text

    for sep in _CLAUSE_SEPS:
        if sep not in text:
            continue
        parts = text.split(sep)
        acc = parts[0]
        if len(acc) > budget:
            continue
        for part in parts[1:]:
            cand = f"{acc}{sep}{part}"
            if len(cand) <= budget:
                acc = cand
            else:
                break
        if acc:
            return acc.strip()

    if " " in text:
        words = text.split()
        kept = []
        for word in words:
            cand = " ".join(kept + [word])
            if len(cand) <= budget:
                kept.append(word)
            else:
                break
        if kept:
            return " ".join(kept)

    return text[:budget].rstrip()


def fit_dub_segments(segments, lang: str) -> int:
    """Rewrite each segment's dub text in-place. Returns how many lines were shortened."""
    n = 0
    for seg in segments:
        original = (seg.translated_text_dub or "").strip()
        if not original:
            continue
        fitted = fit_text(original, speech_char_budget(seg.duration, lang))
        if fitted != original:
            seg.translated_text_dub = fitted
            n += 1
    return n
