"""Transcript cleanup: deterministic filler rules run on every line at once,
then a local open-weight LLM re-writes only the lines that still look
disfluent, using neighbouring lines as context. All inference stays on this
machine."""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from .fillers import (
    SPOKEN_REFUSAL,
    is_hesitation,
    is_letter_label,
    remove_fillers,
)
from .llm import LlmEngine
from .log import error_kind

log = logging.getLogger(__name__)

DROP_TOKEN = "[DROP]"
BACKLOG_CAP = 8
FINISH_DEADLINE_SECONDS = 5.0
_LABEL_PREFIXES = ("LINE:", "PREV:", "NEXT:")
_DROP_REPLY = re.compile(r"\W*drop\W*", re.IGNORECASE)
# A sign changes what was said as much as a word does: "15%", "$5", "-5".
_WORD = re.compile(
    r"(?:(?<![\w.])\.)?\d+(?:[.,:]\d+)*|\w+(?:'\w+)*"
    r"|[$€£¥₩₹¢%‰°+=<>#&@×÷*/^~±]|(?<!\w)-(?=[$€£¥]?\.?\d)|(?<=\d)-(?=\d)"
)
_NUMBER_WORDS = frozenset(
    _WORD.findall(
        """
    zero oh one two three four five six seven eight nine ten eleven twelve
    thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty
    forty fifty sixty seventy eighty ninety hundred thousand million billion
    """
    )
)
_LEGIT_DOUBLES = frozenset({"had", "that", "is", "no", "not", "very", "really", "uh"})
_WHISPER_HALLUCINATIONS = frozenset(
    {
        "thanks for watching",
        "thank you for watching",
        "thanks for watching everyone",
        "please subscribe",
        "like and subscribe",
        "please like and subscribe",
        "subtitles by the amara org community",
    }
)
_PHRASES = ("you know", "i mean", "sort of", "kind of")
_PHRASE = rf"\b(?:{'|'.join(_PHRASES)}|like)\b"
_FILLER_PHRASES = re.compile(
    r"(?!(?:sort|kind) of(?:\W+(?:yes|yeah|yep|yup|no|nope)\b)+\W*$)"
    rf"(?:(?:^|(?<=[,.?!;:…—–])|(?<=[,.?!;:…—–-]\s)){_PHRASE}(?=\s*(?:[,—–…]|\.\.\.|-\s))"
    rf"|(?<=,\s){_PHRASE}(?=[.?!]|$))",
    re.IGNORECASE,
)
# "Option A, a new vendor", "World War I, I think": the first is a name.
_LABEL_THEN_WORD = re.compile(
    r"(?<=[\w'] )(?:[A-Z][\w']* (?=I, I(?![\w'-]))|(?=A, a(?![\w'-])))"
)
# A broken-off start of the next word: "sh- ship", "b-b-but".
_CUT_OFF = re.compile(
    r"(?<![\w'-])(?:([^\W\d_]+)-\s+(?=\1)|([^\W\d_]{1,2})-(?:\2-)+(?=\2))",
    re.IGNORECASE,
)
_SENTENCE_BREAK = re.compile(r"[?!;:]|(?<!\.)\.(?![.\w])")
_MAX_REPEATED_RUN = 4
SYSTEM_PROMPT = (
    "You clean up speech-to-text transcript lines. Remove filler words "
    "(um, uh, like, you know), stutters, repeated fragments, and "
    "transcription artifacts. Only delete words: never add, change or "
    "reorder one, and never paraphrase. You are given nearby lines only as context — never "
    "rewrite or repeat them, only the target line. If the entire target "
    f"line is meaningless gibberish or a transcription artifact, reply with "
    f"exactly {DROP_TOKEN}. Reply with the cleaned target line only."
)

OnCleaned = Callable[[int, "str | None"], None]


class LineCleaner(Protocol):
    def clean(
        self, text: str, before: Sequence[str] = (), after: Sequence[str] = ()
    ) -> str | None: ...


def build_prompt(
    target: str, before: Sequence[str] = (), after: Sequence[str] = ()
) -> str:
    """Frame the target line between its neighbours. With no context this is
    just the line itself, so a context-free cleaner behaves as before."""
    if not before and not after:
        return target
    lines = [f"PREV: {text}" for text in before]
    lines.append(f"LINE: {target}")
    lines.extend(f"NEXT: {text}" for text in after)
    return (
        "Clean only the line labelled LINE, using the PREV/NEXT lines as "
        "context. Do not output the PREV or NEXT lines.\n\n" + "\n".join(lines)
    )


def _normalise(text: str) -> str:
    """One spelling for apostrophes and dashes, character for character."""
    return text.replace("’", "'").replace("−", "-").replace("–", "-")


def _words(text: str) -> list[str]:
    return _WORD.findall(_normalise(text).lower())


def _is_hallucination(text: str) -> bool:
    return " ".join(_words(text)) in _WHISPER_HALLUCINATIONS


def _is_all_filler(text: str) -> bool:
    if SPOKEN_REFUSAL.search(text):
        return False
    previous = ""
    for token in text.split():
        if not is_hesitation(token, previous):
            return False
        previous = token
    return True


def _removable(text: str) -> tuple[list[str], set[int], dict[int, list[int]]]:
    """The words of ``text`` and all that a cleanup may take out of them: the
    positions of hesitations, set-off filler phrases and cut-off starts, and
    for each repeat the jump from one copy to the next, which stays."""
    text = _normalise(text)
    found = list(_WORD.finditer(text))
    words = [match.group().lower() for match in found]

    spans = [match.span() for match in _FILLER_PHRASES.finditer(text)]
    spans += [
        match.span()
        for match in _CUT_OFF.finditer(text)
        if match.group(1) is None or match.group(1).lower() not in _NUMBER_WORDS
    ]
    tokens: list[str] = []
    before: list[str] = []  # the token ahead of each token
    for match in re.finditer(r"\S+", text):
        previous = tokens[-1] if tokens else ""
        if is_hesitation(match.group().rstrip("—-"), previous):
            spans.append(match.span())
        tokens.append(match.group())
        before.append(previous)
    refusals = [match.span() for match in SPOKEN_REFUSAL.finditer(text)]

    def inside(match: re.Match, ranges: list[tuple[int, int]]) -> bool:
        return any(start <= match.start() < end for start, end in ranges)

    spare = {
        index
        for index, match in enumerate(found)
        if inside(match, spans) and not inside(match, refusals)
    }

    labels = {
        match.start()
        for match, token, previous in zip(
            re.finditer(r"\S+", text), tokens, before, strict=True
        )
        if is_letter_label(token, previous)
    } | {match.end() for match in _LABEL_THEN_WORD.finditer(text)}
    core = [index for index in range(len(words)) if index not in spare]
    repeats: dict[int, list[int]] = {}
    for position, first in enumerate(core):
        for size in range(1, _MAX_REPEATED_RUN + 1):
            run = [words[i] for i in core[position : position + size]]
            again = [words[i] for i in core[position + size : position + 2 * size]]
            if len(again) < size or run != again:
                continue
            second = core[position + size]
            if any(w in _NUMBER_WORDS or any(c.isdigit() for c in w) for w in run):
                continue
            if size == 1 and (run[0] in _LEGIT_DOUBLES or found[first].start() in labels):
                continue
            if _SENTENCE_BREAK.search(text, found[first].start(), found[second].start()):
                continue
            repeats.setdefault(first, []).append(second)
    return words, spare, repeats


def looks_disfluent(text: str) -> bool:
    """Whether a line that has been through the filler rules still needs the
    model: it has something the guard would let the model remove, or is a known
    Whisper hallucination."""
    _, spare, repeats = _removable(text)
    return bool(spare or repeats) or _is_hallucination(text)


def _is_faithful(reply: str, original: str) -> bool:
    """Whether ``reply`` is ``original`` with nothing added, changed or moved,
    and nothing removed but disfluency."""
    wanted = _words(reply)
    if not wanted or "\n" in reply:
        return False
    words, spare, repeats = _removable(original)
    # matched[i]: how much of the reply the first i words can account for
    matched: list[set[int]] = [set() for _ in range(len(words) + 1)]
    matched[0].add(0)
    for index, word in enumerate(words):
        for count in matched[index]:
            if count < len(wanted) and wanted[count] == word:
                matched[index + 1].add(count + 1)
            if index in spare:
                matched[index + 1].add(count)
            for following in repeats.get(index, ()):
                matched[following].add(count)
    return len(wanted) in matched[-1]


def postprocess_output(output: str, original: str) -> str | None:
    """Apply the anti-hallucination guardrails to one model reply.

    Returns ``None`` to drop the line, otherwise the text to keep — falling
    back to ``original`` whenever the reply looks untrustworthy. A drop is
    honoured only for a line that is all filler or a known hallucination.
    """
    cleaned = output.strip()
    for prefix in _LABEL_PREFIXES:
        if cleaned.upper().startswith(prefix):
            cleaned = cleaned[len(prefix):].strip()
            break
    if cleaned.startswith('"') and cleaned.endswith('"') and len(cleaned) > 1:
        cleaned = cleaned[1:-1].strip()
    if _DROP_REPLY.fullmatch(cleaned):
        droppable = _is_all_filler(original) or _is_hallucination(original)
        return None if droppable else original
    if DROP_TOKEN.lower() in cleaned.lower() and DROP_TOKEN.lower() not in original.lower():
        return original
    return cleaned if _is_faithful(cleaned, original) else original


class TranscriptCleaner:
    """Cleanup prompts on top of the shared ``LlmEngine``. The engine
    serializes generation, so dictation formatting can use the same model
    concurrently without the two conversations interleaving."""

    def __init__(self, engine: LlmEngine) -> None:
        self._engine = engine

    def clean(
        self, text: str, before: Sequence[str] = (), after: Sequence[str] = ()
    ) -> str | None:
        original = text.strip()
        if not original:
            return None
        max_new_tokens = min(160, 16 + 2 * len(original.split()))
        output = self._engine.generate(
            SYSTEM_PROMPT,
            build_prompt(original, before, after),
            max_new_tokens,
            background=True,
        )
        return postprocess_output(output, original)

    def warm_up(self) -> None:
        """One dummy generation so the first real line isn't slowed by
        lazy compilation (mirrors the whisper warm_up)."""
        self.clean("um, hello there")


@dataclass
class _PendingLine:
    line_id: int
    text: str | None
    submitted_at: float
    needs_model: bool


class CleanupWorker:
    """Rules at once, then context-window cleanup by the LLM where needed.

    ``submit`` publishes the filler rules' result immediately, so call it after
    the raw line has been shown. A line that still looks disfluent goes to the
    model once ``context_after`` later lines have arrived, or
    ``max_wait_seconds`` after it landed if the conversation goes quiet. When
    more than ``BACKLOG_CAP`` such lines are waiting, the oldest keep the rules
    result. ``finish`` spends at most its deadline on the backlog; nothing is
    published after it or ``cancel`` returns.
    """

    def __init__(
        self,
        cleaner: LineCleaner,
        on_cleaned: OnCleaned,
        context_before: int = 2,
        context_after: int = 2,
        max_wait_seconds: float = 15.0,
        needs_model: Callable[[str], bool] = looks_disfluent,
    ) -> None:
        self._cleaner = cleaner
        self._on_cleaned = on_cleaned
        self._before = max(0, context_before)
        self._after = max(0, context_after)
        self._max_wait = max_wait_seconds
        self._needs_model = needs_model
        self._queue: queue.Queue = queue.Queue()
        self._results: dict[int, str | None] = {}
        self._results_lock = threading.RLock()
        self._closed = False
        self._ended = False
        self._give_up_at: float | None = None
        self._buffer: list[_PendingLine] = []
        self._cursor = 0
        self._waiting = 0
        self._lines = 0
        self._needed = 0
        self._calls = 0
        self._seconds = 0.0
        self._thread = threading.Thread(
            target=self._run, name="transcript-cleanup", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def submit(self, line_id: int, text: str) -> None:
        if self._closed:
            return
        ruled = remove_fillers(text) or None
        if ruled != text:
            self._publish(line_id, ruled)
        needs_model = ruled is not None and self._needs_model(ruled)
        self._lines += 1
        self._needed += needs_model
        self._queue.put(_PendingLine(line_id, ruled, time.monotonic(), needs_model))

    def finish(self, deadline: float = FINISH_DEADLINE_SECONDS) -> None:
        """Signal end of input and clean what can be cleaned in ``deadline``
        seconds; the rest keeps the rules result."""
        if self._closed:
            return
        self._give_up_at = time.monotonic() + deadline
        self._queue.put(None)
        if self._thread.is_alive():
            self._thread.join(deadline)
        self._close()

    def cancel(self) -> None:
        """Stop at once, without waiting for a model call in flight."""
        if self._closed:
            return
        self._close()
        self._queue.put(None)

    def results(self) -> dict[int, str | None]:
        """Snapshot of cleaned/dropped lines, keyed by MeetingLog line id."""
        with self._results_lock:
            return dict(self._results)

    def _close(self) -> None:
        with self._results_lock:
            self._closed = True
        log.info(
            "transcript cleanup: %d lines, %d model calls in %.1f s,"
            " %d not needing the model, %d skipped",
            self._lines,
            self._calls,
            self._seconds,
            self._lines - self._needed,
            self._needed - self._calls,
        )

    def _publish(self, line_id: int, text: str | None) -> None:
        with self._results_lock:
            if self._closed:
                return
            self._results[line_id] = text
            try:
                self._on_cleaned(line_id, text)
            except Exception as error:
                log.error("showing a cleaned line failed: %s", error_kind(error))

    def _run(self) -> None:
        while not self._closed:
            while not self._queue.empty():
                self._accept(self._queue.get_nowait())
            if self._advance():
                continue
            if self._ended:
                return
            try:
                self._accept(self._queue.get(timeout=self._poll_timeout()))
            except queue.Empty:
                pass

    def _accept(self, item: _PendingLine | None) -> None:
        if item is None:
            self._ended = True
            return
        self._buffer.append(item)
        self._waiting += item.needs_model

    def _poll_timeout(self) -> float | None:
        return 1.0 if self._cursor < len(self._buffer) else None

    def _advance(self) -> bool:
        """Deal with the oldest unhandled line if it is ready."""
        if self._closed or self._cursor >= len(self._buffer):
            return False
        index = self._cursor
        pending = self._buffer[index]
        if pending.needs_model:
            out_of_time = self._give_up_at is not None and time.monotonic() >= self._give_up_at
            if not out_of_time and self._waiting <= BACKLOG_CAP:
                has_future = (len(self._buffer) - 1 - index) >= self._after
                aged = (time.monotonic() - pending.submitted_at) >= self._max_wait
                if not (self._ended or has_future or aged):
                    return False
                self._clean_index(index)
            self._waiting -= 1
        self._cursor += 1
        return True

    def _clean_index(self, index: int) -> None:
        pending = self._buffer[index]
        ruled = pending.text
        assert ruled is not None
        before = self._context_before(index)
        after = self._context_after(index)
        self._calls += 1
        started = time.monotonic()
        try:
            cleaned = self._cleaner.clean(ruled, before=before, after=after)
        except Exception as error:
            log.error("transcript cleanup failed: %s", error_kind(error))
            return
        finally:
            self._seconds += time.monotonic() - started
        pending.text = cleaned
        if cleaned != ruled:
            self._publish(pending.line_id, cleaned)

    def _context_before(self, index: int) -> list[str]:
        out: list[str] = []
        position = index - 1
        while position >= 0 and len(out) < self._before:
            text = self._buffer[position].text
            if text:
                out.append(text)
            position -= 1
        out.reverse()
        return out

    def _context_after(self, index: int) -> list[str]:
        out: list[str] = []
        position = index + 1
        while position < len(self._buffer) and len(out) < self._after:
            text = self._buffer[position].text
            if text:
                out.append(text)
            position += 1
        return out
