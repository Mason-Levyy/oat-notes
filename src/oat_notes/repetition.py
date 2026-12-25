"""Collapse the phrase-level repetition loops Whisper falls into.

Greedy decoding can lock onto a phrase and emit it until the chunk runs out.
The decoder-side guards in ``transcriber`` catch most of it; this is the
backstop for what still gets through, and the only guard on a loop that
straddles two chunks — dictation joins several chunks into one utterance, so
no single decode ever sees the repetition.

``format`` separately collapses a stuttered *word*. This deliberately starts
where that stops: a single word has to appear four times before it is treated
as a loop. Numbers are not collapsed, since a repeated digit is usually a real
one; the exception is "oh" four or more times with no other number beside it.
"""

from __future__ import annotations

import re

_TOKEN = re.compile(r"\S+")
_STRIPPED = "\"'“”‘’.,!?;:—–-…()[]"
_MAX_RUN_TOKENS = 60
_NUMBER_WORDS = frozenset({
    "zero", "oh", "one", "two", "three", "four", "five", "six", "seven",
    "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
    "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
    "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    "hundred", "thousand", "million", "billion", "point", "double", "triple",
})
_NUMBER_MODIFIERS = frozenset({"point", "double", "triple"})
_SENTENCE_ENDS = (".", "!", "?")


def is_number(word: str) -> bool:
    """Digits, or a spoken number such as "five" or "twenty-one"."""
    if any(character.isdigit() for character in word):
        return True
    parts = word.casefold().split("-")
    return all(part in _NUMBER_WORDS for part in parts)


def _key(token: str) -> str:
    """Match on the words alone, so a run still collapses when only the last
    repetition carries the full stop."""
    stripped = token.strip(_STRIPPED)
    return (stripped or token).casefold()


def _is_a_loop(keys: list[str], tokens: list[str], repeats: int) -> bool:
    """People repeat themselves: one word needs four copies, and so do two
    words unless each copy is a finished sentence, when three will do. A
    phrase of three to five words needs three, or two when the first copy is
    a finished sentence; six words or more twice is already a loop.
    A run made only of numbers never is, though "point", "double" and "triple"
    with no number among them are not one."""
    numeric = all(map(is_number, keys)) and not _NUMBER_MODIFIERS.issuperset(keys)
    if repeats < 2 or numeric:
        return False
    if len(keys) >= 6:
        return True
    finished = tokens[-1].rstrip("\"'”’)").endswith(_SENTENCE_ENDS)
    if len(keys) >= 3:
        return repeats >= 3 or finished
    return repeats >= 4 or (len(keys) == 2 and repeats >= 3 and finished)


def _is_an_oh_loop(keys: list[str], start: int, repeats: int) -> bool:
    """"oh" is also the spoken zero, so it counts as a digit next to one."""
    end = start + repeats
    beside = keys[max(0, start - 1) : start] + keys[end : end + 1]
    return keys[start] == "oh" and repeats >= 4 and not any(map(is_number, beside))


def _repeats_at(keys: list[str], start: int, run_length: int) -> int:
    repeats = 1
    while (
        start + (repeats + 1) * run_length <= len(keys)
        and keys[start + repeats * run_length : start + (repeats + 1) * run_length]
        == keys[start : start + run_length]
    ):
        repeats += 1
    return repeats


def _collapse_line(line: str) -> str:
    tokens = list(_TOKEN.finditer(line))
    keys = [_key(token.group()) for token in tokens]
    total = len(keys)

    cuts: list[tuple[int, int]] = []
    position = 0
    while position < total:
        longest = min(_MAX_RUN_TOKENS, (total - position) // 2)
        best_length = 0
        best_repeats = 0
        for run_length in range(1, longest + 1):
            repeats = _repeats_at(keys, position, run_length)
            end = position + run_length
            first_copy = [token.group() for token in tokens[position:end]]
            oh_loop = run_length == 1 and _is_an_oh_loop(keys, position, repeats)
            if not oh_loop and not _is_a_loop(keys[position:end], first_copy, repeats):
                continue
            if run_length * repeats > best_length * best_repeats:
                best_length, best_repeats = run_length, repeats
        if not best_length:
            position += 1
            continue
        cuts.append(
            (
                tokens[position + best_length - 1].end(),
                tokens[position + best_length * best_repeats - 1].end(),
            )
        )
        position += best_length * best_repeats

    for start, end in reversed(cuts):
        line = line[:start] + line[end:]
    return line


def collapse_repeated_runs(text: str) -> str:
    """Reduce every back-to-back repetition of a token run to one occurrence.

    The first occurrence is kept verbatim and everything outside a collapsed
    run is returned byte for byte, so this is safe to run over text nothing
    else is going to normalize.
    """
    if not text:
        return text
    return "\n".join(_collapse_line(line) for line in text.split("\n"))
