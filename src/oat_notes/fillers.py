"""Deterministic removal of the fillers and stutters that are safe to delete
without knowing what the speaker meant.

Anything that can carry meaning is left alone: acknowledgements ("mhm",
"uh-huh"), a spoken refusal ("uh uh" where a sentence starts), all-capital
abbreviations ("ER"), units after a number ("5 mm"), a letter used as a name
("Series A a year ago") and words that legitimately double ("had had").
"""

from __future__ import annotations

import re

SAFE_FILLERS = frozenset({"um", "uhm", "uh", "erm", "er"})
HESITATIONS = SAFE_FILLERS | {"ah", "hmm", "mm"}
DICTATION_FILLERS = HESITATIONS | {"mhm"}
SPOKEN_REFUSAL = re.compile(
    r"(?:(?<![\w'-])uh-uh|(?:^\s*|(?<=[.?!…]\s))uh(?:\s*,\s*|\s+)uh)(?![\w']|-(?!uh\b))",
    re.IGNORECASE,
)
_SAFE_TO_DEDUPLICATE = frozenset(
    {"i", "the", "a", "an", "and", "but", "we", "they", "my", "our"}
)
_TRAILING_PUNCTUATION = ",.?!;:…"
_SENTENCE_ENDS = (".", "?", "!", "…")
_NUMBER_AT_END = re.compile(r"\d[.,]?$")
_SET_OFF = _TRAILING_PUNCTUATION + "—–-"


def is_letter_label(token: str, previous: str) -> bool:
    """A capital "A" in mid-sentence names something ("Series A"), so an "a"
    after it is not a stutter."""
    return token == "A" and bool(previous) and not previous.endswith(_SENTENCE_ENDS)


def split_token(token: str) -> tuple[str, str]:
    """A token as its word and the punctuation that follows it."""
    word = token.rstrip(_TRAILING_PUNCTUATION)
    return word, token[len(word):]


def is_hesitation(token: str, previous: str, words: frozenset[str] = HESITATIONS) -> bool:
    word, _ = split_token(token)
    if word.lower() not in words or (word != word.capitalize() and not word.islower()):
        return False
    if word.lower() == "mm" and previous and previous[-1] not in _SET_OFF:
        return False  # "five mm" is a unit; a hum is set off from what precedes it
    return not _NUMBER_AT_END.search(previous)


def _refuses_with(token: str, neighbour: str, between: str) -> bool:
    """Whether two adjacent tokens are the halves of "uh uh", meaning no."""
    words = (split_token(token)[0].lower(), split_token(neighbour)[0].lower())
    return words == ("uh", "uh") and between in ("", ",")


def _starts_a_sentence(kept: list[str]) -> bool:
    return not kept or kept[-1].endswith(_SENTENCE_ENDS)


def _is_stutter(previous: str, token: str) -> bool:
    first, between = split_token(previous)
    second, _ = split_token(token)
    if between or first.lower() != second.lower():
        return False
    if first.lower() not in _SAFE_TO_DEDUPLICATE:
        return False
    return second == "I" or (second.islower() and (first.islower() or first.istitle()))


def remove_fillers(text: str) -> str:
    """``text`` without safe fillers and stutters; returned unchanged when there
    is nothing to remove, and empty when nothing else was said."""
    tokens = text.split()
    kept: list[str] = []
    changed = False
    capitalize_next = False
    for position, spoken in enumerate(tokens):
        token = spoken
        following = tokens[position + 1] if position + 1 < len(tokens) else ""
        exclamation = split_token(following)[0].lower() in ("oh", "huh")
        previous = kept[-1] if kept else ""
        before = tokens[position - 1] if position else ""
        refusal = (
            _starts_a_sentence(tokens[:position])
            and _refuses_with(token, following, split_token(token)[1])
        ) or (
            _starts_a_sentence(tokens[: max(position - 1, 0)])
            and _refuses_with(token, before, split_token(before)[1])
        )
        if not (exclamation or refusal) and is_hesitation(token, previous, SAFE_FILLERS):
            changed = True
            word, punctuation = split_token(token)
            capitalize_next = capitalize_next or (
                word[0].isupper() and _starts_a_sentence(kept)
            )
            if punctuation.startswith(_SENTENCE_ENDS) and not _starts_a_sentence(kept):
                kept[-1] = kept[-1].rstrip(",;:") + punctuation
            continue
        if capitalize_next:
            if token.islower():
                token = token[0].upper() + token[1:]
            capitalize_next = False
        label = len(kept) > 1 and is_letter_label(kept[-1], kept[-2])
        if kept and not label and _is_stutter(kept[-1], token):
            changed = True
            kept[-1] = split_token(kept[-1])[0] + split_token(token)[1]
            continue
        kept.append(token)
    return " ".join(kept) if changed else text
