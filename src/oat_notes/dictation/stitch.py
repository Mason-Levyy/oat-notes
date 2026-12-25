"""Joining the transcribed fragments of one utterance back into prose.

Whisper sees each VAD chunk on its own, so every fragment arrives looking
like a complete sentence: capital first word, full stop at the end. The pause
that produced the split says which of those were real. A breath is not a
sentence boundary; a long silence is.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .words import ORDINARY_WORDS

_LINE_COMMAND = re.compile(r"^new\s+(?:line|paragraph)(?!\w)", re.IGNORECASE)
_MIN_WORDS_FOR_FULL_STOP = 3
_ENDS_IN_A_DETERMINER = re.compile(
    r"(?<![\w'’-])(?:a|an|the|every|my|our|your|their|another|each|its|whole)\.?$",
    re.IGNORECASE,
)
_ENDS_IN_A_WORD_THAT_ALSO_CLOSES_SENTENCES = re.compile(
    r"(?<![\w'’-])(?:this|that|any|no|his|her)\.?$", re.IGNORECASE
)
_LINE_COMMAND_RUNNING_ON = re.compile(
    r"^(?i:new\s+(?:line|paragraph))\s+[a-z]"
)
_OPENING_WORD = re.compile(r"[A-Za-z][A-Za-z'’-]*")
_CAPITAL_MID_SENTENCE = re.compile(r"(?<=[^\s.!?])[ \t]+([A-Z][\w'’-]*)")
_CAPITALISED = re.compile(r"(?<![\w'’-])[A-Z][\w'’-]*")
_CONTRACTION = re.compile(r"(?:n['’]t|['’](?:s|re|ve|ll|d|m))$", re.IGNORECASE)
_WILL_AS_A_VERB = re.compile(r"Will\s+(?:be|not)(?!\w)")
_OPENS_A_PLACE_OR_TITLE = re.compile(
    r"(?:New|North|South|East|West|Great|Central|United)[ \t]+(?!I(?!\w))[A-Z]"
)


@dataclass(frozen=True)
class Piece:
    """``pause_before`` is the silence between the speech that ended the
    previous fragment and the speech that opened this one — zero for the
    first fragment and after a forced split."""

    text: str
    pause_before: float = 0.0


def stitch_pieces(
    pieces: list[Piece],
    clause_gap_seconds: float,
    sentence_gap_seconds: float,
    vocabulary: str = "",
) -> str:
    """``vocabulary`` holds the user's spellings, whose capitals are kept."""
    names = _capitalised_on_purpose(pieces, vocabulary)
    spellings = [form.strip() for form in vocabulary.split(",") if form.strip()]
    stitched = ""
    for piece in pieces:
        text = piece.text.strip()
        if not any(char.isalnum() for char in text):
            continue
        if not stitched:
            stitched = text
        elif _splits_new_line_from_its_determiner(stitched, text, piece.pause_before, sentence_gap_seconds):
            stitched = f"{stitched.removesuffix('.')} {text[0].lower()}{text[1:]}"
        elif piece.pause_before < clause_gap_seconds:
            stitched = _continue_sentence(stitched, text, names)
        elif piece.pause_before >= sentence_gap_seconds:
            stitched = _end_sentence(stitched, text, spellings)
        else:
            stitched = f"{stitched} {text}"
    return stitched


def _splits_new_line_from_its_determiner(
    stitched: str, text: str, pause: float, sentence_gap_seconds: float
) -> bool:
    """"The / new line is here" is a noun, not the command."""
    return bool(
        pause < sentence_gap_seconds
        and _LINE_COMMAND.match(text)
        and (
            _ENDS_IN_A_DETERMINER.search(stitched)
            or (
                _LINE_COMMAND_RUNNING_ON.match(text)
                and _ENDS_IN_A_WORD_THAT_ALSO_CLOSES_SENTENCES.search(stitched)
            )
        )
    )


def keeps_its_case(text: str, spellings: Sequence[str]) -> bool:
    """Whether what opens ``text`` is an address, an iPhone or one of the
    user's own spellings, none of which takes a capital."""
    word = text.split(maxsplit=1)[0]
    return (
        "@" in word
        or any(char.isupper() for char in word[1:])
        or any(re.match(re.escape(form) + r"(?!\w)", text) for form in spellings)
    )


def _capitalised_on_purpose(pieces: list[Piece], vocabulary: str) -> set[str]:
    """Words capitalised where position does not explain it."""
    words = _CAPITALISED.findall(vocabulary)
    for piece in pieces:
        words += _CAPITAL_MID_SENTENCE.findall(piece.text)
    return {_CONTRACTION.sub("", word) for word in words}


def _continue_sentence(stitched: str, text: str, names: set[str]) -> str:
    if _LINE_COMMAND.match(text):
        return f"{stitched} {text}"
    trailing_off = stitched.endswith("...")
    if stitched.endswith(".") and not trailing_off:
        stitched = stitched[:-1].rstrip()
    if trailing_off or stitched[-1] not in "!?":
        text = _lowercase_first_word(text, names)
    return f"{stitched} {text}"


def _end_sentence(stitched: str, text: str, spellings: Sequence[str]) -> str:
    is_sentence_length = len(stitched.split()) >= _MIN_WORDS_FOR_FULL_STOP
    if stitched[-1].isalnum() and is_sentence_length:
        stitched += "."
    if not keeps_its_case(text, spellings):
        text = text[0].upper() + text[1:]
    return f"{stitched} {text}"


def _lowercase_first_word(text: str, names: set[str]) -> str:
    """Only an ordinary word: anything else may be a name."""
    opening = _OPENING_WORD.match(text)
    if opening is None:
        return text
    word = opening.group()
    stem = _CONTRACTION.sub("", word)
    if word[1:] != word[1:].lower() or stem in names:
        return text
    if _OPENS_A_PLACE_OR_TITLE.match(text):
        return text
    is_ordinary = stem.split("-")[0].lower() in ORDINARY_WORDS
    if is_ordinary or _WILL_AS_A_VERB.match(text):
        return text[0].lower() + text[1:]
    return text
