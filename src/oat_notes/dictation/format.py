"""Turning a raw dictation transcript into the text to insert.

Every dictation gets ``apply_rules`` — pure regex work, and enough on its own
because Whisper already emits punctuation and capitalisation. The local LLM
is reserved for email formatting.

Deciding whether something is an email has the same shape: a free scoring
heuristic answers the clear-cut cases, and only ambiguous text costs a call.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from ..fillers import DICTATION_FILLERS
from ..llm import LlmEngine
from ..log import error_kind
from ..repetition import is_number
from .stitch import keeps_its_case

log = logging.getLogger(__name__)

_FILLERS_THAT_ARE_ALSO_WORDS = ("er", "ah", "mm")
_HESITATIONS_ANYWHERE = ("er", "ah")
_FILLERS = tuple(sorted(DICTATION_FILLERS.difference(_FILLERS_THAT_ARE_ALSO_WORDS)))


def _filler(words: Sequence[str]) -> str:
    return r"(?<![\w-])(?!(?-i:[A-Z]{2}))(?:" + "|".join(words) + r")(?![\w-])"


_FILLER_WITH_SURROUNDING_COMMAS = re.compile(
    r"(?<!\d)(?<!\d )[ \t]*,?[ \t]*" + _filler(_FILLERS) + r"[ \t]*,?[ \t]*",
    re.IGNORECASE,
)
_HESITATION_SET_OFF_BY_PUNCTUATION = re.compile(
    r"(?:(?<![^,.!?;:\n])[ \t]*" + _filler(_HESITATIONS_ANYWHERE) + r"[ \t]*,"
    r"|(?<![^.!?\n])[ \t]*" + _filler(("mm",)) + r"[ \t]*,"
    r"|,[ \t]*" + _filler(_HESITATIONS_ANYWHERE) + r"(?=[ \t]*(?:[.!?;:\n]|$)))[ \t]*",
    re.IGNORECASE | re.MULTILINE,
)
_WORDS_THAT_ARE_ONLY_STUTTERED = ("the", "a", "an", "i", "we", "to", "and", "of", "my", "but")
_REPEAT_PATTERN = re.compile(
    r"(?<![\w'-])(?!(?<=\w )(?-i:A a\b))(" + "|".join(_WORDS_THAT_ARE_ONLY_STUTTERED) + r")(?:[ \t]+\1(?![\w'-]))+",
    re.IGNORECASE,
)
_LOOPED_PHRASE = re.compile(
    r"(?<!\S)(\S+(?:[ \t]+\S+){2,59}?)(?:[ \t]+\1){2,}(?![\w'-])", re.IGNORECASE
)
_LOOPED_WORD_OR_PAIR = re.compile(
    r"(?<!\S)(\S+(?:[ \t]+\S+)?)(?:[ \t]+\1){3,}(?![\w'-])", re.IGNORECASE
)

_LOOPED_NUMBER_MODIFIER = re.compile(
    r"(?<!\S)(point|double|triple)(?:[ \t]+\1(?![\w'-])){3,}", re.IGNORECASE
)

_WORDS_THAT_MAKE_NEW_LINE_A_NOUN = (
    "a", "an", "the", "new", "each", "every", "this", "that", "another", "any",
    "our", "your", "my", "his", "her", "their", "its", "no", "whole",
)


_WORDS_THAT_MAKE_PUNCTUATION_A_NOUN = (
    "(?-i:a)", "an", "the", "each", "every", "any",
    "our", "your", "my", "his", "their", "its",
)


def _unless_a_noun(
    spoken: str,
    nouns_after: Sequence[str] = _WORDS_THAT_MAKE_PUNCTUATION_A_NOUN,
) -> str:
    """Matches the word, but not "a comma" or "the period of"."""
    after_determiner = "".join(rf"(?<!\b{word}\s)" for word in nouns_after)
    if "(?-i:a)" in nouns_after:
        after_determiner += r"(?<!^A\s)(?<![.!?\n]\s(?-i:A)\s)(?<!\n(?-i:A)\s)"
    return rf"{after_determiner}(?<!\w)(?:{spoken})(?!\w)(?!\s+of\b(?!\s+course\b))"


_AT_THE_END_OF_A_SENTENCE = (
    r"(?=[.,!?;:]*[ \t]*(?:$|\n)|[.,!?;:]+\s+(?-i:[A-Z])|\s+(?-i:(?!I(?![\w-]))[A-Z])"
    r"|[.,!?;:]*[ \t]+(?:(?:close|end)\s+quotes?|close\s+(?:paren|parenthesis|bracket))\b)"
)
_DASH_DETERMINERS = (
    "the", "another", "each", "every", "any", "no",
    "our", "your", "my", "his", "her", "their", "its",
)
_A_AS_AN_ARTICLE = (
    r"(?<!\w[ \t](?-i:a)\s)(?<!^(?-i:A)\s)"
    r"(?<![.!?\n]\s(?-i:A)\s)(?<!\n(?-i:A)\s)"
)
_WORDS_THAT_NAME_A_PERIOD = (
    "trial", "grace", "notice", "time", "billing", "pay", "probation",
    "probationary", "waiting", "cooling[ -]off", "reporting", "warranty",
    "transition", "review", "lunch", "holding", "blackout", "long", "short",
    "same", "first", "last", "next",
)
_NOT_AFTER_A_PERIOD_NAME = "".join(
    rf"(?<!\b{word}\s)" for word in _WORDS_THAT_NAME_A_PERIOD
) + "".join(rf"(?<!-{unit}\s)" for unit in ("day", "week", "month", "year"))
_DETERMINERS_OF_A_STOP = (*_WORDS_THAT_MAKE_PUNCTUATION_A_NOUN, "this")
_DETERMINERS_OF_A_STOP_IN_RUNNING_SPEECH = (
    *_DETERMINERS_OF_A_STOP,
    "that", "another", "no", "at", "what", "which", "one", "her",
)
_WORDS_THAT_FOLLOW_A_NOUN = (
    "is|was|are|were|will|would|has|had|ends|ended|starts|started|begins|began"
    "|closes|closed|between|when|where|during|from|for|in|on|after|before"
)
_IN_RUNNING_SPEECH = (
    rf"(?![ \t]+(?:{_WORDS_THAT_FOLLOW_A_NOUN})(?![\w'-]))"
    r"[ \t]+((?-i:[a-z]|I(?![\w-])))"
)


def _stop_in_running_speech(match: re.Match) -> str:
    letter = match.group(1)
    if not keeps_its_case(match.string[match.start(1) :], ()):
        letter = letter.upper()
    return f". {letter}"


def _spoken_stops(spoken: str) -> tuple[tuple[str, object], ...]:
    """Ending a sentence, the word becomes a stop unless a noun phrase takes
    it. Running on into more words takes a little more to rule the noun out."""
    ending = _unless_a_noun(spoken, _DETERMINERS_OF_A_STOP)
    running = _unless_a_noun(spoken, _DETERMINERS_OF_A_STOP_IN_RUNNING_SPEECH)
    return (
        (r"\s*" + _NOT_AFTER_A_PERIOD_NAME + ending + _AT_THE_END_OF_A_SENTENCE, "."),
        (
            r"\s*" + _NOT_AFTER_A_PERIOD_NAME + running + _IN_RUNNING_SPEECH,
            _stop_in_running_speech,
        ),
    )



def _line_command(noun: str) -> re.Pattern:
    """Matches the spoken command, but not "the new line of products"."""
    after_determiner = "".join(
        rf"(?<!\b{word} )" for word in _WORDS_THAT_MAKE_NEW_LINE_A_NOUN
    )
    return re.compile(
        rf"[ \t]*(?<!\w){after_determiner}new\s+{noun}(?!\w)(?!\s+(?:of|items?)\b)[.,]?[ \t]*",
        re.IGNORECASE,
    )


_LINE_COMMANDS = (
    (_line_command("paragraph"), "\n\n"),
    (_line_command("line"), "\n"),
)
_SPOKEN_PUNCTUATION = tuple(
    (re.compile(pattern, re.IGNORECASE), mark)
    for pattern, mark in (
        (r"\s*" + _unless_a_noun(r"question\s+mark"), "?"),
        (r"\s*" + _unless_a_noun(r"exclamation\s+(?:mark|point)"), "!"),
        (r"\s*" + _unless_a_noun("semicolon"), ";"),
        *_spoken_stops(r"full\s+stop"),
        *_spoken_stops("period"),
        (r"\s*" + _unless_a_noun("comma"), ","),
        (r"\s*" + _unless_a_noun("colon"), ":"),
        (r"\s*" + _unless_a_noun(r"(?:close|end)\s+quotes?"), '"'),
        (_unless_a_noun(r"(?:open|begin)\s+quotes?") + r"\s*", '"'),
        (r"\s*" + _unless_a_noun(r"close\s+(?:paren|parenthesis|bracket)"), ")"),
        (_unless_a_noun(r"open\s+(?:paren|parenthesis|bracket)") + r"\s*", "("),
        (
            r"\s*" + _A_AS_AN_ARTICLE
            + _unless_a_noun("dash|hyphen", _DASH_DETERMINERS) + r"\s*",
            "-",
        ),
    )
)
_STOP_AFTER_A_QUESTION_OR_EXCLAMATION = re.compile(r"([?!])\.(?![A-Za-z0-9])")
_SPACE_BEFORE_PUNCTUATION = re.compile(r"\s+([,;:!?)]|\.(?![A-Za-z0-9]))")
_COMMA_AFTER_PUNCTUATION = re.compile(r"([,.;:!?])\s*,")
_COMMA_BEFORE_STOP = re.compile(r",\s*([.!?])(?![A-Za-z0-9])")
_DOUBLE_STOP = re.compile(r"(?<!\.)\.\s*\.(?![.A-Za-z0-9])")
_SENTENCE_START = re.compile(r"(^|\n\n)([a-z]\S*)")
_MIN_WORDS_FOR_FULL_STOP = 3


def _end_paragraphs(text: str) -> str:
    """A spoken "new paragraph" ends a sentence, whether or not Whisper
    heard a full stop before it. Fragments too short to be sentences —
    a greeting, a sign-off — are left as they are."""
    paragraphs = text.split("\n\n")
    for position, paragraph in enumerate(paragraphs[:-1]):
        is_sentence_length = len(paragraph.split()) >= _MIN_WORDS_FOR_FULL_STOP
        if paragraph and paragraph[-1].isalnum() and is_sentence_length:
            paragraphs[position] = paragraph + "."
    return "\n\n".join(paragraphs)


def _collapse_loop(match: re.Match) -> str:
    """Digits and number words repeat in real phone numbers and codes."""
    words = [word.strip(".,!?;:") for word in match.group(1).split()]
    return match.group(0) if all(map(is_number, words)) else match.group(1)


def _capitalise(match: re.Match, written_forms: Sequence[str]) -> str:
    """Leaves iPhone, addresses and the user's own spellings as they are."""
    lead, word = match.group(1), match.group(2)
    if not keeps_its_case(match.string[match.start(2) :], written_forms):
        word = word[0].upper() + word[1:]
    return lead + word


def vocabulary_hotwords(vocabulary: Sequence[tuple[str, str]]) -> str | None:
    """The written forms, for Whisper to bias towards while decoding —
    cheaper than mis-hearing a name and patching it afterwards."""
    written = [
        item.strip() for heard, item in vocabulary if heard.strip() and item.strip()
    ]
    return ", ".join(dict.fromkeys(written)) or None


def apply_vocabulary(text: str, vocabulary: Sequence[tuple[str, str]]) -> str:
    """Whole-word, case-insensitive substitutions.

    Worth more than everything else here put together: Whisper is reliable on
    ordinary English and hopeless on colleague and product names. Where the
    written form contains the heard one, text already spelled that way is left
    as it is rather than expanded again.
    """
    for heard_raw, written in vocabulary:
        heard = heard_raw.strip()
        if not heard:
            continue
        forms = [written, heard] if heard.lower() in written.lower() else [heard]
        text = re.sub(
            r"(?<!\w)(?:" + "|".join(map(re.escape, forms)) + r")(?!\w)",
            written.replace("\\", "\\\\"),
            text,
            flags=re.IGNORECASE,
        )
    return text


def apply_rules(
    text: str,
    vocabulary: Sequence[tuple[str, str]] = (),
    spoken_punctuation: bool = False,
) -> str:
    """The default dictation path: deterministic and effectively free."""
    cleaned = text.strip()
    if not cleaned:
        return ""

    cleaned = _HESITATION_SET_OFF_BY_PUNCTUATION.sub(" ", cleaned)
    cleaned = _FILLER_WITH_SURROUNDING_COMMAS.sub(" ", cleaned).strip()
    if not any(char.isalnum() for char in cleaned):
        return ""
    cleaned = _REPEAT_PATTERN.sub(r"\1", cleaned)
    cleaned = _LOOPED_NUMBER_MODIFIER.sub(r"\1", cleaned)
    cleaned = _LOOPED_PHRASE.sub(_collapse_loop, cleaned)
    cleaned = _LOOPED_WORD_OR_PAIR.sub(_collapse_loop, cleaned)
    for pattern, replacement in _LINE_COMMANDS:
        cleaned = pattern.sub(replacement, cleaned)
    if spoken_punctuation:
        for pattern, replacement in _SPOKEN_PUNCTUATION:
            cleaned = pattern.sub(replacement, cleaned)
    cleaned = apply_vocabulary(cleaned, vocabulary)

    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r" *\n *", "\n", cleaned)
    cleaned = _SPACE_BEFORE_PUNCTUATION.sub(r"\1", cleaned)
    cleaned = _COMMA_AFTER_PUNCTUATION.sub(r"\1", cleaned)
    cleaned = _COMMA_BEFORE_STOP.sub(r"\1", cleaned)
    cleaned = _DOUBLE_STOP.sub(".", cleaned)
    if spoken_punctuation:
        cleaned = _STOP_AFTER_A_QUESTION_OR_EXCLAMATION.sub(r"\1", cleaned)
    cleaned = _end_paragraphs(cleaned.strip())
    written_forms = [written.strip() for _, written in vocabulary if written.strip()]
    return _SENTENCE_START.sub(lambda match: _capitalise(match, written_forms), cleaned)


_EXPLICIT_EMAIL = re.compile(
    r"^\W*(?:please\s+)?(?:write|send|draft|compose)\s+(?:me\s+)?an?\s+email(?!\w)",
    re.IGNORECASE,
)
_GREETING_ADDRESSEE_AND_COMMA = re.compile(
    r"^\s*(?:hey|hi|hello|dear|good\s+(?:morning|afternoon|evening))"
    r"[^,.!?\n]{0,30},",
    re.IGNORECASE,
)
_CLOSINGS = (
    "thanks", "thank you", "best", "regards", "cheers", "let me know",
    "looking forward", "talk soon", "speak soon", "appreciate it",
)
_CLOSING = re.compile(r"(?<!\w)(?:" + "|".join(_CLOSINGS) + r")(?!\w)")
_SECOND_PERSON = re.compile(r"(?<!\w)(?:you|your|you're|yours)(?!\w)", re.IGNORECASE)

EMAIL_SCORE_HIGH = 0.8
EMAIL_SCORE_LOW = 0.3

_CLASSIFY_SYSTEM = (
    "You label dictated text. Reply with exactly EMAIL if the text is meant "
    "to be sent to someone as an email or message with a greeting and a "
    "sign-off. Reply with exactly TEXT for anything else — notes, search "
    "queries, code, chat messages, or thinking out loud. Reply with one word."
)


def email_score(text: str) -> float:
    """0 means certainly not an email, 1 certainly is."""
    stripped = text.strip()
    if not stripped:
        return 0.0
    if _EXPLICIT_EMAIL.search(stripped):
        return 1.0

    words = stripped.split()
    score = 0.0
    if _GREETING_ADDRESSEE_AND_COMMA.search(stripped):
        score += 0.45
    tail = " ".join(words[-12:]).lower()
    if _CLOSING.search(tail):
        score += 0.3
    elif _CLOSING.search(stripped.lower()):
        score += 0.15
    if len(words) >= 25:
        score += 0.15
    if len(words) >= 60:
        score += 0.05
    if _SECOND_PERSON.search(stripped):
        score += 0.1
    return min(1.0, score)


def classify_email(text: str, engine: LlmEngine) -> bool:
    """One short model call for the ambiguous band. Any failure means 'not an
    email' — inserting plain text where an email was wanted is a much smaller
    annoyance than the reverse."""
    try:
        reply = engine.generate(_CLASSIFY_SYSTEM, text.strip()[:600], max_new_tokens=3)
    except Exception as error:
        log.warning("email classification failed: %s", error_kind(error))
        return False
    return "EMAIL" in reply.strip().upper()


def detect_email(text: str, engine: LlmEngine | None = None) -> bool:
    score = email_score(text)
    if score >= EMAIL_SCORE_HIGH:
        return True
    if score <= EMAIL_SCORE_LOW or engine is None:
        return False
    return classify_email(text, engine)


_PLACEHOLDER = re.compile(r"\[[^\]\n]{1,40}\]|<[a-z ]{1,30}>", re.IGNORECASE)
_PREAMBLE = re.compile(
    r"^(?:sure|certainly|of course|here(?:'s| is)|okay|ok)\b[^\n:]{0,60}?"
    r"\b(?:e-?mail|message|draft|version|rewrite|formatted|text)\b[^\n:]{0,30}:\s*\n?",
    re.IGNORECASE,
)
_SUBJECT_LINE = re.compile(
    r"^[ \t]*[*#>]*[ \t]*subject[ \t]*:.*(?:\r?\n|$)", re.IGNORECASE
)
MIN_RETAINED_RATIO = 0.6

EMAIL_SYSTEM_PROMPT = (
    "You format dictated speech into an email. Keep every fact, request and "
    "commitment exactly as dictated. Never invent recipients, dates, "
    "numbers, deadlines, or promises that were not spoken. Never write a "
    "subject line — start at the greeting. Fix grammar and punctuation, "
    "remove filler words, and break the body into short paragraphs. Keep the "
    "speaker's own wording and tone wherever it already reads well. Reply "
    "with the email itself and nothing else — no commentary, no explanation, "
    "and never a bracketed placeholder of any kind."
)


def build_email_prompt(text: str) -> str:
    closing = (
        "End with a short closing line such as 'Thanks,' and do not sign "
        "a name after it."
    )
    return f"{closing}\n\nDictated text:\n{text.strip()}"


def _words(text: str) -> str:
    return " ".join(re.findall(r"[\w']+", text.lower()))


def postprocess_email(output: str, original: str) -> str | None:
    """Guardrails for the email pass.

    Unlike transcript cleanup there is no growth clamp — reformatting into
    paragraphs legitimately expands the text. The failure modes are the
    opposite ones: dropped content and placeholder tokens. Returns None when
    the reply cannot be trusted.

    The subject line is stripped rather than merely forbidden in the prompt,
    because a 1.5B model writes one anyway often enough to matter.
    """
    cleaned = output.strip()
    preamble = _PREAMBLE.match(cleaned)
    if preamble and _words(preamble.group()) not in _words(original):
        cleaned = cleaned[preamble.end() :].strip()
    cleaned = _SUBJECT_LINE.sub("", cleaned, count=1).strip()
    if cleaned.startswith('"') and cleaned.endswith('"') and len(cleaned) > 1:
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        return None
    if _PLACEHOLDER.search(cleaned):
        return None
    if len(cleaned) < MIN_RETAINED_RATIO * len(original.strip()):
        return None
    return cleaned


def format_email(text: str, engine: LlmEngine) -> str:
    """Rewrite as an email, falling back to the input if anything looks off."""
    original = text.strip()
    if not original:
        return ""
    max_new_tokens = int(64 + 2.5 * len(original.split()))
    try:
        output = engine.generate(
            EMAIL_SYSTEM_PROMPT, build_email_prompt(original), max_new_tokens
        )
    except Exception as error:
        log.warning("email formatting failed: %s", error_kind(error))
        return original
    return postprocess_email(output, original) or original


TEXT_MODE = "text"
EMAIL_MODE = "email"


def format_dictation(
    raw: str,
    engine: LlmEngine | None = None,
    force_email: bool = False,
    vocabulary: Sequence[tuple[str, str]] = (),
    spoken_punctuation: bool = False,
    detect: bool = True,
) -> tuple[str, str]:
    """Raw transcript in, text-to-insert and its mode out."""
    cleaned = apply_rules(raw, vocabulary, spoken_punctuation)
    if not cleaned:
        return "", TEXT_MODE
    wants_email = force_email or (
        detect and engine is not None and detect_email(cleaned, engine)
    )
    if not wants_email or engine is None:
        return cleaned, TEXT_MODE
    return format_email(cleaned, engine), EMAIL_MODE
