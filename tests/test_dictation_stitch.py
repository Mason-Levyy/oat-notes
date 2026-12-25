import pytest

from oat_notes.dictation.format import apply_rules
from oat_notes.dictation.stitch import Piece, stitch_pieces

CLAUSE_GAP = 0.7
SENTENCE_GAP = 1.2


def stitch(*pieces):
    return stitch_pieces(list(pieces), CLAUSE_GAP, SENTENCE_GAP)


def test_a_breath_does_not_end_the_sentence():
    assert stitch(
        Piece("So I was thinking."),
        Piece("That we should ship on Thursday.", pause_before=0.3),
    ) == "So I was thinking that we should ship on Thursday."


def test_a_long_pause_does_end_the_sentence():
    assert stitch(
        Piece("Let's ship on Thursday"),
        Piece("QA needs the time.", pause_before=1.5),
    ) == "Let's ship on Thursday. QA needs the time."


def test_a_medium_pause_trusts_whisper():
    assert stitch(
        Piece("Let's ship on Thursday."),
        Piece("QA needs the time.", pause_before=0.9),
    ) == "Let's ship on Thursday. QA needs the time."
    assert stitch(
        Piece("Let's ship on Thursday"),
        Piece("if QA has the time.", pause_before=0.9),
    ) == "Let's ship on Thursday if QA has the time."


def test_a_forced_split_carries_no_pause_and_so_never_breaks():
    assert stitch(
        Piece("The number we saw yesterday."),
        Piece("Was high to me.", pause_before=0.0),
    ) == "The number we saw yesterday was high to me."


def test_the_pronoun_i_keeps_its_capital():
    assert stitch(
        Piece("When it lands."),
        Piece("I'll let you know.", pause_before=0.2),
    ) == "When it lands I'll let you know."


def test_an_acronym_keeps_its_capitals():
    assert stitch(
        Piece("Hand it to."),
        Piece("QA first.", pause_before=0.2),
    ) == "Hand it to QA first."


def test_a_question_or_exclamation_still_ends_the_sentence():
    assert stitch(Piece("Does that work?"), Piece("Great.", pause_before=0.2)) == (
        "Does that work? Great."
    )


def test_an_ellipsis_trails_off_into_the_next_words():
    assert stitch(Piece("Well..."), Piece("Maybe.", pause_before=0.2)) == "Well... maybe."


def test_no_full_stop_is_invented_for_a_short_fragment():
    assert stitch(Piece("Okay"), Piece("let's go with option B.", pause_before=2.0)) == (
        "Okay Let's go with option B."
    )


def test_empty_pieces_are_skipped():
    assert stitch(Piece(""), Piece("hello", pause_before=0.1), Piece("  ")) == "hello"
    assert stitch() == ""


@pytest.mark.parametrize("pause", [0.0, 0.3, 0.69])
def test_anything_under_the_clause_gap_continues(pause):
    assert stitch(Piece("One."), Piece("And two.", pause_before=pause)) == "One and two."


@pytest.mark.parametrize(
    "first, second, expected",
    [
        ("We are meeting with.", "Sarah on Monday.", "We are meeting with Sarah on Monday."),
        ("I will fly to.", "Boston next week.", "I will fly to Boston next week."),
        ("Send it to the team on.", "Friday.", "Send it to the team on Friday."),
        ("The API uses.", "OpenAI's model.", "The API uses OpenAI's model."),
        ("We saw.", "Will and May.", "We saw Will and May."),
        ("It was fine.", "The end.", "It was fine the end."),
        ("Hello sarah.", "New line.", "Hello sarah. New line."),
    ],
)
def test_a_continuation_only_lowercases_ordinary_words(first, second, expected):
    assert stitch(Piece(first), Piece(second)) == expected


@pytest.mark.parametrize(
    "first, second, expected",
    [
        ("I'll send it.", "Tomorrow morning.", "I'll send it tomorrow morning."),
        ("We need to.", "Ship this week.", "We need to ship this week."),
        ("The build is.", "Broken again.", "The build is broken again."),
        ("Can you.", "Check the logs?", "Can you check the logs?"),
        ("We think it.", "Will be fine.", "We think it will be fine."),
        ("We really.", "Don't know.", "We really don't know."),
    ],
)
def test_an_ordinary_word_loses_its_capital_mid_sentence(first, second, expected):
    assert stitch(Piece(first), Piece(second)) == expected


@pytest.mark.parametrize(
    "second",
    [
        "I, for one, agree.",
        "I'd say so.",
        "I’m sure.",
        "GitHub is down.",
        "NASA called.",
        "Friday works.",
        "March works.",
        "Priya agreed.",
        "New York works.",
        "Will, are you there?",
    ],
)
def test_a_continuation_keeps_a_capital_that_means_something(second):
    assert stitch(Piece("We saw"), Piece(second)) == f"We saw {second}"


@pytest.mark.parametrize(
    "second",
    [
        "Drew about it.",
        "Guy tomorrow.",
        "Long and Price.",
        "Little agreed.",
        "Best agreed.",
        "Field agreed.",
        "Fields agreed.",
        "Day agreed.",
        "Love agreed.",
        "House agreed.",
        "Chance agreed.",
        "Skip agreed.",
        "Teams this week.",
        "Windows machines.",
        "Drive has it.",
        "Docs has it.",
        "Pages has it.",
        "Office has it.",
        "Will need to approve it.",
        "Will have it.",
    ],
)
def test_a_word_that_is_often_a_name_keeps_its_capital(second):
    assert stitch(Piece("We saw"), Piece(second)) == f"We saw {second}"


def test_a_word_capitalised_mid_sentence_elsewhere_is_a_name():
    assert stitch(
        Piece("Then we asked."), Piece("Check about it."), Piece("Ask Check too.", 2.0)
    ) == "Then we asked Check about it. Ask Check too."


def test_a_vocabulary_spelling_keeps_its_capital():
    stitched = stitch_pieces(
        [Piece("It lives in."), Piece("Box now.")], CLAUSE_GAP, SENTENCE_GAP, "Box, Oat"
    )
    assert stitched == "It lives in Box now."


@pytest.mark.parametrize("stray", [".", "...", "?"])
def test_a_chunk_of_only_punctuation_is_dropped(stray):
    assert stitch(Piece(stray), Piece("And then.")) == "And then."
    assert stitch(Piece("We left."), Piece(stray)) == "We left."
    assert stitch(Piece(stray)) == ""


@pytest.mark.parametrize(
    "opening",
    ["iPhone sales rose.", "bob@example.com is mine.", "kubectl is great."],
)
def test_a_long_pause_keeps_a_spelling_that_starts_lowercase(opening):
    pieces = [Piece("We are done now."), Piece(opening, 2.0)]
    stitched = stitch_pieces(pieces, 0.7, 1.2, "iPhone, kubectl")
    assert stitched == f"We are done now. {opening}"


@pytest.mark.parametrize("pause", [0.3, 0.9])
def test_a_pause_after_the_does_not_make_new_line_a_command(pause):
    pieces = [Piece("The."), Piece("New line is here.", pause)]
    stitched = stitch_pieces(pieces, 0.7, 1.2)
    assert apply_rules(stitched) == "The new line is here."


@pytest.mark.parametrize(
    "before, after",
    [
        ("Add another.", "New line to the file."),
        ("Add this.", "New line to the file."),
    ],
)
def test_a_pause_after_a_determiner_does_not_make_a_line_break(before, after):
    pieces = [Piece(before), Piece(after, pause_before=1.0)]
    assert "\n" not in apply_rules(stitch_pieces(pieces, 0.6, 2.0))


def test_new_line_said_after_a_sentence_ending_in_that_is_still_a_command():
    pieces = [Piece("I like that."), Piece("New line.", pause_before=1.0)]
    assert apply_rules(stitch_pieces(pieces, 0.6, 2.0)) == "I like that."
