import pytest

from oat_notes.repetition import collapse_repeated_runs


def test_a_dictated_sentence_printed_five_times_collapses_to_one():
    sentence = "Thanks for the update."
    assert collapse_repeated_runs(" ".join([sentence] * 5)) == sentence


def test_a_long_meeting_loop_collapses():
    line = "The churn number looks high to me."
    assert collapse_repeated_runs(" ".join([line] * 30)) == line


def test_the_run_still_collapses_when_only_the_last_one_is_punctuated():
    assert (
        collapse_repeated_runs("let's ship it let's ship it let's ship it.")
        == "let's ship it"
    )


def test_capitalisation_does_not_hide_a_loop():
    assert collapse_repeated_runs("Send it over. send it over.") == "Send it over."


def test_a_phrase_said_twice_for_emphasis_survives():
    assert collapse_repeated_runs("thank you thank you") == "thank you thank you"
    assert collapse_repeated_runs("no no") == "no no"


def test_a_single_word_needs_three_before_it_reads_as_a_loop():
    assert collapse_repeated_runs("had had a point") == "had had a point"
    assert collapse_repeated_runs("yeah yeah yeah yeah") == "yeah"


def test_only_the_repeated_run_is_touched():
    assert (
        collapse_repeated_runs("First, the plan. The plan. The plan. Then we go.")
        == "First, the plan. Then we go."
    )


def test_text_without_repetition_is_returned_byte_for_byte():
    original = "We should  revisit the model assumptions on Tuesday."
    assert collapse_repeated_runs(original) == original


def test_lines_are_collapsed_independently():
    assert (
        collapse_repeated_runs("ship it. ship it. ship it.\nreally ship it")
        == "ship it.\nreally ship it"
    )


def test_empty_and_whitespace_are_left_alone():
    assert collapse_repeated_runs("") == ""
    assert collapse_repeated_runs("   ") == "   "


@pytest.mark.parametrize(
    "spoken",
    [
        "The code is five five five one two",
        "My pin is 0 0 0 7",
        "call 555 555 555 now",
        "it's twenty-one twenty-one twenty-one",
        "I don't know, I don't know if it works",
        "no, no, no, that's wrong",
    ],
)
def test_digits_and_ordinary_repeats_are_left_alone(spoken):
    assert collapse_repeated_runs(spoken) == spoken


@pytest.mark.parametrize(
    "spoken",
    ["Thank you, thank you, thank you.", "Come on, come on, come on!"],
)
def test_a_pair_said_three_times_is_ordinary_speech(spoken):
    assert collapse_repeated_runs(spoken) == spoken


def test_a_pair_said_four_times_is_a_loop():
    assert collapse_repeated_runs(" ".join(["Thank you."] * 4)) == "Thank you."


def test_a_loop_that_mentions_a_number_still_collapses():
    sentence = "We need 5 more seats."
    assert collapse_repeated_runs(" ".join([sentence] * 6)) == sentence


def test_a_long_phrase_said_twice_is_a_loop():
    phrase = "and that is what we decided on"
    assert collapse_repeated_runs(f"{phrase} {phrase}") == phrase


@pytest.mark.parametrize(
    "looped, collapsed",
    [
        ("oh, oh, oh, oh", "oh,"),
        ("Oh, oh, oh, oh, oh, oh, oh, oh.", "Oh,"),
        ("and then oh oh oh oh oh it broke", "and then oh it broke"),
    ],
)
def test_a_loop_of_oh_collapses(looped, collapsed):
    assert collapse_repeated_runs(looped) == collapsed


@pytest.mark.parametrize(
    "spoken",
    [
        "oh, oh, oh",
        "five oh oh oh oh",
        "oh oh oh oh seven",
        "extension 4 oh oh oh oh",
        "one one one one",
    ],
)
def test_oh_as_a_digit_and_other_numbers_survive(spoken):
    assert collapse_repeated_runs(spoken) == spoken


@pytest.mark.parametrize("word", ["point", "double", "triple"])
def test_a_loop_of_a_number_modifier_alone_collapses(word):
    assert collapse_repeated_runs(" ".join([word] * 30)) == word


def test_a_spoken_number_with_a_point_is_left_alone():
    said = "five point five point five point five"
    assert collapse_repeated_runs(said) == said
