import pytest

from oat_notes.dictation.format import (
    EMAIL_MODE,
    EMAIL_SCORE_HIGH,
    EMAIL_SCORE_LOW,
    TEXT_MODE,
    apply_rules,
    apply_vocabulary,
    detect_email,
    email_score,
    format_dictation,
    format_email,
    postprocess_email,
    vocabulary_hotwords,
)


class FakeEngine:
    """Stands in for LlmEngine — the seam every LLM test in this repo uses."""

    def __init__(self, reply="", explode=False):
        self.reply = reply
        self.explode = explode
        self.calls = []

    def generate(self, system_prompt, prompt, max_new_tokens):
        if self.explode:
            raise RuntimeError("model unavailable")
        self.calls.append((system_prompt, prompt, max_new_tokens))
        return self.reply


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("um so I think we should ship it", "So I think we should ship it"),
        ("uh, the build is green", "The build is green"),
        ("it's, um, mostly done", "It's mostly done"),
        ("the the deployment failed", "The deployment failed"),
        ("I I I need more coffee", "I need more coffee"),
        ("  lots   of   space  ", "Lots of space"),
        ("hello world", "Hello world"),
        ("", ""),
        ("   ", ""),
    ],
)
def test_rule_cleanup(raw, expected):
    assert apply_rules(raw) == expected


def test_legitimate_double_words_survive():
    assert apply_rules("I had had enough") == "I had had enough"
    assert apply_rules("the thing that that team built") == (
        "The thing that that team built"
    )


def test_fillers_inside_words_are_left_alone():
    assert apply_rules("the summary is umbrella shaped") == (
        "The summary is umbrella shaped"
    )


def test_no_trailing_period_is_invented():
    assert apply_rules("weather in london tomorrow") == "Weather in london tomorrow"


def test_spoken_line_commands():
    assert apply_rules("first line new line second line") == (
        "First line\nsecond line"
    )
    assert apply_rules("one new paragraph two") == "One\n\nTwo"


def test_spoken_punctuation_is_off_by_default():
    assert apply_rules("the period was short") == "The period was short"
    assert apply_rules("that works period", spoken_punctuation=True) == "That works."


def test_spoken_punctuation_when_enabled():
    assert apply_rules(
        "are you free comma tomorrow question mark", spoken_punctuation=True
    ) == "Are you free, tomorrow?"


def test_vocabulary_substitution_is_whole_word_and_case_insensitive():
    vocabulary = (("oat notes", "Oat Notes"), ("sherpa", "sherpa-onnx"))
    assert apply_vocabulary("i use OAT NOTES daily", vocabulary) == (
        "i use Oat Notes daily"
    )
    assert apply_vocabulary("sherpanoise", vocabulary) == "sherpanoise"


def test_vocabulary_runs_inside_apply_rules():
    assert apply_rules("um ask ada about it", (("ada", "Ada"),)) == (
        "Ask Ada about it"
    )


def test_vocabulary_ignores_blank_entries():
    assert apply_vocabulary("hello", (("", "x"), ("  ", "y"))) == "hello"


def test_vocabulary_hotwords_are_the_written_forms_once_each():
    vocabulary = (("ada", "Ada"), ("oat notes", "Oat Notes"), ("aider", "Ada"), ("", "x"))
    assert vocabulary_hotwords(vocabulary) == "Ada, Oat Notes"
    assert vocabulary_hotwords(()) is None


def test_vocabulary_replacement_with_backslashes_is_literal():
    assert apply_vocabulary("path", (("path", r"C:\temp"),)) == r"C:\temp"


@pytest.mark.parametrize(
    "text",
    [
        (
            "Hey Sarah, following up on the deployment we talked about yesterday. "
            "I think we should push it to Thursday so QA has time to run the full "
            "suite. Let me know if that works for you."
        ),
        (
            "Hi team, quick update on the migration. We finished the first half "
            "this morning and the rest should land by Friday afternoon. Thanks for "
            "your patience with the downtime while we sorted the indexes out."
        ),
        "write an email to Dave about the invoice",
    ],
)
def test_obvious_emails_score_high(text):
    assert email_score(text) >= EMAIL_SCORE_HIGH


@pytest.mark.parametrize(
    "text",
    [
        "hey can you check this",
        "weather in london tomorrow",
        "git rebase interactive head three",
        "remind me to buy milk",
        "",
    ],
)
def test_obvious_non_emails_score_low(text):
    assert email_score(text) <= EMAIL_SCORE_LOW


def test_salutation_needs_an_addressee_and_a_comma():
    assert email_score("Hey Sarah, thanks") > email_score("Hey can you check this")


def test_explicit_request_is_decisive():
    assert email_score("send an email to legal") == 1.0


def test_high_score_skips_the_model_entirely():
    engine = FakeEngine(reply="TEXT")
    text = (
        "Hey Sarah, following up on the deployment. I think we should push it "
        "to Thursday so QA has time to run the suite. Let me know if that works."
    )
    assert detect_email(text, engine) is True
    assert engine.calls == []


def test_low_score_skips_the_model_entirely():
    engine = FakeEngine(reply="EMAIL")
    assert detect_email("weather in london", engine) is False
    assert engine.calls == []


def test_ambiguous_text_asks_the_model():
    engine = FakeEngine(reply="EMAIL")
    text = "Hi team, quick update: the build is green."
    assert EMAIL_SCORE_LOW < email_score(text) < EMAIL_SCORE_HIGH
    assert detect_email(text, engine) is True
    assert len(engine.calls) == 1


def test_ambiguous_text_without_a_model_stays_plain():
    text = "Hi team, quick update: the build is green."
    assert detect_email(text, None) is False


def test_classifier_failure_falls_back_to_plain_text():
    assert detect_email("Hi team, quick update: the build is green.", FakeEngine(explode=True)) is False


def test_placeholder_output_is_rejected():
    assert postprocess_email("Hi Dave,\n\nThanks.\n\n[Your Name]", "Hi Dave thanks") is None
    assert postprocess_email("Hi <recipient>, thanks", "Hi Dave thanks") is None


def test_truncated_output_is_rejected():
    original = "a" * 100
    assert postprocess_email("short", original) is None


def test_expanded_output_is_accepted():
    original = "hey dave the build is green"
    expanded = "Hi Dave,\n\nJust letting you know the build is green.\n\nThanks,"
    assert postprocess_email(expanded, original) == expanded


@pytest.mark.parametrize(
    "reply",
    [
        "Subject: Build status\n\nHi Dave,\n\nThe build is green and ready.",
        "subject: build status\nHi Dave,\n\nThe build is green and ready.",
        "**Subject:** Build status\n\nHi Dave,\n\nThe build is green and ready.",
        "Sure, here is the email:\nSubject: Build\n\nHi Dave,\n\nThe build is green and ready.",
    ],
)
def test_subject_lines_are_stripped(reply):
    cleaned = postprocess_email(reply, "hey dave the build is green and ready")
    assert cleaned is not None
    assert "ubject" not in cleaned
    assert cleaned.startswith("Hi Dave,")


def test_a_body_mentioning_a_subject_is_left_alone():
    body = "Hi Dave,\n\nThe subject: line in your draft looks wrong to me."
    assert postprocess_email(body, "hey dave the subject line looks wrong") == body


def test_assistant_preamble_is_stripped():
    assert postprocess_email(
        "Sure, here is the email:\nHi Dave,\n\nThe build is green.",
        "hey dave the build is green",
    ) == "Hi Dave,\n\nThe build is green."


def test_empty_output_is_rejected():
    assert postprocess_email("   ", "something") is None


def test_format_email_falls_back_on_a_bad_reply():
    original = "Hey Dave, the build is green and ready to go out today."
    assert format_email(original, FakeEngine(reply="[Your Name]")) == original


def test_format_email_falls_back_when_the_model_throws():
    original = "Hey Dave, the build is green."
    assert format_email(original, FakeEngine(explode=True)) == original


def test_the_model_is_told_not_to_sign_a_name():
    engine = FakeEngine(reply="Hi Dave,\n\nThe build is green and ready.\n\nThanks,")
    format_email("Hey Dave the build is green and ready", engine)
    assert "do not sign a name" in engine.calls[0][1]


def test_plain_dictation_never_touches_the_model():
    engine = FakeEngine(reply="should not be used")
    text, mode = format_dictation("um, git status please", engine=engine)
    assert (text, mode) == ("Git status please", TEXT_MODE)
    assert engine.calls == []


def test_detected_email_is_formatted():
    formatted = (
        "Hi Sarah,\n\nFollowing up on the deployment — I think we should push "
        "it to Thursday so QA has time to run the full suite.\n\nLet me know "
        "if that works for you.\n\nThanks,"
    )
    engine = FakeEngine(reply=formatted)
    raw = (
        "Hey Sarah, following up on the deployment. I think we should push it "
        "to Thursday so QA has time to run the suite. Let me know if that works."
    )
    text, mode = format_dictation(raw, engine=engine)
    assert mode == EMAIL_MODE and text == formatted


def test_force_email_overrides_detection():
    engine = FakeEngine(reply="Hi,\n\nThe build is green and ready to ship.\n\nThanks,")
    _, mode = format_dictation(
        "the build is green and ready to ship", engine=engine, force_email=True
    )
    assert mode == EMAIL_MODE


def test_force_email_without_a_loaded_model_still_inserts_text():
    text, mode = format_dictation("the build is green", engine=None, force_email=True)
    assert (text, mode) == ("The build is green", TEXT_MODE)


def test_detection_can_be_disabled():
    engine = FakeEngine(reply="should not be used")
    raw = (
        "Hey Sarah, following up on the deployment. I think we should push it "
        "to Thursday so QA has time. Let me know if that works for you."
    )
    _, mode = format_dictation(raw, engine=engine, detect=False)
    assert mode == TEXT_MODE and engine.calls == []


def test_empty_dictation_produces_nothing():
    assert format_dictation("   ", engine=FakeEngine()) == ("", TEXT_MODE)


def test_a_looped_phrase_is_collapsed_before_it_reaches_the_target_window():
    assert (
        apply_rules("Thanks for the update. Thanks for the update. Thanks for the update.")
        == "Thanks for the update."
    )


def test_collapsing_a_loop_leaves_deliberate_repetition_alone():
    assert apply_rules("no no, that won't work") == "No no, that won't work"


def test_a_paragraph_break_ends_the_sentence_before_it():
    assert apply_rules("I think we should ship it new paragraph thanks") == (
        "I think we should ship it.\n\nThanks"
    )
    assert apply_rules("So that is done. New paragraph. Next point") == (
        "So that is done.\n\nNext point"
    )


def test_punctuation_before_a_line_command_is_the_users():
    assert apply_rules("hello sarah, new line thanks for the update") == (
        "Hello sarah,\nthanks for the update"
    )


def test_short_paragraphs_get_no_invented_full_stop():
    assert apply_rules("hi dave new paragraph the build is green") == (
        "Hi dave\n\nThe build is green"
    )


def test_doubled_punctuation_is_collapsed():
    assert apply_rules("that works., and so does this") == "That works. and so does this"
    assert apply_rules("no,, wait") == "No, wait"
    assert apply_rules("done. . next") == "Done. next"
    assert apply_rules("well... maybe") == "Well... maybe"


def test_spoken_quotes_parens_and_dashes():
    assert apply_rules(
        "he said open quote fine close quote and left", spoken_punctuation=True
    ) == 'He said "fine" and left'
    assert apply_rules(
        "the total open paren before tax close paren is ten", spoken_punctuation=True
    ) == "The total (before tax) is ten"
    assert apply_rules("a dash b", spoken_punctuation=True) == "A-b"


def test_a_correct_transcript_is_not_expanded_a_second_time():
    vocabulary = (("oat", "Oat Notes"), ("notes", "Oat Notes"), ("sherpa", "sherpa-onnx"))
    text = "Oat Notes uses sherpa-onnx, and oat notes is new."
    assert apply_vocabulary(text, vocabulary) == (
        "Oat Notes uses sherpa-onnx, and Oat Notes is new."
    )
    assert apply_vocabulary("oat and sherpa", vocabulary) == "Oat Notes and sherpa-onnx"


def test_repeated_digits_survive_dictation_cleanup():
    assert apply_rules("my pin is 0 0 0 7") == "My pin is 0 0 0 7"
    assert apply_rules("dial five five five") == "Dial five five five"


@pytest.mark.parametrize(
    "text",
    [
        "The new line of products launches Friday.",
        "Add a new line item to the budget.",
        "Each new paragraph starts with an indent.",
        "Take him to the ER now.",
        "The part is 5 mm wide.",
        "I met him in Ah Kim's shop.",
        "Uh-huh, that works.",
        "Uh-oh, the server is down.",
        "She gave her her keys.",
        "The problem was was the cable.",
        "I will will the estate to him.",
        "My number is five five five one two one two.",
        "The code is 5 5 5 1 2.",
        "The code is one one one one.",
        "Call 415 555 555 5555.",
        "The sum is 1 000 000 000.",
        "I visited Walla Walla last year.",
        "We saw Duran Duran in New York, New York.",
        "Bye bye.",
        "Go go go!",
        "It was so so good.",
        "I'm very very very happy.",
        "The ratio is 3 to 1, 3 to 1.",
        "Thank you, thank you, thank you.",
        "Use .NET for this.",
        "Open the .env file.",
        "It costs .5 dollars.",
        "We are done. .env is next.",
        "iPhone sales are up.",
        "bob@example.com is my address.",
    ],
)
def test_correct_words_are_not_rewritten(text):
    assert apply_rules(text) == text


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("The ER was full, er, packed.", "The ER was full, packed."),
        ("Mm, sounds good.", "Sounds good."),
        ("So we left, um, and then, uh, came back.", "So we left and then came back."),
        ("To to be honest, we we are done.", "To be honest, we are done."),
        ("go go go go!", "Go!"),
        ("Hi Sarah, new line. Thanks.", "Hi Sarah,\nThanks."),
        ("That is all. New paragraph. Next point", "That is all.\n\nNext point"),
    ],
)
def test_hesitations_stutters_and_commands_are_still_cleaned(raw, expected):
    assert apply_rules(raw) == expected


@pytest.mark.parametrize(
    "vocabulary, raw",
    [
        ((("oat", "Oat Notes"),), "Oat Notes is open"),
        ((("notes", "Oat Notes"),), "Oat Notes is open"),
        ((("iphone", "iPhone"),), "iPhone is here"),
    ],
)
def test_vocabulary_is_not_applied_to_its_own_written_form(vocabulary, raw):
    assert apply_rules(raw, vocabulary) == raw


def test_a_vocabulary_spelling_keeps_its_lowercase_start():
    assert apply_rules("npm install fails", (("npm", "npm"),)) == "npm install fails"


@pytest.mark.parametrize(
    "text",
    [
        "Don't send an email to the client until legal signs off.",
        "I need to write an email later about the budget.",
        "Remind me to send an email to Bob.",
        "How do I draft an email in Outlook?",
    ],
)
def test_mentioning_an_email_is_not_asking_for_one(text):
    assert email_score(text) <= EMAIL_SCORE_LOW


def test_closings_match_whole_words_only():
    assert email_score("Hi Bob, the bestseller list is out") == email_score(
        "Hi Bob, the list is out"
    )


@pytest.mark.parametrize(
    "body",
    [
        "Here is what I need from you:\nThe signed contract by Friday.",
        "Here is the plan:\nWe ship Monday and review on Friday.",
    ],
)
def test_a_first_line_that_was_dictated_is_not_taken_for_a_preamble(body):
    assert postprocess_email(body, body.replace("\n", " ")) == body


@pytest.mark.parametrize("raw", ["Um.", "Hmm, um.", "Uh...", "."])
def test_a_dictation_of_only_hesitation_is_empty(raw):
    assert apply_rules(raw) == ""


def test_a_short_vocabulary_spelling_only_matches_a_whole_word():
    vocabulary = (("go lang", "go"),)
    assert apply_rules("good morning team", vocabulary) == "Good morning team"
    assert apply_rules("go is fine", vocabulary) == "go is fine"


def test_millimetres_in_a_list_of_units_are_kept():
    assert apply_rules("We use cm, mm, and m.") == "We use cm, mm, and m."


def test_a_letter_used_as_a_name_is_not_a_stutter():
    assert apply_rules("We raised a Series A a year ago.") == "We raised a Series A a year ago."
    assert apply_rules("It was a a year ago.") == "It was a year ago."
