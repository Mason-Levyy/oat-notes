import threading
import time

import pytest

from oat_notes.cleanup import (
    BACKLOG_CAP,
    DROP_TOKEN,
    CleanupWorker,
    build_prompt,
    looks_disfluent,
    postprocess_output,
)
from oat_notes.fillers import remove_fillers


class FakeCleaner:
    """Stands in for TranscriptCleaner — no model download or inference.
    Records the context each call receives so tests can assert on it."""

    def __init__(self, transform):
        self._transform = transform
        self.calls = []

    def clean(self, text, before=(), after=()):
        self.calls.append((text, tuple(before), tuple(after)))
        return self._transform(text)


def model_worker(cleaner, on_cleaned, **kwargs):
    """A worker that sends every line to the model."""
    return CleanupWorker(cleaner, on_cleaned, needs_model=lambda text: True, **kwargs)


def drain(worker, submissions):
    for line_id, text in submissions:
        worker.submit(line_id, text)
    worker.start()
    worker.finish()


def test_postprocess_keeps_a_normal_cleaned_reply():
    original = "So, um, the budget is fine."
    assert postprocess_output(" So the budget is fine. ", original) == (
        "So the budget is fine."
    )


def test_postprocess_unwraps_a_quoted_reply():
    assert postprocess_output('"Hello there."', "Hello, um, there.") == "Hello there."


def test_postprocess_strips_a_line_label_prefix():
    assert postprocess_output("LINE: the budget is fine", "um the budget is fine") == (
        "the budget is fine"
    )


def test_postprocess_drop_token_drops_the_line():
    assert postprocess_output(DROP_TOKEN, "Um, uh.") is None
    assert postprocess_output(f" {DROP_TOKEN}. ", "Hmm.") is None


def test_postprocess_drop_token_inside_a_sentence_is_not_a_drop():
    reply = f"He said {DROP_TOKEN} during the standup meeting yesterday"
    assert postprocess_output(reply, "He said drop during the standup meeting yesterday")


def test_postprocess_empty_reply_keeps_the_original():
    assert postprocess_output("   ", "keep me") == "keep me"


def test_postprocess_invented_content_keeps_the_original():
    original = "short line"
    invented = (
        "this reply is far longer than the original line and is clearly"
        " invented content the model made up"
    )
    assert postprocess_output(invented, original) == original


def test_build_prompt_without_context_is_just_the_line():
    assert build_prompt("hello") == "hello"


def test_build_prompt_frames_the_target_between_neighbours():
    prompt = build_prompt("target", before=["p1", "p2"], after=["n1", "n2"])
    assert "PREV: p1" in prompt and "PREV: p2" in prompt
    assert "LINE: target" in prompt
    assert "NEXT: n1" in prompt and "NEXT: n2" in prompt


def test_worker_cleans_and_records_results():
    events = []
    cleaner = FakeCleaner(str.upper)
    worker = model_worker(cleaner, lambda i, t: events.append((i, t)))
    drain(worker, [(0, "hello"), (1, "world")])

    assert worker.results() == {0: "HELLO", 1: "WORLD"}
    assert events == [(0, "HELLO"), (1, "WORLD")]


def test_worker_feeds_cleaned_prior_and_raw_future_context():
    cleaner = FakeCleaner(str.upper)
    worker = model_worker(cleaner, lambda i, t: None, context_before=2, context_after=2)
    drain(worker, [(i, ch) for i, ch in enumerate(["a", "b", "c", "d", "e"])])

    assert cleaner.calls == [
        ("a", (), ("b", "c")),
        ("b", ("A",), ("c", "d")),
        ("c", ("A", "B"), ("d", "e")),
        ("d", ("B", "C"), ("e",)),
        ("e", ("C", "D"), ()),
    ]


def test_worker_excludes_dropped_lines_from_prior_context():
    cleaner = FakeCleaner(lambda t: None if t == "junk" else t.upper())
    worker = model_worker(cleaner, lambda i, t: None, context_before=3, context_after=0)
    drain(worker, [(0, "hello"), (1, "junk"), (2, "there"), (3, "friend")])

    last = cleaner.calls[-1]
    assert last[0] == "friend"
    assert last[1] == ("HELLO", "THERE")


def test_worker_skips_unchanged_lines():
    events = []
    worker = model_worker(FakeCleaner(lambda t: t), lambda i, t: events.append((i, t)))
    drain(worker, [(0, "already clean")])

    assert worker.results() == {}
    assert events == []


def test_worker_records_dropped_lines_as_none():
    worker = model_worker(FakeCleaner(lambda t: None), lambda i, t: None)
    drain(worker, [(3, "asdfjkl")])

    assert worker.results() == {3: None}


def test_worker_error_leaves_line_raw_and_hides_captured_words(caplog):
    def boom(text):
        raise RuntimeError("captured words must stay private")

    events = []
    worker = model_worker(FakeCleaner(boom), lambda i, t: events.append(t))
    drain(worker, [(0, "hello")])

    assert worker.results() == {}
    assert events == []
    assert "RuntimeError" in caplog.text
    assert "captured words must stay private" not in caplog.text


def test_worker_backlog_beyond_the_cap_keeps_the_rules_result_and_is_counted(caplog):
    caplog.set_level("INFO")
    cleaner = FakeCleaner(str.upper)
    worker = model_worker(cleaner, lambda i, t: None)
    drain(worker, [(index, f"um line {index}") for index in range(140)])

    results = worker.results()
    assert len(results) == 140
    assert [call[0] for call in cleaner.calls] == [
        f"line {index}" for index in range(140 - BACKLOG_CAP, 140)
    ]
    assert results[0] == "line 0"
    assert results[139] == "LINE 139"
    assert f"{140 - BACKLOG_CAP} skipped" in caplog.text
    assert "line 139" not in caplog.text


def test_worker_age_fallback_cleans_a_line_when_no_future_arrives():
    results = []
    cleaner = FakeCleaner(str.upper)
    worker = model_worker(
        cleaner, lambda i, t: results.append((i, t)), context_after=2, max_wait_seconds=0.0
    )
    worker.start()
    worker.submit(0, "hello")
    deadline = time.monotonic() + 3.0
    while not results and time.monotonic() < deadline:
        time.sleep(0.05)
    worker.finish()

    assert results == [(0, "HELLO")]
    assert cleaner.calls[0] == ("hello", (), ())


def test_filler_rules_publish_at_once_without_the_model():
    cleaner = FakeCleaner(str.upper)
    events = []
    worker = CleanupWorker(cleaner, lambda i, t: events.append((i, t)))
    worker.submit(0, "Um, we we ship on Friday.")
    worker.submit(1, "Uh.")

    assert events == [(0, "We ship on Friday."), (1, None)]
    worker.start()
    worker.finish()
    assert cleaner.calls == []
    assert worker.results() == {0: "We ship on Friday.", 1: None}


@pytest.mark.parametrize(
    "text",
    [
        "Take them to the ER.",
        "It is 5 mm wide.",
        "Uh-huh.",
        "Mhm.",
        "Uh oh.",
        "We had had enough.",
        "I know that that works.",
        "No, no, not that one.",
        "I told you you were right.",
    ],
)
def test_filler_rules_leave_meaningful_words_alone(text):
    worker = CleanupWorker(
        FakeCleaner(str.upper), lambda i, t: None, needs_model=lambda line: False
    )
    drain(worker, [(0, text)])

    assert worker.results() == {}


@pytest.mark.parametrize(
    "text",
    [
        "It was, like, a week.",
        "We should- we should ship Monday.",
        "I want... I want to ship Monday.",
        "So, you know, we ship Monday.",
        "I, I think so.",
        "we should we should go",
        "Hmm.",
        "Thanks for watching!",
    ],
)
def test_disfluent_lines_go_to_the_model(text):
    assert looks_disfluent(text)


@pytest.mark.parametrize(
    "text",
    ["", "Yeah.", "I like it.", "The budget is fine.", "We had had enough.", "It is 5 mm."],
)
def test_clean_lines_do_not_go_to_the_model(text):
    assert not looks_disfluent(text)


COMMITMENT = (
    "I will send the signed contract to the vendor by Friday and then "
    "update the budget sheet for you."
)


@pytest.mark.parametrize(
    "reply",
    [
        "Yes.",
        "I'm sorry, I can't help with that.",
        "Sounds good, let's circle back on the roadmap next week.",
        f"Here is the cleaned line: {COMMITMENT}",
        f"{COMMITMENT}\nNEXT: ok",
        COMMITMENT.replace("I will", "I will not"),
        COMMITMENT.replace("Friday", "Friday 5"),
    ],
)
def test_postprocess_rejects_destructive_rewrites(reply):
    assert postprocess_output(reply, COMMITMENT) == COMMITMENT


def test_postprocess_accepts_removing_filler_phrases_and_repeats():
    original = "So, like, you know, we should we should ship it."
    assert postprocess_output("So we should ship it.", original) == "So we should ship it."


@pytest.mark.parametrize("reply", [DROP_TOKEN, "DROP", "[drop]", "Drop."])
def test_postprocess_ignores_a_drop_of_real_speech(reply):
    assert postprocess_output(reply, "Yes, do it.") == "Yes, do it."


@pytest.mark.parametrize("reply", ["DROP", "[drop]", " [Drop]. "])
def test_postprocess_honours_any_spelling_of_drop_for_filler(reply):
    assert postprocess_output(reply, "Hmm.") is None
    assert postprocess_output(reply, "Thanks for watching!") is None


def test_postprocess_never_writes_the_drop_token_into_a_line():
    assert postprocess_output(f"Yes, do it. {DROP_TOKEN}", "Yes, do it.") == "Yes, do it."


def test_following_context_survives_a_backlog():
    def slow(text):
        time.sleep(0.02)
        return text

    cleaner = FakeCleaner(slow)
    worker = model_worker(cleaner, lambda i, t: None, max_wait_seconds=0.0)
    for index, text in enumerate("abcdef"):
        worker.submit(index, text)
    worker.start()
    worker.finish()

    assert [len(call[2]) for call in cleaner.calls] == [2, 2, 2, 2, 1, 0]


class StuckCleaner:
    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def clean(self, text, before=(), after=()):
        self.calls += 1
        self.entered.set()
        self.release.wait(5.0)
        return text.upper()


@pytest.mark.parametrize("stop", ["finish", "cancel"])
def test_stopping_does_not_wait_for_a_stuck_model(stop):
    cleaner = StuckCleaner()
    events = []
    worker = model_worker(cleaner, lambda i, t: events.append(t), context_after=0)
    worker.start()
    for index in range(4):
        worker.submit(index, f"line {index}")
    assert cleaner.entered.wait(2.0)

    started = time.monotonic()
    if stop == "finish":
        worker.finish(deadline=0.1)
    else:
        worker.cancel()
    assert time.monotonic() - started < 1.0

    cleaner.release.set()
    worker._thread.join(2.0)
    assert not worker._thread.is_alive()
    assert events == [] and worker.results() == {}
    assert cleaner.calls == 1


@pytest.mark.parametrize(
    "text",
    [
        "We covered World War I, I think.",
        "Neither do I, I just assumed.",
        "We went with Option A, a new vendor.",
        "She gave it an A, a first for him.",
        "Uh uh.",
        "Uh, uh, absolutely not.",
    ],
)
def test_filler_rules_keep_words_split_by_a_comma_and_spoken_refusals(text):
    assert remove_fillers(text) == text


def test_filler_rules_do_not_capitalise_a_mixed_case_word():
    assert remove_fillers("Um, iPhone sales are up.") == "iPhone sales are up."
    assert remove_fillers("Um, i'm sure.") == "I'm sure."


@pytest.mark.parametrize("text", ["Uh uh.", "Uh, uh.", "Uh-uh."])
def test_a_spoken_refusal_is_neither_sent_nor_dropped(text):
    assert not looks_disfluent(text)
    assert postprocess_output(DROP_TOKEN, text) == text


def test_postprocess_keeps_a_spoken_refusal_inside_a_line():
    original = "Uh uh, we are not going to ship it, um, this week."
    assert postprocess_output("We are not going to ship it this week.", original) == original


@pytest.mark.parametrize(
    "old, new",
    [
        (" by Friday", ""),
        ("Friday", "Monday"),
        ("signed", "unsigned"),
    ],
)
def test_postprocess_rejects_changed_words_and_lost_days(old, new):
    assert postprocess_output(COMMITMENT.replace(old, new), COMMITMENT) == COMMITMENT


@pytest.mark.parametrize(
    "fact",
    ["fifteen percent", "in March", "tomorrow", "twenty dollars", "the third", "at noon"],
)
def test_postprocess_never_deletes_a_fact(fact):
    original = f"We can offer the renewal to the whole team {fact} if they sign the form."
    reply = original.replace(f" {fact}", "")
    assert postprocess_output(reply, original) == original


def test_postprocess_rejects_a_substituted_number_word():
    original = "We can offer them fifteen percent off the renewal if they sign this week."
    assert postprocess_output(original.replace("fifteen", "fifty"), original) == original


@pytest.mark.parametrize(
    "original, phrase",
    [
        ("I mean it.", "I mean "),
        ("I mean it when I say the whole team has to be there on time.", "I mean "),
        ("Do you know the answer to the question they asked us in the room?", "you know "),
        ("What kind of contract did the vendor send over to the legal team?", "kind of "),
    ],
)
def test_filler_phrases_that_carry_meaning_are_kept(original, phrase):
    assert not looks_disfluent(original)
    assert postprocess_output(original.replace(phrase, ""), original) == original


@pytest.mark.parametrize(
    "original, reply",
    [
        ("I mean, we can ship it.", "We can ship it."),
        ("It is done, you know.", "It is done."),
        ("We- we can ship it.", "We can ship it."),
        ("I want— I want to ship it.", "I want to ship it."),
    ],
)
def test_set_off_fillers_and_restarts_can_still_be_removed(original, reply):
    assert looks_disfluent(original)
    assert postprocess_output(reply, original) == reply


@pytest.mark.parametrize(
    "text",
    [
        "I think we should- we can ship Monday.",
        "So the thing is— we need more time.",
        "It was going to be... the launch moved to May.",
        "We don't- we can't ship Monday.",
    ],
)
def test_false_starts_the_guard_would_reject_are_not_sent(text):
    assert not looks_disfluent(text)


@pytest.mark.parametrize(
    "original, reply",
    [
        ("The door code is 4 4 1 2.", "The door code is 4 1 2."),
        ("Call me on five five five, one two one two.", "Call me on five, one two."),
        ("We shipped it in twenty twenty.", "We shipped it in twenty."),
        ("We covered World War I, I think.", "We covered World War I think."),
        ("We went with Option A, a new vendor.", "We went with Option A new vendor."),
        ("Option A, a new vendor.", "Option A new vendor."),
        ("Sort of, yeah.", "Yeah."),
        ("Kind of, yes.", "Yes."),
    ],
)
def test_postprocess_keeps_repeats_that_carry_meaning(original, reply):
    assert remove_fillers(original) == original
    assert postprocess_output(reply, original) == original


@pytest.mark.parametrize(
    "heard, cleaned",
    [
        ("Um, so we ship on Friday.", "So we ship on Friday."),
        ("We can, uh, ship it, erm, tomorrow.", "We can, ship it, tomorrow."),
        ("Ah, that makes sense.", "That makes sense."),
        ("Hmm, I am not sure about that.", "I am not sure about that."),
        ("Mm, maybe next week.", "Maybe next week."),
        ("So, you know, we ship Monday.", "So, we ship Monday."),
        ("It was, like, a whole week.", "It was a whole week."),
        ("I mean, we could try it.", "We could try it."),
        ("It is, sort of, finished.", "It is finished."),
        ("That is the plan, you know.", "That is the plan."),
        ("We should, kind of, wait.", "We should wait."),
        ("I, I think so.", "I think so."),
        ("The the report is late.", "The report is late."),
        ("we should we should go", "we should go"),
        ("I want to I want to see it.", "I want to see it."),
        ("I want... I want to ship Monday.", "I want to ship Monday."),
        ("We- we can ship it.", "We can ship it."),
        ("We need to sh- ship it.", "We need to ship it."),
        ("B-b-but that was agreed.", "But that was agreed."),
        ("Can you, can you send it?", "Can you send it?"),
        ("It's, um, it's done.", "It's done."),
        ("So the, you know, the budget is $5,000.", "So the budget is $5,000."),
        ("I I I think it is up 15%.", "I think it is up 15%."),
        ("Like, the ER was full.", "The ER was full."),
        ("We we saw Series A a year ago.", "We saw Series A a year ago."),
        ("Uh, it is 5 mm wide.", "It is 5 mm wide."),
        ("Thank you thank you all for coming.", "Thank you all for coming."),
    ],
)
def test_ordinary_disfluent_lines_still_get_cleaned(heard, cleaned):
    ruled = remove_fillers(heard)
    assert postprocess_output(cleaned, ruled) == cleaned
    assert ruled == cleaned or looks_disfluent(ruled)


@pytest.mark.parametrize(
    "original, reply",
    [
        ("We can't sign unless legal objects to the terms.", "We can't sign to the terms."),
        ("Please send the whole team the final draft today.", "Please send the team the draft today."),
        ("Call nine one one.", "Call nine one."),
        ("It was in twenty twenty.", "It was in twenty."),
        ("The code is 4 4 7.", "The code is 4 7."),
        ("Sales are up 15% this year.", "Sales are up 15 this year."),
        ("It costs $5 a seat.", "It costs 5 a seat."),
        ("It was -5 outside.", "It was 5 outside."),
        ("It was −5 outside.", "It was 5 outside."),
        ("Book rooms 5-10 for us.", "Book rooms 5 10 for us."),
        ("The ratio is 3.5 now.", "The ratio is 3 5 now."),
        ("Take them to the ER now.", "Take them to the now."),
        ("It is 5 mm wide.", "It is 5 wide."),
        ("It is five mm wide.", "It is five wide."),
        ("We raised a Series A a year ago.", "We raised a Series A year ago."),
        ("We had had enough.", "We had enough."),
        ("It is not not true.", "It is not true."),
        ("Send it to Tom. Tom will sign.", "Send it to Tom will sign."),
        ("The e-mail went out.", "The mail went out."),
        ("Uh, uh-huh.", "Huh."),
        ("Uh uh.", "Uh."),
    ],
)
def test_postprocess_never_deletes_real_speech(original, reply):
    assert postprocess_output(reply, original) == original


@pytest.mark.parametrize(
    "original, reply",
    [
        ("So I, I think we ship.", "So I think we ship."),
        ("We need a, a plan.", "We need a plan."),
        ("I don't, I don't know.", "I don't know."),
    ],
)
def test_postprocess_still_removes_ordinary_repeats(original, reply):
    assert postprocess_output(reply, original) == reply


@pytest.mark.parametrize(
    "text, ruled",
    [
        ("I, uh, uh, I think we should.", "I, I think we should."),
        ("So uh uh we ship.", "So we ship."),
        ("Did we ship? Uh uh.", "Did we ship? Uh uh."),
        ("Uh, uh, we did not.", "Uh, uh, we did not."),
    ],
)
def test_uh_uh_is_a_refusal_only_where_a_sentence_starts(text, ruled):
    assert remove_fillers(text) == ruled


def test_a_line_answered_with_sort_of_is_not_sent_to_the_model():
    assert not looks_disfluent("Sort of, yeah.")


@pytest.mark.parametrize(
    "text", ["Call nine one one.", "It was twenty twenty.", "It is five mm wide."]
)
def test_numbers_and_units_do_not_go_to_the_model(text):
    assert not looks_disfluent(text)


def test_an_acknowledgement_after_uh_is_not_a_refusal():
    assert remove_fillers("Uh, uh-huh.") == "Uh-huh."
    assert looks_disfluent("Uh, uh-huh.")
    assert postprocess_output("Uh-huh.", "Uh, uh-huh.") == "Uh-huh."
    assert not looks_disfluent("Uh-uh-uh.")


def test_filler_rules_keep_the_article_after_a_letter_used_as_a_name():
    text = "We raised a Series A a year ago."
    assert remove_fillers(text) == text
    assert remove_fillers("A a dog barked.") == "A dog barked."
