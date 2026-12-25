"""The page's JavaScript, run for real: a parse of the whole script and the
pure helpers exercised in node. Skipped where node is not installed."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

HTML = (Path(__file__).parents[1] / "src" / "oat_notes" / "web" / "index.html").read_text(
    encoding="utf-8"
)
SCRIPT = HTML[HTML.rindex("<script>") + len("<script>") : HTML.rindex("</script>")]

node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def function_source(name: str) -> str:
    match = re.search(rf"\nfunction {name}\(.*?\n}}\n", SCRIPT, re.DOTALL)
    assert match, name
    return match.group(0)


def run_node(source: str) -> str:
    completed = subprocess.run(
        ["node", "-e", source], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
    return completed.stdout


@node
def test_the_whole_script_parses(tmp_path):
    script = tmp_path / "page.js"
    script.write_text(SCRIPT, encoding="utf-8")
    completed = subprocess.run(
        ["node", "--check", str(script)], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr


@node
def test_name_matching_modes():
    source = function_source("nameMatches") + """
const checks = [
  nameMatches("Sarah K", "sarah k", "exact"),
  !nameMatches("Sarah K", "sarah", "exact"),
  nameMatches("Sarah K", "SAR", "prefix"),
  !nameMatches("Sarah K", "rah", "prefix"),
  nameMatches("Sarah K", "rah", "contains"),
  !nameMatches("Dev", "sarah", "contains"),
];
console.log(checks.every(Boolean) ? "ok" : "fail " + checks.join(","));
"""
    assert run_node(source).strip() == "ok"


@node
def test_error_helpers_write_uppercase_and_report_it():
    source = """
const nodes = { statusline: { textContent: "" }, "settings-message": { textContent: "", className: "" } };
const $ = (id) => nodes[id];
const state = { recording: false };
""" + function_source("showError") + function_source("showSettingsError") + """
const results = [
  showError({ error: "not recording" }) === true && nodes.statusline.textContent === "NOT RECORDING",
  showError({ recording: true }) === false,
  showSettingsError({ error: "bad" }) === true && nodes["settings-message"].className.includes("error"),
  showSettingsError({}) === false,
];
console.log(results.every(Boolean) ? "ok" : "fail " + results.join(","));
"""
    assert run_node(source).strip() == "ok"


PAGE = """
const nodes = {};
const $ = (id) => nodes[id] || (nodes[id] = { style: {} });
const asked = [], posted = [];
let answer = false;
const window = { confirm: (text) => { asked.push(text); return answer; } };
const post = (path) => { posted.push(path); return { then: () => {}, catch: () => {} }; };
const refreshOrShowError = () => {};
const document = { body: {} };
"""


def handler_source(button: str) -> str:
    match = re.search(rf'\n\$\("{button}"\)\.onclick = .*?\n}};\n', SCRIPT, re.DOTALL)
    assert match, button
    return match.group(0)


@node
def test_giving_up_is_offered_after_a_failed_save_and_asks_first():
    source = PAGE + function_source("showSaveFailure") + handler_source("give-up-btn") + """
showSaveFailure(false);
const before = $("give-up-btn").hidden;
showSaveFailure(true);
const after = $("give-up-btn").hidden;
$("give-up-btn").onclick();
const refused = posted.length;
answer = true;
$("give-up-btn").onclick();
console.log(JSON.stringify([before, after, refused, posted]));
"""
    assert run_node(source).strip() == '[true,false,0,["/api/give_up_save"]]'


@node
def test_off_says_unsaved_guest_names_are_dropped_and_can_be_cancelled():
    source = PAGE + function_source("meetingUnfinished") + handler_source("quit-btn") + """
const state = { pending_backfill: ["Guest 1"] };
$("quit-btn").onclick();
console.log(JSON.stringify([posted, /names/.test(asked[0])]));
"""
    assert run_node(source).strip() == "[[],true]"


@node
def test_the_health_warning_is_short_and_only_shows_when_it_matters():
    source = "const BEHIND_WARNING_SECONDS = 10;\n" + function_source("healthWarning") + """
const checks = [
  healthWarning({}) === "",
  healthWarning({ seconds_behind: 4, dropped_seconds: 0 }) === "",
  healthWarning({ seconds_behind: 42.4 }) === "TRANSCRIPTION IS 42S BEHIND",
  healthWarning({ seconds_behind: 4, dropped_seconds: 2.1 }) === "3S OF AUDIO DROPPED",
  healthWarning({ seconds_behind: 42, dropped_seconds: 0.03 }) ===
    "TRANSCRIPTION IS 42S BEHIND · 1S OF AUDIO DROPPED",
];
console.log(checks.every(Boolean) ? "ok" : "fail " + checks.join(","));
"""
    assert run_node(source).strip() == "ok"


FAKE_DOM = """
const ROW = 20;
class FakeElement {
  constructor(tag = "div") {
    this.tag = tag; this.children = []; this.parent = null; this.dataset = {};
    this.className = ""; this.innerHTML = ""; this.title = "";
    this.hidden = false; this.style = {}; this.offsetWidth = 0; this.scrollTop = 0; this.id = "";
    const self = this;
    this.classList = {
      list: () => self.className.split(" ").filter(Boolean),
      contains: (name) => self.classList.list().includes(name),
      add: (name) => { if (!self.classList.contains(name)) self.className += " " + name; },
      remove: (name) => { self.className = self.classList.list().filter((c) => c !== name).join(" "); },
      toggle: (name, on) => { if (on) self.classList.add(name); else self.classList.remove(name); },
    };
  }
  get textContent() { return this.text ?? this.innerHTML.replace(/<[^>]*>/g, ""); }
  set textContent(value) { this.text = value; }
  get isConnected() { return !!this.parent; }
  get firstChild() { return this.children[0] || null; }
  get nextSibling() {
    return this.parent ? this.parent.children[this.parent.children.indexOf(this) + 1] || null : null;
  }
  get offsetHeight() { return this.hidden ? 0 : ROW; }
  get offsetTop() {
    let top = 0;
    for (const child of this.parent.children) {
      if (child === this) return top;
      if (child.classList.contains("line")) top += child.offsetHeight;
    }
    return top;
  }
  get scrollHeight() {
    return this.children.filter((c) => c.classList.contains("line"))
      .reduce((sum, c) => sum + c.offsetHeight, 0);
  }
  insertBefore(node, ref) {
    node.remove();
    const at = ref ? this.children.indexOf(ref) : this.children.length;
    this.children.splice(at, 0, node);
    node.parent = this;
    return node;
  }
  appendChild(node) { return this.insertBefore(node, null); }
  remove() {
    if (!this.parent) return;
    this.parent.children.splice(this.parent.children.indexOf(this), 1);
    this.parent = null;
  }
  querySelectorAll(selector) {
    const wanted = selector.replace(/^\\./, "").split("[")[0];
    const id = /data-line-id="(\\d+)"/.exec(selector);
    return this.children.filter((c) => c.classList.contains(wanted)
      && (!id || String(c.dataset.lineId) === id[1]));
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  setAttribute() {}
}
const nodes = {};
const $ = (id) => {
  if (id === "live-cursor") return nodes[id] || null;
  return nodes[id] || (nodes[id] = new FakeElement());
};
const anchorLinePicker = () => {};
let findQuery = "", highestLineId = -1, linesEditable = true;
const openLinePicker = () => {};
const document = { createElement: (tag) => new FakeElement(tag) };
const escapeHtml = (text) => String(text);
"""


def check(source: str) -> None:
    assert run_node(source).strip() == "ok"


def report(*expressions: str) -> str:
    joined = ", ".join(expressions)
    return (
        f"\nconst results = [{joined}];\n"
        'console.log(results.every(Boolean) ? "ok" : "fail " + results.join(","));\n'
    )


def transcript_functions() -> str:
    names = ("lineHtml", "keepPlace", "paintLine", "lineElement", "findLine", "addLine",
             "countNewLines",
             "syncLines", "applyLineEvent", "showUnseen", "applyFind", "findInTranscript")
    return "".join(function_source(name) for name in names)


@node
def test_lines_arriving_while_reading_back_are_counted_on_the_pill():
    check(
        FAKE_DOM
        + 'let unseenLines = 0; const LINE_CLICK_HINT = "";\n'
        + transcript_functions()
        + """
const line = (id) => ({ id, time: "00:00:01", label: "Alex", text: "words " + id });
for (let id = 0; id < 40; id++) addLine(line(id));
const atTop = unseenLines === 0;
$("screen").scrollTop = 400;
addLine(line(40));
addLine(line(41));
"""
        + report(
            "atTop",
            "unseenLines === 2",
            '$("new-lines").textContent.includes("2 NEW LINES")',
            '$("new-lines").hidden === false',
            '$("screen").scrollTop === 440',
        )
    )


def test_the_browser_does_not_also_anchor_the_scroll_position():
    assert re.search(r"\.screen \{[^}]*overflow-anchor: none", HTML)


@node
def test_losing_the_server_stops_the_timer_and_says_so():
    check(
        FAKE_DOM
        + """
document.body = new FakeElement();
let connected = true, tick = null, sessionEpoch = 0;
const state = { recording: true };
const running = new Set();
globalThis.setInterval = () => { running.add(running.size + 1); return running.size; };
globalThis.clearInterval = (id) => { running.delete(id); };
"""
        + function_source("startTimer")
        + function_source("setConnected")
        + """
startTimer();
setConnected(false);
const lost = [running.size === 0, $("offline").hidden === false,
  $("rec-label").textContent === "NOT CONNECTED"];
startTimer();
const stayedStopped = running.size === 0;
setConnected(true);
"""
        + report(
            "...lost",
            "stayedStopped",
            "running.size === 1",
            '$("offline").hidden === true',
            '$("rec-label").textContent === "REC"',
        )
    )


@node
def test_post_reports_every_kind_of_failure_as_an_error_result():
    check(
        function_source("post")
        + """
const reply = (ok, status, json) => () => Promise.resolve({ ok, status, json });
const attempt = (fetcher) => { globalThis.fetch = fetcher; return post("/api/stop"); };
(async () => {
  const down = await attempt(() => Promise.reject(new TypeError("refused")));
  const html = await attempt(reply(false, 500, () => Promise.reject(new SyntaxError("<"))));
  const bare = await attempt(reply(false, 404, () => Promise.resolve({})));
  const said = await attempt(reply(false, 409, () => Promise.resolve({ error: "not recording" })));
  const fine = await attempt(reply(true, 200, () => Promise.resolve({ recording: true })));
"""
        + report(
            'down.error.includes("can\'t reach oat-notes")',
            'html.error.includes("500")',
            'bare.error.includes("404")',
            'said.error === "not recording"',
            "fine.recording === true && !fine.error",
        )
        + "})();\n"
    )


@node
def test_a_button_is_disabled_and_ignores_a_second_press_while_its_request_is_out():
    check(
        "const inFlight = new Set();\n"
        'const state = { model_status: "ready" }; const $ = () => null;\n'
        + function_source("blockedByState")
        + function_source("whileBusy")
        + """
const button = { id: "start-btn", disabled: false };
let started = 0, finish;
const request = () => { started++; return new Promise((resolve) => { finish = resolve; }); };
(async () => {
  const first = whileBusy(button, request);
  whileBusy(button, request);
  const during = button.disabled;
  finish();
  await first;
"""
        + report("during", "started === 1", "button.disabled === false", "inFlight.size === 0")
        + "})();\n"
    )


@node
def test_a_state_refresh_patches_only_the_lines_that_changed():
    check(
        FAKE_DOM
        + 'let unseenLines = 0; const LINE_CLICK_HINT = "";\n'
        + transcript_functions()
        + """
const line = (id, text) => ({ id, time: "00:00:01", label: "Alex", text });
const screen = $("screen");
const texts = () => screen.querySelectorAll(".line").map((el) => el.dataset.lineId).join();
syncLines([0, 1, 2, 3].map((id) => line(id, "words")));
const before = screen.querySelectorAll(".line");
let writes = 0;
before.forEach((el) => {
  let html = el.innerHTML;
  Object.defineProperty(el, "innerHTML", { get: () => html, set: (v) => { writes++; html = v; } });
});
let moves = 0;
const insert = screen.insertBefore.bind(screen);
screen.insertBefore = (node, ref) => { moves++; return insert(node, ref); };
syncLines([line(0, "words"), line(2, "tidied"), line(3, "words"), line(4, "new")]);
const after = screen.querySelectorAll(".line");
"""
        + report(
            'texts() === "4,3,2,0"',
            "after[1] === before[0] && after[2] === before[1] && after[3] === before[3]",
            "writes === 1",
            "moves === 1",
        )
    )


@node
def test_a_line_already_on_screen_is_not_added_twice():
    check(
        FAKE_DOM
        + 'let unseenLines = 0; const LINE_CLICK_HINT = "";\n'
        + transcript_functions()
        + """
const line = { type: "line", id: 7, time: "00:00:01", label: "Alex", text: "once" };
applyLineEvent(line);
applyLineEvent(line);
"""
        + report('$("screen").querySelectorAll(".line").length === 1')
    )


@node
def test_typed_guest_names_survive_a_state_refresh():
    check(
        """
const made = [];
const fields = {
  children: [],
  set innerHTML(value) { this.children = []; },
  appendChild(wrap) { this.children.push(wrap); },
  querySelectorAll() { return this.children.flatMap((wrap) => wrap.controls); },
};
const $ = () => fields;
const escapeHtml = (text) => String(text);
let people = [];
const librarySpeakers = () => people;
const document = { createElement: () => ({
  set innerHTML(html) {
    const guest = /data-guest="([^"]*)"/.exec(html)[1];
    this.controls = [{ dataset: { guestSpeaker: guest }, value: "" },
      { dataset: { guest }, value: "" }];
  },
}) };
let backfillKey = null;
"""
        + function_source("renderBackfill")
        + """
const typed = () => fields.querySelectorAll()[1];
renderBackfill(["Guest 1"]);
typed().value = "Jordan Lee";
renderBackfill(["Guest 1"]);
const unchanged = typed().value === "Jordan Lee";
people = [{ id: "a", name: "Ann" }];
renderBackfill(["Guest 1"]);
const rebuilt = typed().value === "Jordan Lee";
renderBackfill(null);
renderBackfill(["Guest 1"]);
"""
        + report("unchanged", "rebuilt", 'typed().value === ""')
    )


@node
def test_focus_returns_to_the_rebuilt_control_and_is_never_taken():
    check(
        """
const CSS = { escape: (text) => text };
let rebuilt = null;
const make = () => ({ type: "text", value: "Sa", selectionStart: 1, selectionEnd: 1,
  isConnected: true, getAttribute: () => "speaker-name",
  setSelectionRange(a, b) { this.selectionStart = a; this.selectionEnd = b; },
  focus() { document.activeElement = this; } });
const body = { getAttribute: () => null };
const document = { activeElement: body, querySelector: () => rebuilt };
const redraw = () => {
  const old = document.activeElement;
  if (old !== body) { old.isConnected = false; document.activeElement = body; }
  rebuilt = make();
};
"""
        + function_source("keepFocus")
        + """
keepFocus(redraw);
const notStolen = document.activeElement === body;
const editing = make();
document.activeElement = editing;
keepFocus(redraw);
"""
        + report(
            "notStolen",
            "document.activeElement === rebuilt && rebuilt !== editing",
            "rebuilt.selectionStart === 1",
        )
    )


@node
def test_learning_progress_is_worded_so_it_can_be_understood():
    check(
        "const state = { library: { ready_seconds: 5 } };\n"
        + function_source("profileText")
        + report(
            'profileText({ profile_state: "ready" }) === "READY"',
            'profileText({ profile_state: "untrained" }) === "NOT LEARNED"',
            'profileText({ profile_state: "learning", enrollment_seconds: 2 }) '
            '=== "LEARNING 2.0/5.0s"',
        )
    )


def test_the_active_highlight_beats_the_untrained_style():
    assert re.search(
        r"\.chip\.active\.untrained, \.chip\.active\.learning \{ background: var\(--oat\)", HTML
    )


@node
def test_find_filters_the_transcript_including_lines_that_arrive_later():
    check(
        FAKE_DOM
        + 'let unseenLines = 0; const LINE_CLICK_HINT = "";\n'
        + transcript_functions()
        + """
const say = (id, label, text) => applyLineEvent(
  { type: "line", id, time: "00:00:01", label, text });
const shown = () => $("screen").querySelectorAll(".line")
  .filter((el) => !el.hidden).map((el) => el.dataset.lineId).join();
say(0, "Priya", "churn is up");
say(1, "Alex", "roadmap next");
findInTranscript(" CHURN ");
const filtered = shown() === "0" && $("find-count").textContent === "1 MATCH";
say(2, "Alex", "what churn");
say(3, "Alex", "lunch");
const live = shown() === "2,0" && $("find-count").textContent === "2 MATCHES";
findInTranscript("priya");
const byName = shown() === "0";
findInTranscript("");
"""
        + report("filtered", "live", "byName", 'shown() === "3,2,1,0"',
                 '$("find-count").textContent === ""')
    )


@node
def test_adding_a_vocabulary_pair_saves_it_at_once_and_keeps_the_typing_if_that_fails():
    check(
        """
const nodes = {};
const $ = (id) => nodes[id] || (nodes[id] = { id, value: "", textContent: "", focus() {} });
const inFlight = new Set();
const sent = [];
let reply = { settings: {} };
const post = (path, body) => { sent.push([path, body]); return Promise.resolve(reply); };
const refreshState = () => Promise.resolve();
const renderVocabulary = () => {};
let vocabulary = [["cube", "Kube"]];
"""
        + "".join(function_source(name) for name in
                  ("blockedByState", "whileBusy", "showSettingsError", "saveVocabulary",
                   "addVocabularyPair"))
        + """
const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
(async () => {
  $("vocabulary-heard").value = "oat notes";
  $("vocabulary-written").value = "Oat Notes";
  addVocabularyPair();
  await settle();
  const saved = sent[0][0] === "/api/settings"
    && JSON.stringify(sent[0][1].dictation_vocabulary)
      === '[["cube","Kube"],["oat notes","Oat Notes"]]'
    && $("vocabulary-heard").value === "";
  reply = { error: "could not save settings" };
  $("vocabulary-heard").value = "pria";
  addVocabularyPair();
  await settle();
"""
        + report("saved", '$("vocabulary-heard").value === "pria"', "vocabulary.length === 2")
        + "})();\n"
    )


@node
def test_a_finished_button_takes_its_state_from_the_page_not_from_before_the_press():
    check(
        """
const inFlight = new Set();
const state = { model_status: "ready", recording: false, speaker_model_status: "ready" };
let enrolling = false;
const enrollmentBusy = () => enrolling;
const onPage = {};
const $ = (id) => onPage[id] || null;
"""
        + function_source("recordBlocked")
        + function_source("blockedByState")
        + function_source("whileBusy")
        + """
const press = (id, meanwhile) => {
  const button = onPage[id] = { id, disabled: false };
  return whileBusy(button, () => Promise.resolve().then(meanwhile)).then(() => onPage[id].disabled);
};
(async () => {
  const redrawn = await press("add-guest", () => { onPage["add-guest"] = { id: "add-guest", disabled: true }; });
  const modelLost = await press("start-btn", () => { state.model_status = "error"; });
  const meetingOver = await press("notes-submit", () => { state.recording = false; });
  const sampling = await press("record-a", () => { enrolling = true; });
  enrolling = false;
  const idle = await press("record-a", () => {});
"""
        + report("redrawn === false", "modelLost", "meetingOver", "sampling", "idle === false")
        + "})();\n"
    )


@node
def test_end_can_be_pressed_again_when_the_app_cannot_be_reached():
    check(
        """
const nodes = {};
const $ = (id) => nodes[id] || (nodes[id] = {});
const state = { saving: false };
const refreshState = () => Promise.resolve();
const showError = () => true;
"""
        + function_source("showSaving")
        + function_source("applySaved")
        + """
showSaving(true);
applySaved({ error: "can't reach oat-notes" }).then(() => {
"""
        + report('$("stop-btn").disabled === false', '$("discard-btn").disabled === false',
                 '!$("stop-btn").innerHTML.includes("SAVING")')
        + "});\n"
    )


@node
def test_a_first_connection_that_hangs_is_reported_as_not_connected():
    wiring = SCRIPT[SCRIPT.index("const SILENCE_LIMIT_MS"):SCRIPT.index("\nfunction applyEvent(")]
    check(
        """
const seen = [];
const setConnected = (value) => seen.push(value);
const timers = [];
globalThis.setTimeout = (run, ms) => timers.push({ run, ms });
globalThis.clearTimeout = () => {};
class EventSource {}
"""
        + wiring
        + """
timers.forEach((timer) => timer.run());
"""
        + report('JSON.stringify(seen) === "[false]"')
    )


@node
def test_lines_find_is_hiding_are_not_counted_on_the_pill_after_a_refresh():
    check(
        FAKE_DOM
        + 'let unseenLines = 0; const LINE_CLICK_HINT = "";\n'
        + transcript_functions()
        + """
const line = (id, text) => ({ id, time: "00:00:01", label: "Alex", text });
const lines = [];
for (let id = 0; id < 40; id++) lines.push(line(id, "churn " + id));
syncLines(lines);
findInTranscript("churn");
$("screen").scrollTop = 400;
syncLines(lines.concat([line(40, "lunch")]));
const none = unseenLines === 0;
syncLines(lines.concat([line(40, "lunch"), line(41, "churn again"), line(42, "tea")]));
"""
        + report("none", "unseenLines === 1")
    )


@node
def test_an_open_speaker_picker_stays_put_when_find_hides_its_line():
    check(
        """
const line = { hidden: false, offsetTop: 400, offsetHeight: 20, classList: { add() {} } };
const picker = { style: {}, offsetHeight: 80 };
const screen = { scrollTop: 300, clientHeight: 600, querySelector: () => line,
  getBoundingClientRect: () => ({ top: 0 }) };
const $ = (id) => (id === "line-picker" ? picker : screen);
const window = { innerHeight: 800 };
const closeLinePicker = () => {};
const pickingLineId = 3;
"""
        + function_source("anchorLinePicker")
        + """
anchorLinePicker();
const before = picker.style.top;
Object.assign(line, { hidden: true, offsetTop: 0, offsetHeight: 0 });
anchorLinePicker();
"""
        + report('before === "424px"', "picker.style.top === before")
    )


@node
def test_a_late_speaker_event_does_not_undo_a_rename():
    check(
        """
const state = { speakers: [{ id: "a", name: "Priya", profile_state: "learning" }] };
const saved = { id: "a", name: "Priya" };
const librarySpeakers = () => [saved];
"""
        + function_source("mergeSpeaker")
        + """
mergeSpeaker({ index: 0, id: "a", name: "Guest 1", profile_state: "ready" });
"""
        + report('state.speakers[0].name === "Priya"',
                 'state.speakers[0].profile_state === "ready"', 'saved.profile_state === "ready"')
    )


def test_a_fixed_model_still_shows_that_it_is_loading_or_failed():
    check(
        """
const message = {};
const $ = (id) => (id === "model-message" ? message : { appendChild() {} });
const escapeHtml = String;
const state = { backend: "openvino", transcription_model: "m on NPU", settings: {} };
"""
        + function_source("drawModelSettings")
        + """
const shown = (status) => { state.model_status = status; drawModelSettings(); return message.textContent; };
"""
        + report(
            'shown("loading") === "LOADING MODEL…"',
            'shown("error") === "MODEL FAILED TO LOAD"',
            'shown("ready").startsWith("RUNNING M ON NPU")',
            '!shown("ready").includes("CPU BACKEND")',
        )
    )


@node
def test_a_model_given_on_the_command_line_is_the_one_named_ready():
    check(
        """
const message = {};
const $ = (id) => (id === "model-message" ? message : { appendChild() {} });
const escapeHtml = String;
const state = { backend: "faster_whisper", model_status: "ready",
  transcription_model: "medium.en", settings: { whisper_model: "small.en" } };
"""
        + function_source("drawModelSettings")
        + """
drawModelSettings();
const overridden = message.textContent;
state.transcription_model = "small.en";
drawModelSettings();
"""
        + report(
            'overridden.startsWith("RUNNING MEDIUM.EN")',
            'overridden.includes("--MODEL")',
            'message.textContent === "SMALL.EN READY"',
        )
    )


def test_a_dictation_phase_that_arrives_during_a_refresh_is_not_overwritten():
    declaration = re.search(r"const REPLAYED_EVENTS = .*?\]\);", SCRIPT, re.DOTALL)
    assert '"dictation"' in declaration.group(0)


@node
def test_record_buttons_are_redrawn_when_a_voice_recording_starts_and_ends():
    source = (
        function_source("enrollmentBusy")
        + function_source("applyEvent")
        + """
const LINE_EVENTS = new Set();
const ENROLLMENT_TERMINAL = new Set(["done", "stopped", "error"]);
const state = { enrollment: null };
const drawn = [];
const renderEnrollmentStatus = () => {};
const renderLibrarySettings = () => drawn.push(enrollmentBusy());
const fetch = () => ({ then: () => ({ then: () => {} }) });
["listening", "captured", "done"].forEach((phase) => applyEvent({ type: "enrollment", phase }));
console.log(JSON.stringify(drawn));
"""
    )
    assert run_node(source).strip() == "[true,false]"
