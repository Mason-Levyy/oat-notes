"""The whole page script, run in node against a small fake DOM, a fake server
and a fake clock. Skipped where node is not installed."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

HTML = (Path(__file__).parents[1] / "src" / "oat_notes" / "web" / "index.html").read_text(
    encoding="utf-8"
)
SCRIPT = HTML[HTML.rindex("<script>") + len("<script>") : HTML.rindex("</script>")]
IDS = re.findall(r'\bid="([\w-]+)"', HTML[: HTML.rindex("<script>")])

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

HARNESS = r"""
const vm = require("vm");
const { script, ids, scenario } = JSON.parse(require("fs").readFileSync(0, "utf-8"));

const escape = (t) => String(t).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const plain = (t) => t.replace(/<[^>]*>/g, "").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&");

class El {
  constructor(id = "") {
    Object.assign(this, { id, children: [], parent: null, dataset: {}, style: {}, attributes: {},
      className: "", html: "", value: "", title: "", hidden: false, disabled: false, checked: false,
      scrollTop: 0, offsetTop: 0, offsetHeight: 20, offsetWidth: 0, clientHeight: 600,
      listeners: {}, stubs: {}, options: [], scrolls: 0 });
    const names = () => this.className.split(" ").filter(Boolean);
    this.classList = {
      contains: (n) => names().includes(n),
      add: (n) => { if (!names().includes(n)) this.className += " " + n; },
      remove: (n) => { this.className = names().filter((c) => c !== n).join(" "); },
      toggle: (n, on) => {
        const want = on === undefined ? !names().includes(n) : on;
        if (want) this.classList.add(n); else this.classList.remove(n);
      },
    };
  }
  get innerHTML() { return this.html; }
  set innerHTML(v) { this.children.forEach((c) => { c.parent = null; }); this.children = []; this.html = v; }
  get textContent() { return plain(this.html) + this.children.map((c) => c.textContent).join(""); }
  set textContent(v) { this.innerHTML = escape(v); }
  get isConnected() { return true; }
  get firstChild() { return this.children[0] || null; }
  get nextSibling() {
    return this.parent ? this.parent.children[this.parent.children.indexOf(this) + 1] || null : null;
  }
  insertBefore(node, ref) {
    node.remove();
    this.children.splice(ref ? this.children.indexOf(ref) : this.children.length, 0, node);
    node.parent = this;
    return node;
  }
  appendChild(node) { return this.insertBefore(node, null); }
  append(...nodes) { nodes.forEach((n) => this.appendChild(n)); }
  insertAdjacentHTML(_, html) { this.html += html; }
  remove() {
    if (!this.parent) return;
    this.parent.children.splice(this.parent.children.indexOf(this), 1);
    this.parent = null;
  }
  *walk() { for (const c of this.children) { yield c; yield* c.walk(); } }
  querySelectorAll(selector) {
    const match = /^((?:\.[\w-]+)+)(?:\[data-line-id="(\d+)"\])?$/.exec(selector);
    if (!match) return [];
    const classes = match[1].slice(1).split(".");
    return [...this.walk()].filter((c) => classes.every((n) => c.classList.contains(n))
      && (match[2] === undefined || String(c.dataset.lineId) === match[2]));
  }
  querySelector(selector) {
    if (selector.startsWith(".")) return this.querySelectorAll(selector)[0] || null;
    return this.stubs[selector] || (this.stubs[selector] = new El());
  }
  setAttribute(n, v) { this.attributes[n] = String(v); }
  getAttribute(n) { return this.attributes[n] ?? null; }
  addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); }
  removeEventListener(type, fn) { this.listeners[type] = (this.listeners[type] || []).filter((f) => f !== fn); }
  dispatch(type, extra = {}) {
    const event = { type, target: this, defaultPrevented: false, ...extra,
      preventDefault() { this.defaultPrevented = true; }, stopPropagation() {} };
    if (this["on" + type]) this["on" + type](event);
    (this.listeners[type] || []).slice().forEach((fn) => fn(event));
    return event;
  }
  click() { if (!this.disabled) this.dispatch("click"); }
  focus() {}
  setSelectionRange() {}
  contains(node) { return node === this || [...this.walk()].includes(node); }
  getBoundingClientRect() { return { top: 0, bottom: this.offsetHeight }; }
  scrollIntoView() { this.scrolls += 1; }
  requestSubmit() { this.dispatch("submit"); }
}

const fixed = Object.fromEntries(ids.map((id) => [id, new El(id)]));
const document = new El();
document.body = new El();
document.activeElement = document.body;
document.createElement = () => new El();
document.getElementById = (id) => {
  if (fixed[id]) return fixed[id];
  for (const root of Object.values(fixed)) {
    for (const el of [root, ...root.walk()]) {
      if (el.id === id) return el;
      if (el.html.includes(`id="${id}"`)) return el.stubs[id] || (el.stubs[id] = new El(id));
    }
  }
  return null;
};
document.querySelector = () => null;

let now = 0, nextTimer = 1;
const timers = new Map();
const addTimer = (fn, ms, every) => { timers.set(nextTimer, { fn, at: now + ms, every }); return nextTimer++; };
function advance(ms) {
  const end = now + ms;
  for (;;) {
    const due = [...timers].filter(([, t]) => t.at <= end).sort((a, b) => a[1].at - b[1].at)[0];
    if (!due) break;
    const [key, timer] = due;
    now = timer.at;
    if (timer.every) timer.at += timer.every; else timers.delete(key);
    timer.fn();
  }
  now = end;
}

const server = {
  snapshot: {
    recording: false, saving: false, speakers: [], lines: [], notes: [], warning: null,
    model_status: "ready", cleanup_status: "ready", hotkey_bank: 0, elapsed: 0,
    library: { speakers: [], groups: [], ready_seconds: 5 }, settings: {},
    dictation: { enabled: true, phase: "idle" }, pending_backfill: null, seconds_behind: 0,
    dropped_seconds: 0,
  },
  replies: {}, posts: [], holding: null, held: [],
  release() { this.holding = null; this.held.splice(0).forEach((done) => done()); },
};
function fetch(path, options) {
  if (options) server.posts.push(path);
  const body = JSON.stringify(server.replies[path] || server.snapshot);
  const reply = { ok: true, status: 200, json: () => Promise.resolve(JSON.parse(body)) };
  if (server.holding !== path) return Promise.resolve(reply);
  return new Promise((resolve) => server.held.push(() => resolve(reply)));
}

let events;
class EventSource { constructor() { events = this; } }

const context = vm.createContext({
  document, server, advance, fetch, EventSource, console,
  window: { innerHeight: 800, confirm: () => true, prompt: () => null },
  CSS: { escape: (t) => t },
  setTimeout: (fn, ms) => addTimer(fn, ms || 0), clearTimeout: (k) => timers.delete(k),
  setInterval: (fn, ms) => addTimer(fn, ms, ms), clearInterval: (k) => timers.delete(k),
  settle: async () => { for (let i = 0; i < 20; i++) await new Promise((r) => setImmediate(r)); },
  emit: (event) => events.onmessage({ data: JSON.stringify(event) }),
  stream: () => events,
});
vm.runInContext(script, context);
const helpers = `
const results = [];
const check = (name, ok) => results.push(ok ? null : name);
const line = (id) => ({ id, time: "00:00:01", label: "Alex", text: "words " + id,
  speaker_index: 0, active_speaker: 0 });
const person = (name, slot) => ({ name, hotkey_slot: slot, profile_state: "untrained",
  spoken: false, removed: false, id: null });
const lines = () => $("screen").querySelectorAll(".line");
const record = async (extra) => {
  Object.assign(server.snapshot, { recording: true }, extra);
  stream().onopen();
  await settle();
};
`;
vm.runInContext(helpers, context);
vm.runInContext(`(async () => { await settle(); ${scenario}
  return results.filter(Boolean); })()`, context)
  .then((failed) => console.log(JSON.stringify(failed)));
"""


def page(scenario: str) -> None:
    completed = subprocess.run(
        ["node", "-e", HARNESS],
        input=json.dumps({"script": SCRIPT, "ids": IDS, "scenario": scenario}),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == [], completed.stdout


def test_an_older_snapshot_keeps_what_arrived_while_it_was_on_the_way():
    page("""
await record({ speakers: [person("Alex", 0), person("Bo", 1)], lines: [line(0), line(1)] });
$("screen").scrollTop = 400;
server.holding = "/api/state";
emit({ type: "status" });
emit({ type: "line", ...line(2) });
emit({ type: "note", id: 0, time: "00:00:02", text: "ship it" });
emit({ type: "speaker", index: 1, speaker: { ...person("Bo", 1), index: 1, spoken: true } });
server.release();
await settle();
check("lines", lines().length === 3);
check("note", $("notes-list").children.length === 1);
check("speaker", state.active_speaker === 1 && state.speakers[1].spoken);
check("counted once", $("new-lines").textContent.includes("1 NEW LINE"));
$("new-lines").click();
check("pill", $("screen").scrollTop === 0 && $("new-lines").hidden);
""")


def test_a_reply_to_a_post_is_not_painted_over_newer_state():
    page("""
await record({ speakers: [person("Alex", 0)], lines: [line(0)] });
server.replies["/api/hotkey_bank"] = { ...server.snapshot };
server.snapshot.lines = [line(0), line(1)];
emit({ type: "line", ...line(1) });
$("bank-next").click();
await settle();
check("posted", server.posts.includes("/api/hotkey_bank"));
check("lines", lines().length === 2);
""")


def test_a_silent_or_closed_stream_shows_as_disconnected_until_it_speaks_again():
    page("""
await record();
advance(9000);
emit({ type: "ping" });
advance(9000);
check("kept alive", $("offline").hidden);
advance(4000);
check("silent", !$("offline").hidden && $("rec-label").textContent === "NOT CONNECTED");
emit({ type: "ping" });
check("back", $("offline").hidden);
stream().onerror();
check("closed", !$("offline").hidden);
""")


def test_the_session_warning_comes_back_after_a_delay_or_an_error():
    page("""
await record({ warning: "no system audio" });
const shown = () => $("statusline").textContent;
emit({ type: "health", seconds_behind: 20, dropped_seconds: 0 });
check("behind", shown() === "TRANSCRIPTION IS 20S BEHIND");
emit({ type: "health", seconds_behind: 0, dropped_seconds: 0 });
check("caught up", shown() === "NO SYSTEM AUDIO");
showError({ error: "speaker has already spoken" });
emit({ type: "health", seconds_behind: 0, dropped_seconds: 0 });
emit({ type: "status" });
await settle();
check("error held", shown() === "SPEAKER HAS ALREADY SPOKEN");
advance(7000);
check("restored", shown() === "NO SYSTEM AUDIO");
""")


def test_enter_presses_the_add_button_beside_each_name_field():
    page("""
await record();
for (const [field, button, path] of [
  ["live-person-search", "live-add-btn", "/api/roster/add"],
  ["library-new-name", "library-create", "/api/library/speakers/create"],
  ["group-new-name", "group-create", "/api/library/groups/create"],
]) {
  $(field).value = "Nia";
  $(field).dispatch("keydown", { key: "Enter" });
  await settle();
  check(path, server.posts.includes(path));
}
""")


def test_a_library_error_is_written_beside_the_control_that_caused_it():
    page("""
server.replies["/api/library/groups/create"] = { error: "group already exists" };
$("group-new-name").value = "Crew";
$("group-create").click();
await settle();
check("beside", $("group-message").textContent === "GROUP ALREADY EXISTS");
check("in view", $("group-message").scrolls === 1);
check("kept", $("group-new-name").value === "Crew");
""")


def test_escape_and_the_close_button_both_close_the_notes():
    page("""
const open = () => $("notes-drawer").classList.contains("open");
$("notes-tab").click();
document.dispatch("keydown", { key: "Escape" });
check("escape", !open());
$("notes-tab").click();
$("notes-close").click();
check("button", !open());
""")


def test_lines_stop_offering_a_click_once_the_meeting_has_ended():
    page("""
await record({ speakers: [person("Alex", 0)], lines: [line(0)] });
check("live", lines()[0].tabIndex === 0 && lines()[0].title !== "");
server.snapshot.recording = false;
emit({ type: "status" });
await settle();
check("ended", lines()[0].tabIndex === -1 && lines()[0].title === "");
check("styled", $("screen").classList.contains("readonly"));
""")


def test_a_failed_model_and_a_short_sample_say_what_happened():
    page("""
server.snapshot.model_status = "error";
emit({ type: "status" });
await settle();
check("button", $("start-btn").innerHTML === "MODEL FAILED");
emit({ type: "enrollment", phase: "rejected", reason: "too short", name: "Nia" });
check("sample", $("enrollment-status").innerHTML.includes("TOO SHORT"));
""")


def test_the_active_player_is_scrolled_to_once_and_paging_stops_past_the_last_bank():
    page("""
await record({ speakers: [person("Alex", 0), person("Bo", 9)], active_speaker: 0 });
const chip = () => $("players").querySelector(".chip.active");
check("scrolled", chip().scrolls === 1);
emit({ type: "speaker", index: 0 });
check("not again", chip().scrolls === 0);
check("first bank", $("bank-prev").disabled && !$("bank-next").disabled);
emit({ type: "hotkey_bank", bank: 1 });
check("last used bank", !$("bank-next").disabled);
emit({ type: "hotkey_bank", bank: 2 });
check("one empty bank", $("bank-next").disabled && !$("bank-prev").disabled);
""")


def test_a_refused_give_up_is_shown():
    page("""
server.replies["/api/give_up_save"] = { error: "there is no failed save to give up on" };
$("give-up-btn").click();
await settle();
check("sent", server.posts.includes("/api/give_up_save"));
check("said", $("statusline").textContent === "THERE IS NO FAILED SAVE TO GIVE UP ON");
""")


def test_a_replayed_note_is_shown_once():
    page("""
await record();
const note = { type: "note", id: 0, time: "00:00:02", text: "ship it" };
emit(note);
emit(note);
check("once", $("notes-list").children.length === 1);
""")


def test_settings_and_library_are_off_while_saving_and_come_back():
    page("""
const model = () => $("whisper-model-grid").children[0].innerHTML.includes(" disabled>");
const remove = () => $("library-list").querySelectorAll(".danger")[0];
server.snapshot.library.speakers = [{ id: "a", name: "Al", sources: {} }];
const refresh = async (saving) => {
  server.snapshot.saving = saving;
  server.snapshot.speaker_model_status = "ready";
  server.snapshot.settings = { whisper_models: [{ name: "base", label: "small" }] };
  emit({ type: "status" });
  await settle();
};
await refresh(true);
check("model off", model());
check("library off", remove().disabled);
await refresh(false);
check("model back", !model());
check("library back", !remove().disabled);
""")


def test_a_status_refresh_does_not_overwrite_why_the_save_failed():
    page("""
Object.assign(server.snapshot, { pending_backfill: [], save_failed: true,
  save_error: "transcript not saved: full" });
emit({ type: "status" });
await settle();
check("reason", $("statusline").textContent === "TRANSCRIPT NOT SAVED: FULL");
""")


def test_a_restart_with_another_model_redraws_the_model_settings():
    page("""
Object.assign(server.snapshot, { backend: "faster_whisper", transcription_model: "small.en",
  settings: { whisper_model: "small.en" } });
stream().onopen();
await settle();
check("before", $("model-message").textContent === "SMALL.EN READY");
server.snapshot.transcription_model = "medium.en";
stream().onopen();
await settle();
check("after", $("model-message").textContent.startsWith("RUNNING MEDIUM.EN"));
""")
