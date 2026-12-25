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
const applyOrShowError = () => {};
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
