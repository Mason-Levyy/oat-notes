import re
from html.parser import HTMLParser
from pathlib import Path

HTML = (
    Path(__file__).parents[1] / "src" / "oat_notes" / "web" / "index.html"
).read_text(encoding="utf-8")


def test_group_picker_is_a_roster_preset_before_individual_people():
    assert HTML.index('id="group-select"') < HTML.index('id="person-search"')
    assert 'id="add-group-btn"' not in HTML
    assert "setupRoster = [];" in HTML
    assert '<button type="button" class="row-btn" id="group-select"' in HTML
    assert '$("group-select").onclick' in HTML
    assert "function renderGroupOptions()" in HTML
    assert "LOAD A SAVED GROUP" in HTML
    assert "NO SAVED GROUPS" in HTML


def test_live_roster_highlights_only_the_current_speaker():
    assert "if (index === state.active_speaker)" in HTML
    assert "index === state.actives.mic || index === state.actives.loopback" not in HTML
    assert "state.active_speaker = Object.prototype.hasOwnProperty.call" in HTML
    assert 'Object.prototype.hasOwnProperty.call(event, "active_speaker")' in HTML


def test_the_live_cursor_sits_at_the_top_of_the_transcript():
    assert "$(\"screen\").insertBefore(cursor, $(\"screen\").firstChild);" in HTML


def test_cleanup_updates_lines_in_place_with_a_toggle():
    assert 'new Set(["line", "line_update", "line_drop"])' in HTML
    assert 'event.type === "line_drop"' in HTML
    assert "div.dataset.lineId = line.id" in HTML
    assert 'id="cleanup"' in HTML
    assert 'cleanup: $("cleanup").checked' in HTML
    assert "div.title = event.original" in HTML


def test_chips_offer_mid_meeting_rename():
    assert '"/api/roster/rename"' in HTML
    assert 'rename.title = `Name ${speaker.name}`;' in HTML


def test_recovered_transcripts_are_surfaced_in_the_status_line():
    assert "s.recovered" in HTML
    assert "RECOVERED" in HTML


def test_cleanup_download_state_is_shown_to_the_user():
    assert "downloading:" in HTML
    assert "Downloading cleanup model" in HTML


def test_nearest_guess_speakers_are_flagged_in_the_live_transcript():
    assert 'line.attribution === "nearest"' in HTML
    assert "who guess" in HTML
    assert ".line .who.guess" in HTML


def test_one_control_both_finds_a_saved_person_and_creates_a_new_one():
    assert 'id="new-person-name"' not in HTML
    assert 'id="create-person-btn"' not in HTML
    assert 'id="add-person-btn"' not in HTML
    assert "function renderPersonResults()" in HTML
    assert "function commitChoice(choice)" in HTML
    assert '"/api/library/speakers/create"' in HTML
    assert 'if (query && !matchingSpeaker(query)) personResults.push({ type: "create", name: query });' in HTML
    assert '`+ CREATE "${choice.name.toUpperCase()}"`' in HTML


def test_person_results_exclude_people_already_on_the_roster():
    assert "const onRoster = new Set(setupRoster.map((entry) => entry.speaker_id));" in HTML
    assert "!onRoster.has(speaker.id)" in HTML


def test_person_results_are_keyboard_navigable():
    assert 'if (event.key === "ArrowDown" || event.key === "ArrowUp")' in HTML
    assert "paintPersonActive()" in HTML
    assert 'aria-activedescendant' in HTML
    assert 'if (event.key === "Escape") { closePersonResults(); return; }' in HTML


def test_enter_in_the_person_search_adds_a_person_instead_of_starting_the_meeting():
    assert 'if (event.key !== "Enter") return;' in HTML
    assert "const choice = personResults[personActive] || personResults[0];" in HTML
    assert "if (choice) commitChoice(choice);" in HTML


def test_roster_rows_reorder_by_drag_or_by_keyboard():
    assert "button.title = `Move ${entry.name} ${word} to hotkey slot ${target + 1}`;" not in HTML
    assert 'grip.className = "grip"' in HTML
    assert "row.draggable = true;" in HTML
    assert "row.ondrop = (event) => {" in HTML
    assert "moveRosterEntry(from, index);" in HTML
    assert "Press Alt+Up or Alt+Down to move." in HTML
    assert 'const delta = event.key === "ArrowUp" ? -1 : event.key === "ArrowDown" ? 1 : 0;' in HTML
    assert 'rosterFocus = { action: "grip", index: to };' in HTML
    assert 'remove.title = `Remove ${entry.name} from this meeting`;' in HTML


def test_the_grip_is_drawn_in_css_not_a_font_glyph():
    assert ".grip::before" in HTML
    assert "box-shadow: 0 4px #6b6558" in HTML


def test_capture_options_share_one_row():
    assert '<div class="check-row"' in HTML
    assert ".check-row { display: flex;" in HTML
    assert "SYSTEM AUDIO" in HTML
    assert "CLEAN (AI)" in HTML


def test_a_pending_hotkey_choice_survives_background_state_updates():
    assert "let editingShortcut = null;" in HTML
    assert "let shortcutDraft = [];" in HTML
    assert "shortcutDraft = shortcutChord(shortcut);" in HTML
    assert "editingShortcut = null;\n    shortcutDraft = [];\n    refreshState()" in HTML


def test_roster_instructions_are_a_disclosure_rather_than_permanent_copy():
    assert '<details class="help">' in HTML
    assert "HOW THE ROSTER WORKS" in HTML
    assert 'id="hotkey-hint"' in HTML


def test_destructive_library_actions_sit_behind_an_overflow_toggle():
    assert 'actions.className = "row-actions"' in HTML
    assert "actions.append(rename, reset, remove);" in HTML
    assert "row.append(record, more, actions);" in HTML
    assert ".library-row.open .row-actions { display: flex; }" in HTML


def test_the_library_gains_a_filter_only_once_the_list_is_long():
    assert 'id="library-search"' in HTML
    assert "LIBRARY_FILTER_THRESHOLD" in HTML
    assert 'nameMatches(speaker.name, needle, "contains")' in HTML


def test_groups_collapse_by_default_and_label_their_member_list():
    assert 'document.createElement("details")' in HTML
    assert "card.open = openGroups.has(group.id);" in HTML
    assert "MEMBERS — ORDER SETS HOTKEY SLOTS" in HTML
    assert '${count} MEMBER${count === 1 ? "" : "S"}' in HTML


def test_selected_states_are_marked_with_the_oat_accent():
    assert ".nav-btn.active { background: var(--oat); }" in HTML
    assert "background: var(--oat); box-shadow: 3px 3px 0 var(--ink);" in HTML
    assert '.notes-tab[aria-expanded="true"] { background: var(--oat-dark); }' in HTML


def test_secondary_buttons_stay_unfilled():
    assert 'id="live-add-btn">+ ADD' in HTML
    assert 'class="mini primary" id="library-create"' not in HTML
    assert 'class="mini primary" id="group-create"' not in HTML
    assert 'record.className = trained ? "mini" : "mini primary";' in HTML


def test_chip_controls_use_glyphs_the_bundled_pixel_font_actually_has():
    assert '"✎"' not in HTML
    assert 'rename.textContent = "EDIT";' in HTML
    assert ".chip .label {\n  flex: 1 1 auto; min-width: 0;" in HTML


def test_profile_learning_feedback_uses_the_new_three_and_five_second_rules():
    assert "profile_learning: null" in HTML
    assert "LEARN ${Number(learning.speech_seconds || 0).toFixed(1)}" in HTML
    assert "SAMPLE ADDED" in HTML
    assert "SAMPLE SKIPPED" in HTML
    assert "ready_seconds: 5.0" in HTML


def test_every_shortcut_lives_in_one_card():
    assert 'id="shortcut-list"' in HTML
    assert "function renderShortcuts()" in HTML
    for field in (
        "dictation_modifiers", "dictation_email_modifiers", "hotkey_modifiers"
    ):
        assert f'field: "{field}"' in HTML
    assert 'class="modifier-grid" id=' not in HTML


def test_shortcut_rows_collapse_to_a_single_line():
    assert 'class="shortcut-chord' in HTML
    assert 'data-edit="${shortcut.id}"' in HTML
    assert 'data-save="${shortcut.id}"' in HTML
    assert 'data-cancel="${shortcut.id}"' in HTML


def test_the_speaker_shortcut_is_locked_while_recording():
    assert "lockedWhileRecording: true" in HTML
    assert "shortcut.lockedWhileRecording && (state.recording || state.saving)" in HTML


def test_dictation_card_keeps_behaviour_and_vocabulary():
    assert 'id="dictation-form"' in HTML
    assert 'id="vocabulary-list"' in HTML
    assert "function renderVocabulary()" in HTML
    assert "DICTATION" in HTML


def test_dictation_card_edits_are_not_clobbered_by_status_events():
    assert "if (!dictationDirty) {" in HTML
    assert "dictationDirty = true;" in HTML
    submit = HTML[HTML.index('$("dictation-form").onsubmit'):]
    assert submit.index("dictationDirty = false;") < submit.index("refreshState()")


def test_dictation_save_sends_every_field_it_owns():
    for field in (
        "dictation_email_detection", "dictation_restore_clipboard",
        "dictation_spoken_punctuation",
        "dictation_vocabulary", "overlay_enabled",
    ):
        assert f"{field}:" in HTML


def test_the_enable_switch_lives_in_the_card_header():
    head = HTML[HTML.index('<div class="card-head">'):]
    head = head[:head.index("</div>")]
    assert 'id="dictation-enabled"' in head


def test_the_enable_switch_applies_without_a_save():
    handler = HTML[HTML.index('$("dictation-enabled").onchange'):]
    handler = handler[:handler.index("\n};")]
    assert '"/api/dictation/toggle"' in handler
    submit = HTML[HTML.index('$("dictation-form").onsubmit'):]
    assert "dictation_enabled:" not in submit


def test_turning_dictation_off_greys_out_the_rest_of_the_card():
    assert 'id="dictation-body"' in HTML
    assert '.card-body.off {' in HTML
    assert 'body.classList.toggle("off", !enabled);' in HTML
    assert "body.inert = !enabled;" in HTML


def test_the_dictation_card_no_longer_saves_chords():
    submit = HTML[HTML.index('$("dictation-form").onsubmit'):]
    submit = submit[:submit.index("};")]
    assert "dictation_modifiers" not in submit
    assert "hotkey_modifiers" not in submit


def test_dictation_status_mirrors_the_overlay():
    assert 'id="dictation-status"' in HTML
    assert 'event.type === "dictation"' in HTML
    assert "function renderDictationStatus()" in HTML
    assert "DICTATION_LABELS" in HTML


def test_empty_email_chord_reads_as_off():
    assert 'allowEmpty: true' in HTML
    assert 'shortcut.allowEmpty ? "OFF" : "CHOOSE A MODIFIER"' in HTML


def test_navigation_is_a_vertical_rail_not_tabs():
    assert '<nav class="nav-rail" role="tablist" aria-orientation="vertical"' in HTML
    assert 'class="tabs"' not in HTML
    for section in ("nav-meeting", "nav-dictation", "nav-settings", "nav-info"):
        assert f'id="{section}"' in HTML
    assert "function openSection(name)" in HTML
    assert "function openTab(" not in HTML


def test_every_rail_button_maps_to_a_section():
    for view in ("meeting-view", "dictation-view", "settings-view", "info-view"):
        assert f'id="{view}"' in HTML


def test_rail_glyphs_are_drawn_in_css_not_a_font():
    assert ".nav-glyph.info" in HTML
    assert ".nav-glyph.dictation" in HTML
    assert "clip-path: polygon" in HTML


def test_history_is_listed_with_copy_and_clear():
    assert 'id="history-list"' in HTML
    assert 'id="history-clear"' in HTML
    assert "function renderHistory()" in HTML
    assert '"/api/dictation/copy"' in HTML
    assert '"/api/dictation/history/clear"' in HTML


def test_history_offers_copy_rather_than_reinsert():
    assert ">COPY<" in HTML
    assert '"/api/dictation/insert"' not in HTML


def test_transcript_text_never_rides_the_event_stream():
    assert 'if (event.phase === "inserted") refreshHistory();' in HTML


def test_history_state_does_not_shadow_the_window_global():
    assert "let dictationHistory = [];" in HTML
    assert "let history = [];" not in HTML


def test_info_summarises_status_and_shortcuts():
    assert "function renderInfo()" in HTML
    assert 'id="info-status"' in HTML
    assert 'id="info-shortcuts"' in HTML
    assert "dictation_replay_label" in HTML


def test_transient_dictation_phases_reset_in_the_browser():
    assert "DICTATION_TRANSIENT" in HTML
    assert 'phase: "idle"' in HTML
    assert "clearTimeout(dictationReset)" in HTML


def test_meeting_is_the_landing_section():
    assert '<button class="nav-btn active" id="nav-meeting"' in HTML
    assert 'id="nav-home"' not in HTML
    assert HTML.index('id="nav-meeting"') < HTML.index('id="nav-dictation"')


def test_info_is_pinned_to_the_bottom_of_the_rail():
    assert HTML.index('id="nav-info"') > HTML.index('id="nav-settings"')
    assert ".nav-btn.info {" in HTML
    assert "margin-top: auto;" in HTML


def test_roster_controls_stay_inside_the_rail():
    assert ".chip-row .chip { flex: 1 1 150px; width: auto; min-width: 0; }" in HTML
    assert ".chip-row { display: flex; flex-wrap: wrap;" in HTML
    assert "position: relative; z-index: 1;" in HTML


def test_a_narrow_chip_keeps_the_name_and_drops_the_slot_tag():
    assert ".chip .label {\n  flex: 1 1 auto; min-width: 0;\n  overflow-wrap: anywhere;\n}" in HTML
    assert "container-type: inline-size;" in HTML
    assert "@container (max-width: 240px) {\n  .chip .progress { display: none; }" in HTML
    assert "@container (max-width: 190px) {\n  .chip .slot { display: none; }" in HTML
    assert "chip.title = `${speaker.name} — hotkey ${bankKey}" in HTML


def test_enter_files_a_note_and_shift_enter_writes_a_newline():
    assert '$("notes-input").addEventListener("keydown"' in HTML
    assert 'if (event.key !== "Enter" || event.shiftKey) return;' in HTML
    assert '$("notes-form").requestSubmit();' in HTML


def test_an_open_notes_drawer_makes_room_instead_of_covering_the_transcript():
    assert '@media (min-width: 1050px) {' in HTML
    assert "body.notes-open .console { margin-right: 320px; }" in HTML
    assert "body.notes-open .notes-tab { right: 320px; }" in HTML
    assert 'document.body.classList.toggle("notes-open", open);' in HTML


def test_the_notes_tab_does_not_cover_the_transcript():
    assert "padding: 18px 42px 18px 18px;" in HTML
    assert "padding: 24px 42px 24px 24px;" in HTML


def test_the_console_fills_the_window():
    assert "max-width: 1060px;" not in HTML
    assert ".console {\n  height: 100%;" in HTML
    assert ".console-body { display: flex; align-items: stretch; flex: 1; min-height: 0; }" in HTML
    assert ".body { display: flex; flex: 1; min-height: 0; }" in HTML
    assert "max-height: 68vh;" not in HTML


def test_the_transcription_model_is_pickable_from_settings():
    assert 'id="whisper-model-grid"' in HTML
    assert "function renderModelSettings()" in HTML
    assert 'post("/api/settings", { whisper_model: name })' in HTML
    assert HTML.index('id="whisper-model-grid"') < HTML.index('id="dictation-form"')


def test_the_model_picker_is_disabled_on_the_openvino_backend():
    assert 'state.backend === "openvino"' in HTML
    assert "state.transcription_model" in HTML
    assert "THE MODEL CHOICE DOES NOT APPLY TO THE OPENVINO BACKEND" in HTML


def test_naming_a_guest_in_the_roster_also_identifies_them():
    assert "function speakerEditor(" in HTML
    assert "let editingSpeaker = null;" in HTML
    assert 'post("/api/roster/rename", { index, name: name.trim() })' not in HTML
    assert "const match = matchingSpeaker(name);" in HTML
    assert "speaker_id: match ? match.id : null," in HTML


def test_the_inline_name_editor_survives_a_repaint():
    assert "let speakerDraft" in HTML
    assert "keepFocus(drawPlayers);" in HTML
    assert 'input.dataset.focus = "speaker-name";' in HTML


def test_a_poisoned_voice_profile_can_be_reset_without_ending_the_meeting():
    assert 'post("/api/roster/reset_profile", { index })' in HTML
    assert '>RESET<' in HTML or 'resetVoice.textContent = "RESET";' in HTML
    assert "you retrain by pressing their hotkey." in HTML
    assert 'speaker.profile_state !== "untrained"' in HTML


def test_an_unknown_line_can_be_put_on_someone_by_clicking_it():
    assert "function openLinePicker(" in HTML
    assert 'assignLine({ id: lineId, index })' in HTML
    assert '{ speaker: { name: "Unknown" }, index: null }' in HTML
    assert ".line-picker" in HTML
    assert "div.tabIndex = linesEditable ? 0 : -1;" in HTML


def test_a_new_person_can_be_named_right_from_the_line():
    assert 'input.placeholder = "Type a name";' in HTML
    assert 'input.setAttribute("list", "live-person-options");' in HTML
    assert 'assignLine({ id: lineId, name, speaker_id: match ? match.id : null });' in HTML
    assert 'if (event.key === "Escape")' in HTML
    assert '.line .who.unknown' in HTML


def test_the_line_picker_survives_a_status_repaint():
    assert '$("screen").appendChild(picker);' in HTML
    assert "function anchorLinePicker()" in HTML
    assert "if (!s.recording) {\n    closeLinePicker();" in HTML
    assert "  anchorLinePicker();\n}" in HTML


def test_relabelling_a_line_keeps_its_click_hint():
    assert "if (event.original) div.title = event.original;" in HTML
    assert 'div.title = event.original || "";' not in HTML


def test_an_automatically_named_line_needs_no_new_browser_code():
    assert 'new Set(["line", "line_update", "line_drop"])' in HTML
    assert "paintLine(div, event);" in HTML


def test_start_end_and_save_sit_in_the_pinned_footer_of_the_rail():
    for button in ("start-btn", "stop-btn", "discard-btn", "finalize-btn"):
        before = HTML[: HTML.index(f'id="{button}"')]
        footer = before.rindex('<div class="rail-foot">')
        assert "</div>" not in before[footer:], button
    assert re.search(r"\.rail-head, \.rail-foot \{ position: sticky", HTML)


def css_colour(value: str) -> str:
    variable = re.fullmatch(r"var\((--[\w-]+)\)", value)
    if variable:
        value = re.search(rf"{variable[1]}: (#[0-9A-Fa-f]+);", HTML)[1]
    digits = value.lstrip("#")
    return digits if len(digits) == 6 else "".join(d * 2 for d in digits)


def contrast(first: str, second: str) -> float:
    def luminance(colour: str) -> float:
        channels = [int(css_colour(colour)[i : i + 2], 16) / 255 for i in (0, 2, 4)]
        linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    light, dark = sorted((luminance(first), luminance(second)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


def declared(selector: str, prop: str) -> str:
    rule = re.search(rf"\n{re.escape(selector)} \{{([^}}]*)\}}", HTML)
    assert rule, selector
    return re.search(rf"(?<![\w-]){prop}: ([^;]+);", rule[1])[1].split()[-1]


def test_small_text_meets_wcag_aa_contrast():
    for selector, background in (
        (".status-grid .value.warn", "var(--paper)"),
        (".mini.danger", "var(--paper)"),
        (".settings-message.error", "#fff"),
        (".settings-message.saved", "#fff"),
        (".profile-pill.ready", "var(--paper)"),
        (".statusline .saved", "var(--paper)"),
        (".history-row .email-tag", "var(--paper)"),
        (".screen .empty", "var(--screen)"),
        (".line .t", "var(--screen)"),
        (".dictation-status.failed", "var(--screen)"),
        (".setup-roster-row.untrained, .setup-roster-row.learning", "#d2d0ca"),
    ):
        assert contrast(declared(selector, "color"), background) >= 4.5, selector
    for selector in (".btn.stop", ".dictation-status.live"):
        assert contrast("#fff", declared(selector, "background")) >= 4.5, selector


def test_focus_rings_stand_out_from_what_is_behind_them():
    rings = re.findall(r"focus[^{}]*\{[^}]*outline: \d+px solid (var\(--[\w-]+\))", HTML)
    assert rings and set(rings) == {"var(--ink)", "var(--screen-hi)"}
    assert contrast("var(--ink)", "var(--paper)") >= 3
    assert contrast("var(--screen-hi)", "var(--screen)") >= 3


def test_the_transcript_is_announced_once_not_as_a_live_region():
    assert '<div class="screen" id="screen">' in HTML
    assert 'id="announcer" aria-live="polite"' in HTML


def test_the_not_connected_notice_is_outside_every_view_that_can_be_hidden():
    class Ancestors(HTMLParser):
        def __init__(self):
            super().__init__()
            self.stack, self.found = [], None

        def handle_starttag(self, tag, attrs):
            if tag in ("meta", "link", "input", "br", "img"):
                return
            self.stack.append(dict(attrs).get("id"))
            if self.stack[-1] == "offline":
                self.found = self.stack[:-1]

        def handle_endtag(self, tag):
            if self.stack:
                self.stack.pop()

    parser = Ancestors()
    parser.feed(HTML)
    views = {"meeting-view", "dictation-view", "settings-view", "info-view"}
    assert parser.found is not None and not views & set(parser.found)


def test_the_offline_body_state_does_not_share_a_class_with_the_banner():
    assert 'class="offline-banner pixel" id="offline"' in HTML
    assert not re.search(r"\n\.offline \{", HTML)


def test_a_saving_meeting_cannot_be_ended_twice():
    assert "const saving = !!s.saving;" in HTML
    assert 'saving ? "SAVING…"' in HTML
    assert '$("stop-btn").disabled = saving;' in HTML


def test_power_off_asks_first_while_a_meeting_is_unfinished():
    assert "state.recording || state.saving || Array.isArray(state.pending_backfill)" in HTML
    assert "if (unfinished && !window.confirm(" in HTML


def test_the_recovery_notice_has_its_own_line_and_can_be_dismissed():
    assert 'id="recovery"' in HTML
    assert 'id="recovery-dismiss"' in HTML
    assert 'renderRecovery(s.recovered || []);' in HTML
