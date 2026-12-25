"""The meeting endpoints: start, stop, finalize, the live roster, and the
transcript lines and notes."""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING

from ..attribution import Speaker
from ..line_feed import LineFeed
from ..log import error_kind
from ..session import MicrophoneError, Session, SessionOptions
from .bridge import SessionBridge
from .requests import (
    Body,
    bad_request,
    conflict,
    not_found,
    parse_direction,
    parse_flag,
    parse_int,
    parse_object,
    parse_optional_id,
    parse_optional_int,
    parse_renames,
    parse_roster,
    parse_text,
)
from .state import AppState, guests_with_lines

if TYPE_CHECKING:
    from ..speaker_store import SpeakerStore

log = logging.getLogger(__name__)

QUIT_SAVE_LIMIT_SECONDS = 180.0
SAVING_PROGRESS_SECONDS = 1.0
MICROPHONE_FAILED = (
    "could not start the meeting: check that the microphone is plugged in"
    " and allowed in Windows privacy settings"
)


def _library_name(store: SpeakerStore | None, speaker_id: str | None) -> str | None:
    """The saved name behind a library id; None when no id was given."""
    if speaker_id is None or store is None:
        return None
    profile = store.find(speaker_id)
    if profile is None:
        raise not_found("speaker not found")
    return profile.name


def _roster_from(state: AppState, body: Body) -> tuple[Speaker, ...]:
    roster = []
    for entry in parse_roster(body):
        name = entry.name
        if entry.speaker_id and state.speaker_store is not None:
            profile = state.speaker_store.find(entry.speaker_id)
            if profile is None:
                raise not_found("saved speaker not found")
            name = profile.name
        if name:
            roster.append(Speaker(name=name, speaker_id=entry.speaker_id, hotkey_slot=entry.hotkey_slot))
    return tuple(roster)


def _rescan_audio_devices(state: AppState) -> None:
    """The meeting's default speakers and microphone are whatever is plugged
    in now, not whatever was plugged in when the app launched."""
    if state.dictation is None or state.dictation.rescan_audio_devices():
        return
    log.warning("audio devices not rescanned: dictation is busy; using the list from launch")


def start_session(state: AppState, body: Body) -> dict:
    _rescan_audio_devices(state)
    with state.lock:
        if state.shutdown.is_set():
            raise conflict("oat-notes is shutting down")
        state.refuse_while_saving()
        if state.awaiting_backfill is not None:
            raise conflict("save the last meeting before starting a new one")
        if state.session is not None:
            raise conflict("already recording")
        if state.enrollment is not None:
            raise conflict("stop the voice recording before starting a meeting")
        if state.transcriber is None:
            if state.model_status == "error":
                raise conflict(state.model_error or "model failed to load")
            raise conflict("transcription model is still loading")
        roster = _roster_from(state, body)
        if roster and state.speaker_model_status == "loading":
            raise conflict("speaker recognition is still loading, try again in a moment")
        meeting_name = parse_text(body, "name") or "meeting"
        options = SessionOptions(
            speakers=roster,
            vocabulary=state.settings.dictation_vocabulary,
            meeting_name=meeting_name,
            use_loopback=parse_flag(body, "loopback", True) and state.use_loopback,
            device_index=state.device_index,
            loopback_index=state.loopback_index,
            out_dir=state.out_dir,
            hotkey_modifiers=state.settings.hotkey_modifiers,
            hotkey_listener=state.hotkey_listener,
            speaker_store=state.speaker_store,
            embedding_engine=state.embedding_engine,
            tracking_embedding_engine=state.tracking_embedding_engine,
            cleaner=state.cleaner if parse_flag(body, "cleanup", True) else None,
        )
        previous = (state.roster, state.meeting_name, state.lines)
        state.roster, state.meeting_name, state.lines = roster, meeting_name, LineFeed()
        session = None
        bridge = SessionBridge(state)
        try:
            session = Session(state.config, options, state.transcriber, bridge.events())
            session.start()
        except Exception as error:
            log.error("the meeting did not start: %s", error_kind(error))
            if session is not None:
                _abandon(session)
            state.roster, state.meeting_name, state.lines = previous
            raise conflict(_start_failure(error)) from error
        state.session = session
        state.last_saved = None
    threading.Thread(
        target=bridge.watch_health, args=(session,), name="health", daemon=True
    ).start()
    state.publish_status()
    return state.status()


def _start_failure(error: Exception) -> str:
    if isinstance(error, MicrophoneError):
        return MICROPHONE_FAILED
    reason = getattr(error, "strerror", None) or error_kind(error)
    return f"could not start the meeting: {reason} (see the oat-notes log)"


def _abandon(session: Session) -> None:
    """Tear down a meeting that only partly started."""
    for step in (session.stop, session.discard):
        try:
            step()
        except Exception as error:
            log.error("cleaning up a failed start failed: %s", error_kind(error))


def _save(state: AppState, session: Session, renames: dict[str, str] | None = None) -> None:
    """Save the meeting, or keep it waiting so SAVE TRANSCRIPT tries again.
    Call with the state lock held."""
    try:
        saved = session.save(renames)
    except Exception as error:
        log.error("saving the transcript failed: %s", error_kind(error))
        state.awaiting_backfill = session
        state.save_failed = True
        reason = getattr(error, "strerror", None) or error_kind(error)
        state.save_error = f"transcript not saved, try again: {reason}"
        state.publish_status()
        raise conflict(state.save_error) from error
    state.awaiting_backfill = None
    state.save_failed = False
    state.save_error = None
    state.last_saved = str(saved) if saved else None


def stop_session(state: AppState, body: Body) -> dict:
    discard = parse_flag(body, "discard", False)
    with state.lock:
        session = state.require_session()
        state.session = None
        state.saving_session = session
        state.save_done.clear()
    try:
        state.publish_status()
        threading.Thread(
            target=_report_saving, args=(state,), name="saving-progress", daemon=True
        ).start()
        _drain_and_save(state, session, discard)
    finally:
        state.saving_session = None
        state.save_done.set()
        state.publish_status()
    return state.status()


def _report_saving(state: AppState) -> None:
    """Tell the page how much audio is still to be transcribed."""
    while not state.save_done.wait(SAVING_PROGRESS_SECONDS):
        state.hub.publish({"type": "saving", "seconds_left": state.saving_seconds_left})


def _drain_and_save(state: AppState, session: Session, discard: bool) -> None:
    if discard:
        session.cancel_cleanup()
    try:
        session.stop()
    except Exception as error:
        log.error("stopping the meeting failed, saving what there is: %s", error_kind(error))
    needs_backfill = not discard and bool(guests_with_lines(session)) and not session.log.is_empty
    with state.lock:
        if needs_backfill:
            state.awaiting_backfill = session
        elif discard:
            session.discard()
            state.last_saved = None
        else:
            _save(state, session)


def save_before_quit(state: AppState, limit: float = QUIT_SAVE_LIMIT_SECONDS) -> bool:
    """Finish and write every meeting still in memory, waiting at most
    ``limit`` seconds. False means only the crash-safety journal is left."""
    worker = threading.Thread(
        target=_save_everything, args=(state,), name="save-on-quit", daemon=True
    )
    worker.start()
    worker.join(limit)
    if worker.is_alive():
        log.error("quitting before the meeting finished saving; its journal is kept")
        return False
    return state.session is None and state.awaiting_backfill is None


def _save_everything(state: AppState) -> None:
    while True:
        state.save_done.wait()
        with state.lock:
            live = state.session is not None
        if live:
            try:
                stop_session(state, {})
            except Exception as error:
                log.error("stopping the meeting on quit failed: %s", error_kind(error))
        if not state.saving:
            break
    with state.lock:
        if state.awaiting_backfill is not None:
            try:
                _save(state, state.awaiting_backfill)
            except Exception as error:
                log.error("saving on quit failed: %s", error_kind(error))


def finalize(state: AppState, body: Body) -> dict:
    renames = parse_renames(body)
    guest_profiles = parse_object(body, "guest_profiles")
    with state.lock:
        session = state.awaiting_backfill
        if session is None:
            raise conflict("nothing awaiting backfill")
        if state.speaker_store is not None:
            chosen = _guest_choices(state.speaker_store, guest_profiles)
            renames.update(_identify_guests(state.speaker_store, session, chosen))
        _save(state, session, renames)
        state.lines.relabel(renames)
    state.publish_status()
    return state.status()


def _guest_choices(
    store: SpeakerStore, selections: Body
) -> list[tuple[str, str | None, str]]:
    """Every guest's choice as (guest, saved id, new name), checked before any
    of them is acted on, so one bad entry leaves nothing half done."""
    chosen = []
    for guest_name, selection in selections.items():
        if not isinstance(selection, dict):
            continue
        speaker_id = parse_optional_id(selection)
        name = parse_text(selection, "name")
        if speaker_id:
            if store.find(speaker_id) is None:
                raise conflict("speaker not found")
        elif name:
            try:
                name = store.clean_name(name)
            except ValueError as error:
                raise conflict(str(error)) from error
        else:
            continue
        chosen.append((str(guest_name), speaker_id, name))
    return chosen


def _identify_guests(
    store: SpeakerStore, session: Session, chosen: list[tuple[str, str | None, str]]
) -> dict[str, str]:
    """A typed name that is already saved means that person."""
    renames = {}
    for guest_name, speaker_id, name in chosen:
        if speaker_id:
            profile = store.profile(speaker_id)
        else:
            profile = store.find_by_name(name) or store.create_speaker(name)
        try:
            session.persist_guest(guest_name, profile.speaker_id)
        except (KeyError, ValueError) as error:
            log.warning("guest voice samples not kept: %s", error_kind(error))
        renames[guest_name] = profile.name
    return renames


def give_up_save(state: AppState, body: Body) -> dict:
    """Stop trying to save a meeting the drive keeps refusing, after one last
    attempt. If that fails too its journal stays, so the next launch recovers
    what reached it."""
    with state.lock:
        session = state.awaiting_backfill
        if session is None or not state.save_failed:
            raise conflict("there is no failed save to give up on")
        try:
            saved = session.save()
        except Exception as error:
            log.error("saving the transcript failed: %s", error_kind(error))
            session.keep_journal()
            saved = None
        state.awaiting_backfill = None
        state.save_failed = False
        state.save_error = None
        state.last_saved = str(saved) if saved else None
    state.publish_status()
    return state.status()


def add_guest(state: AppState, body: Body) -> dict:
    with state.lock:
        session = state.require_session()
        index = session.add_guest()
        state.sync_roster(session)
        session.show_bank_of(index)
    state.publish_status()
    return state.status()


def add_roster_speaker(state: AppState, body: Body) -> dict:
    with state.lock:
        session = state.require_session()
        speaker_id = parse_optional_id(body)
        name = _library_name(state.speaker_store, speaker_id) or parse_text(body, "name")
        if not name:
            raise bad_request("a name is required")
        index = session.add_speaker(name, speaker_id)
        state.sync_roster(session)
        session.show_bank_of(index)
    state.publish_status()
    return state.status()


def remove_roster_speaker(state: AppState, body: Body) -> dict:
    index = parse_int(body, "index")
    with state.lock:
        session = state.require_session()
        error = session.remove_speaker(index)
        if error:
            raise conflict(error)
        state.sync_roster(session)
    state.publish_status()
    return state.status()


def rename_roster_speaker(state: AppState, body: Body) -> dict:
    index = parse_int(body, "index")
    with state.lock:
        session = state.require_session()
        old = session.roster[index].name if 0 <= index < len(session.roster) else None
        speaker_id = parse_optional_id(body)
        _library_name(state.speaker_store, speaker_id)
        error = session.rename_speaker(index, str(body.get("name") or ""), speaker_id)
        if error:
            raise conflict(error)
        new_name = session.roster[index].name
        if old is not None and old != new_name:
            state.lines.relabel({old: new_name})
        state.sync_roster(session)
    state.publish_status()
    return state.status()


def assign_line(state: AppState, body: Body) -> dict:
    """Put a transcript line on a person by hand: a roster ``index``, or a
    ``name`` (with an optional library ``speaker_id``) for someone who is not
    on the roster yet. Recording only: once the meeting stops the session —
    and with it the log this writes through to — is gone."""
    line_id = parse_int(body, "id")
    with state.lock:
        session = state.require_session()
        if "name" in body:
            speaker_id = parse_optional_id(body)
            name = _library_name(state.speaker_store, speaker_id) or str(body.get("name") or "")
            index, error = session.assign_line_to_name(line_id, name, speaker_id)
            if error:
                raise conflict(error)
            state.sync_roster(session)
            state.publish_status()
        else:
            index = parse_optional_int(body, "index")
            error = session.assign_line(line_id, index)
            if error:
                raise conflict(error)
        name = "Unknown" if index is None else session.roster[index].name
        SessionBridge(state).relabel(line_id, name, index, "manual", None)
    if "name" not in body:
        state.publish_status()
    return state.status()


def reset_roster_profile(state: AppState, body: Body) -> dict:
    """The in-meeting counterpart to the library reset, which is refused
    while a session is live."""
    index = parse_int(body, "index")
    with state.lock:
        session = state.require_session()
        error = session.reset_speaker_profile(index)
        if error:
            raise conflict(error)
    state.publish_status()
    return state.status()


def cancel_profile_learning(state: AppState, body: Body) -> dict:
    with state.lock:
        session = state.require_session()
    session.cancel_profile_learning()
    return state.status()


def add_note(state: AppState, body: Body) -> dict:
    text = parse_text(body, "text", required_message="note text is required")
    with state.lock:
        session = state.require_session()
        session.add_note(text)
    return state.status()


def switch_speaker(state: AppState, body: Body) -> dict:
    index = parse_int(body, "index")
    with state.lock:
        session = state.session
    if session is not None:
        session.switch_speaker(index)
    return state.status()


def page_hotkeys(state: AppState, body: Body) -> dict:
    direction = parse_direction(body)
    with state.lock:
        session = state.session
    if session is not None:
        session.page_hotkeys(direction)
    return state.status()
