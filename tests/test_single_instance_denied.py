from types import SimpleNamespace

from oat_notes import single_instance


def test_a_lock_held_by_an_elevated_copy_turns_this_one_away(tmp_path, monkeypatch):
    kernel32 = SimpleNamespace(CreateMutexW=lambda *a: None)
    monkeypatch.setattr(single_instance, "_IS_WINDOWS", True)
    monkeypatch.setattr(single_instance, "_kernel32", kernel32)
    monkeypatch.setattr(single_instance.ctypes, "get_last_error", lambda: 5, raising=False)
    lock = single_instance.SingleInstance(record=tmp_path / "instance.json")
    assert lock.acquire(8737) == "http://127.0.0.1:8737"
