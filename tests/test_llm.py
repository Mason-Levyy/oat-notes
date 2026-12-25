import threading
import time

import pytest

from oat_notes.llm import MAX_FOREGROUND_STREAK, LlmEngine, PriorityLock


class Holders:
    """Threads that queue on the lock and record the order they got in."""

    def __init__(self, lock):
        self.lock = lock
        self.order = []
        self.threads = []

    def queue(self, name, background):
        before = self.lock._waiting[background]

        def run():
            with self.lock.hold(background):
                self.order.append(name)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        self.threads.append(thread)
        deadline = time.monotonic() + 2.0
        while self.lock._waiting[background] == before and time.monotonic() < deadline:
            time.sleep(0.001)

    def join(self):
        for thread in self.threads:
            thread.join(2.0)
            assert not thread.is_alive()


def test_foreground_callers_go_ahead_of_waiting_background_ones():
    lock = PriorityLock()
    holders = Holders(lock)
    with lock.hold(background=True):
        holders.queue("cleanup", True)
        holders.queue("dictation", False)
    holders.join()

    assert holders.order == ["dictation", "cleanup"]


def test_a_background_caller_is_not_starved():
    lock = PriorityLock()
    holders = Holders(lock)
    with lock.hold(background=False):
        holders.queue("cleanup", True)
        for index in range(MAX_FOREGROUND_STREAK + 3):
            holders.queue(f"dictation {index}", False)
    holders.join()

    assert holders.order.index("cleanup") == MAX_FOREGROUND_STREAK


def test_a_failed_generation_releases_the_engine():
    class Pipeline:
        def start_chat(self, system_prompt):
            pass

        def finish_chat(self):
            pass

        def generate(self, prompt, **kwargs):
            if prompt == "bad":
                raise RuntimeError("boom")
            return prompt

    engine = LlmEngine.__new__(LlmEngine)
    engine._lock = PriorityLock()
    engine._pipeline = Pipeline()

    with pytest.raises(RuntimeError):
        engine.generate("s", "bad", 4, background=True)
    assert engine.generate("s", "good", 4) == "good"
