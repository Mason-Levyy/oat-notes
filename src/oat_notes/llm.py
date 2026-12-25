"""One local open-weight LLM, shared by every consumer.

Transcript cleanup and dictation formatting want the same small instruct
model, and loading it twice would cost about a gigabyte and a second cold
start. The lock is what makes sharing safe: ``start_chat``/``finish_chat``
mutate pipeline state, so two threads generating at once would splice each
other's conversations together. Someone is waiting on a dictation and
nobody is waiting on cleanup, so foreground calls go first.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

from .config import Config
from .models import (
    load_on_device_or_fall_back,
    openvino_cache_dir,
    openvino_model_cached,
    resolve_openvino_model,
)

MAX_FOREGROUND_STREAK = 4


class PriorityLock:
    """A lock that serves foreground holders before background ones. After
    ``MAX_FOREGROUND_STREAK`` in a row a waiting background holder gets a
    turn, so neither side starves."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._held = False
        self._waiting = {False: 0, True: 0}
        self._streak = 0

    @contextmanager
    def hold(self, background: bool) -> Iterator[None]:
        with self._changed:
            self._waiting[background] += 1
            try:
                self._changed.wait_for(lambda: self._may_enter(background))
            finally:
                self._waiting[background] -= 1
                self._changed.notify_all()
            self._held = True
            overtaking = not background and self._waiting[True]
            self._streak = self._streak + 1 if overtaking else 0
        try:
            yield
        finally:
            with self._changed:
                self._held = False
                self._changed.notify_all()

    def _may_enter(self, background: bool) -> bool:
        if self._held:
            return False
        background_is_owed = self._streak >= MAX_FOREGROUND_STREAK
        if background:
            return background_is_owed or not self._waiting[False]
        return not (background_is_owed and self._waiting[True])


def load_runtime():
    """The optional OpenVINO GenAI package, or an ``ImportError`` saying how to
    install it."""
    try:
        import openvino_genai
    except ImportError as error:
        raise ImportError(
            "The local LLM is an optional extra — install it with:"
            " uv sync --extra openvino"
        ) from error
    return openvino_genai


class LlmEngine:
    def __init__(
        self, model: str, device: str = "CPU", offline: bool = False
    ) -> None:
        openvino_genai = load_runtime()
        model_dir = resolve_openvino_model(model, offline)
        self.model = model
        self._lock = PriorityLock()
        cache_dir = str(openvino_cache_dir())
        self._pipeline, self.device = load_on_device_or_fall_back(
            lambda chosen: openvino_genai.LLMPipeline(
                model_dir, device=chosen, CACHE_DIR=cache_dir
            ),
            device,
            "language model",
            model_dir,
        )

    @classmethod
    def from_config(cls, config: Config) -> LlmEngine:
        return cls(config.cleanup_model, config.cleanup_device, config.offline)

    def generate(
        self,
        system_prompt: str,
        prompt: str,
        max_new_tokens: int,
        background: bool = False,
    ) -> str:
        """Greedy single-turn generation. Each call is its own conversation,
        so no state carries between a cleanup line and a dictation."""
        with self._lock.hold(background):
            self._pipeline.start_chat(system_prompt)
            try:
                output = self._pipeline.generate(
                    prompt, max_new_tokens=max_new_tokens, do_sample=False
                )
            finally:
                self._pipeline.finish_chat()
        return str(output)

    def warm_up(self, system_prompt: str = "You are a helpful assistant.") -> None:
        """One dummy generation so the first real request isn't slowed by
        lazy compilation."""
        self.generate(system_prompt, "hello", max_new_tokens=4)


def model_is_cached(config: Config) -> bool:
    return openvino_model_cached(config.cleanup_model)
