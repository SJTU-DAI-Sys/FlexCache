"""Native EngineCore entry-point signatures must survive Scheduler subclassing.

No model or allocator is replaced in integration tests. Here we isolate the
thin forwarding wrapper itself, including the actual EngineCore bool argument.
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

from vllm.v1.core.sched.scheduler import Scheduler
from flexkv_vllm.scheduler import FlexKVScheduler


@pytest.mark.parametrize("throttle_prefills", [False, True])
@pytest.mark.parametrize("keyword", [False, True])
def test_schedule_accepts_native_engine_throttle_argument_and_forwards_unchanged(
        monkeypatch, throttle_prefills, keyword):
    calls, notes = [], []
    scheduled = {"already-admitted-request": 32}
    result = SimpleNamespace(num_scheduled_tokens=scheduled)

    def native_schedule(self, throttle_prefills=False):
        calls.append(throttle_prefills)
        return result

    monkeypatch.setattr(Scheduler, "schedule", native_schedule)
    scheduler = object.__new__(FlexKVScheduler)
    scheduler.flexkv_bridge = SimpleNamespace(note_scheduled=notes.append)
    returned = (scheduler.schedule(throttle_prefills=throttle_prefills) if keyword
                else scheduler.schedule(throttle_prefills))
    assert returned is result
    assert len(calls) == 1 and calls[0] is throttle_prefills
    assert len(notes) == 1 and notes[0] is scheduled


@pytest.mark.parametrize("bridge_enabled", [False, True])
def test_schedule_default_keeps_native_false_and_original_result(monkeypatch, bridge_enabled):
    calls, notes = [], []
    result = SimpleNamespace(num_scheduled_tokens={})

    def native_schedule(self, throttle_prefills=False):
        calls.append(throttle_prefills)
        return result

    monkeypatch.setattr(Scheduler, "schedule", native_schedule)
    scheduler = object.__new__(FlexKVScheduler)
    scheduler.flexkv_bridge = (SimpleNamespace(note_scheduled=notes.append)
                               if bridge_enabled else None)
    assert scheduler.schedule() is result
    assert len(calls) == 1 and calls[0] is False
    assert notes == ([result.num_scheduled_tokens] if bridge_enabled else [])


def test_all_public_overrides_accept_current_native_positional_and_keyword_calls():
    methods = {name for name,value in FlexKVScheduler.__dict__.items()
               if callable(value) and (not name.startswith("_") or name == "__init__")}
    assert methods == {"__init__", "add_request", "schedule", "update_from_output",
                       "finish_requests", "shutdown"}
    marker = object()
    for name in sorted(methods):
        native = inspect.signature(getattr(Scheduler, name))
        adapter = inspect.signature(getattr(FlexKVScheduler, name))
        for with_optional in (False, True):
            positional, keyword_pos, keywords = [], [], {}
            for parameter in native.parameters.values():
                if parameter.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                    continue
                if not with_optional and parameter.default is not inspect.Parameter.empty:
                    continue
                if parameter.kind is inspect.Parameter.POSITIONAL_ONLY or parameter.name == "self":
                    positional.append(marker)
                    keyword_pos.append(marker)
                elif parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD:
                    positional.append(marker)
                    keywords[parameter.name] = marker
                else:
                    # All inspected native public entry points currently have
                    # no keyword-only params; preserve a valid check if added.
                    keywords[parameter.name] = marker
            native.bind(*keyword_pos, **keywords)
            adapter.bind(*keyword_pos, **keywords)
            kw_only = {p.name:marker for p in native.parameters.values()
                       if p.kind is inspect.Parameter.KEYWORD_ONLY
                       and (with_optional or p.default is inspect.Parameter.empty)}
            native.bind(*positional, **kw_only)
            adapter.bind(*positional, **kw_only)


def test_schedule_publishes_after_native_batch_before_schedule_metadata(monkeypatch):
    events = []
    scheduled = {"second":16,"first":32}
    result = SimpleNamespace(num_scheduled_tokens=scheduled)
    def native_schedule(self, throttle_prefills=False):
        events.append(("native",throttle_prefills))
        return result
    monkeypatch.setattr(Scheduler,"schedule",native_schedule)
    scheduler = object.__new__(FlexKVScheduler)
    scheduler.flexkv_bridge = SimpleNamespace(
        publish_unicache_hits=lambda ids:events.append(("publish",ids)),
        note_scheduled=lambda ids:events.append(("note",ids)))
    assert scheduler.schedule() is result
    assert events == [("native",False),("publish",scheduled),("note",scheduled)]


def test_schedule_discards_pending_feedback_when_native_batch_fails(monkeypatch):
    events = []
    def native_schedule(self, throttle_prefills=False):
        events.append("native")
        raise RuntimeError("native batch failed")
    monkeypatch.setattr(Scheduler,"schedule",native_schedule)
    scheduler = object.__new__(FlexKVScheduler)
    scheduler.flexkv_bridge = SimpleNamespace(
        discard_unicache_hits=lambda:events.append("discard"),
        publish_unicache_hits=lambda ids:events.append("publish"),
        note_scheduled=lambda ids:events.append("note"))
    with pytest.raises(RuntimeError,match="native batch failed"):
        scheduler.schedule()
    assert events == ["native","discard"]
