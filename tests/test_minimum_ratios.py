"""CPU regressions for independent target-quota minima and legacy parity."""
from __future__ import annotations

import importlib.util
import json
import random
import sys
from types import ModuleType

import pytest

from native_support import historical_package, config_type

from flexkv_vllm.config import FlexKVConfig
from flexkv_vllm.core import (
    ConfirmedEfficiencyCapacityController,
    minimum_simplex_projection,
)


def config(**overrides):
    options = dict(mode="efficiency_partition", history_enabled=False,
                   capacity_feedback="confirmed_efficiency", floor_total=0,
                   capacity_initial_agent_ratio=0.8, max_transfer=0.1)
    options.update(overrides)
    return FlexKVConfig(**options)


def controller(**overrides):
    return ConfirmedEfficiencyCapacityController(config(**overrides), 100, 1600)


def confirm(ctrl, region, saved=128):
    tick = ctrl.observe_request(f"{region}-{ctrl._observation_tick}")
    ctrl.commit_confirmed(region, 128, saved, reusable_tokens=saved,
                          observation_tick=tick)


@pytest.fixture(scope="module")
def legacy_modules():
    source = historical_package("uniform_main_060_090_20261108/recovery_02/campaign/runs/round01_ratio080_flexcache/source_tree/base")
    package_name = "_frozen_minimum_ratio_reference"
    package = ModuleType(package_name)
    package.__path__ = [str(source)]
    sys.modules[package_name] = package
    loaded = []
    for name in ("config", "core"):
        spec = importlib.util.spec_from_file_location(f"{package_name}.{name}", source / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        loaded.append(module)
    return loaded


def exercise_pair(first, second, *, steps=200):
    rng = random.Random(20261113)
    for i in range(steps):
        region = rng.choice(("agent", "request"))
        hit = rng.randrange(129)
        for ctrl in (first, second):
            confirm(ctrl, region, hit)
        agent_used = rng.randrange(first.capacity_blocks + 1)
        used = dict(agent=agent_used, request=first.capacity_blocks-agent_used)
        assert first.refresh(used) == second.refresh(used)
        assert first.last_target == second.last_target
        assert first.last_efficiency == second.last_efficiency
        assert first.quotas() == second.quotas()
        assert first._saved_confirmed == second._saved_confirmed
        free = {r: rng.randrange(used[r]+1) for r in used}
        assert first.eligible_regions(region, used, free, bool(i % 2)) == second.eligible_regions(region, used, free, bool(i % 2))


@pytest.mark.parametrize("floor,initial", [(0, 0.8), (0.4, 0.8), (0.8, 0.5), (1, 0.5)])
@pytest.mark.parametrize("enabled", [True, False])
def test_missing_minima_is_numerically_identical_to_frozen_controller(legacy_modules, floor, initial, enabled):
    old_config, old_core = legacy_modules
    options = dict(mode="efficiency_partition", history_enabled=False,
                   capacity_feedback="confirmed_efficiency", floor_total=floor,
                   capacity_initial_agent_ratio=initial,
                   capacity_adjustment_enabled=enabled)
    old = old_core.ConfirmedEfficiencyCapacityController(config_type(old_config)(**options), 31, 496)
    new = ConfirmedEfficiencyCapacityController(FlexKVConfig(**options), 31, 496)
    exercise_pair(old, new)


def test_symmetric_explicit_minima_match_legacy_point_two_exactly():
    old = controller(floor_total=0.4)
    new = controller(minimum_ratios=dict(agent=0.2, request=0.2))
    exercise_pair(old, new)


@pytest.mark.parametrize("agent_floor", [i / 10 for i in range(9)])
@pytest.mark.parametrize("favored", ["agent", "request"])
def test_all_sweep_floors_obey_bounds_transfer_limit_and_audit(agent_floor, favored):
    ctrl = controller(minimum_ratios=dict(agent=agent_floor, request=0.2))
    confirm(ctrl, favored)
    for _ in range(12):
        previous = dict(ctrl.ratios)
        ratios = ctrl.refresh(dict(agent=80, request=20))
        assert ratios["agent"] >= agent_floor - 1e-12
        assert ratios["request"] >= 0.2 - 1e-12
        assert sum(ratios.values()) == pytest.approx(1)
        assert sum(abs(ratios[r] - previous[r]) for r in ratios) / 2 <= 0.1 + 1e-12
    expected_agent = 0.8 if favored == "agent" else agent_floor
    assert ratios["agent"] == pytest.approx(expected_agent)
    snapshot = ctrl.snapshot()
    assert snapshot["effective_minimum_ratios"] == dict(agent=agent_floor, request=0.2)
    assert snapshot["last_raw_target"][favored] == 1
    constrained = "request" if favored == "agent" else "agent"
    expected_count = 12 if snapshot["effective_minimum_ratios"][constrained] > 0 else 0
    assert snapshot["minimum_constraint_refreshes"] == expected_count
    assert snapshot["minimum_constraint_by_region"][constrained] == expected_count


@pytest.mark.parametrize("enabled", [True, False])
def test_sum_one_minima_are_exact_fixed_eighty_twenty_endpoint(enabled):
    ctrl = controller(minimum_ratios=dict(agent=0.8, request=0.2),
                      capacity_adjustment_enabled=enabled)
    assert ctrl.ratios == dict(agent=0.8, request=0.2)
    assert ctrl.quotas() == dict(agent=80, request=20)
    assert ctrl.refresh(dict(agent=80, request=20)) == dict(agent=0.8, request=0.2)
    for region in ("request", "agent"):
        confirm(ctrl, region)
        assert ctrl.refresh(dict(agent=80, request=20)) == dict(agent=0.8, request=0.2)
    assert ctrl.counters["ratio_updates"] == 0


def test_disabled_adjustment_still_records_raw_and_constrained_targets():
    ctrl = controller(minimum_ratios=dict(agent=0, request=0.2), capacity_adjustment_enabled=False)
    confirm(ctrl, "request")
    initial = dict(ctrl.ratios)
    assert ctrl.refresh(dict(agent=80, request=20)) == initial
    assert ctrl.snapshot()["last_raw_target"] == dict(agent=0, request=1)
    assert ctrl.last_target == dict(agent=0, request=1)
    assert ctrl.counters["capacity_adjustments_disabled"] == 1


@pytest.mark.parametrize("minima", [
    {}, {"agent": 0.2}, {"agent": 0.2, "ordinary": 0.2},
    {"agent": 0.2, "request": 0.2, "other": 0}, [],
    {"agent": True, "request": 0.2}, {"agent": "0.2", "request": 0.2},
    {"agent": None, "request": 0.2}, {"agent": float("nan"), "request": 0.2},
    {"agent": float("inf"), "request": 0.2}, {"agent": -0.1, "request": 0.2},
    {"agent": 1.1, "request": 0}, {"agent": 10**400, "request": 0},
    {"agent": 0.9, "request": 0.2},
])
def test_invalid_minimum_ratios_are_rejected(minima):
    with pytest.raises(ValueError):
        config(minimum_ratios=minima)


@pytest.mark.parametrize("overrides", [
    {"mode": "dynamic"}, {"mode": "fixed"},
    {"capacity_feedback": "author_efficiency"}, {"capacity_feedback": "total_benefit"},
    {"fixed_ratios": {"agent": 0.8, "request": 0.2}},
    {"capacity_initial_agent_ratio": 0.9}, {"capacity_initial_agent_ratio": 0.1},
    {"capacity_initial_agent_ratio": "0.8"}, {"capacity_initial_agent_ratio": True},
    {"capacity_initial_agent_ratio": float("nan")},
    {"capacity_initial_agent_ratio": 10**400},
    {"capacity_initial_agent_ratio": 0.9, "capacity_adjustment_enabled": False},
])
def test_minimum_ratios_reject_unsupported_modes_and_invalid_initial_fixed_ratios(overrides):
    with pytest.raises(ValueError):
        config(minimum_ratios=dict(agent=0.2, request=0.2), **overrides)


def test_implicit_initial_ratio_must_be_feasible_and_explicit_minima_override_floor(tmp_path):
    with pytest.raises(ValueError):
        config(minimum_ratios=dict(agent=0.8, request=0.2), capacity_initial_agent_ratio=None)
    cfg = config(minimum_ratios=dict(agent=0.2, request=0.2), floor_total=0.9)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg.to_dict()))
    assert FlexKVConfig.from_file(path).minimum_ratios == cfg.minimum_ratios
    implicit = config(minimum_ratios=dict(agent=0, request=0.2), capacity_initial_agent_ratio=None)
    assert ConfirmedEfficiencyCapacityController(implicit, 100, 1600).ratios == dict(agent=0.5, request=0.5)


class NoHistoricalScan(dict):
    def __iter__(self):
        raise AssertionError("refresh must not iterate historical evidence")

    def items(self):
        raise AssertionError("refresh must not scan historical evidence")

    def values(self):
        raise AssertionError("refresh must not scan historical evidence")


def test_refresh_retains_constant_work_independent_of_evidence_window():
    ctrl = controller(minimum_ratios=dict(agent=0, request=0.2))
    for i in range(100):
        confirm(ctrl, "agent" if i % 2 else "request")
    ctrl._evidence_by_tick = NoHistoricalScan(ctrl._evidence_by_tick)
    for _ in range(100):
        ctrl.refresh(dict(agent=80, request=20))
    assert ctrl.snapshot()["feedback"]["evidence_buckets"] == 100


def test_donor_rules_protect_within_quota_idle_cache_and_reclaim_only_excess():
    ctrl = controller(minimum_ratios=dict(agent=0.8, request=0.2))
    ctrl.set_activity(dict(agent=1, request=0))
    assert ctrl.eligible_regions("agent", dict(agent=80, request=20), dict(agent=80, request=20), True) == ("agent",)
    assert ctrl.eligible_regions("agent", dict(agent=79, request=21), dict(agent=79, request=21), True) == ("request",)
    assert ctrl.eligible_regions("agent", dict(agent=80, request=20), dict(agent=0, request=20), True) == ()
    zero = controller(minimum_ratios=dict(agent=0, request=0.2))
    confirm(zero, "request")
    for _ in range(10):
        zero.refresh(dict(agent=80, request=20))
    assert zero.quotas() == dict(agent=0, request=100)
    assert zero.eligible_regions("agent", dict(agent=0, request=100), dict(agent=0, request=100), True) == ()


def test_asymmetric_projection_projects_remaining_mass_after_each_minimum():
    assert minimum_simplex_projection(dict(agent=1, request=0), dict(agent=0, request=0.2)) == dict(agent=0.8, request=0.2)
    assert minimum_simplex_projection(dict(agent=0, request=1), dict(agent=0.7, request=0.2)) == pytest.approx(dict(agent=0.7, request=0.3))
    assert minimum_simplex_projection(dict(agent=0.3, request=0.7), dict(agent=0.1, request=0.2)) == pytest.approx(dict(agent=0.3, request=0.7))


@pytest.mark.parametrize("initial", [0.0, 0.1, 0.8, 1.0])
def test_sum_one_initial_validation_tolerates_float_complement_roundoff(initial):
    minima = dict(agent=initial, request=1-initial)
    ctrl = controller(minimum_ratios=minima, capacity_initial_agent_ratio=initial)
    assert ctrl.ratios == minima
    assert ctrl.quotas()["agent"] == round(initial * 100)


@pytest.mark.parametrize("agent_floor", [0.0, 0.4, 0.8])
def test_explicit_minima_preserve_real_native_donor_regressions(monkeypatch, agent_floor):
    """Reuse established native scenarios with the new configuration enabled."""
    from dataclasses import replace
    import test_partition_idle_boundary as native_regressions

    original_config = native_regressions._config

    def with_minima(*, initial_agent_ratio=0.8):
        return replace(original_config(initial_agent_ratio=initial_agent_ratio),
                       minimum_ratios=dict(agent=agent_floor, request=0.2))

    monkeypatch.setattr(native_regressions, "_config", with_minima)
    api = native_regressions.native_api()
    for incoming in ("agent", "request"):
        native_regressions.test_idle_peer_at_quota_is_protected_when_own_lru_exists(api, incoming)
        native_regressions.test_hashless_pages_hidden_behind_cached_pages_are_used_first(api, incoming)
        native_regressions.test_full_pool_with_own_all_active_preserves_explicit_progress_exception(api, incoming)
    native_regressions.test_return_is_a_quantity_and_uses_peer_native_lru_not_borrowed_page_tags(api)
