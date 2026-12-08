# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The optional stricter preset, judged from the committed evaluation. Nothing is retrained."""

import json
from pathlib import Path
from typing import Any

from cooling_surrogate.presets import PRESETS, judge_recorded, resolve_policy

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))
    return data


def test_stricter_preset_passes_float32_and_blocks_int8() -> None:
    evaluation = _load("evaluation.json")
    gate_v3 = _load("gate-v3.json")
    published = json.loads((ROOT / "configs" / "full.json").read_text(encoding="utf-8"))["gate"]
    float32 = evaluation["1"]["test"]
    int8 = evaluation["3"]["test"]

    assert published == PRESETS["published"]
    assert resolve_policy(published) is published
    stricter_from_name = resolve_policy({"preset": "stricter"})
    assert stricter_from_name["max_t_cool_rel_error_p95"] == PRESETS["stricter"]["max_t_cool_rel_error_p95"]

    # The committed int8 run passed the two loose error lines and failed physics.
    assert int8["physics_violations"] == {
        "within_bounds": 272,
        "cools_monotonically": 37,
        "coolest_at_face": 677,
        "energy_balance": 6,
        "ejects_at_cooling_time": 10,
    }
    assert int8["cases_failing_any_check"] == 749
    recorded_physics_fails = {
        item["name"] for item in gate_v3["criteria"] if item["name"].startswith("physics:") and not item["passed"]
    }
    published_int8 = judge_recorded(int8, published)
    assert gate_v3["decision"] == "block"
    assert published_int8["decision"] == "block"
    assert set(published_int8["failed"]) == recorded_physics_fails
    assert "t_cool_rel_error_p95" not in published_int8["failed"]
    assert "field_rmse_k_mean" not in published_int8["failed"]
    assert judge_recorded(float32, published)["decision"] == "promote"

    stricter = PRESETS["stricter"]
    assert float32["t_cool_rel_error_p95"]["high"] <= stricter["max_t_cool_rel_error_p95"]
    assert stricter["max_t_cool_rel_error_p95"] < int8["t_cool_rel_error_p95"]["high"]
    assert float32["field_rmse_k_mean"]["high"] <= stricter["max_field_rmse_k_mean"]
    assert stricter["max_field_rmse_k_mean"] < int8["field_rmse_k_mean"]["high"]
    assert stricter["max_violation_rate"] == published["max_violation_rate"]

    assert judge_recorded(float32, stricter)["decision"] == "promote"
    blocked = judge_recorded(int8, {"preset": "stricter"})
    assert blocked["decision"] == "block"
    assert "t_cool_rel_error_p95" in blocked["failed"]
    assert "field_rmse_k_mean" in blocked["failed"]
    assert recorded_physics_fails <= set(blocked["failed"])
