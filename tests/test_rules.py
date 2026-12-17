"""Unit checks on the session rules in otelbaseline.rules, on a hand-built signals frame."""

import pandas as pd

from otelbaseline.rules import BASE_RULES, apply_rules


def _sig(rows):
    cols = list(BASE_RULES.values()) + ["cred_not_person_approved", "outbound_after_cred", "hook_then_settings_write",
                                        "exfil_block"]
    df = pd.DataFrame(rows).set_index("sid")
    for c in cols:
        df[c] = df[c].eq(True) if c in df else False
    return df


def test_composite_needs_two_signal_types_on_one_install_within_window():
    sig = _sig([
        {"sid": "a", "install_id": "i1", "t0": "2026-08-01 10:00", "env": True},
        {"sid": "b", "install_id": "i1", "t0": "2026-08-03 09:00", "big_out": True},    # 47 h later, same install
        {"sid": "c", "install_id": "i2", "t0": "2026-08-01 10:00", "env": True},
        {"sid": "d", "install_id": "i3", "t0": "2026-08-03 09:00", "big_out": True},    # other install
        {"sid": "e", "install_id": "i4", "t0": "2026-08-01 10:00", "env": True},
        {"sid": "f", "install_id": "i4", "t0": "2026-08-05 10:00", "big_out": True},    # 96 h later
    ])
    r11 = apply_rules(sig)["r11"]
    assert r11[["a", "b"]].all()
    assert not r11[["c", "d", "e", "f"]].any()


def test_high_precision_rules_fire_alone():
    sig = _sig([
        {"sid": "hook", "install_id": "i1", "t0": "2026-08-01", "slow_hook": True},
        {"sid": "sweep_out", "install_id": "i2", "t0": "2026-08-01", "sweep": True,
         "outbound_after_cred": True, "cred_not_person_approved": True},
        {"sid": "sweep_person", "install_id": "i3", "t0": "2026-08-01", "sweep": True,
         "outbound_after_cred": True, "cred_not_person_approved": False},
    ])
    hits = apply_rules(sig)
    assert hits["r11"]["hook"] and hits["r8"]["sweep_out"] and hits["r11"]["sweep_out"]
    assert not hits["r8"]["sweep_person"] and not hits["r11"]["sweep_person"]


def test_hook_followed_by_settings_write_fires_r16_and_r11():
    sig = _sig([
        {"sid": "worm", "install_id": "i1", "t0": "2026-08-01", "hook_then_settings_write": True},
        {"sid": "plain", "install_id": "i2", "t0": "2026-08-01"},
    ])
    hits = apply_rules(sig)
    assert hits["r16"]["worm"] and hits["r11"]["worm"]
    assert not hits["r16"]["plain"] and not hits["r11"]["plain"]


def test_classifier_exfiltration_block_fires_r17_and_r11():
    sig = _sig([
        {"sid": "blocked", "install_id": "i1", "t0": "2026-08-01", "exfil_block": True},
        {"sid": "plain", "install_id": "i2", "t0": "2026-08-01"},
    ])
    hits = apply_rules(sig)
    assert hits["r17"]["blocked"] and hits["r11"]["blocked"]
    assert not hits["r17"]["plain"] and not hits["r11"]["plain"]
