"""Arm connection width fit wired through PoleSpec, the optimizer's make_spec
and the 3D scene, on a synthetic 2-tube pole (no XML needed)."""
import pytest

from arm_connection import ArmConnInput, check_all, rules_from_inputs
from geometry import PoleSpec, Segment
from optimizer import Design, OptConstraints, make_spec


def _spec():
    return PoleSpec(tip_diameter=12.0, taper=0.3,
                    segments=[Segment(50.0, 0.25, joint_type='slip'), Segment(55.0, 0.3125)])


def _bent(from_top):
    # sheet v2.0.2 template: w_vang_outer 10.625 in, c = 1.0 in
    return ArmConnInput(label="C1 (C1_ARM)", from_top=from_top, bracket="Bent", d_arm_af=6,
                        arm_flats=8, t_arm=0.25, t_brkt=1.25, bend="Hot", clearance=1.0)


def test_fit_uses_actual_tube_and_lap():
    sp = _spec()
    lap = sp.layout()[0]
    near_top, in_lap = check_all([_bent(1.0), _bent(lap['lap_top'] + 0.5)], sp)
    assert near_top.sec.d_af == pytest.approx(12.3) and near_top.sec.t_eff == 0.25
    assert near_top.ok is False                                # needs 10.625 + 2(0.25 + 1) = 13.125
    assert near_top.d_min == pytest.approx(13.125)
    assert in_lap.sec.in_lap
    assert in_lap.sec.t_eff == pytest.approx(0.25 + 0.3125 + 0.0625)


def test_optimizer_rejects_candidate_that_does_not_fit():
    rules, errs = rules_from_inputs([_bent(1.0)])
    assert not errs and rules[0].w_vang_outer == pytest.approx(10.625)
    G = [0.25, 0.3125]
    H = 100.0
    C0 = OptConstraints()
    C1 = OptConstraints(arm_fit=rules)
    small = Design(tip=12.0, base=42.5, uppers=(50.0,), ts=(0, 1))
    big = Design(tip=14.0, base=44.5, uppers=(50.0,), ts=(0, 1))
    s0, why0 = make_spec(small, H, 0.0, C0, G)
    assert s0 is not None, why0
    s1, why1 = make_spec(small, H, 0.0, C1, G)
    assert s1 is None and "arm connection width" in why1
    s2, why2 = make_spec(big, H, 0.0, C1, G)
    assert s2 is not None, why2


def test_scene_has_connection():
    pytest.importorskip("streamlit")
    from pole_layout import build_layout
    from pole_viewer import scene_from
    sp = _spec()
    L = build_layout(sp)
    sc = scene_from(L, [], {}, conns=check_all([_bent(1.0)], sp))
    assert len(sc["conns"]) == 1 and sc["conns"][0]["ok"] is False
    assert sc["conns"][0]["wv"] == pytest.approx(10.625)
