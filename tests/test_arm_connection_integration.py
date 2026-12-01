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


def test_carrier_stub_is_not_an_arm():
    """001_RS-S01_105: arm 'swr' (DA1) hangs off the fictitious stub 'fswr'
    ('FICT sw') at P:SW. Only 'swr' is a connection row."""
    from pole_layout import Arm, ArmPoint, Attachment, build_layout
    from arm_connection import inputs_from_layout
    L = build_layout(_spec())
    L.attachments.append(Attachment("SW", "P:SW", "arm", 0.5, L.agl_of(0.5)))
    L.arms += [Arm("fswr", "FICT sw", "SW", 0.0, 0.5, False, "4F", [ArmPoint("fswr:O", 0.6, 1, 10.0)]),
               Arm("swr", "DA1", "SW", 0.0, 3.04, False, "8F",
                   [ArmPoint("swr:O", 1.1, 1, 6.0), ArmPoint("swr:Tip", 4.1, 1, 5.5)])]
    parsed = {"tables": {
        "tubular_davit_properties": [{"rows": [{"davit_property_label": "DA1", "thickness": "0.1875"},
                                               {"davit_property_label": "FICT sw", "thickness": "0.75"}]}],
        "tubular_davit_arm_connectivity": [{"rows": [
            {"davit_label": "fswr", "attach_label": "P:SW"},
            {"davit_label": "swr", "attach_label": "fswr:x"}]}]}}
    rows = inputs_from_layout(L, parsed)
    assert [r.arm_label for r in rows] == ["swr"]
    assert rows[0].d_arm_af == 6.0 and rows[0].arm_flats == 8 and rows[0].t_arm == 0.1875


def test_arm_end_forces_field_names():
    """Field names as in a PLS-POLE 21.01 export; Origin row of the arm davit."""
    from arm_connection import arm_end_forces
    row = dict(element_label="swr", joint_position="Origin", rel_dist="0.00", vert_mom="-7.75",
               horz_mom="-1.71", tors_mom="-0.2", axial_force="0.10", vert_shear="2.53",
               horz_shear="0.55")
    end = dict(row, joint_position="End", rel_dist="3.04", vert_mom="0.35")
    P = {"tables": {"detailed_tubular_davit_arm_usages": [
        {"titledetail": "7 CONSTRUCTION_1CR(+T)", "rows": [row, end]}]}}
    f = arm_end_forces(P, "swr")[0]
    assert f.load_case.startswith("7 CONSTRUCTION")
    assert (f.m_vert, f.m_horz, f.m_tors, f.axial, f.v_vert, f.v_horz) == (-7.75, -1.71, -0.2, 0.10, 2.53, 0.55)
