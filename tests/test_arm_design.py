"""Arm connection design (Tab 9): materials, weld constants, checks, auto-size.
Synthetic forces -- no XML needed."""
import math

import numpy as np

from arm_connection import ArmConnInput, ArmEndForces, PoleSection
from arm_design import (DesignSettings, ForceSet, Sizes, T_MIN_AUTO, _flat_lines_I, arm_weld_size,
                        auto_size, bolt_areas, bolt_mat, design, frac, plate_mat, vang_weld_size,
                        weld_min)


def _forces():
    rows = [("LC1", -150.0, 0.0, 0.0, -7.5, 15.5, 0.0),
            ("LC2 broken", -70.0, -150.0, -10.0, -1.2, 4.7, 9.3)]
    return [ArmEndForces(n, "ARM", mv, mh, mt, a, vv, vh) for n, mv, mh, mt, a, vv, vh in rows]


def _sec(_=None):
    return PoleSection(42.0, 0.3125, "tube 1", False)


def test_octagon_constant_matches_line_model():
    # sheet: w_flat = 0.414 d, I = 0.438 d^3 -> the general flat-line model agrees
    assert abs(_flat_lines_I(8, 1.0, 0.414) - 0.438) < 1e-3


def test_materials_and_bolts():
    S = DesignSettings()
    assert plate_mat(1.25, S)[:2] == (65.0, 80.0)
    assert plate_mat(2.0, S)[:2] == (50.0, 65.0)
    assert plate_mat(4.5, S)[:2] == (42.0, 60.0)
    assert plate_mat(4.5, DesignSettings(finish="W"))[:2] == (46.0, 67.0)        # engineer 2026-12-03
    assert bolt_mat(1.25, "A325", S)[:2] == (92.0, 120.0)                         # published, all sizes
    assert bolt_mat(1.5, "A325", S)[:2] == (92.0, 120.0)
    assert bolt_mat(2.0, "A354 BC", S)[:2] == (109.0, 125.0)
    assert bolt_mat(3.0, "A354 BC", S)[:2] == (99.0, 115.0)
    assert bolt_mat(1.0, "A325", DesignSettings(finish="W"))[2] == "A325 Type 3"
    Ag, As = bolt_areas(1.0)
    assert abs(Ag - math.pi / 4) < 1e-12 and abs(As - math.pi / 4 * (1 - 0.9743 / 8) ** 2) < 1e-12
    assert weld_min(0.25) == 0.125 and weld_min(0.5) == 0.1875 and weld_min(1.0) == 0.3125
    assert vang_weld_size(0.3774) == 0.4375 and vang_weld_size(0.9) == 0.75
    assert arm_weld_size(0.196) == 0.25 and arm_weld_size(0.4) == 0.3125
    assert frac(0.3125) == "5/16" and frac(1.5) == "1-1/2" and frac(1.0) == "1"


def test_design_all_load_cases_and_bolt_formula():
    S = DesignSettings()
    inp = ArmConnInput("C2", 35.0, "3-piece", d_arm_af=22, arm_flats=8, t_arm=0.25, clearance=1.5)
    F = ForceSet.from_list(_forces(), S)
    z = Sizes(1.5, 7, 4.0, "A325", t_legs=0.625, t_face=1.0)
    r = design(inp, z, F, _sec(), _sec, S)
    assert not r.error and set(r.usage) and len(r.usage["bolt_shear"]) == 2
    # v_z by hand for LC1: offsets 0, +-4, +-8, +-12 ; c_y 12 ; Ix = 2*sum(sp^2)
    Ix = 2 * 2 * (16 + 64 + 144)
    Iy = 2 * 7 * 11.0 ** 2
    vz = 150 * 12 * 12 / Ix + 0 + 0 + 7.5 / 14
    assert abs(r.steps["v_z"][0] - vz) < 1e-9
    assert r.fit_ok and abs(r.geo["d_min"] - (22 + 2 * (0.3125 + 1.5))) < 1e-9


def test_auto_size_rules():
    """Engineer rules: plates >= 5/8 in (bolts may set the vang height when lighter)."""
    S = DesignSettings()
    inp = ArmConnInput("C2", 35.0, "3-piece", d_arm_af=22, arm_flats=8, t_arm=0.25, clearance=1.5)
    r = auto_size(inp, ForceSet.from_list(_forces(), S), _sec(), _sec, S)
    if r.ok_conn:
        assert r.sizes.t_legs >= T_MIN_AUTO and r.sizes.t_face >= T_MIN_AUTO
        assert r.geo["h_vang"] == max(r.geo["h_vang_bolts"], r.geo["h_vang_arm"])


def test_auto_size_heavy_case_arm_weld_reported_separately():
    """Heavy broken-wire moment: bolts may set the vang height, so a bracket is found;
    the arm-to-face weld (not changed by bracket sizes) is reported on its own."""
    S = DesignSettings()
    inp = ArmConnInput("C2", 35.0, "3-piece", d_arm_af=22, arm_flats=8, t_arm=0.25, clearance=1.5)
    F = ForceSet.from_list([ArmEndForces("big", "ARM", -400.0, -470.0, -33.0, -1.2, 15.0, 29.3)], S)
    r = auto_size(inp, F, _sec(), _sec, S)
    assert r.auto and r.ok_conn and not r.arm_weld_ok and not r.ok
    assert r.geo["h_vang"] >= r.geo["h_vang_arm"]


def test_auto_size_passes_and_is_lightest_found():
    S = DesignSettings()
    inp = ArmConnInput("C2", 35.0, "3-piece", d_arm_af=22, arm_flats=8, t_arm=0.25, clearance=1.5)
    F = ForceSet.from_list(_forces(), S)
    r = auto_size(inp, F, _sec(), _sec, S)
    assert r.auto and r.ok_conn
    assert all(float(np.max(r.usage[c])) <= 100 + 1e-9
               for c in ("bolt_shear", "bolt_tension", "bolt_comb", "bearing", "vang", "bracket"))
    ws = [w for _, w, _ in r.alternatives]
    assert ws == sorted(ws) and abs(ws[0] - r.steel_weight) < 1.0


def test_bent_auto_size():
    S = DesignSettings()
    inp = ArmConnInput("SW", 1.5, "Bent", d_arm_af=10, arm_flats=8, t_arm=0.25, bend="Hot", clearance=1.0)
    F = ForceSet.from_list([ArmEndForces("LC", "ARM", -33.8, -52.6, 0, 1.3, 3.6, 5.5)], S)
    r = auto_size(inp, F, PoleSection(34.3, 0.3125, "tube 1", False),
                  lambda s: PoleSection(34.4, 0.3125, "tube 1", False), S)
    assert r.ok and r.sizes.t_brkt >= T_MIN_AUTO
