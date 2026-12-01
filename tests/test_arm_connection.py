"""Regression of arm_connection.py against the Mathcad sheets' stored results.

Cases (stored results synchronized in the .mcdx; inputs typed from the sheets):
  v202     Arm_Connection_Design_v2.0.2 template (bent, fails width)
  s001     001_3.5ft_SW  v2.0.2 (bent, 2 in vang reduction)
  da3      DA3           v2.0.2 (bent, 2 in vang reduction)
  p3       3PIECE_BRKT v1.0.6 (3-piece)
002 (v2.0.1) is not used: its results were saved with automatic
recalculation off (233 of 512 results 'Pending', stale values).
The sheets take the pole AF as D_top + taper * elevation; that D is fed in
directly here, the app uses the real tube geometry instead.
"""
import math

import pytest

from arm_connection import (ArmConnInput, PoleSection, bend_radius, check_fit, connection_geometry,
                            edge_distance_geometric, section_from_layout)


def _sec(d, t):
    return PoleSection(d_af=d, t_eff=t, tube="sheet", in_lap=False)


def _bent(d_arm, t_arm, t_brkt, red=0.0, bend="Hot", bolts=(0.75, 2, 4.0)):
    return ArmConnInput(label="x", from_top=0.0, bracket="Bent", d_arm_af=d_arm, arm_flats=8,
                        orientation="F-F", t_arm=t_arm, t_brkt=t_brkt, bend=bend, vang_red=red,
                        d_bolt=bolts[0], n_bolts=bolts[1], sp=bolts[2])


CASES = [
    # name, input, (D sheet, t_pole), w_vang_outer, w_brkt_outer, D_min, ok, h_vang
    ("v202", _bent(6, 0.25, 1.25), (12 + 0.33 * 1, 0.5), 10.625, 13.25, 13.625, False, 7.0),
    ("s001", _bent(6, 0.1875, 0.625, red=2.0), (14 + 0.25238 * 0.5, 0.1875), 6.375, 7.75, 8.75, True, 7.0),
    ("da3", _bent(6, 0.1875, 0.75, red=2.0), (13.5 + 0.332 * 0.5, 0.25), 7.375, 9.0, 9.875, True, 7.0),
]


@pytest.mark.parametrize("name,inp,pole,wv,wo,dmin,ok,hv", CASES)
def test_bent_sheets(name, inp, pole, wv, wo, dmin, ok, hv):
    r = check_fit(inp, _sec(*pole))
    assert r.geom.ok, r.geom.error
    assert r.geom.w_vang_outer == pytest.approx(wv, abs=1e-9)
    assert r.geom.w_brkt_outer == pytest.approx(wo, abs=1e-9)
    assert r.d_min == pytest.approx(dmin, abs=1e-9)
    assert r.ok is ok
    assert r.geom.h_vang == pytest.approx(hv)


def test_bent_before_reduction_matches_sheet_first_pass():
    # s001 / da3 first pass (before w_vang_red): 8.375 / 10.75 and 9.375 / 11.875
    g = connection_geometry(_bent(6, 0.1875, 0.625))
    assert (g.rad_brkt, g.e_brkt, g.w_brkt_outer, g.w_vang_outer) == (1.0, 1.875, 9.75, 8.375)
    g = connection_geometry(_bent(6, 0.1875, 0.75))
    assert (g.rad_brkt, g.e_brkt, g.w_brkt_outer, g.w_vang_outer) == (1.5, 2.5, 11.0, 9.375)


def test_three_piece_sheet():
    inp = ArmConnInput(label="p3", from_top=21.0, bracket="3-piece", d_arm_af=22, arm_flats=8,
                       orientation="F-F", t_arm=0.375, t_legs=1.0, t_face=1.75,
                       d_bolt=1.5, n_bolts=6, sp=4.0)
    r = check_fit(inp, _sec(28 + 0.37241 * 21, 0.625))
    g = r.geom
    assert g.w_vang_outer == 22 and g.w_brkt_outer == pytest.approx(24.125)
    assert g.w_brkt_inner == pytest.approx(22.125) and g.w_face == pytest.approx(26.125)
    assert r.d_min == pytest.approx(26.25) and r.ok is True
    assert g.L_e == 2.0 and g.h_vang == 24.0 and g.h_face == 26.0
    assert g.L_brkt_2B == pytest.approx(2.875)


def test_bend_radius_table():
    assert bend_radius(1.25, "Hot")[0] == 2.0
    assert bend_radius(1.5, "Hot")[0] == 3.0
    assert bend_radius(1.75, "Hot")[0] == pytest.approx(5.25)
    assert bend_radius(1.25, "Cold")[0] == pytest.approx(3.75)
    assert bend_radius(2.5, "Hot")[0] is None


def test_pp_orientation_uses_corner_width():
    g = connection_geometry(ArmConnInput(label="pp", from_top=0, bracket="3-piece", d_arm_af=10,
                                         arm_flats=8, orientation="P-P", t_arm=0.25, t_legs=1.0))
    assert g.w_vang_outer == pytest.approx(10 / math.cos(math.pi / 8))


def test_reduction_below_arm_af_is_an_error():
    g = connection_geometry(_bent(6, 0.1875, 0.625, red=2.5))
    assert not g.ok and "shall not be less" in g.error


def test_edge_distance():
    assert edge_distance_geometric(0.75) == 1.5
    assert edge_distance_geometric(1.5) == 2.0


def test_section_in_lap_uses_both_walls():
    lay = [dict(tube_no=1, start=0.0, end=50.0, lap=4.0, thickness=0.25, d_top=12.0),
           dict(tube_no=2, start=46.0, end=100.0, lap=0.0, thickness=0.3125, d_top=0.0)]
    s = section_from_layout(lay, 0.3, 48.0, 0.125)
    assert s.in_lap and s.d_af == pytest.approx(12 + 0.3 * 48)
    assert s.t_eff == pytest.approx(0.25 + 0.3125 + 0.0625)
    s2 = section_from_layout(lay, 0.3, 20.0, 0.125)
    assert not s2.in_lap and s2.t_eff == 0.25
