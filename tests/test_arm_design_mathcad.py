"""Regression: the app's bent-bracket design reproduces Jainesh's solved
Arm_Connection_Design_v2.0.2 Mathcad sheets (SW_ARM_9.5, COND_ARM_23.25,
COND_ARM_27; Intact case, Load_Case_control = 1), every intermediate value.
Inputs and results copied from the .mcdx files on 2026-12-03."""
import pytest

from arm_connection import ArmConnInput, ArmEndForces, PoleSection
from arm_design import DesignSettings, ForceSet, Sizes, design

SHEETS = {
 "SW_ARM_9.5": {
  "inputs": {
   "M_vert_1": 7.33,
   "M_horz_1": 52.46,
   "M_tors_1": 0.0,
   "A_axial_1": 0.52,
   "V_vert_1": 0.83,
   "V_horz_1": 5.5,
   "no_flats": 8.0,
   "dia_pole_top_AF": 34.0,
   "t_pole": 0.3125,
   "d_arm_AF": 10.0,
   "taper": 0.22819,
   "t_arm": 0.25,
   "Elev_arm_top": 1.5,
   "Elev_arm_bot": 1.5,
   "No_circuits": 2.0,
   "d_bolt": 0.75,
   "no_bolts": 4.0,
   "sp": 4.0,
   "t_brkt": 0.75,
   "w_vang_red": 0.0
  },
  "text": {
   "Arm_orientation": "F-F",
   "Finish": "G",
   "Bolt_Grade_0": "A325",
   "bolt_threads_inc": "NO",
   "Brkt_Bend_Radius": "Hot"
  },
  "results": {
   "w_brkt_outer": 15.25,
   "w_vang_outer": 13.625,
   "dia_pole_AF_min_top_arm": 16.25,
   "I_x": 159.99999999999997,
   "I_y": 371.28124999999994,
   "v_z": 14.914325688073395,
   "v_res": 14.914686546904898,
   "Bolt_Shear_Usage_Ratio": 0.6251841550238305,
   "Bolt_Tension_Usage_Ratio": 0.02283947426088103,
   "Combined_Usage_Ratio": 0.48150686821295474,
   "L_c": 0.07143553032821007,
   "L_e_design": 1.5000000000000002,
   "h_vang": 14.999999999999998,
   "f_br": 26.564101917081164,
   "Bearing_Usage_Ratio": 0.40867849103201787,
   "f_comb_vang": 6.208982856806442,
   "Vang_Usage_Ratio": 0.1061364590907084,
   "f_y_bending_brkt": 60.15445553719008,
   "f_ax_brkt": 0.03409836065573771,
   "f_y_shear_brkt": 0.036888888888888895,
   "t": 2.873131959763152,
   "T_a": 16.4925,
   "τ_max": 5.8640000000000025,
   "f_comb_brkt": 61.122478562695946,
   "Brkt_Usage_Ratio": 0.940345824041476,
   "WT_brkt": 80.54876249999998,
   "L_vang": 43.5,
   "WT_vangs": 277.53434999999996,
   "ecc_pole_brkt": 9.000000000000002,
   "L_brkt": 6.500000000000001,
   "f_z_tension_weld": 1.281066666666667,
   "f_x_weld": 0.4255351681957188,
   "f_y_weld": 3.107886850152906,
   "f_r_vang_weld": 3.388387914210703,
   "w": 0.0898776635069152,
   "Thru_Vang_weld_min_size": 0.18749999999999997,
   "f_brkt_weld_tension": 1.0243682769014666,
   "throat_brkt_calc": 0.19347758882206045,
   "E_weld_min_size": 0.25,
   "S_weld_min_size": 0.37499999999999994
  }
 },
 "COND_ARM_23.25": {
  "inputs": {
   "M_vert_1": 275.89,
   "M_horz_1": 0.05,
   "M_tors_1": 0.0,
   "A_axial_1": 7.33,
   "V_vert_1": 15.56,
   "V_horz_1": 0.0,
   "no_flats": 8.0,
   "dia_pole_top_AF": 34.0,
   "t_pole": 0.3125,
   "d_arm_AF": 26.0,
   "taper": 0.22819,
   "t_arm": 0.25,
   "Elev_arm_top": 11.0,
   "Elev_arm_bot": 59.5,
   "No_circuits": 2.0,
   "d_bolt": 1.0,
   "no_bolts": 8.0,
   "sp": 4.0,
   "t_brkt": 1.5,
   "w_vang_red": 0.0
  },
  "text": {
   "Arm_orientation": "F-F",
   "Finish": "G",
   "Bolt_Grade_0": "A325",
   "bolt_threads_inc": "NO",
   "Brkt_Bend_Radius": "Hot"
  },
  "results": {
   "w_brkt_outer": 35.75,
   "w_vang_outer": 32.625,
   "dia_pole_AF_min_top_arm": 35.25,
   "I_x": 1344.0,
   "I_y": 4257.562499999999,
   "v_z": 34.94667385057472,
   "v_res": 34.96020265199335,
   "Bolt_Shear_Usage_Ratio": 0.8243094908976488,
   "Bolt_Tension_Usage_Ratio": 0.0,
   "Combined_Usage_Ratio": 0.8736110953847493,
   "L_c": 0.12350643858967256,
   "L_e_design": 1.5000000000000002,
   "h_vang": 31.0,
   "f_br": 23.306801767995566,
   "Bearing_Usage_Ratio": 0.4661360353599113,
   "f_comb_vang": 6.982867241616288,
   "Vang_Usage_Ratio": 0.15517482759147305,
   "f_y_bending_brkt": 0.004606867439240038,
   "f_ax_brkt": 0.10251748251748252,
   "f_y_shear_brkt": 0.16731182795698926,
   "t": 41.5924218899704,
   "T_a": 620.7524999999999,
   "τ_max": 26.699032258064513,
   "f_comb_brkt": 46.53399627446435,
   "Brkt_Usage_Ratio": 0.930679925489287,
   "WT_brkt": 642.7950749999999,
   "L_vang": 57.0,
   "WT_vangs": 1503.15156,
   "ecc_pole_brkt": 11.249999999999998,
   "L_brkt": 8.749999999999998,
   "f_z_tension_weld": 10.940684183142562,
   "f_x_weld": 0.0,
   "f_y_weld": 0.25156099369670004,
   "f_r_vang_weld": 10.943575893135456,
   "w": 0.3773646859701882,
   "Thru_Vang_weld_min_size": 0.4375,
   "f_brkt_weld_tension": 5.683888627251868,
   "throat_brkt_calc": 0.19611603840918454,
   "E_weld_min_size": 0.25,
   "S_weld_min_size": 0.37499999999999994
  }
 },
 "COND_ARM_27": {
  "inputs": {
   "M_vert_1": 333.66,
   "M_horz_1": 0.07,
   "M_tors_1": 0.0,
   "A_axial_1": 7.37,
   "V_vert_1": 15.36,
   "V_horz_1": 0.0,
   "no_flats": 8.0,
   "dia_pole_top_AF": 34.0,
   "t_pole": 0.3125,
   "d_arm_AF": 26.0,
   "taper": 0.22819,
   "t_arm": 0.25,
   "Elev_arm_top": 35.0,
   "Elev_arm_bot": 35.0,
   "No_circuits": 2.0,
   "d_bolt": 1.0,
   "no_bolts": 9.0,
   "sp": 4.0,
   "t_brkt": 1.5,
   "w_vang_red": 0.0
  },
  "text": {
   "Arm_orientation": "F-F",
   "Finish": "G",
   "Bolt_Grade_0": "A325",
   "bolt_threads_inc": "NO",
   "Brkt_Bend_Radius": "Hot"
  },
  "results": {
   "w_brkt_outer": 35.75,
   "w_vang_outer": 32.625,
   "dia_pole_AF_min_top_arm": 35.25,
   "I_x": 1919.9999999999995,
   "I_y": 4789.757812499999,
   "v_z": 33.77830523627076,
   "v_res": 33.78908229609757,
   "Bolt_Shear_Usage_Ratio": 0.7966962177722633,
   "Bolt_Tension_Usage_Ratio": 0.0,
   "Combined_Usage_Ratio": 0.7909225354055125,
   "L_c": 0.11099446897540143,
   "L_e_design": 1.5000000000000002,
   "h_vang": 35.0,
   "f_br": 22.526054864065053,
   "Bearing_Usage_Ratio": 0.450521097281301,
   "f_comb_vang": 6.618662220683815,
   "Vang_Usage_Ratio": 0.14708138268186255,
   "f_y_bending_brkt": 0.006449614414936052,
   "f_ax_brkt": 0.1030769230769231,
   "f_y_shear_brkt": 0.1462857142857143,
   "t": 50.301669099305975,
   "T_a": 750.735,
   "τ_max": 28.59942857142858,
   "f_comb_brkt": 49.78915811148218,
   "Brkt_Usage_Ratio": 0.9957831622296436,
   "WT_brkt": 725.7363749999998,
   "L_vang": 51.0,
   "WT_vangs": 1518.4637999999998,
   "ecc_pole_brkt": 11.249999999999998,
   "L_brkt": 8.749999999999998,
   "f_z_tension_weld": 10.281344897959183,
   "f_x_weld": 0.0,
   "f_y_weld": 0.2201642036124794,
   "f_r_vang_weld": 10.283701920385656,
   "w": 0.3546104110477813,
   "Thru_Vang_weld_min_size": 0.37499999999999994,
   "f_brkt_weld_tension": 6.855062622753772,
   "throat_brkt_calc": 0.23647875177835864,
   "E_weld_min_size": 0.25,
   "S_weld_min_size": 0.37499999999999994
  }
 }
}


def _run(s):
    i, t = s["inputs"], s["text"]
    D = i["dia_pole_top_AF"] + i["taper"] * i["Elev_arm_top"]
    D3 = i["dia_pole_top_AF"] + i["taper"] * i["Elev_arm_bot"]
    inp = ArmConnInput("x", i["Elev_arm_top"], "Bent", d_arm_af=i["d_arm_AF"], arm_flats=int(i["no_flats"]),
                       orientation=t["Arm_orientation"], t_arm=i["t_arm"], t_brkt=i["t_brkt"],
                       bend=t["Brkt_Bend_Radius"], vang_red=i["w_vang_red"])
    z = Sizes(i["d_bolt"], int(i["no_bolts"]), i["sp"], t["Bolt_Grade_0"], t_brkt=i["t_brkt"],
              threads=t["bolt_threads_inc"] == "YES")
    S = DesignSettings(finish=t["Finish"])
    F = ForceSet.from_list([ArmEndForces("Intact", "ARM", i["M_vert_1"], i["M_horz_1"], i["M_tors_1"],
                                         i["A_axial_1"], i["V_vert_1"], i["V_horz_1"])], S)
    return design(inp, z, F, PoleSection(D, i["t_pole"], "tube 1", False),
                  lambda _: PoleSection(D3, i["t_pole"], "tube 1", False), S, sides=int(i["No_circuits"]))


@pytest.mark.parametrize("name", list(SHEETS))
def test_matches_mathcad_sheet(name):
    s = SHEETS[name]
    r = _run(s)
    assert not r.error
    st, g, sides = r.steps, r.geo, int(s["inputs"]["No_circuits"])
    app = {
        "w_brkt_outer": g["w_brkt_outer"], "w_vang_outer": g["w_vang_outer"],
        "dia_pole_AF_min_top_arm": g["d_min"], "I_x": st["Ix_b"], "I_y": st["Iy_b"],
        "v_z": st["v_z"][0], "v_res": st["V"][0],
        "Bolt_Shear_Usage_Ratio": r.usage["bolt_shear"][0] / 100,
        "Bolt_Tension_Usage_Ratio": r.usage["bolt_tension"][0] / 100,
        "Combined_Usage_Ratio": r.usage["bolt_comb"][0] / 100, "L_c": st["Lc"][0],
        "L_e_design": g["L_e"], "h_vang": g["h_vang"], "f_br": st["f_br"][0],
        "Bearing_Usage_Ratio": st["br_sheet"][0] / 100, "f_comb_vang": st["f_vang"][0],
        "Vang_Usage_Ratio": r.usage["vang"][0] / 100, "f_y_bending_brkt": st["f_b"][0],
        "f_ax_brkt": st["f_axb"][0], "f_y_shear_brkt": st["f_ysb"][0], "t": st["tq"][0],
        "T_a": st["T_a"][0], "τ_max": st["tau"][0], "f_comb_brkt": st["f_brk"][0],
        "Brkt_Usage_Ratio": r.usage["bracket"][0] / 100, "WT_brkt": r.weights["bracket"] / sides,
        "L_vang": g["vang_length"], "WT_vangs": r.weights["vangs"], "ecc_pole_brkt": g["ecc_pole_brkt"],
        "L_brkt": g["L_brkt"], "f_z_tension_weld": st["fz"][0], "f_x_weld": st["fx"][0],
        "f_y_weld": st["fy"][0], "f_r_vang_weld": st["fr_v"][0], "w": st["need_v"][0],
        "Thru_Vang_weld_min_size": r.welds["vang_pole"], "f_brkt_weld_tension": st["fte"][0],
        "throat_brkt_calc": st["need_E"][0], "E_weld_min_size": r.welds["arm_E"],
        "S_weld_min_size": r.welds["arm_S"],
    }
    bad = {k: (v, s["results"][k]) for k, v in app.items()
           if abs(v - s["results"][k]) > 1e-6 + 1e-6 * abs(s["results"][k])}
    assert not bad, bad


def test_matches_3piece_sheet_27ft_c2_broken():
    """27ft_Arm_Connection_Design_3PIECE_BRKT_v1.0.6 (C2, Load_Case_control = 2,
    Deadend/Broken = the C2_ARM Origin row of 5c BROKEN PHASE C2 (-T)).
    Bolt usage differs by decision: sheet A325 F_u 105 ksi at 1-1/2 in, app 120."""
    D = 34 + 0.22819 * 35
    inp = ArmConnInput("C2", 35, "3-piece", d_arm_af=22, arm_flats=8, orientation="F-F", t_arm=0.25,
                       t_legs=1.0, t_face=1.75)
    z = Sizes(1.5, 6, 4.0, "A325", t_legs=1.0, t_face=1.75)
    S = DesignSettings(finish="W")
    F = ForceSet.from_list([ArmEndForces("Broken", "ARM", 73.94, 473.76, 33.3, 1.22, 4.72, 29.3)], S)
    r = design(inp, z, F, PoleSection(D, 0.3125, "tube 1", False),
               lambda _: PoleSection(D, 0.3125, "tube 1", False), S, sides=2)
    st, g = r.steps, r.geo
    app = {"v_res": st["V"][0], "L_c": st["Lc"][0], "L_e_design": g["L_e"], "h_vang": g["h_vang"],
           "f_br": st["f_br"][0], "f_comb_vang": st["f_vang"][0], "Vang_Usage_Ratio": r.usage["vang"][0] / 100,
           "h_brkt_face": g["h_face"], "w_brkt_face": g["w_face"], "f_y_bending_brkt": st["f_b"][0],
           "f_ax_brkt": st["f_axb"][0], "T_a": st["T_a"][0], "τ_max": st["tau"][0],
           "f_comb_brkt": st["f_brk"][0], "Brkt_Usage_Ratio": r.usage["bracket"][0] / 100,
           "L_vang": g["vang_length"], "WT_vangs": r.weights["vangs"], "ecc_pole_brkt": g["ecc_pole_brkt"],
           "f_r_vang_weld": st["fr_v"][0], "w": st["need_v"][0], "Thru_Vang_weld_min_size": r.welds["vang_pole"],
           "throat_brkt_calc": st["need_E"][0], "E_weld_min_size": r.welds["arm_E"],
           "WT_brkt": (r.weights["legs"] + r.weights["face"]) / 2, "bolt_shear_stress": st["f_v"][0]}
    ref = {"v_res": 62.04356282406435, "L_c": 0.43285889093833785, "L_e_design": 2, "h_vang": 24,
           "f_br": 41.41299583426356, "f_comb_vang": 16.51978272733545, "Vang_Usage_Ratio": 0.28238944833052054,
           "h_brkt_face": 26, "w_brkt_face": 26.125, "f_y_bending_brkt": 21.31711825017089,
           "f_ax_brkt": 0.02001367053998633, "T_a": 166.365, "τ_max": 6.2680690737833595,
           "f_comb_brkt": 24.240839760100503, "Brkt_Usage_Ratio": 0.48481679520201004, "L_vang": 52,
           "WT_vangs": 707.76576, "ecc_pole_brkt": 6.875, "f_r_vang_weld": 12.007831356250202,
           "w": 0.4504413251644019, "Thru_Vang_weld_min_size": 0.5, "throat_brkt_calc": 0.3638186021689114,
           "E_weld_min_size": 0.3125, "WT_brkt": 403.41726750000004, "bolt_shear_stress": 35.10947452615963}
    bad = {k: (app[k], v) for k, v in ref.items() if abs(app[k] - v) > 1e-6 + 1e-6 * abs(v)}
    assert not bad, bad
    assert not r.arm_weld_ok                     # 0.364 in needed > 5/16 in (sheet prints 5/16)
