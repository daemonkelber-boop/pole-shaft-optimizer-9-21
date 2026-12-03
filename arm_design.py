"""
arm_design.py -- full arm-to-pole connection design (thru-vang + bent or
3-piece bracket), every load case in the XML (or the two Mathcad cases).

Check: the sizes the user typed (the Mathcad sheet's inputs).
Auto-size (Phase 2): the lightest vang + bracket steel (then fewest /
smallest bolts) that passes every check for every load case.

BENT BRACKET = line-for-line port of Arm_Connection_Design_v2.0.2.mcdx as
used on SW_ARM_9.5 / COND_ARM_23.25 / COND_ARM_27 (2026-12-03); the
regression test tests/test_arm_design_mathcad.py reproduces those three
sheets. 3-PIECE = same structure with the v1.0.6 geometry from the skill
notes -- NOT yet verified against a solved 3-piece sheet.

Engineer decisions (2026-12-03): clearance fixed 1.0 in bent / 1.5 in
3-piece; A325 = published 92/120 ksi (0.5-1.5 in) on both brackets; bearing
as the sheet (check 1.65 Fy); weathering plate > 4 in = 46/67 ksi; vang /
bracket / legs / face >= 0.625 in in auto-size; bolts may set the vang
height when lighter; A354 BC in the search; 2-sided vangs by default.
Items to look at later: FUTURE_REVIEW (shown in Tab 9, FUTURE_REVIEW.md).

Units: in, kip, ksi; XML / sheet moments in ft-k (x12 to in-k). Forces are
used as magnitudes (the sheet is filled in with magnitudes).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from arm_connection import (ArmConnInput, ArmEndForces, PoleSection, arm_width, bend_radius,
                            bolt_offsets, ceil_to, connection_geometry, d_af_min)

RHO = 0.28356                      # lb/in^3 steel, as the sheets
CLR_VANG = 3.0                     # in, vang length clearance (sheets)
_E = 1e-9

#: UNC threads per inch (sheet table)
TPI = {0.25: 20, 0.375: 16, 0.5: 13, 0.625: 11, 0.75: 10, 0.875: 9, 1.0: 8, 1.125: 7, 1.25: 7,
       1.375: 6, 1.5: 6, 1.75: 5, 2.0: 4.5, 2.25: 4.5, 2.5: 4, 2.75: 4, 3.0: 4}
#: AISC J3.4 minimum edge distance (sheet table); > 1-1/4 in -> 1.25 d
AISC_EDGE = {0.5: 0.75, 0.625: 0.875, 0.75: 1.0, 0.875: 1.125, 1.0: 1.25, 1.125: 1.5, 1.25: 1.625}
#: bracket torsion: number of effective arm flats (sheet table no_flats_eff)
N_EFF = {("F-F", 4): 1, ("P-P", 4): 2, ("F-F", 6): 2, ("P-P", 6): 3, ("F-F", 8): 3, ("P-P", 8): 4,
         ("F-F", 12): 5, ("P-P", 12): 6}

BOLT_GRADES = ["A325", "A354 BC"]
#: auto-size bolt search: A325 to 1-1/2 in, A354 BC to 2-1/2 in
BOLT_SIZES = [0.75, 0.875, 1.0, 1.125, 1.25, 1.375, 1.5, 1.75, 2.0, 2.25, 2.5]
T_MIN_AUTO = 0.625                 # in, engineer: vangs / brackets / legs / face not below 5/8
T_PLATES = [x / 16 for x in range(10, 33, 2)]              # 5/8 .. 2 in, 1/8 steps

#: Items the engineer flagged for future review (shown at the top of Tab 9
#: and in FUTURE_REVIEW.md). Keep in sync with FUTURE_REVIEW.md.
FUTURE_REVIEW = [
    ("Vang bearing limit",
     "Sheet checks f_br <= 1.65 Fy but its text cites Eq. 6.2-5 (1.9 Fy) and it prints the usage "
     "ratio as f_br / Fy. The app follows the sheet check (1.65 Fy) and shows usage against that "
     "limit; the sheet's f_br / Fy ratio is shown in the calc sheet. Look up the governing limit."),
    ("Edge distance L_c trigger",
     "L_e_min switches on the L_c (bearing) term when P > 0.24 Fu_BOLT t d, while P_check just "
     "above uses Fu_VANG. Kept as the sheet; confirm which Fu is intended."),
    ("Arm-to-bracket weld section",
     "Sheet uses octagon constants (w_flat = 0.414(d - t - 2BR), I = 0.438 d^3, 8 sides) for every "
     "arm, also 4-, 6- and 12-sided arms. Kept; an 'actual flats' option exists in the engine "
     "(it reproduces 0.438 d^3 for octagons)."),
    ("V_horz carried as bolt tension",
     "Sheet takes the arm's horizontal shear V_horz as bolt TENSION (T_s = V_horz / 2n), on top of "
     "the bolt shear from the moments. To review: the vang bolts run through both vangs, i.e. "
     "horizontally across the arm; V_horz (horizontal, perpendicular to the arm in PLS-POLE davit "
     "axes) therefore loads them along their axis only if that axis convention holds. Confirm the "
     "PLS-POLE davit force axes against the bracket, and whether V_horz should be bolt shear "
     "(combined with v_y) instead of, or as well as, tension."),
    ("Arm-to-bracket weld allowable",
     "The arm weld reuses f_allow_shear_brkt = 0.58 min(Fy_vang, Fy_pole) from the vang weld block "
     "instead of min(Fy_arm, Fy_brkt). Same numbers for the sheets checked (65/50 ksi); differs when "
     "the arm or bracket grade differs. Kept as the sheet."),
    ("Arm weld: M_horz counted as shear",
     "Arm-to-bracket weld puts M_horz into f_brkt_weld_shear_y (M_horz c / I) and only M_vert into "
     "tension. M_horz bends the arm sideways, so it is a normal (push-pull) stress on the weld like "
     "M_vert. Treated as shear, the arm wall looks overloaded (27ft C2 broken: 13.7 k/in on 1/4 in = "
     "55 ksi vs 0.58 Fy = 37.7); treated as normal it is 54 ksi vs Fy 65 (84%), consistent with "
     "PLS-POLE's own arm usage of 91.3% at the base. Also review whether a CJP groove weld with "
     "matching filler should be checked on the base metal instead of the 0.5 F_EXX throat check."),
    ("Weld sizes silently capped",
     "Sheet caps the arm weld throat at 5/16 in and the vang weld at 3/4 in without failing. The app "
     "keeps the sheet sizes but FLAGS a connection whose calculated size exceeds the cap."),
    ("Arm TP-4 effective throat",
     "Sheet computes t_eff_throat = t_arm - 1/8 (0.125 in for a 1/4 in arm) but never compares it "
     "with the required throat E (often 1/4 in). Review the PJP prep vs the required throat."),
    ("Doubler for 3-piece brackets",
     "Bent sheet adds a doubler when the vang weld exceeds the pole wall; the 3-piece sheet has no "
     "such provision, so the app does not flag it for 3-piece. Engineering need not confirmed -- the "
     "same through-wall weld condition exists."),
    ("Bent bracket thickness above 1-1/4 in",
     "Sheet note says to use a 3-piece bracket above 1-1/4 in, but your conductor-arm sheets use "
     "1-1/2 in bent brackets (Hot bend table goes to 2 in). The app allows bent up to 2 in."),
    ("Vang length elevation",
     "Sheet sizes every vang of a type with the pole AF at the BOTTOM arm (Elev_arm_bot). The app uses "
     "the pole AF at the bottom of each vang (shorter, lighter vangs for upper arms)."),
    ("Pole section at the arm",
     "Sheet: one taper from the pole top and one t_pole. App: actual tube AF and wall at the arm "
     "(including slip-joint laps)."),
    ("A325 strength on the 3-piece sheet",
     "The 3-piece sheet (v1.0.6) still uses A325 81/105 ksi above 1 in; the app uses the published "
     "92/120 ksi (decision 2026-12-03), so bolt usages are lower than the sheet for 1-1/8 to 1-1/2 in "
     "bolts (27ft C2 sheet: shear 74.3% sheet vs 65.0% app). Update the sheet's Bolt_capacity table."),
    ("3-piece verified on one sheet only",
     "3-piece checked against 27ft_Arm_Connection_Design_3PIECE_BRKT_v1.0.6 (C2, Deadend/Broken case) -- "
     "every value matches except the bolt strength above. The fillet vang weld, face size and "
     "bracket bending follow that sheet."),
    ("3-piece stiffener",
     "Not designed (not used at the moment) -- flag only."),
    ("Bolt weight in auto-size",
     "Auto-size ranks by vang + bracket steel; bolts are not weighed."),
]


@dataclass
class DesignSettings:
    finish: str = "G"                    # 'G' galvanized / 'W' weathering
    target: float = 100.0                # % usage limit for every check
    fexx: float = 80.0
    bearing_coef: float = 1.65           # sheet check f_br <= 1.65 Fy
    arm_weld_shape: str = "octagon"      # 'octagon' (sheet) or 'actual'
    vh_tension: bool = True              # sheet: V_horz as bolt tension
    abs_forces: bool = True
    clr_vang: float = CLR_VANG

# --------------------------------------------------------------------------
# materials
# --------------------------------------------------------------------------

def plate_mat(t: float, S: DesignSettings) -> tuple[float, float, str]:
    """(Fy, Fu, grade) for a bracket / vang plate by thickness (sheet table;
    weathering > 4 in = A588 Gr46 at 46/67 ksi per engineer 2026-12-03)."""
    w = S.finish == "W"
    if t <= 1.25 + _E:
        return 65.0, 80.0, "A871 Gr65" if w else "A572 Gr65"
    if t <= 4.0 + _E:
        return 50.0, 65.0, "A588 Gr50" if w else "A572 Gr50"
    if w:
        return 46.0, 67.0, "A588 Gr46"
    return 42.0, 60.0, "A572 Gr42"


def arm_mat(t_arm: float, flats: int) -> tuple[float, float]:
    """Arm (Fy, Fu): sheet Arm_cap -- 50/62 for 4 flats, else 65/80."""
    return (50.0, 62.0) if flats == 4 else (65.0, 80.0)


def pole_mat(t_pole: float) -> tuple[float, float]:
    """Pole (Fy, Fu): sheet Pole_cap by wall thickness."""
    if t_pole <= 1.25 + _E:
        return 65.0, 80.0
    if t_pole <= 4.0 + _E:
        return 50.0, 65.0
    return 42.0, 60.0


def bolt_mat(d: float, grade: str, S: DesignSettings) -> tuple[float, float, str]:
    """(Fy, Fu, label). Published strengths: ASTM F3125 Gr A325 92/120 ksi
    for 1/2-1-1/2 in; ASTM A354 Gr BC 109/125 ksi to 2-1/2 in, 99/115 above."""
    if grade == "A325":
        if d < 0.5 - _E or d > 1.5 + _E:
            raise ValueError(f"A325 not available at d = {d:g} in (1/2 - 1-1/2 in)")
        return 92.0, 120.0, "A325 Type 3" if S.finish == "W" else "A325 Type 1"
    if d <= 2.5 + _E:
        return 109.0, 125.0, "A354 Gr BC"
    return 99.0, 115.0, "A354 Gr BC"


def bolt_areas(d: float) -> tuple[float, float]:
    """(A_g, A_s) in^2; A_s = pi/4 (d - 0.9743 / n)^2 (sheet)."""
    n = TPI.get(round(d, 4))
    if n is None:
        n = min(TPI.items(), key=lambda kv: abs(kv[0] - d))[1]
    return math.pi * d * d / 4.0, math.pi / 4.0 * (d - 0.9743 / n) ** 2


def aisc_edge(d: float) -> float:
    for k, v in AISC_EDGE.items():
        if abs(d - k) < 1e-6:
            return v
    return 1.25 * d if d > 1.25 else 0.0


def weld_min(t_thin: float) -> float:
    """Vang weld minimum by the thinner part (sheet Thru_Vang_weld_min_size)."""
    if t_thin <= 0.25 + _E:
        return 0.125
    if t_thin <= 0.5 + _E:
        return 0.1875
    if t_thin <= 0.75 + _E:
        return 0.25
    return 0.3125


def weld_min_arm(t_thin: float) -> float:
    """Arm weld minimum throat by the thinner part (sheet E_weld_min_size)."""
    for lim, v in ((0.25, 0.125), (0.5, 0.1875), (0.75, 0.25), (1.5, 0.3125), (2.25, 0.375), (6.0, 0.5)):
        if t_thin <= lim + _E:
            return v
    return 0.625


def vang_weld_size(w: float) -> float:
    """Sheet Thru_Vang_weld_design_size: next 1/16 up to 11/16, else 3/4."""
    for k in range(2, 12):
        if w <= k / 16 + _E:
            return k / 16
    return 0.75


def arm_weld_size(E: float) -> float:
    """Sheet throat_brkt_weld_calc_size: 1/8, 3/16, 1/4, else 5/16."""
    for v in (0.125, 0.1875, 0.25):
        if E <= v + _E:
            return v
    return 0.3125


def frac(x: Optional[float]) -> str:
    """0.3125 -> '5/16'."""
    if x is None:
        return "—"
    n = round(x * 16)
    if abs(n / 16 - x) > 1e-6:
        return f"{x:.3f}"
    g = math.gcd(n, 16)
    whole, rem = divmod(n // g, 16 // g)
    if rem == 0:
        return f"{whole}"
    return (f"{whole}-" if whole else "") + f"{rem}/{16 // g}"


# --------------------------------------------------------------------------
# forces
# --------------------------------------------------------------------------

@dataclass
class ForceSet:
    names: list
    Mv: np.ndarray      # in-k
    Mh: np.ndarray
    Mt: np.ndarray
    A: np.ndarray       # k
    Vv: np.ndarray
    Vh: np.ndarray

    @staticmethod
    def from_list(forces: list, S: DesignSettings) -> "ForceSet":
        f = (np.abs if S.abs_forces else (lambda x: x))
        arr = lambda k, m=1.0: f(np.array([getattr(x, k) for x in forces], float) * m)
        return ForceSet([x.load_case for x in forces], arr("m_vert", 12), arr("m_horz", 12),
                        arr("m_tors", 12), arr("axial"), arr("v_vert"), arr("v_horz"))

    def __len__(self):
        return len(self.names)


# --------------------------------------------------------------------------
# one design (fixed sizes) for all load cases
# --------------------------------------------------------------------------

CHECKS = ["bolt_shear", "bolt_tension", "bolt_comb", "bearing", "vang", "bracket",
          "weld_vang", "weld_arm"]
GROUPS = {"Bolts": ["bolt_shear", "bolt_tension", "bolt_comb"], "Vang bearing": ["bearing"],
          "Vang stress": ["vang"], "Bracket": ["bracket"],
          "Weld vang–pole": ["weld_vang"], "Weld arm–face": ["weld_arm"]}
STRENGTH = ["bolt_shear", "bolt_tension", "bolt_comb", "bearing", "vang", "bracket"]


@dataclass
class Sizes:
    d_bolt: float
    n_bolts: int
    sp: float
    grade: str
    t_brkt: float = 0.0       # bent
    t_legs: float = 0.0       # 3-piece
    t_face: float = 0.0
    threads: bool = False     # threads included in the shear plane (sheet default "NO")


@dataclass
class DesignResult:
    label: str
    bracket: str
    sizes: Sizes
    ok: bool
    error: str = ""
    usage: dict = field(default_factory=dict)        # check -> np.ndarray (%)
    geo: dict = field(default_factory=dict)          # dimensions
    weights: dict = field(default_factory=dict)      # lb
    welds: dict = field(default_factory=dict)        # sizes
    mats: dict = field(default_factory=dict)
    steps: dict = field(default_factory=dict)        # per-LC intermediate arrays for the calc sheet
    notes: list = field(default_factory=list)
    names: list = field(default_factory=list)
    fit_ok: Optional[bool] = None
    ok_conn: bool = False        # every check except the arm-to-face weld
    arm_weld_ok: bool = False    # arm weld depends on the arm, not the bracket sizes
    auto: bool = False
    alternatives: list = field(default_factory=list)

    @property
    def lc_max(self) -> np.ndarray:
        return np.max(np.vstack([self.usage[c] for c in CHECKS]), axis=0) if self.usage else np.array([])

    @property
    def max_usage(self) -> float:
        m = self.lc_max
        return float(m.max()) if m.size else float("nan")

    def group_max(self, g: str) -> tuple[float, int]:
        u = np.max(np.vstack([self.usage[c] for c in GROUPS[g]]), axis=0)
        i = int(np.argmax(u))
        return float(u[i]), i

    @property
    def steel_weight(self) -> float:
        return float(sum(v for v in self.weights.values() if v))


def _inp_with(inp: ArmConnInput, z: Sizes) -> ArmConnInput:
    return replace(inp, d_bolt=z.d_bolt, n_bolts=z.n_bolts, sp=z.sp,
                   t_brkt=z.t_brkt if inp.bracket == "Bent" else inp.t_brkt,
                   t_legs=z.t_legs if inp.bracket == "3-piece" else inp.t_legs,
                   t_face=z.t_face if inp.bracket == "3-piece" else inp.t_face)


def design(inp: ArmConnInput, z: Sizes, F: ForceSet, sec_arm: PoleSection, sec_of,
           S: DesignSettings, fy_pole: Optional[float] = None, sides: int = 1,
           keep_steps: bool = True) -> DesignResult:
    """All checks, all load cases, for one connection with sizes z.

    sec_arm: pole section at the arm (fit, vang weld wall, pole Fy).
    sec_of(from_top_ft) -> PoleSection (vang length at the vang bottom)."""
    R = DesignResult(inp.label, inp.bracket, z, ok=False, names=list(F.names))
    I = _inp_with(inp, z)
    g = connection_geometry(I)
    if not g.ok:
        R.error = g.error
        return R
    if z.n_bolts < 2 or z.n_bolts > 10:
        R.error = "2 to 10 bolts per vang (sheet)"
        return R
    try:
        bfy, bfu, blabel = bolt_mat(z.d_bolt, z.grade, S)
    except ValueError as e:
        R.error = str(e)
        return R
    bent = inp.bracket == "Bent"
    nf, orient = int(inp.arm_flats), inp.orientation
    t_v = g.t_vang
    vfy, vfu, vgrade = plate_mat(t_v, S)
    t_bk = z.t_brkt if bent else z.t_face
    kfy, kfu, kgrade = plate_mat(t_bk, S)
    afy, afu = arm_mat(inp.t_arm, nf)
    t_pole = sec_arm.t_eff
    pfy = fy_pole if fy_pole else pole_mat(t_pole)[0]
    R.mats = {"vang": f"{vgrade} ({vfy:g}/{vfu:g})",
              ("bracket" if bent else "face"): f"{kgrade} ({kfy:g}/{kfu:g})",
              "bolts": f"{blabel} ({bfy:g}/{bfu:g})", "arm": f"{afy:g}/{afu:g}", "pole Fy": f"{pfy:g}"}
    if not bent:
        lfy, lfu, lgrade = plate_mat(z.t_legs, S)
        R.mats["legs"] = f"{lgrade} ({lfy:g}/{lfu:g})"
    lim = S.target / 100.0
    zero = np.zeros(len(F))

    # ---- bolts (sheet: v_z from the moments + axial, v_y from V_vert)
    d, n, sp = z.d_bolt, z.n_bolts, z.sp
    w = g.w_vang_outer
    offs = bolt_offsets(n, sp)
    c_y = max(offs)
    Ix_b = 2.0 * sum(o * o for o in offs)
    Iy_b = 2.0 * n * (w / 2.0) ** 2
    Ag, As = bolt_areas(d)
    Fv = (0.35 if z.threads else 0.45) * bfu
    Ft = 0.75 * bfu
    v_z = F.Mv * c_y / Ix_b + F.Mh * (w / 2) / Iy_b + F.Mt * (w / 2) / Iy_b + F.A / (2 * n)
    v_y = F.Vv / (2 * n)
    V = np.sqrt(v_z ** 2 + v_y ** 2)                       # v_res, per bolt (k)
    f_v = V / Ag
    T_s = (F.Vh / (2 * n)) if S.vh_tension else zero
    f_t = T_s / As
    with np.errstate(invalid="ignore", divide="ignore"):
        F_tv = Ft * np.sqrt(np.clip(1 - (f_v / Fv) ** 2, 0, None))
        f_cb = np.sqrt(f_v ** 2 + f_t ** 2)
        comb = np.where(F_tv > 0, f_cb / F_tv * 100, np.inf)
    R.usage["bolt_shear"] = f_v / Fv * 100
    R.usage["bolt_tension"] = f_t / Ft * 100
    R.usage["bolt_comb"] = comb

    # ---- edge distance and vang height (sheet; P = v_res)
    P = V
    P_check = 0.24 * vfu * t_v * d
    Lc = np.where(P > P_check, P / (0.96 * vfu * t_v) - d / 4.0, 0.0)
    trig = P > 0.24 * bfu * t_v * d
    base_le = max(1.3 * d, aisc_edge(d), 1.5)
    Le_min = np.where(trig, np.maximum(base_le, Lc), base_le)
    Le = ceil_to(float(Le_min.max()) if len(F) else base_le, 0.25)
    h1 = 2 * c_y + 2 * Le
    h2 = g.h_vang_arm
    h = max(h1, h2)
    if sp < 8.0 / 3.0 * d - _E:
        R.notes.append(f"bolt spacing {sp:g} in < sp_min = 8/3 d = {8 / 3 * d:.3f} in")

    # ---- vang bearing (sheet: P_comb = f_combined_bolt * A_g)
    P_comb = f_cb * Ag
    f_br = P_comb / (d * t_v)
    R.usage["bearing"] = f_br / (S.bearing_coef * vfy) * 100
    bearing_sheet_ratio = f_br / vfy * 100

    # ---- vang combined stress (sheet, VQ/It shear)
    A_v = h * t_v
    Ix_v = 2 * t_v * h ** 3 / 12
    Iy_v = 2 * h * t_v ** 3 / 12 + 2 * h * t_v * ((w - t_v) / 2) ** 2
    Qx_v = 2 * (h * t_v / 2 * h / 4)
    Qy_v = h * t_v * (w - t_v) / 2
    fa = F.A / (2 * A_v)
    fbx = F.Mv * (0.5 * h) / Ix_v
    fby = F.Mh * (0.5 * w) / Iy_v
    fys = F.Vv * Qx_v / (Ix_v * t_v * 2)
    fxs = F.Vh * Qy_v / (Iy_v * t_v * 2)
    f_vang = np.sqrt((fa + fbx + fby) ** 2 + 3 * (fxs + fys) ** 2)
    R.usage["vang"] = f_vang / (0.9 * vfy) * 100

    # ---- bracket (sheet). 3-piece: face plate in place of the bent plate.
    d_arm = g.d_arm
    if bent:
        h_b, t_b, fy_b, w_b = h, z.t_brkt, kfy, g.w_brkt_outer
        a = (w - d_arm) / 2.0
        L2A = Le
        L2B = Le + g.rad_brkt + 0.5
        L_drafting = 2 * (L2A + L2B) + w_b
        L_brkt = L2A + L2B + z.t_brkt + 0.75
    else:
        fil = max(2.0, 2 * (0.5 * z.t_legs + 5.0 / 16))
        h_b, t_b, fy_b, w_b = ceil_to(h + fil, 0.125), z.t_face, kfy, g.w_face
        a = max((w - d_arm) / 2.0, 0.05 * d_arm)     # v1.0.6: load point >= 5% d_arm
        L2A = Le
        L2B = ceil_to(Le + 0.5 * z.t_legs + 5.0 / 16, 0.125)   # max(Weld_tol, w_stiffener = 0)
        L_drafting = None
        L_brkt = L2A + L2B                              # v1.0.6 (no face + 3/4 in as in v2.0.2)
    L = g.w_brkt_inner
    b = L - (w - d_arm) / 2.0                           # both sheets: b = w_brkt_inner - ecc
    I_xb = w_b * t_b ** 3 / 12
    Pb = F.Mh / d_arm
    Mb = np.maximum(Pb * a * b * b / L ** 2, Pb * a * a * b / L ** 2)
    f_b = Mb * (t_b / 2) / I_xb
    Q_vb = (h_b * t_b / 2) * (t_b / 4)
    f_axb = F.A * Q_vb / (2 * h_b * I_xb)
    f_ysb = F.Vv / (2 * h_b * t_b)
    f_xsb = F.Vh / (2 * h_b * t_b)
    w_af = inp.d_arm_af * math.sin(math.pi / nf)
    tq = F.Mv / (w_af * nf)
    n_eff = N_EFF.get((orient, nf))
    if n_eff is None:
        R.error = f"no torsion flat count for {orient} {nf}-sided arm (sheet table: 4/6/8/12)"
        return R
    T_a = tq * n_eff * w_af / 2.0
    J = h_b * t_b ** 3 / 3
    tau = T_a * t_b / J
    f_brk = np.sqrt((f_axb + f_b) ** 2 + 3 * (f_xsb + f_ysb + tau) ** 2)
    R.usage["bracket"] = f_brk / fy_b * 100

    # ---- vang -> pole weld (sheet elastic group: 2 lines of length h, b = 1)
    ecc = (L_brkt - L2A) + 4.0
    A_w = 2 * h
    Ix_w = 2 * h ** 3 / 12
    Iy_w = 2 * h * (w / 2) ** 2
    fz = F.Mv * (0.5 * h) / Ix_w + F.A / (2 * A_w) + F.Vv * ecc * 0.5 * h / Ix_w
    fx = F.Mt * (0.5 * w) / Iy_w + F.Vh / (2 * h) + F.Vh * ecc * (0.5 * w) / Iy_w
    fy = F.Mh * (0.5 * w) / Iy_w + F.Vv / (2 * h)
    fr_v = np.sqrt(fz ** 2 + fx ** 2 + fy ** 2)
    fy_min = min(vfy, pfy)
    allow_v = min(0.5 * S.fexx, min(0.58 * fy_min, 1.0 * fy_min))
    need_v = fr_v / (allow_v * lim)
    if not bent:
        need_v = need_v / math.cos(math.pi / 4)           # fillet leg (3-piece notes)
    wmax = float(need_v.max()) if len(F) else 0.0
    wv = max(weld_min(min(t_pole, t_v)), vang_weld_size(wmax))
    R.usage["weld_vang"] = need_v / 0.75 * 100            # vs the sheet's 3/4 in top size
    doubler = None
    if bent and wv > t_pole + _E:
        doubler = max(wv - t_pole, 0.5)

    # ---- arm -> bracket face weld, TP-4 PJP (sheet)
    BR = 4 * inp.t_arm
    if S.arm_weld_shape == "octagon":
        wf = 0.414 * (d_arm - inp.t_arm - 2 * BR)
        Aw2, Iw2 = 8 * wf, 0.438 * d_arm ** 3
    else:
        wf = math.tan(math.pi / nf) * (d_arm - inp.t_arm - 2 * BR)
        Aw2, Iw2 = nf * wf, _flat_lines_I(nf, d_arm, wf)
    c2 = d_arm / 2
    fsx = F.Mt * c2 / Iw2 + F.Vh / Aw2
    fsy = F.Mh * c2 / Iw2 + F.Vv / Aw2
    fte = F.Mv * c2 / Iw2 + F.A / Aw2
    fr_a = np.sqrt(fte ** 2 + fsx ** 2 + fsy ** 2)
    allow_a = allow_v                                      # sheet reuses the vang-weld allowable
    need_E = fr_a / (allow_a * lim)
    Emax = float(need_E.max()) if len(F) else 0.0
    E = max(weld_min_arm(min(inp.t_arm, t_bk)), arm_weld_size(Emax))
    R.usage["weld_arm"] = need_E / 0.3125 * 100           # vs the sheet's 5/16 in top size
    R.welds = {"vang_pole": wv, "vang_pole_type": "PJP" if bent else "fillet", "vang_pole_calc": wmax,
               "vang_pole_min": weld_min(min(t_pole, t_v)), "arm_E": E, "arm_S": E + 0.125,
               "arm_E_calc": Emax, "arm_min": weld_min_arm(min(inp.t_arm, t_bk)),
               "doubler": doubler is not None, "doubler_t": doubler}
    if doubler is not None:
        R.notes.append(f"vang weld {frac(wv)} in > pole wall {t_pole:g} in: doubler plate "
                       f"{frac(doubler)} in (sheet: max(weld - t_pole, 1/2 in))")
    vang_weld_ok = wmax <= 0.75 + _E
    if not vang_weld_ok:
        R.notes.append(f"vang weld needs {wmax:.3f} in > 3/4 in (the sheet would cap it at 3/4 in)")

    # ---- geometry, fit, lengths, weights
    sec_bot = sec_of(inp.from_top + h / 2 / 12.0)
    D3 = sec_bot.d_af
    if sides >= 2:
        Lv = ceil_to(D3 + 2 * (S.clr_vang + Le), 0.5)
    else:
        Lv = ceil_to(D3 + S.clr_vang + Le + max(t_v, 1.0), 0.5)
    dmin = d_af_min(w, sec_arm.t_eff, inp.c)
    R.fit_ok = sec_arm.d_af + _E >= dmin
    R.weights["vangs"] = 2 * RHO * h * t_v * Lv
    if bent:
        R.weights["bracket"] = RHO * h * z.t_brkt * L_drafting * sides
    else:
        R.weights["legs"] = 2 * RHO * h * z.t_legs * (L2A + L2B) * sides
        R.weights["face"] = RHO * g.w_face * h_b * z.t_face * sides
    R.geo = {"d_arm": d_arm, "t_vang": t_v, "w_vang_outer": w, "w_brkt_inner": g.w_brkt_inner,
             "w_brkt_outer": g.w_brkt_outer, "rad_brkt": g.rad_brkt, "e_brkt": g.e_brkt,
             "w_face": g.w_face, "h_face": None if bent else h_b, "h_vang": h, "h_vang_bolts": h1,
             "h_vang_arm": h2, "L_e": Le, "L_c": float(Lc.max()) if len(F) else 0.0,
             "vang_length": Lv, "sides": sides, "pole_af": sec_arm.d_af, "t_pole": t_pole,
             "tube": sec_arm.tube, "pole_af_bot": D3, "d_min": dmin, "c": inp.c, "sp": sp,
             "bolt_offsets": offs, "a": a, "span": L, "L_brkt_2A": L2A, "L_brkt_2B": L2B,
             "L_brkt_drafting": L_drafting, "L_brkt": L_brkt, "ecc_pole_brkt": ecc, "n_eff": n_eff}
    # (bent > 1-1/4 in: listed in FUTURE_REVIEW; the engineer's sheets use 1-1/2 in bent brackets)
    R.notes += [x for x in g.notes if "without the bearing term" not in x and "recommends a 3-piece" not in x]
    if keep_steps:
        R.steps = dict(v_z=v_z, v_y=v_y, V=V, f_v=f_v, Fv=Fv, f_t=f_t, Ft=Ft, F_tv=F_tv, f_cb=f_cb,
                       Ag=Ag, As=As, Ix_b=Ix_b, Iy_b=Iy_b, c_y=c_y, f_br=f_br, br_sheet=bearing_sheet_ratio,
                       vfy=vfy, fa=fa, fbx=fbx, fby=fby, fxs=fxs, fys=fys, f_vang=f_vang, Pb=Pb, Mb=Mb,
                       f_b=f_b, f_axb=f_axb, f_ysb=f_ysb, f_xsb=f_xsb, tq=tq, T_a=T_a, tau=tau,
                       f_brk=f_brk, fy_b=fy_b, h_b=h_b, t_b=t_b, I_xb=I_xb, fz=fz, fx=fx, fy=fy,
                       fr_v=fr_v, allow_v=allow_v, need_v=need_v, fte=fte, fsx=fsx, fsy=fsy,
                       fr_a=fr_a, allow_a=allow_a, need_E=need_E, Aw2=Aw2, Iw2=Iw2, Lc=Lc)
    ok_lc = np.all(np.vstack([R.usage[c] for c in STRENGTH]) <= S.target + _E, axis=0)
    R.ok_conn = bool(np.all(ok_lc) and R.fit_ok and vang_weld_ok)
    R.arm_weld_ok = bool(Emax <= 0.3125 + _E)
    R.ok = R.ok_conn and R.arm_weld_ok
    if not R.arm_weld_ok:
        R.notes.append(f"arm-to-face TP-4 weld needs E = {Emax:.3f} in > 5/16 in (the sheet would cap "
                       "it at 5/16 in): not solvable by bracket / bolt sizes -- arm wall, base sleeve "
                       "or weld detail")
    if not R.fit_ok:
        R.notes.insert(0, f"pole {sec_arm.d_af:.2f} in AF < {dmin:.2f} in needed for the vangs "
                          "(CHANGE POLE TOP DIA)")
    return R


def _flat_lines_I(n: int, d: float, wf: float) -> float:
    """I (in^3, per unit throat) of n flat weld lines of length wf centred on
    the flats of an n-gon with across-flats d (lines only, corners excluded)."""
    tot = 0.0
    for k in range(n):
        th = 2 * math.pi * k / n
        cx, cy = (d / 2) * math.cos(th), (d / 2) * math.sin(th)
        ux, uy = -math.sin(th), math.cos(th)
        y1, y2 = cy - uy * wf / 2, cy + uy * wf / 2
        tot += wf * (y1 * y1 + y1 * y2 + y2 * y2) / 3
    return tot


# --------------------------------------------------------------------------
# Phase 2: auto-size
# --------------------------------------------------------------------------

def auto_size(inp: ArmConnInput, F: ForceSet, sec_arm, sec_of, S: DesignSettings,
              sp_default: float = 4.0, fy_pole: Optional[float] = None, sides: int = 1,
              threads: bool = False, grades=("A325", "A354 BC"), n_alt: int = 5) -> DesignResult:
    """Lightest passing sizes: minimise vang + bracket steel, then the bolt
    count, then the bolt size, then A325 before A354 BC.

    Engineer rules (2026-12-03): plates (bent bracket = vang; 3-piece legs =
    vang, face) >= 5/8 in. The bolt group MAY set the vang height when that
    gives the lighter design (the height is part of the weight ranked). The
    arm-to-face weld is reported but not part of the search."""
    found, tried = [], 0
    if inp.bracket == "Bent":
        plates = [(t, 0.0, 0.0) for t in T_PLATES]
    else:
        plates = [(0.0, tl, tf) for tl in T_PLATES for tf in T_PLATES if tl >= tf - 0.75 - _E]
    for grade in grades:
        for d in BOLT_SIZES:
            if grade == "A325" and d > 1.5 + _E:
                continue
            sp = max(sp_default, ceil_to(8.0 / 3.0 * d, 0.125))
            for n in range(2, 11):
                for k, (tb, tl, tf) in enumerate(plates):
                    z = Sizes(d, n, sp, grade, tb, tl, tf, threads)
                    r = design(inp, z, F, sec_arm, sec_of, S, fy_pole, sides, keep_steps=False)
                    tried += 1
                    if r.error:
                        continue
                    if inp.bracket != "Bent" and k == 0:
                        bu = max(float(np.max(r.usage[c])) for c in GROUPS["Bolts"])
                        if bu > S.target + _E:
                            break                   # 3-piece: bolt checks independent of the plates
                    if r.ok_conn:
                        found.append(r)
                        if inp.bracket == "Bent":
                            break                   # weight grows with t at this (d, n)
    if not found:
        z0 = Sizes(BOLT_SIZES[-1], 2, max(sp_default, ceil_to(8 / 3 * BOLT_SIZES[-1], 0.125)),
                   grades[-1], T_PLATES[-1] if inp.bracket == "Bent" else 0.0, T_PLATES[-1],
                   T_PLATES[-1], threads)
        r = design(inp, z0, F, sec_arm, sec_of, S, fy_pole, sides)
        r.auto = True
        r.ok = r.ok_conn = False
        r.notes.insert(0, f"auto-size: no passing combination in {tried} tried with plates >= 5/8 in "
                          "(showing the largest plates)")
        return r
    key = lambda r: (round(r.steel_weight, 1), r.sizes.n_bolts, r.sizes.d_bolt,
                     0 if r.sizes.grade == "A325" else 1)
    found.sort(key=key)
    best = design(inp, found[0].sizes, F, sec_arm, sec_of, S, fy_pole, sides)
    best.auto = True
    best.alternatives = [(x.sizes, x.steel_weight, x.max_usage) for x in found[:n_alt]]
    return best


def default_sides(arms_at_attach: int = 2) -> int:
    """Default No_circuits: 2-sided vangs (engineer 2026-12-03), whatever the XML shows."""
    return 2
