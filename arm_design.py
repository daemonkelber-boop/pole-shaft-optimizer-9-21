"""
arm_design.py -- full arm-to-pole connection design (thru-vang + bent or
3-piece bracket), every load case in the XML.

Phase 1: check the sizes the user typed (bolts, plates).
Phase 2: auto-size -- the lightest bracket + vang steel (then fewest / smallest
bolts) that passes every check for every load case at the usage target.

Port of the Mathcad sheets (see the arm-connection-design skill):
  * Arm_Connection_Design_v2.0.2.mcdx            (bent bracket)
  * Arm_Connection_Design_3PIECE_BRKT_v1.0.6.mcdx (3-piece bracket)
Width chain / fit: arm_connection.py (unchanged, shared with Tab 8 and the
optimizer).

OPEN DECISIONS -- where the two sheets disagree, or the skill notes do not
give a term, the choice is a field of `DesignSettings` with the SHEET value
(or the stated assumption) as default, so the engineer can switch it in the
app.  See DECISIONS for the list shown in the UI.

Units: in, ft, kip, ksi; moments from the XML in ft-k (x12 to in-k).
Forces are taken as absolute values (conservative; settings.abs_forces).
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

#: UNC threads per inch (ASME B1.1 coarse; 8UN above 1 in is NOT used -- the
#: sheets take n_threads from the coarse series)
TPI = {0.5: 13, 0.625: 11, 0.75: 10, 0.875: 9, 1.0: 8, 1.125: 7, 1.25: 7, 1.375: 6, 1.5: 6,
       1.75: 5, 2.0: 4.5, 2.25: 4.5, 2.5: 4, 2.75: 4, 3.0: 4}
#: AISC J3.4 minimum edge distance (sheet table); > 1-1/4 in -> 1.25 d
AISC_EDGE = {0.5: 0.75, 0.625: 0.875, 0.75: 1.0, 0.875: 1.125, 1.0: 1.25, 1.125: 1.5, 1.25: 1.625}
#: torsion effective-flat factor n_eff (F-F and P-P alike in the sheets)
N_EFF = {4: 0.5, 6: 2.0 / 3.0, 8: 0.75, 12: 5.0 / 6.0}

BOLT_GRADES = ["A325", "A354 BC"]
BOLT_SIZES = [0.75, 0.875, 1.0, 1.125, 1.25, 1.5]        # auto-size search (A325 to 1.5 in)
T_PLATES = [x / 16 for x in range(6, 33, 2)]               # 3/8 .. 2 in, 1/8 steps

DECISIONS = [
    ("clearance", "Pole clearance c: bent 1.0 in, 3-piece 1.5 in (as each sheet)."),
    ("a325_table", "A325 strengths: bent v2.0.2 table (92/120 ksi up to 1.5 in) vs 3-piece v1.0.6 "
                   "(81/105 ksi above 1 in)."),
    ("bearing", "Vang bearing limit 1.65 Fy (check) vs 1.9 Fy (Eq. 6.2-5 text); usage shown "
                "against the limit (the sheet prints f_br / Fy)."),
    ("le_fu", "Edge distance L_c trigger P > 0.24 Fu t d uses the BOLT Fu (sheet) vs the vang Fu."),
    ("arm_weld_shape", "Arm-to-face TP-4 weld: octagon constants 0.414 / 0.438 d^3 (sheet) vs the "
                       "arm's actual flats."),
    ("vh_tension", "V_horz taken as bolt tension (sheet)."),
    ("w_thick_fy", "Weathering plate > 4 in: 42/60 ksi (sheet strength table) vs 46/67 ksi "
                   "(A588 Gr46, as labelled)."),
    ("assumed_terms", "Not in the sheet notes, ASSUMED: vang-to-pole weld force from an elastic "
                      "weld group (4 lines, both faces of both vangs, at one pole wall); bracket "
                      "f_ax / f_v on the face section h x t; vang shear = V / (2 h t)."),
    ("stiffener", "3-piece stiffener: not designed (no check in the sheet notes); legs use "
                  "weld tolerance only."),
]


@dataclass
class DesignSettings:
    finish: str = "G"                    # 'G' galvanized / 'W' weathering
    target: float = 100.0                # % usage limit for every check
    threads_included: bool = True        # Fv = 0.35 Fu (else 0.45 Fu)
    fexx: float = 80.0
    a325_table: str = "v2.0.2"           # or 'v1.0.6'
    bearing_coef: float = 1.65           # f_br <= coef * Fy
    le_fu: str = "bolt"                  # 'bolt' (sheet) or 'vang'
    arm_weld_shape: str = "octagon"      # 'octagon' (sheet) or 'actual'
    vh_tension: bool = True
    w_thick_46: bool = False             # weathering > 4 in at 46/67
    abs_forces: bool = True
    clr_vang: float = CLR_VANG


# --------------------------------------------------------------------------
# materials
# --------------------------------------------------------------------------

def plate_mat(t: float, S: DesignSettings) -> tuple[float, float, str]:
    """(Fy, Fu, grade) for a bracket / vang plate by thickness."""
    w = S.finish == "W"
    if t <= 1.25 + _E:
        return 65.0, 80.0, "A871 Gr65" if w else "A572 Gr65"
    if t <= 4.0 + _E:
        return 50.0, 65.0, "A588 Gr50" if w else "A572 Gr50"
    if w and S.w_thick_46:
        return 46.0, 67.0, "A588 Gr46"
    return 42.0, 60.0, "A588 Gr46 (42/60 per sheet)" if w else "A572 Gr42"


def arm_mat(t_arm: float, flats: int, bracket: str, S: DesignSettings) -> tuple[float, float]:
    """Arm shaft (Fy, Fu): bent v2.0.2 -> 50/62 for 4 flats else 65/80;
    3-piece v1.0.6 -> plate table on t_arm."""
    if bracket == "Bent":
        return (50.0, 62.0) if flats == 4 else (65.0, 80.0)
    fy, fu, _ = plate_mat(t_arm, S)
    return fy, fu


def bolt_mat(d: float, grade: str, S: DesignSettings) -> tuple[float, float, str]:
    """(Fy, Fu, label) or raises ValueError."""
    if grade == "A325":
        if d < 0.5 - _E or d > 1.5 + _E:
            raise ValueError(f"A325 not available at d = {d:g} in (0.5-1.5 in)")
        if S.a325_table == "v1.0.6" and d > 1.0 + _E:
            fy, fu = 81.0, 105.0
        else:
            fy, fu = 92.0, 120.0
        return fy, fu, "A325 Type 3" if S.finish == "W" else "A325 Type 1"
    if d <= 2.5 + _E:
        return 109.0, 125.0, "A354 Gr BC"
    return 99.0, 115.0, "A354 Gr BC"


def bolt_areas(d: float) -> tuple[float, float]:
    """(A_g, A_s) in^2; A_s = pi/4 (d - 0.9743 / n)^2."""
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
    """Minimum weld by the thinner part (sheet table)."""
    if t_thin <= 0.25 + _E:
        return 0.125
    if t_thin <= 0.5 + _E:
        return 0.1875
    if t_thin <= 0.75 + _E:
        return 0.25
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


@dataclass
class Sizes:
    d_bolt: float
    n_bolts: int
    sp: float
    grade: str
    t_brkt: float = 0.0       # bent
    t_legs: float = 0.0       # 3-piece
    t_face: float = 0.0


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
           S: DesignSettings, fy_pole: float = 65.0, sides: int = 1,
           keep_steps: bool = True) -> DesignResult:
    """All checks, all load cases, for one connection with sizes z.

    sec_arm: pole section at the arm elevation (fit, vang weld wall).
    sec_of(from_top_ft) -> PoleSection (vang length at the vang bottom)."""
    R = DesignResult(inp.label, inp.bracket, z, ok=False, names=list(F.names))
    I = _inp_with(inp, z)
    g = connection_geometry(I)
    if not g.ok:
        R.error = g.error
        return R
    if z.n_bolts < 2:
        R.error = "at least 2 bolts per vang"
        return R
    try:
        bfy, bfu, blabel = bolt_mat(z.d_bolt, z.grade, S)
    except ValueError as e:
        R.error = str(e)
        return R
    bent = inp.bracket == "Bent"
    t_v = g.t_vang
    vfy, vfu, vgrade = plate_mat(t_v, S)
    t_bk = z.t_brkt if bent else z.t_face
    kfy, kfu, kgrade = plate_mat(t_bk, S)
    afy, afu = arm_mat(inp.t_arm, inp.arm_flats, inp.bracket, S)
    R.mats = {"vang": f"{vgrade} ({vfy:g}/{vfu:g})", "bracket" if bent else "face": f"{kgrade} ({kfy:g}/{kfu:g})",
              "bolts": f"{blabel} ({bfy:g}/{bfu:g})", "arm": f"{afy:g}/{afu:g}"}
    if not bent:
        lfy, lfu, lgrade = plate_mat(z.t_legs, S)
        R.mats["legs"] = f"{lgrade} ({lfy:g}/{lfu:g})"

    d, n, sp = z.d_bolt, z.n_bolts, z.sp
    w = g.w_vang_outer
    offs = bolt_offsets(n, sp)
    c_y = max(offs)
    Ix_b = 2.0 * sum(o * o for o in offs)
    Iy_b = 2.0 * n * (w / 2.0) ** 2
    Ag, As = bolt_areas(d)
    Fv = (0.35 if S.threads_included else 0.45) * bfu
    Ft = 0.75 * bfu

    # ---- bolts
    v_z = F.Mv * c_y / Ix_b + F.Mh * (w / 2) / Iy_b + F.Mt * (w / 2) / Iy_b + F.A / (2 * n)
    v_y = F.Vv / (2 * n)
    V = np.sqrt(v_z ** 2 + v_y ** 2)                       # resultant per bolt (k)
    f_v = V / Ag
    T_s = (F.Vh / (2 * n)) if S.vh_tension else np.zeros(len(F))
    f_t = T_s / As
    with np.errstate(invalid="ignore", divide="ignore"):
        cap = Ft * np.sqrt(np.clip(1 - (f_v / Fv) ** 2, 0, None))
        comb = np.where(cap > 0, np.sqrt(f_v ** 2 + f_t ** 2) / cap * 100, np.inf)
    R.usage["bolt_shear"] = f_v / Fv * 100
    R.usage["bolt_tension"] = f_t / Ft * 100
    R.usage["bolt_comb"] = comb

    # ---- edge distance (with the bearing term), vang height
    P = float(V.max()) if len(F) else 0.0
    fu_test = bfu if S.le_fu == "bolt" else vfu
    Lc = (P / (0.96 * vfu * t_v) - d / 4.0) if P > 0.24 * fu_test * t_v * d else 0.0
    Le = ceil_to(max(1.3 * d, Lc, aisc_edge(d), 1.5), 0.25)
    h = max(2 * c_y + 2 * Le, g.h_vang_arm)
    if sp < 8.0 / 3.0 * d - _E:
        R.notes.append(f"bolt spacing {sp:g} in < 2.67 d = {8 / 3 * d:.3f} in")

    # ---- vang bearing and combined stress (both vangs)
    f_br = V / (d * t_v)
    R.usage["bearing"] = f_br / (S.bearing_coef * vfy) * 100
    A_v = 2 * h * t_v
    Ix_v = 2 * t_v * h ** 3 / 12
    Iy_v = 2 * h * t_v ** 3 / 12 + 2 * h * t_v * ((w - t_v) / 2) ** 2
    fa = F.A / A_v
    fbx = F.Mv * (h / 2) / Ix_v
    fby = F.Mh * (w / 2) / Iy_v
    fvx, fvy = F.Vv / A_v, F.Vh / A_v
    f_vang = np.sqrt((fa + fbx + fby) ** 2 + 3 * (fvx + fvy) ** 2)
    R.usage["vang"] = f_vang / (0.9 * vfy) * 100

    # ---- bracket face: bending (fixed-fixed) + torsion
    d_arm = g.d_arm
    if bent:
        h_b, t_b, fy_b = h, z.t_brkt, kfy
        a = (w - d_arm) / 2.0
    else:
        fil = max(2.0, 2 * (0.5 * z.t_legs + 5.0 / 16))
        h_b, t_b, fy_b = ceil_to(h + fil, 0.125), z.t_face, kfy
        a = max((w - d_arm) / 2.0, 0.05 * d_arm)
    L = g.w_brkt_inner
    b = L - a
    Pb = F.Mh / d_arm
    Mb = np.maximum(Pb * a * b * b / L ** 2, Pb * a * a * b / L ** 2)
    f_b = Mb * (t_b / 2) / (h_b * t_b ** 3 / 12)
    nf = inp.arm_flats
    q = F.Mv / (nf * inp.d_arm_af * math.sin(math.pi / nf))
    w_flat = inp.d_arm_af * math.tan(math.pi / nf)
    T_a = q * N_EFF.get(nf, 0.75) * w_flat / 2
    J = h_b * t_b ** 3 / 3
    tau = T_a * t_b / J
    A_f = h_b * t_b
    f_brk = np.sqrt((F.A / A_f + f_b) ** 2 + 3 * (F.Vv / A_f + F.Vh / A_f + tau) ** 2)
    R.usage["bracket"] = f_brk / fy_b * 100

    # ---- welds
    lim = S.target / 100.0
    # vang -> pole: elastic weld group, 4 lines of length h at x = +-w/2 (ASSUMED)
    Aw = 4 * h
    Ixw = 4 * h ** 3 / 12
    Iyw = 4 * h * (w / 2) ** 2
    r = math.hypot(w / 2, h / 2)
    fn = F.A / Aw + F.Mv * (h / 2) / Ixw + F.Mh * (w / 2) / Iyw
    fs = np.hypot(F.Vv, F.Vh) / Aw + F.Mt * r / (Ixw + Iyw)
    fr_v = np.hypot(fn, fs)
    t_pole = sec_arm.t_eff
    allow_v = min(0.5 * S.fexx, 0.58 * min(vfy, fy_pole))
    need_v = fr_v / (allow_v * lim) / (1.0 if bent else math.cos(math.pi / 4))
    wmin_v = weld_min(min(t_v, t_pole))
    wv = max(wmin_v, ceil_to(float(need_v.max()), 1 / 16)) if len(F) else wmin_v
    R.usage["weld_vang"] = need_v / 0.75 * 100          # vs the 3/4 in maximum weld
    # arm -> face, TP-4 PJP
    BR = 4 * inp.t_arm
    if S.arm_weld_shape == "octagon":
        wf = 0.414 * (d_arm - inp.t_arm - 2 * BR)
        Aw2, Iw2 = 8 * wf, 0.438 * d_arm ** 3
    else:
        wf = math.tan(math.pi / nf) * (d_arm - inp.t_arm - 2 * BR)
        Aw2, Iw2 = nf * wf, _flat_lines_I(nf, d_arm, wf)
    c2 = d_arm / 2
    fn2 = F.A / Aw2 + np.hypot(F.Mv, F.Mh) * c2 / Iw2
    fs2 = np.hypot(F.Vv, F.Vh) / Aw2 + F.Mt * c2 / (2 * Iw2)
    fr_a = np.hypot(fn2, fs2)
    allow_a = min(0.5 * S.fexx, 0.58 * min(afy, kfy))
    need_E = fr_a / (allow_a * lim)
    Emin = weld_min(min(inp.t_arm, t_bk))
    E = max(Emin, ceil_to(float(need_E.max()), 1 / 16)) if len(F) else Emin
    R.usage["weld_arm"] = need_E / 0.3125 * 100          # vs the 5/16 in throat maximum
    R.welds = {"vang_pole": wv, "vang_pole_type": "PJP" if bent else "fillet",
               "vang_pole_min": wmin_v, "arm_E": E, "arm_S": E + 0.125, "arm_min": Emin,
               "doubler": bool(bent and wv > t_pole + _E)}
    if R.welds["doubler"]:
        R.notes.append(f"vang weld {frac(wv)} in > pole wall {t_pole:g} in: doubler required "
                       "(extend 6 in above/below and onto adjacent flats)")
    if wv > 0.75 + _E:
        R.notes.append(f"vang weld {wv:.3f} in exceeds the 3/4 in maximum")

    # ---- geometry, fit, lengths, weights
    from_top_bot = inp.from_top + h / 2 / 12.0
    sec_bot = sec_of(from_top_bot)
    D3 = sec_bot.d_af
    if sides >= 2:
        Lv = ceil_to(D3 + 2 * (S.clr_vang + Le), 0.5)
    else:
        Lv = ceil_to(D3 + S.clr_vang + Le + max(t_v, 1.0), 0.5)
    dmin = d_af_min(w, sec_arm.t_eff, inp.c)
    R.fit_ok = sec_arm.d_af + _E >= dmin
    R.weights["vangs"] = 2 * RHO * h * t_v * Lv
    if bent:
        Lb = 2 * (Le + Le + g.rad_brkt + 0.5) + g.w_brkt_outer
        R.weights["bracket"] = RHO * h * z.t_brkt * Lb * sides
        hf = None
    else:
        weld_tol = 0.5 * z.t_legs + 5.0 / 16
        L_legs = Le + ceil_to(Le + weld_tol, 0.125)
        hf = h_b
        R.weights["legs"] = 2 * RHO * h * z.t_legs * L_legs * sides
        R.weights["face"] = RHO * g.w_face * hf * z.t_face * sides
    R.geo = {"d_arm": d_arm, "t_vang": t_v, "w_vang_outer": w, "w_brkt_inner": g.w_brkt_inner,
             "w_brkt_outer": g.w_brkt_outer, "rad_brkt": g.rad_brkt, "e_brkt": g.e_brkt,
             "w_face": g.w_face, "h_face": hf, "h_vang": h, "L_e": Le, "L_c": Lc,
             "vang_length": Lv, "sides": sides, "pole_af": sec_arm.d_af, "t_pole": sec_arm.t_eff,
             "tube": sec_arm.tube, "pole_af_bot": D3, "d_min": dmin, "c": inp.c,
             "sp": sp, "bolt_offsets": offs, "a": a, "span": L}
    R.notes += [x for x in g.notes if "without the bearing term" not in x]
    if keep_steps:
        R.steps = dict(v_z=v_z, v_y=v_y, V=V, f_v=f_v, Fv=Fv, f_t=f_t, Ft=Ft, Ag=Ag, As=As,
                       Ix_b=Ix_b, Iy_b=Iy_b, c_y=c_y, f_br=f_br, fa=fa, fbx=fbx, fby=fby,
                       fvx=fvx, fvy=fvy, f_vang=f_vang, vfy=vfy, Pb=Pb, Mb=Mb, f_b=f_b, tau=tau,
                       T_a=T_a, f_brk=f_brk, fy_b=fy_b, h_b=h_b, t_b=t_b, fr_v=fr_v,
                       allow_v=allow_v, need_v=need_v, fr_a=fr_a, allow_a=allow_a,
                       need_E=need_E, Aw2=Aw2, Iw2=Iw2)
    ok_lc = np.all(np.vstack([R.usage[c] for c in CHECKS if not c.startswith("weld")])
                   <= S.target + _E, axis=0)
    R.ok_conn = bool(np.all(ok_lc) and R.fit_ok and wv <= 0.75 + _E)
    R.arm_weld_ok = bool(E <= 0.3125 + _E)
    R.ok = R.ok_conn and R.arm_weld_ok
    if not R.arm_weld_ok:
        R.notes.append(f"arm-to-face TP-4 weld needs E = {float(need_E.max()):.3f} in > 5/16 in maximum "
                       "throat: not solvable by bracket / bolt sizes (arm wall, base sleeve or "
                       "weld detail)")
    if not R.fit_ok:
        R.notes.insert(0, f"pole {sec_arm.d_af:.2f} in AF < {dmin:.2f} in needed for the vangs")
    return R


def _flat_lines_I(n: int, d: float, wf: float) -> float:
    """I (in^3, per unit throat) of n flat weld lines of length wf centred on
    the flats of an n-gon with across-flats d, about a centroidal axis
    through two flats (lines only, corners excluded)."""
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
              grade: str = "A325", sp_default: float = 4.0, fy_pole: float = 65.0,
              sides: int = 1, n_alt: int = 5) -> DesignResult:
    """Lightest passing sizes: minimise vang + bracket steel weight, then the
    bolt count, then the bolt diameter. The arm-to-face weld is reported but
    not part of the search (no bracket or bolt size changes it). Bent plates up to 1.25 in (sheet note:
    use a 3-piece bracket above); 3-piece t_legs >= t_face - 3/4 in."""
    found = []
    tried = 0
    if inp.bracket == "Bent":
        plates = [(t, 0.0, 0.0) for t in T_PLATES if t <= 1.25 + _E]
    else:
        plates = [(0.0, tl, tf) for tl in T_PLATES for tf in T_PLATES
                  if tl >= tf - 0.75 - _E and tf >= 0.5 - _E]
    sizes = [d for d in BOLT_SIZES if not (grade == "A325" and d > 1.5 + _E)]
    for d in sizes:
        sp = max(sp_default, ceil_to(8.0 / 3.0 * d, 0.125))
        for n in range(2, 11):
            # Bent: weight and vang width both grow with t, so the first passing
            # t is the lightest at this (d, n). 3-piece: w_vang = arm width, so
            # the bolt checks do not depend on the plates -- skip (d, n) when the
            # bolts fail; otherwise keep every passing (t_legs, t_face).
            for k, (tb, tl, tf) in enumerate(plates):
                z = Sizes(d, n, sp, grade, tb, tl, tf)
                r = design(inp, z, F, sec_arm, sec_of, S, fy_pole, sides, keep_steps=False)
                tried += 1
                if r.error:
                    continue
                if inp.bracket != "Bent" and k == 0:
                    bolt_u = max(float(np.max(r.usage[c])) for c in GROUPS["Bolts"])
                    if bolt_u > S.target + _E:
                        break
                if r.ok_conn:
                    found.append(r)
                    if inp.bracket == "Bent":
                        break
    if not found:
        z0 = Sizes(sizes[-1], 10, max(sp_default, ceil_to(8 / 3 * sizes[-1], 0.125)), grade,
                   1.25 if inp.bracket == "Bent" else 0.0, 2.0, 2.0)
        r = design(inp, z0, F, sec_arm, sec_of, S, fy_pole, sides)
        r.auto = True
        r.notes.insert(0, f"auto-size: no passing combination in {tried} tried "
                          "(largest sizes shown)")
        return r
    key = lambda r: (round(r.steel_weight, 1), r.sizes.n_bolts, r.sizes.d_bolt)
    found.sort(key=key)
    best = design(inp, found[0].sizes, F, sec_arm, sec_of, S, fy_pole, sides)
    best.auto = True
    best.alternatives = [(x.sizes, x.steel_weight, x.max_usage) for x in found[:n_alt]]
    return best


def default_sides(arms_at_attach: int) -> int:
    """Two arms on one attachment (opposite sides) -> double-sided vang."""
    return 2 if arms_at_attach >= 2 else 1
