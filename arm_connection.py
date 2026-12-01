"""
arm_connection.py -- arm-to-pole thru-vang connection (bent or 3-piece bracket).

Port of the Mathcad sheets
  * Arm_Connection_Design_v2.0.2.mcdx          (bent bracket)
  * Arm_Connection_Design_3PIECE_BRKT_v1.0.6.mcdx (3-piece bracket)

SCOPE (Dec 2026): geometry and the pole WIDTH FIT only. The thru-vangs pass
through the pole, so the pole must be wide enough across flats (AF) for the
outer-to-outer vang width plus a clearance and the wall on each side:

    D_AF_min = w_vang_outer + 2 * (t_pole + c)        OK if D_AF >= D_AF_min

The strength checks of the sheets (bolts, vang bearing / combined stress,
bracket bending + torsion, welds) are NOT ported yet. `ArmEndForces` and
`arm_end_forces()` read the arm-end forces for every load case from the XML
so those checks can be added without changing the data path.

Every formula below quotes the active (not disabled) region of the sheets.
Units: in, ft, kip, ksi. Elevations are ft FROM THE POLE TOP (PoleSpec
rel_dist / PoleLayout from_top).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

BRACKET_TYPES = ["None", "Bent", "3-piece"]
BEND_TYPES = ["Hot", "Cold", "3T"]
ORIENTATIONS = ["F-F", "P-P"]

#: Clearance c (in) between the vang outer face and the pole wall, per side.
#: Values in the ACTIVE regions of the sheets -- see DEFAULT_NOTE. The app
#: exposes both as settings.
DEFAULT_CLEARANCE = {"Bent": 1.0, "3-piece": 1.5}
DEFAULT_NOTE = ("Clearance c per the Mathcad sheets: bent v2.0.2 uses 1.0 in (its 1.5 in line, "
                "'Changed 04-25-2025', is disabled); 3-piece v1.0.6 uses 1.5 in.")

_EPS = 1e-9


def ceil_to(x: float, inc: float) -> float:
    """Mathcad Ceil(x, inc): smallest multiple of inc >= x (float-safe)."""
    return math.ceil(round(x / inc, 9)) * inc


def flats_from_shape(shape: str, default: int = 8) -> int:
    """'8F' -> 8, '12F' -> 12; default if unreadable."""
    digits = "".join(ch for ch in str(shape or "") if ch.isdigit())
    return int(digits) if digits else default


def arm_width(d_arm_af: float, no_flats: int, orientation: str) -> float:
    """d_arm: AF if 'F-F', corner-to-corner (AF / cos(180/n)) if 'P-P'."""
    if orientation == "F-F":
        return d_arm_af
    return d_arm_af / math.cos(math.radians(180.0 / no_flats))


def bend_radius(t_brkt: float, kind: str) -> tuple[Optional[float], str]:
    """Inside bend radius of the bent bracket, v2.0.2 active table.
    Returns (radius, '') or (None, reason) where the sheet gives 99999 in
    or 'USE 3-PIECE BRACKET'."""
    t = t_brkt
    if kind == "Hot":
        for lim, r in ((0.625, 1.0), (1.0, 1.5), (1.25, 2.0), (1.5, 3.0)):
            if t <= lim + _EPS:
                return r, ""
        if t <= 2.0 + _EPS:
            return 3.0 * t, ""
        return None, "hot bend not defined above 2 in plate"
    if kind == "Cold":
        if t <= 0.625 + _EPS:
            return 1.0, ""
        if t <= 1.0 + _EPS:
            return 1.5, ""
        if t <= 2.0 + _EPS:
            return 3.0 * t, ""
        return None, "cold bend not defined above 2 in plate"
    if kind == "3T":
        if t <= 2.0 + _EPS:
            return 3.0 * t, ""
        return None, "3T bend not defined above 2 in plate"
    return None, "USE 3-PIECE BRACKET"


# --------------------------------------------------------------------------
# inputs / geometry
# --------------------------------------------------------------------------

@dataclass
class ArmConnInput:
    label: str                       # table row label, e.g. 'C2 (C2_ARM)'
    from_top: float                  # ft, arm attachment centreline from the pole top
    bracket: str = "None"            # 'None' | 'Bent' | '3-piece'
    azimuth: float = 0.0             # deg (XML), for drawing only
    d_arm_af: float = 0.0            # in, arm base across flats
    arm_flats: int = 8
    orientation: str = "F-F"
    t_arm: float = 0.0               # in
    # bent bracket
    t_brkt: float = 0.0              # in
    bend: str = "Hot"
    vang_red: float = 0.0            # in, w_vang_red (weld on radius); bent only
    # 3-piece bracket
    t_legs: float = 0.0              # in (also the vang thickness)
    t_face: float = 0.0              # in
    # pole-side clearance per side (in); None = DEFAULT_CLEARANCE[bracket]
    clearance: Optional[float] = None
    # bolts (vang height only; optional)
    d_bolt: float = 0.0              # in
    n_bolts: int = 0                 # per vang
    sp: float = 0.0                  # in, bolt spacing
    arm_label: str = ""              # XML davit label (forces lookup)

    @property
    def checked(self) -> bool:
        return self.bracket in ("Bent", "3-piece")

    @property
    def c(self) -> float:
        return DEFAULT_CLEARANCE.get(self.bracket, 0.0) if self.clearance is None else self.clearance


@dataclass
class ConnGeometry:
    ok: bool                          # geometry could be built
    error: str = ""
    d_arm: float = 0.0
    t_vang: float = 0.0
    w_vang_outer: float = 0.0
    w_brkt_inner: float = 0.0
    w_brkt_outer: float = 0.0
    rad_brkt: Optional[float] = None  # bent only
    e_brkt: Optional[float] = None    # bent only
    w_face: Optional[float] = None    # 3-piece only
    h_vang: Optional[float] = None    # needs bolts (else None)
    h_vang_arm: float = 0.0           # vang height from the arm size alone
    h_face: Optional[float] = None    # 3-piece face height (needs h_vang)
    L_e: Optional[float] = None
    L_brkt_2B: Optional[float] = None
    notes: list = field(default_factory=list)

    @property
    def height(self) -> Optional[float]:
        """Overall height of the connection on the pole (in) for the keepout band:
        bracket face for a 3-piece, vang / bent bracket height otherwise."""
        if self.h_vang is None:
            return None
        return max(self.h_vang, self.h_face or 0.0)


def edge_distance_geometric(d_bolt: float) -> float:
    """L_e_design WITHOUT the bearing term L_c (needs arm-end forces):
    Ceil(max(1.3 d, AISC J3.4, 1.5 in), 0.25). ASCE 48-19 Eq 6.2-7 (punched
    holes) is excluded, as in both sheets since 04-01-2026."""
    table = {0.5: 0.75, 0.625: 0.875, 0.75: 1.0, 0.875: 1.125, 1.0: 1.25, 1.125: 1.5, 1.25: 1.625}
    aisc = None
    for k, v in table.items():
        if abs(d_bolt - k) < 1e-6:
            aisc = v
    if aisc is None:
        aisc = 1.25 * d_bolt if d_bolt > 1.25 else 0.0   # sheet has no value for other sizes
    return ceil_to(max(1.3 * d_bolt, aisc, 1.5), 0.25)


def bolt_offsets(n: int, sp: float) -> list[float]:
    """Vertical bolt offsets from the vang centreline (sheet SP_n_bolt)."""
    if n <= 0:
        return []
    return [(i - (n - 1) / 2.0) * sp for i in range(n)]


def connection_geometry(inp: ArmConnInput) -> ConnGeometry:
    """Width chain (and heights where possible) for one arm connection."""
    g = ConnGeometry(ok=False)
    if not inp.checked:
        g.error = "no bracket type"
        return g
    if inp.d_arm_af <= 0:
        g.error = "arm base diameter missing"
        return g
    g.d_arm = arm_width(inp.d_arm_af, inp.arm_flats, inp.orientation)

    if inp.bracket == "Bent":
        if inp.t_brkt <= 0 or inp.t_arm <= 0:
            g.error = "bent bracket needs t_brkt and t_arm"
            return g
        r, why = bend_radius(inp.t_brkt, inp.bend)
        if r is None:
            g.error = f"bend radius: {why}"
            return g
        g.rad_brkt = r
        w_assumed = inp.t_arm                                   # weld thickness assuming CJP
        g.e_brkt = r + (w_assumed + inp.t_brkt + 1.0 / 16)
        w_out = ceil_to(g.d_arm + 2 * g.e_brkt, 0.25)            # Approach #1
        w_in = w_out - 2 * inp.t_brkt
        w_vang = w_in - 1.0 / 8
        if inp.vang_red > 0:                                     # weld on radius (v2.0.2)
            w_vang = w_vang - inp.vang_red
            if w_vang < inp.d_arm_af - 1e-9:
                g.error = (f"vang width {w_vang:.3f} in after the {inp.vang_red:g} in reduction is less "
                           f"than the arm AF {inp.d_arm_af:g} in (sheet: shall not be less)")
                return g
            w_in = w_vang + 1.0 / 8
            w_out = w_in + 2 * inp.t_brkt
            g.notes.append(f"vang width reduced {inp.vang_red:g} in: arm shaft welds on the bracket radius "
                           "(sheet: verify with engineering manager)")
        if inp.t_brkt > 1.25 + 1e-9:
            g.notes.append("plate > 1.25 in: sheet recommends a 3-piece bracket")
        g.t_vang = inp.t_brkt
        g.w_vang_outer, g.w_brkt_inner, g.w_brkt_outer = w_vang, w_in, w_out
    else:                                                        # 3-piece
        if inp.t_legs <= 0:
            g.error = "3-piece bracket needs t_legs"
            return g
        g.w_vang_outer = g.d_arm
        g.w_brkt_outer = g.w_vang_outer + 2 * (1.0 / 16) + 2 * inp.t_legs
        g.w_brkt_inner = g.w_brkt_outer - 2 * inp.t_legs
        g.t_vang = inp.t_legs
        fil = max(2.0, 2 * (0.5 * inp.t_legs + 5.0 / 16))
        g.w_face = ceil_to(g.w_brkt_outer + fil, 0.125)
        if inp.t_face > 0 and inp.t_legs < inp.t_face - 0.75 - 1e-9:
            g.notes.append("t_legs below the sheet minimum t_face - 3/4 in")

    # heights
    g.h_vang_arm = ceil_to(g.d_arm + 2 * max(inp.t_arm, 0.5), 0.5)
    if inp.d_bolt > 0 and inp.n_bolts > 0 and inp.sp > 0:
        g.L_e = edge_distance_geometric(inp.d_bolt)
        offs = bolt_offsets(inp.n_bolts, inp.sp)
        h1 = 2 * max(offs) + 2 * g.L_e
        g.h_vang = max(h1, g.h_vang_arm)
        if inp.sp < 8.0 / 3.0 * inp.d_bolt - 1e-9:
            g.notes.append(f"bolt spacing {inp.sp:g} in < 2.67 d = {8 / 3 * inp.d_bolt:.3f} in "
                           "(the sheets compute this minimum but do not check it)")
        if inp.bracket == "3-piece":
            fil = max(2.0, 2 * (0.5 * inp.t_legs + 5.0 / 16))
            g.h_face = ceil_to(g.h_vang + fil, 0.125)
            weld_tol = 0.5 * inp.t_legs + 1.0 / 16 + 1.0 / 4
            g.L_brkt_2B = ceil_to(g.L_e + weld_tol, 0.125)       # no stiffeners
        else:
            g.L_brkt_2B = g.L_e + g.rad_brkt + 0.5
        g.notes.append("vang height uses edge distance without the bearing term L_c "
                       "(needs arm-end forces; full design not in scope yet)")
    g.ok = True
    return g


# --------------------------------------------------------------------------
# pole section at an elevation, and the fit check
# --------------------------------------------------------------------------

@dataclass
class PoleSection:
    d_af: float          # in, outside flat-to-flat (outer tube in a lap)
    t_eff: float         # in, wall thickness the vang passes through, per side
    tube: str            # e.g. 'tube 2' or 'lap: tube 1 over 2'
    in_lap: bool


def section_from_layout(lay: list, taper: float, from_top: float,
                        slip_clearance: float = 0.125) -> PoleSection:
    """D and wall at an elevation from PoleSpec.layout() rows.

    Outside a lap: that tube's D and t. Inside a slip-joint lap the vang
    passes through BOTH walls; the clear inside width is that of the male
    tube, D_male - 2 t_male, with D_male = D_female - 2 t_female - clearance.
    So D = D_female (outside) and t_eff = t_female + t_male + clearance/2,
    which keeps D - 2 t_eff equal to the true clear width."""
    hits = [tb for tb in lay if tb["start"] - 1e-6 <= from_top <= tb["end"] + 1e-6]
    if not hits:
        tb = min(lay, key=lambda t: min(abs(t["start"] - from_top), abs(t["end"] - from_top)))
        hits = [tb]
    hits.sort(key=lambda t: t["tube_no"])
    top = hits[0]
    d = top["d_top"] + taper * (from_top - top["start"])
    if len(hits) >= 2 and top.get("lap"):
        male = hits[1]
        t_eff = top["thickness"] + male["thickness"] + slip_clearance / 2.0
        return PoleSection(d, t_eff, f"lap: tube {top['tube_no']} over {male['tube_no']}", True)
    return PoleSection(d, top["thickness"], f"tube {top['tube_no']}", False)


def section_at(spec, from_top: float) -> PoleSection:
    return section_from_layout(spec.layout(), spec.taper, from_top, spec.slip_clearance)


@dataclass
class FitResult:
    inp: ArmConnInput
    geom: ConnGeometry
    sec: Optional[PoleSection]
    d_min: Optional[float]
    margin: Optional[float]           # in, D_AF - D_AF_min
    ok: Optional[bool]                # None = not checked / geometry error
    reason: str = ""


def d_af_min(w_vang_outer: float, t_pole: float, c: float) -> float:
    return w_vang_outer + 2 * (t_pole + c)


def check_fit(inp: ArmConnInput, sec: PoleSection) -> FitResult:
    g = connection_geometry(inp)
    if not inp.checked:
        return FitResult(inp, g, sec, None, None, None, "not checked")
    if not g.ok:
        return FitResult(inp, g, sec, None, None, False, g.error)
    dmin = d_af_min(g.w_vang_outer, sec.t_eff, inp.c)
    m = sec.d_af - dmin
    ok = m >= -1e-9
    why = "" if ok else f"pole {sec.d_af:.3f} in AF < {dmin:.3f} in needed"
    return FitResult(inp, g, sec, dmin, m, ok, why)


def check_all(inputs: list, spec) -> list[FitResult]:
    lay = spec.layout()
    return [check_fit(i, section_from_layout(lay, spec.taper, i.from_top, spec.slip_clearance))
            for i in inputs]


@dataclass(frozen=True)
class ArmFitRule:
    """Pole-independent part of a fit check, for the optimizer's hot loop."""
    label: str
    from_top: float
    w_vang_outer: float
    c: float


def rules_from_inputs(inputs: list) -> tuple[list[ArmFitRule], list[str]]:
    """Rules for every checked row with valid geometry; errors listed separately
    (a row with a geometry error cannot be enforced and is reported)."""
    rules, errs = [], []
    for i in inputs:
        if not i.checked:
            continue
        g = connection_geometry(i)
        if g.ok:
            rules.append(ArmFitRule(i.label, i.from_top, g.w_vang_outer, i.c))
        else:
            errs.append(f"{i.label}: {g.error}")
    return rules, errs


def rule_conflict(lay: list, taper: float, slip_clearance: float, rule: ArmFitRule) -> str:
    """'' if the candidate fits, else the reason."""
    s = section_from_layout(lay, taper, rule.from_top, slip_clearance)
    dmin = d_af_min(rule.w_vang_outer, s.t_eff, rule.c)
    if s.d_af + 1e-9 < dmin:
        return f"{rule.label}: pole {s.d_af:.2f} in AF < {dmin:.2f} in for thru-vangs"
    return ""


# --------------------------------------------------------------------------
# arm-end forces (framework for the full design; not used by the width fit)
# --------------------------------------------------------------------------

@dataclass
class ArmEndForces:
    load_case: str
    arm: str
    m_vert: float = 0.0     # ft-k
    m_horz: float = 0.0     # ft-k
    m_tors: float = 0.0     # ft-k
    axial: float = 0.0      # kips
    v_vert: float = 0.0     # kips
    v_horz: float = 0.0     # kips
    raw: dict = field(default_factory=dict)


#: candidate XML field names (first found wins). Detailed Tubular Davit Arm
#: Usages: vert_mom, horz_mom, tors_mom, axial_force, vert_shear, horz_shear --
#: confirmed on a PLS-POLE 21.01 export (001_RS-S01_105). Read at the ARM
#: davit's Origin (arm base at the bracket face), not at a carrier stub: the
#: 001 sheet's forces are that arm-base set rounded up.
_FORCE_FIELDS = {
    "m_vert": ("vert_mom", "vert_mom_local_mx", "trans_mom_local_mx"),
    "m_horz": ("horz_mom", "horz_mom_local_my", "long_mom_local_my"),
    "m_tors": ("tors_mom",),
    "axial": ("axial_force",),
    "v_vert": ("vert_shear", "tran_shear"),
    "v_horz": ("horz_shear", "long_shear"),
}


def _num(v):
    if isinstance(v, dict):
        v = v.get("value")
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def arm_end_forces(parsed: dict, arm_label: str) -> list[ArmEndForces]:
    """Arm-end (Origin joint) forces for every load case, from the per-load-case
    'detailed_tubular_davit_arm_usages' tables (titledetail = load case)."""
    out = []
    for inst in parsed.get("tables", {}).get("detailed_tubular_davit_arm_usages", []):
        lc = inst.get("titledetail") or ""
        rows = [r for r in inst.get("rows", []) if str(r.get("element_label")) == arm_label]
        if not rows:
            continue
        org = [r for r in rows if str(r.get("joint_position", "")).lower() == "origin"]
        r = (org or sorted(rows, key=lambda x: _num(x.get("rel_dist")) or 0.0))[0]
        f = ArmEndForces(load_case=lc, arm=arm_label, raw=r)
        for attr, names in _FORCE_FIELDS.items():
            for n in names:
                if n in r and _num(r[n]) is not None:
                    setattr(f, attr, _num(r[n]))
                    break
        out.append(f)
    return out


def design_checks(inp: ArmConnInput, forces: list[ArmEndForces]):
    """Full connection design (bolts, vangs, bracket, welds) for every load case.
    Not in scope yet -- see the arm-connection-design skill for the equations."""
    raise NotImplementedError("Full arm connection design is not implemented yet (width fit only).")


# --------------------------------------------------------------------------
# defaults from the XML layout
# --------------------------------------------------------------------------

def inputs_from_layout(L, parsed: Optional[dict] = None) -> list[ArmConnInput]:
    """One row per arm that hangs off a pole attachment (directly or through a
    PLS-POLE bracket davit). Arm diameter = the arm's base outer diameter
    from the XML (taken as across flats), thickness from its property set.
    Bracket type 'None' -- nothing is assumed until the user sets it."""
    thick, carriers = {}, set()
    if parsed is not None:
        T = parsed.get("tables", {})
        for inst in T.get("tubular_davit_properties", []):
            for r in inst.get("rows", []):
                thick[r.get("davit_property_label")] = _num(r.get("thickness")) or 0.0
        # a davit that another davit hangs off (attach 'fswr:x') is a stub /
        # PLS-POLE bracket member, not the arm (e.g. 'FICT sw' carrying 'swr')
        for inst in T.get("tubular_davit_arm_connectivity", []):
            for r in inst.get("rows", []):
                att = r.get("attach_label")
                att = att.get("value") if isinstance(att, dict) else att
                if att and not str(att).startswith("P:") and ":" in str(att):
                    carriers.add(str(att).split(":", 1)[0])
    s_of = {a.label: a.from_top for a in L.attachments}
    out = []
    for a in L.arms:
        if a.is_bracket or a.label in carriers or not a.points or a.attach not in s_of:
            continue
        out.append(ArmConnInput(
            label=f"{a.attach} ({a.label})", from_top=s_of[a.attach], azimuth=a.azimuth,
            d_arm_af=round(a.points[0].d, 4), arm_flats=flats_from_shape(a.shape),
            t_arm=thick.get(a.prop, 0.0), arm_label=a.label))
    return out
