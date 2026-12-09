"""Pre-run feasibility check and no-design diagnostics for the optimizer.

Everything here uses the optimizer's own fast pre-screen (layout-independent
pair checks + the lower bound of optimizer.Optimizer), never a full
analysis, except closest_design(), which runs a short search with one rule
relaxed.

  feasibility_map(base, spec, C)        tip x base grid, first check each pair
                                        fails (or 'ok'); a few seconds
  required_values(...)                  what each blocking rule needs, in numbers
  rule_relaxation(base, spec, C)        which single rule, when relaxed, opens
                                        the most tip/base pairs
  closest_design(base, spec, C, rule)   lightest design that breaks only that
                                        rule, and by how much
  baseline_cases(result, H)             per-load-case starting point table

Bracket / vang clearances depend on where the joints land, so the map does
not apply them (they are checked layout by layout during the search); the
relaxation table reports them separately.
"""
from __future__ import annotations

import dataclasses
import math
import time
from typing import Dict, List, Optional, Tuple

from optimizer import (Optimizer, OptConstraints, Design, STAGE_RANK, REASON_LABEL,
                       classify_geometry)
from geometry import w_over_t
from baseplate import size_baseplate

#: rules the troubleshoot table can relax, with a plain-language name
RULES = {
    'deflection': 'Deflection limits',
    'baseplate': 'Base plate / anchor bolts',
    'taper': 'Taper limits',
    'wt': 'w/t limit',
    'thickness': 'Max wall thickness',
    'arm_fit': 'Arm connection width fit',
    'clearance': 'Bracket / vang clearances',
    'ranges': 'Tip / base diameter ranges',
}


def _grid(a: float, b: float, inc: float) -> List[float]:
    n = int(round((b - a) / inc)) if inc > 0 else 0
    return [round(a + i * inc, 3) for i in range(max(n, 0) + 1)]


def _steps(lo: float, hi: float, inc: float, max_n: int) -> float:
    """Smallest multiple of inc giving at most max_n grid points."""
    k = 1
    while (hi - lo) / (inc * k) + 1 > max_n:
        k += 1
    return inc * k


def relaxed(C: OptConstraints, rule: str) -> OptConstraints:
    """Copy of C with one rule switched off / opened up."""
    if rule == 'deflection':
        return dataclasses.replace(C, defl_target=0.0)
    if rule == 'baseplate':
        return dataclasses.replace(C, bp_rules=None)
    if rule == 'taper':
        return dataclasses.replace(C, taper_min=0.0, taper_max=1.0)
    if rule == 'wt':
        return dataclasses.replace(C, max_wt=99.0)
    if rule == 'thickness':
        return dataclasses.replace(C, t_max=C.t_max + 0.5, t_list=None)
    if rule == 'arm_fit':
        return dataclasses.replace(C, arm_fit=[])
    if rule == 'clearance':
        return dataclasses.replace(C, keepout=[])
    if rule == 'ranges':
        return dataclasses.replace(C, tip_min=max(C.tip_min - 10.0, 6.0), tip_max=C.tip_max + 20.0,
                                   base_min=max(C.base_min - 20.0, 10.0), base_max=C.base_max + 30.0)
    raise ValueError(rule)


def active_rules(C: OptConstraints, opt: Optional[Optimizer] = None) -> List[str]:
    out = ['ranges', 'taper', 'wt', 'thickness']
    if not C.defl_disabled() and (opt is None or opt.defl_cases):
        out.insert(0, 'deflection')
    if C.bp_rules is not None and (opt is None or opt.bp_on):
        out.insert(1, 'baseplate')
    if C.arm_fit:
        out.append('arm_fit')
    if C.keepout:
        out.append('clearance')
    return out


def _rep_layouts(opt: Optimizer, max_per_n: int = 6) -> List[Tuple]:
    """A few representative tube-length layouts per segment count (the
    search tries many more; the pair-level checks barely depend on them)."""
    C = opt.C
    if C.custom_uppers is not None:
        return [tuple(C.custom_uppers)]
    vals = [v for v in C.coarse_len_values if C.len_preferred - 1e-9 <= v <= C.len_special_max + 1e-9]
    lays = opt._layouts(vals or list(C.coarse_len_values))
    by_n: Dict[int, List[Tuple]] = {}
    for u in lays:
        by_n.setdefault(len(u), []).append(u)
    out: List[Tuple] = []
    for n_, us in sorted(by_n.items()):
        uni = [u for u in us if len(set(u)) <= 1]            # all uppers equal
        rest = [u for u in us if u not in uni]
        pick = uni[:max_per_n]
        step = max(1, len(rest) // max(1, max_per_n - len(pick)))
        pick += rest[::step][:max(0, max_per_n - len(pick))]
        out += pick
    bs = opt.baseline_spec
    seed = tuple(round(sg.length, 2) for sg in bs.segments[:-1])
    if (seed and len(seed) + 1 <= C.max_segments and seed not in out
            and all(C.min_tube - 1e-9 <= L <= C.len_special_max + 1e-9 for L in seed)
            and (C.n_segments_fixed is None or len(seed) + 1 == C.n_segments_fixed)):
        out.append(seed)
    return out


def _pair_status(opt: Optimizer, tip: float, base: float, lays: List[Tuple]) -> Tuple[str, str]:
    cat, det = opt._pair_precheck(tip, base)
    if cat:
        return cat, det
    best = (-1, 'geometry', 'no tube layout fits the height')
    for up in lays:
        lb, _ = opt._lower_bound(Design(tip, base, up, ()))
        if lb is not None:
            return 'ok', ''
        c_, d_ = opt._lb_why
        if c_ == 'geometry':
            c_ = classify_geometry(d_)
        r_ = STAGE_RANK.get(c_, 0)
        if r_ > best[0]:
            best = (r_, c_, d_)
    return best[1], best[2]


def feasibility_map(base, spec, C: OptConstraints, opt: Optional[Optimizer] = None,
                    max_pairs: int = 900, tips: Optional[List[float]] = None,
                    bases: Optional[List[float]] = None, with_clearance: bool = False) -> dict:
    """Pre-screen every (tip, base) pair on a grid.

    status[i][j] for tips[i], bases[j]: 'ok' or the furthest check that
    rejected the pair (keys of optimizer.REASON_LABEL). Clearances are not
    applied unless with_clearance (they depend on the joint positions)."""
    t0 = time.time()
    C2 = C if with_clearance else dataclasses.replace(C, keepout=[])
    if opt is None or opt.C is not C2:
        opt = Optimizer(base, spec, C2)
    if tips is None or bases is None:
        nt = max(1, int(round((C.tip_max - C.tip_min) / C.tip_inc)) + 1)
        nb = max(1, int(round((C.base_max - C.base_min) / C.base_inc)) + 1)
        k = 1
        while (nt // k + 1) * (nb // k + 1) > max_pairs:
            k += 1
        tips = _grid(C.tip_min, C.tip_max, C.tip_inc * k)
        bases = _grid(C.base_min, C.base_max, C.base_inc * k)
    lays = _rep_layouts(opt)
    status, detail = [], []
    counts: Dict[str, int] = {}
    examples: Dict[str, dict] = {}
    for tp in tips:
        row, drow = [], []
        for bs in bases:
            c_, d_ = _pair_status(opt, tp, bs, lays)
            row.append(c_); drow.append(d_)
            counts[c_] = counts.get(c_, 0) + 1
            if c_ != 'ok' and c_ not in examples:
                examples[c_] = dict(tip=tp, base=bs, detail=d_)
        status.append(row); detail.append(drow)
    ok = [(tp, bs) for i, tp in enumerate(tips) for j, bs in enumerate(bases) if status[i][j] == 'ok']
    win = None
    if ok:
        win = dict(tip_min=min(t for t, _ in ok), tip_max=max(t for t, _ in ok),
                   base_min=min(b for _, b in ok), base_max=max(b for _, b in ok))
    return dict(tips=tips, bases=bases, status=status, detail=detail, counts=counts,
                examples=examples, n_ok=len(ok), n_pairs=len(tips) * len(bases), window=win,
                n_layouts=len(lays), seconds=round(time.time() - t0, 1), opt=opt)


def blocking_order(fmap: dict) -> List[Tuple[str, int]]:
    """Rejection categories by number of pairs, largest first."""
    return sorted(((k, v) for k, v in fmap['counts'].items() if k != 'ok'), key=lambda x: -x[1])


def required_values(base, spec, C: OptConstraints, fmap: dict, opt: Optimizer) -> List[dict]:
    """What each blocking rule needs, in numbers (one dict per rule:
    rule, label, needed, why)."""
    H = opt.H
    out: List[dict] = []
    cats = {k for k, v in fmap['counts'].items() if k != 'ok' and v}
    G = opt.G
    # ---- base plate: smallest base with a layout at the thickest wall ----
    if opt.bp_on:
        found = None
        D = max(20.0, math.floor((min(C.base_min, spec.base_diameter) - 40.0) * 2) / 2.0)
        while D <= C.base_max + 60.0:
            if opt.bp_feasible(D, G[-1]):
                found = D
                break
            D += 0.5
        if found is not None:
            try:
                bp = size_baseplate(found, G[-1], C.fy, opt._bp_reac, opt._bp_R,
                                    bend_radius_factor=C.bend_radius_factor)
                b = bp.get('best') or {}
                lay_ = f"{b.get('n', '?')} × {opt._bp_R.bolt_d:g} in anchor bolts, {b.get('t', '?')} in plate"
            except Exception:
                lay_ = f"{opt._bp_R.bolt_d:g} in anchor bolts"
            Mb = max(math.hypot(x, y) for x, y in zip(opt._bp_reac_baseline['Mx'], opt._bp_reac_baseline['My']))
            out.append(dict(rule='baseplate', label='Base plate',
                            needed=f"base ≥ {found:g} in ({lay_})",
                            why=f"base moment up to {Mb:,.0f} ft-k (baseline); anchor bolts are fixed at "
                                f"{opt._bp_R.bolt_d:g} in, so a smaller base cannot fit enough of them",
                            blocking='baseplate' in cats, value=found))
        else:
            out.append(dict(rule='baseplate', label='Base plate',
                            needed=f"no base up to {C.base_max + 60:g} in works",
                            why="check the Tab 7 base plate settings", blocking=True, value=None))
    # ---- taper: base reachable from the tip range ------------------------
    n_slip = max(0, len(spec.segments) - 1)
    steps = n_slip * (2 * 0.6 + C.slip_clearance)
    hi_b = C.tip_max + C.taper_max * H
    lo_b = C.tip_min + C.taper_min * H
    txt = (f"with tip {C.tip_min:g}–{C.tip_max:g} in and taper {C.taper_min:g}–{C.taper_max:g} in/ft over "
           f"{H:g} ft, the base can be about {lo_b:.1f}–{hi_b:.1f} in (slip joints use about "
           f"{steps:.1f} in of that for the steps)")
    need_tip = None
    bp_val = next((r['value'] for r in out if r['rule'] == 'baseplate' and r.get('value')), None)
    if bp_val and bp_val > hi_b - steps:
        need_tip = math.ceil((bp_val - C.taper_max * H + steps) * 2) / 2
        txt += f"; a {bp_val:g} in base needs a tip of at least about {need_tip:g} in"
    out.append(dict(rule='taper', label='Taper', needed=(f"tip max ≥ {need_tip:g} in" if need_tip else
                                                          f"base {lo_b:.1f}–{hi_b:.1f} in"),
                    why=txt, blocking='taper' in cats, value=need_tip))
    # ---- w/t: largest diameter each of the thickest walls can reach ------
    brf = C.bend_radius_factor
    k_ = 0.268
    rows = []
    for t in G[-3:]:
        Dmax = (C.max_wt + k_ * (1 + 2 * brf)) * t / k_
        rows.append(f"{t:g} in → D ≤ {Dmax:.1f} in")
    out.append(dict(rule='wt', label=f"w/t ≤ {C.max_wt:g}", needed="; ".join(rows),
                    why="w/t = 0.268 D / t − 2.68 at the tube bottom", blocking='wt' in cats, value=None))
    # ---- strength / deflection: from a map over wider ranges -------------
    if cats & {'strength', 'deflection', 'baseplate', 'taper'}:
        Cw = relaxed(C, 'ranges')
        tips_w = _grid(Cw.tip_min, Cw.tip_max, _steps(Cw.tip_min, Cw.tip_max, C.tip_inc, 26))
        bases_w = _grid(Cw.base_min, Cw.base_max, _steps(Cw.base_min, Cw.base_max, C.base_inc, 30))
        wide = feasibility_map(base, spec, Cw, tips=tips_w, bases=bases_w)
        for rule in ('strength', 'deflection'):
            past = [(tips_w[i], bases_w[j]) for i in range(len(tips_w)) for j in range(len(bases_w))
                    if STAGE_RANK.get(wide['status'][i][j], 99) > STAGE_RANK[rule]]
            if wide['counts'].get(rule) or rule in cats:
                if past:
                    mb = min(b for _, b in past)
                    mt = min(t for t, b in past if b <= mb + 6)
                    drv = ''
                    if rule == 'deflection':
                        cs = [d for row in wide['detail'] for d in row if d.startswith('case ')]
                        if cs:
                            from collections import Counter
                            drv = Counter(c.split(':')[0][5:] for c in cs).most_common(1)[0][0]
                    out.append(dict(rule=rule, label='Deflection' if rule == 'deflection' else 'Strength',
                                    needed=f"base ≥ about {mb:g} in (with a tip of about {mt:g} in or more)",
                                    why=(f"governing case {drv}; " if drv else '') +
                                        f"walls are capped at {G[-1]:g} in, so the pole must get its stiffness "
                                        f"from diameter",
                                    blocking=rule in cats, value=mb))
                else:
                    out.append(dict(rule=rule, label=rule.title(), needed="not reached even with wider ranges",
                                    why=f"raise the max wall ({G[-1]:g} in) or review the limits",
                                    blocking=True, value=None))
        if wide['window']:
            w_ = wide['window']
            for r_ in out:
                if r_['rule'] == 'taper' and r_['blocking'] and w_['tip_min'] > C.tip_max:
                    r_['needed'] = f"tip max ≥ about {w_['tip_min']:g} in"
                    r_['why'] += (f"; the wider sweep finds passing pairs only from a tip of "
                                  f"{w_['tip_min']:g} in")
                    r_['value'] = w_['tip_min']
            out.append(dict(rule='window', label='Suggested ranges',
                            needed=f"tip {w_['tip_min']:g}–{w_['tip_max']:g} in, base "
                                   f"{w_['base_min']:g}–{w_['base_max']:g} in",
                            why=f"{wide['n_ok']} of {wide['n_pairs']} tip/base pairs pass every "
                                "pre-screen check in a wider sweep (clearances are checked in the search)",
                            blocking=False, value=w_))
    return out


def rule_relaxation(base, spec, C: OptConstraints, fmap: Optional[dict] = None,
                    rules: Optional[List[str]] = None) -> List[dict]:
    """For each active rule: feasible pairs with only that rule relaxed."""
    opt0 = fmap['opt'] if fmap else Optimizer(base, spec, dataclasses.replace(C, keepout=[]))
    rules = rules or active_rules(C, opt0)
    if fmap is None:
        fmap = feasibility_map(base, spec, C, opt=opt0)
    out = []
    for r in rules:
        t0 = time.time()
        try:
            if r == 'clearance':
                withc = feasibility_map(base, spec, C, tips=fmap['tips'], bases=fmap['bases'],
                                        with_clearance=True)
                out.append(dict(rule=r, label=RULES[r], n_ok=fmap['n_ok'],
                                n_ok_now=withc['n_ok'], n_pairs=fmap['n_pairs'],
                                note="pairs passing with the clearances applied on a few representative "
                                     "layouts vs without (the search also tries splice positions)",
                                seconds=round(time.time() - t0, 1)))
                continue
            Cr = relaxed(C, r)
            if r == 'ranges':
                m = feasibility_map(base, spec, Cr, max_pairs=600)
            else:
                m = feasibility_map(base, spec, Cr, tips=fmap['tips'], bases=fmap['bases'])
            out.append(dict(rule=r, label=RULES[r], n_ok=m['n_ok'], n_ok_now=fmap['n_ok'],
                            n_pairs=m['n_pairs'], window=m['window'],
                            note='', seconds=round(time.time() - t0, 1)))
        except Exception as e:                       # a diagnostic must never break the page
            out.append(dict(rule=r, label=RULES.get(r, r), n_ok=None, n_ok_now=fmap['n_ok'],
                            n_pairs=fmap['n_pairs'], note=f"could not test: {e}", seconds=0))
    return out


def violation(e, C: OptConstraints, rule: str, opt: Optimizer) -> str:
    """How much design e breaks the ORIGINAL rule."""
    spec = e.spec
    lay = spec.layout()
    try:
        if rule == 'deflection':
            r = e.result
            return (f"deflection {r.max_defl_usage:.1f}% ({r.gov_defl_case})"
                    if r is not None and r.max_defl_usage is not None else "deflection not computed")
        if rule == 'baseplate':
            from baseplate import base_reactions
            if e.result is None or C.bp_rules is None:
                return "base plate not checked"
            R = dataclasses.replace(C.bp_rules, target=C.strength_target)
            bp = size_baseplate(spec.base_diameter, spec.segments[-1].thickness, C.fy,
                                base_reactions(e.result.cases), R, bend_radius_factor=C.bend_radius_factor)
            if bp.get('best'):
                return "base plate fits with this design's own reactions"
            rej = bp.get('rejected') or []
            return "no anchor bolt layout fits: " + "; ".join(f"{n} bolts {why}" for n, why in rej[-2:])
        if rule == 'taper':
            return f"taper {spec.taper:.4f} in/ft (limits {C.taper_min:g}–{C.taper_max:g})"
        if rule == 'wt':
            mx = max((w_over_t(tb['d_bot'], tb['thickness'], C.bend_radius_factor), tb['tube_no']) for tb in lay)
            return f"w/t {mx[0]:.1f} in tube {mx[1]} (limit {C.max_wt:g})"
        if rule == 'thickness':
            return f"max wall {max(tb['thickness'] for tb in lay):g} in (limit {C.t_max:g})"
        if rule in ('arm_fit', 'clearance'):
            from optimizer import make_spec
            _, why = make_spec(e.design, opt.H, opt.emb, C, opt.G, check_thick_len=False)
            return why or "passes with the original rule"
        if rule == 'ranges':
            return f"tip {spec.tip_diameter:g} in, base {spec.base_diameter:g} in"
    except Exception as ex:
        return f"could not evaluate: {ex}"
    return ''


def closest_design(base, spec, C: OptConstraints, rule: str, time_limit_s: float = 60.0,
                   progress=None) -> dict:
    """Short search with ONE rule relaxed; the lightest verified design and
    how far it is from passing that rule."""
    Cr = dataclasses.replace(relaxed(C, rule), time_limit_s=time_limit_s, n_alternates=2,
                             refine_rounds=1, verify_extra_max=4)
    t0 = time.time()
    o = Optimizer(base, spec, Cr, progress)
    res = o.run()
    w = res.get('winner')
    if w is None:
        return dict(rule=rule, label=RULES.get(rule, rule), found=False,
                    seconds=round(time.time() - t0, 1),
                    note=f"no design even with {RULES.get(rule, rule).lower()} relaxed")
    lay = w.spec.layout()
    return dict(rule=rule, label=RULES.get(rule, rule), found=True, weight=w.weight,
                strength=w.strength, defl=w.defl, tip=w.spec.tip_diameter,
                base=w.spec.base_diameter, taper=w.spec.taper,
                tubes=' / '.join(f"{tb['length']:g}" for tb in lay),
                walls=' / '.join(f"{tb['thickness']:g}" for tb in lay),
                joints=' / '.join(tb['joint_type'] for tb in lay[:-1]) or '—',
                violation=violation(w, C, rule, o), seconds=round(time.time() - t0, 1),
                truncated=bool(res.get('truncated')))


def no_design_report(base, spec, C: OptConstraints, diag: Optional[dict] = None,
                     closest: bool = True, progress=None) -> dict:
    """Everything the no-design screen shows (run in the background worker)."""
    say = progress or (lambda f, m: None)
    say(0.0, "No design found: checking which rules block")
    fmap = feasibility_map(base, spec, C)
    req = required_values(base, spec, C, fmap, fmap['opt'])
    say(0.3, "Testing each rule relaxed on its own")
    relax = rule_relaxation(base, spec, C, fmap)
    best = None
    cand = [r for r in relax if r.get('n_ok') and r['rule'] != 'clearance' and r['n_ok'] > fmap['n_ok']]
    if fmap['n_ok'] > 0 and C.keepout:
        best = 'clearance'
    elif cand:
        best = max(cand, key=lambda r: r['n_ok'])['rule']
    near = None
    if closest and best:
        say(0.5, f"Finding the closest design with the {RULES.get(best, best).lower()} relaxed")
        try:
            near = closest_design(base, spec, C, best)
        except Exception as e:
            near = dict(rule=best, label=RULES.get(best, best), found=False, note=f"failed: {e}")
    fmap = {k: v for k, v in fmap.items() if k != 'opt'}
    return dict(fmap=fmap, required=req, relax=relax, closest=near, diag=diag or {})


def baseline_cases(result, H: float) -> List[dict]:
    """Starting point per load case: strength usage and deflection limit."""
    rows = []
    for name, cr in (result.cases or {}).items():
        dc = cr.defl_check or {}
        rows.append({
            'Load case': str(name),
            'Strength %': round(cr.max_strength, 1) if cr.max_strength not in (None, float('inf')) else None,
            'Deflection %': round(dc['usage'], 1) if dc.get('usage') is not None else None,
            'Limit': (f"{dc['limit']:g} {str(dc.get('check', '')).replace('Pole ', 'of pole ').lower()}"
                      if dc.get('limit') else 'none'),
            'Allowable (ft)': round(dc['allowable_ft'], 2) if dc.get('allowable_ft') else None,
            'Actual (ft)': round(dc['actual_ft'], 2) if dc.get('actual_ft') is not None and dc.get('limit') else None,
        })
    return rows


def pre_run_report(base, spec, C: OptConstraints, relax_if_blocked: bool = True) -> dict:
    """The check that runs when Run (or Check feasibility) is pressed:
    the tip/base map and the required values; when no pair can work, also
    which single rule blocks (a few seconds more)."""
    t0 = time.time()
    fmap = feasibility_map(base, spec, C)
    req = required_values(base, spec, C, fmap, fmap['opt'])
    relax = rule_relaxation(base, spec, C, fmap) if (relax_if_blocked and fmap['n_ok'] == 0) else None
    fmap = {k: v for k, v in fmap.items() if k != 'opt'}
    return dict(fmap=fmap, required=req, relax=relax, closest=None,
                seconds=round(time.time() - t0, 1))


def summary_lines(diag: dict) -> List[str]:
    """Plain-language pre-screen counts for the candidate log / live panel."""
    if not diag:
        return []
    pr = diag.get('pair_reasons') or {}
    tot = diag.get('pairs_built') or 0
    out = []
    if tot:
        out.append(f"{tot:,} tip/base pairs considered; {diag.get('pairs_with_candidates', 0):,} had at least "
                   f"one layout worth analysing; {sum(pr.values()):,} were ruled out before any analysis")
    for k, v in sorted(pr.items(), key=lambda x: -x[1]):
        out.append(f"{v:,} pairs: {REASON_LABEL.get(k, k)}")
    er = diag.get('eval_reasons') or {}
    if er:
        out.append("during the search: " + ", ".join(f"{v:,} {REASON_LABEL.get(k, k)}"
                                                     for k, v in sorted(er.items(), key=lambda x: -x[1])))
    if diag.get('build_cut'):
        out.append(diag['build_cut'])
    return out
