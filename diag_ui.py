"""Streamlit views for the feasibility check, the no-design screen and the
Troubleshoot section (Tab 6). Data comes from diagnostics.py."""
from __future__ import annotations

import math
from typing import Callable, Optional

import pandas as pd
import streamlit as st

from optimizer import REASON_LABEL
import diagnostics as D

#: map colours, one per category (ok first)
CAT_ORDER = ['ok', 'baseplate', 'deflection', 'strength', 'taper', 'wt', 'arm_fit',
             'clearance', 'length', 'segments', 'geometry']
CAT_COLOR = {'ok': '#2e9e5b', 'baseplate': '#c0392b', 'deflection': '#e67e22', 'strength': '#d4ac0d',
             'taper': '#7f8c8d', 'wt': '#8e44ad', 'arm_fit': '#2980b9', 'clearance': '#16a085',
             'length': '#95a5a6', 'segments': '#bdc3c7', 'geometry': '#5d6d7e'}


def _label(cat: str) -> str:
    return 'passes the pre-screen' if cat == 'ok' else REASON_LABEL.get(cat, cat)


def _snap(v: float, inc: float, up: bool) -> float:
    f = math.ceil if up else math.floor
    return round(f(v / inc) * inc, 3) if inc > 0 else v


def apply_ranges(tip_min, tip_max, base_min, base_max):
    """on_click callback: write suggested ranges into the Tab 6 form keys."""
    S = st.session_state
    ti, bi = float(S.get('o_tip_inc', 0.5) or 0.5), float(S.get('o_base_inc', 0.5) or 0.5)
    S['o_tip_min'] = _snap(tip_min, ti, False)
    S['o_tip_max'] = _snap(tip_max, ti, True)
    S['o_base_min'] = _snap(base_min, bi, False)
    S['o_base_max'] = _snap(base_max, bi, True)
    S['opt_applied_note'] = (f"Applied: tip {S['o_tip_min']:g}–{S['o_tip_max']:g} in, base "
                             f"{S['o_base_min']:g}–{S['o_base_max']:g} in. Press Run.")


def feasibility_map_chart(fmap: dict, key: str):
    import plotly.graph_objects as go
    tips, bases, status, detail = fmap['tips'], fmap['bases'], fmap['status'], fmap['detail']
    present = [c for c in CAT_ORDER if c in fmap['counts']] + \
              [c for c in fmap['counts'] if c not in CAT_ORDER]
    idx = {c: i for i, c in enumerate(present)}
    n = max(len(present), 1)
    z = [[idx[s] for s in row] for row in status]
    hover = [[f"tip {tips[i]:g} in · base {bases[j]:g} in<br><b>{_label(status[i][j])}</b>"
              + (f"<br>{detail[i][j]}" if detail[i][j] else '')
              for j in range(len(bases))] for i in range(len(tips))]
    # discrete colour scale: one flat band per category
    scale = []
    for i, c in enumerate(present):
        col = CAT_COLOR.get(c, '#999999')
        scale += [[i / n, col], [(i + 1) / n, col]]
    fig = go.Figure(go.Heatmap(z=z, x=bases, y=tips, zmin=-0.5, zmax=n - 0.5,
                               colorscale=scale, showscale=False, hoverinfo='text', text=hover,
                               xgap=1, ygap=1))
    for c in present:      # legend entries
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', name=f"{_label(c)} ({fmap['counts'][c]})",
                                 marker=dict(size=11, symbol='square', color=CAT_COLOR.get(c, '#999'))))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10),
                      xaxis_title="Bottom (base) diameter, in", yaxis_title="Top (tip) diameter, in",
                      legend=dict(orientation='h', y=-0.25), title="Tip / base pairs: first check each fails")
    st.plotly_chart(fig, width="stretch", key=key)


def required_table(req: list):
    rows = [dict(Rule=r['label'], Needed=r['needed'], Why=r['why'],
                 Blocks=('yes' if r.get('blocking') else '')) for r in req if r['rule'] != 'window']
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def suggestion_button(req: list, key: str, label: str = "Apply suggested ranges"):
    w = next((r for r in req if r['rule'] == 'window' and r.get('value')), None)
    if not w:
        return
    v = w['value']
    st.markdown(f"**Suggested ranges:** {w['needed']}  \n<small>{w['why']}</small>", unsafe_allow_html=True)
    st.button(label, key=key, on_click=apply_ranges,
              args=(v['tip_min'], v['tip_max'], v['base_min'], v['base_max']),
              help="Writes these ranges into the form above. Taper, w/t, walls and every other "
                   "setting stay as they are.")


def relax_table(rows: Optional[list]):
    if not rows:
        return
    out = []
    for r in rows:
        if r.get('n_ok') is None:
            out.append({'Rule relaxed (only this one)': r['label'], 'Pairs that pass': '—',
                        'Now': r.get('n_ok_now'), 'Where': r.get('note', '')})
            continue
        w = r.get('window')
        out.append({'Rule relaxed (only this one)': r['label'],
                    'Pairs that pass': f"{r['n_ok']} of {r['n_pairs']}",
                    'Now': r.get('n_ok_now'),
                    'Where': (f"tip {w['tip_min']:g}–{w['tip_max']:g}, base {w['base_min']:g}–{w['base_max']:g}"
                              if w else (r.get('note') or ''))})
    st.dataframe(pd.DataFrame(out), width="stretch", hide_index=True)
    st.caption("Each row switches off (or opens up) ONE rule and repeats the fast pre-screen. "
               "The rule whose row opens the most pairs is the one blocking the search. "
               "'Tip / base diameter ranges' widens both ranges (tip +20 in, base +30 in).")


def closest_view(c: Optional[dict]):
    if not c:
        return
    if not c.get('found'):
        st.info(f"Closest design with {c['label'].lower()} relaxed: {c.get('note', 'none found')}.")
        return
    st.markdown(f"**Closest design** — the lightest design that breaks only the "
                f"*{c['label'].lower()}* rule ({c['seconds']:.0f} s search"
                + (", stopped at its time limit" if c.get('truncated') else "") + "):")
    st.dataframe(pd.DataFrame([{
        'Shaft weight (lb)': round(c['weight']), 'Strength %': round(c['strength'], 1),
        'Deflection %': (round(c['defl'], 1) if c.get('defl') is not None else None),
        'Tip / base (in)': f"{c['tip']:g} / {c['base']:g}", 'Taper (in/ft)': round(c['taper'], 4),
        'Tubes (ft)': c['tubes'], 'Walls (in)': c['walls'], 'Joints': c['joints'],
        'Breaks the rule by': c['violation']}]), width="stretch", hide_index=True)


def feasibility_panel(rep: dict, key: str, blocked: bool = False):
    fm = rep['fmap']
    if fm['n_ok'] == 0:
        st.error(f"No tip/base pair in your ranges can pass ({fm['n_pairs']} checked in {rep['seconds']:.1f} s), "
                 "so the search would find nothing. What blocks it and what each rule needs:")
    else:
        w = fm['window']
        st.success(f"{fm['n_ok']} of {fm['n_pairs']} tip/base pairs pass the fast pre-screen "
                   f"(tip {w['tip_min']:g}–{w['tip_max']:g} in, base {w['base_min']:g}–{w['base_max']:g} in; "
                   f"{rep['seconds']:.1f} s).")
    st.caption("Pre-screen = layout-independent checks plus the optimizer's lower bound on a few "
               f"representative tube layouts per pair ({fm['n_layouts']}); no analysis. Bracket / vang "
               "clearances depend on where the joints land, so they are checked layout by layout in "
               "the search, not here.")
    req = rep.get('required') or []
    if req:
        required_table(req)
    suggestion_button(req, key=f"{key}_apply")
    feasibility_map_chart(fm, key=f"{key}_map")
    if rep.get('relax'):
        st.markdown("**Which rule blocks?**")
        relax_table(rep['relax'])


def nodesign_view(res: dict, rep: Optional[dict], key: str, xml_warnings: list):
    diag = res.get('diag') or {}
    n_ev = res.get('n_evals', 0)
    if diag.get('pairs_built') and not diag.get('pairs_with_candidates'):
        st.error("**No design found. Nothing in your ranges could be analysed:** every tip/base pair "
                 "was ruled out by the pre-screen before any analysis"
                 + (f" (the {n_ev:,} analyses were the XML geometry itself, sized as the seed)." if n_ev else "."))
    else:
        st.error(f"**No design found.** {n_ev:,} candidates were analysed, but none passed every "
                 "check on all load cases.")
    lines = D.summary_lines(diag)
    el = res.get('elapsed') or 0.0
    if diag.get('build_s') is not None:
        lines.append(f"time: {diag['build_s']:.1f} s building the candidate list, "
                     f"{max(el - diag['build_s'], 0):.1f} s searching and verifying")
    if lines:
        st.markdown("\n".join(f"- {x}" for x in lines))
    for w in xml_warnings:
        st.warning(w)
    if not rep:
        st.caption("Detailed diagnosis was not run for this result.")
        return
    req = rep.get('required') or []
    if req:
        st.markdown("**What each rule needs**")
        required_table(req)
    suggestion_button(req, key=f"{key}_apply")
    closest_view(rep.get('closest'))
    with st.expander("Feasibility map and rule-by-rule test", expanded=False):
        feasibility_map_chart(rep['fmap'], key=f"{key}_map")
        relax_table(rep.get('relax'))
