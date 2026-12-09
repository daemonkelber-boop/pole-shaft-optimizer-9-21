import streamlit as st
import tempfile, os, hashlib, traceback, math
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

st.set_page_config(page_title="Pole Shaft Optimizer", layout="wide")
import style_b
style_b.apply("Pole Shaft Optimizer", "ASCE 48-19 · 12-sided tapered polygonal steel poles")
SB = style_b.tokens()          # Style B colours for the active light / dark mode

# ── SIDEBAR: upload + analysis settings ────────────────────────────────────
with st.sidebar:
    st.header("Upload XML")
    uploaded = st.file_uploader("PLS-POLE XML export", type=["xml"])
    if uploaded:
        st.success(f"Loaded: {uploaded.name}")
    else:
        st.info("Upload a file to begin.")

    st.header("Analysis settings")
    br_label = st.radio("Inside bend radius", ["4.5t (matches PLS-POLE)", "4.0t (ASCE 48-19 cap)"],
                        index=0, help="Used for flat width w and w/t -> local buckling Fa.")
    BR = 4.5 if br_label.startswith("4.5") else 4.0
    SHEAR = st.radio("Shear for stress check", ["resultant", "transverse_only"], index=0,
                     help="Shear direction used at the perimeter points. Identical on "
                          "tangent structures with no longitudinal load.")
    LAP = st.radio("Slip-joint lap stiffness (deflection)", ["midpoint", "outer", "inner", "sum"], index=0,
                   help="midpoint (default) = female tube above the lap mid-point, male below; "
                        "conservative by +0.1% to +0.6% mean on tip deflection vs PLS-POLE "
                        "(003, 014, 015). outer = female only (+0.4% to +1.9%); "
                        "inner = male only (slightly unconservative); sum = both walls (too stiff).")

    st.caption("Light / dark mode: top-right menu ⋮ → Settings → Theme.")

# ── Cached helpers ─────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def save_xml(data: bytes) -> str:
    h = hashlib.md5(data).hexdigest()
    path = os.path.join(tempfile.gettempdir(), f"pls_{h}.xml")
    if not os.path.exists(path):
        with open(path, "wb") as f:
            f.write(data)
    return path

@st.cache_resource(show_spinner=False)
def load_parsed(path):
    from pls_pole_xml_parser import parse_pls_pole_xml
    return parse_pls_pole_xml(path)

@st.cache_resource(show_spinner=False)
def load_baseline(path):
    from loads import Baseline
    return Baseline.from_xml(path)

def xml_lap_gap(tubes) -> float:
    """PLS-POLE 'Lap Gap or Butt Offset' (in) — the gap on ONE side between
    the male outside face and the female inside face. The diameter step at a
    slip joint is 2 x t_female + 2 x gap. PLS rounds the export to 3 dp
    (0.063), so a value within 0.002 of 1/16 in is taken as 0.0625."""
    from pls_pole_xml_parser import get_field as gf
    vals = [gf(t, 'lap_gap_or_butt_offset') or 0.0 for t in tubes
            if (gf(t, 'lap_length') or 0.0) > 0]
    if not vals:
        return 0.0625
    g = max(set(vals), key=vals.count)
    return 0.0625 if abs(g - 0.0625) < 0.002 else g


def build_spec(p):
    from pls_pole_xml_parser import get_field as gf, get_single_table as gst
    from geometry import PoleSpec, Segment
    prop  = gst(p, 'steel_pole_properties')[0]
    tubes = gst(p, 'steel_tubes_properties')
    conn  = gst(p, 'steel_pole_connectivity')
    is_bp = str(prop.get('base_plate', '')).lower() == 'yes'
    emb = 0.0
    if not is_bp and conn:
        emb = gf(conn[0], 'embed_override') or gf(prop, 'default_embedded_length') or 0.0
    segs = []
    for i, t in enumerate(tubes):
        lap = gf(t, 'lap_length') or 0.0
        # BASELINE ONLY: reproduce the XML exactly. Where the joint above
        # this tube is a flange and PLS-POLE steps the diameter (017: +0.50,
        # 001: +0.38 in -- both = 2 x (t_lower - t_upper)), take the XML top
        # diameter. Candidates do NOT use this: make_spec() keeps flange
        # joints at constant diameter (user rule).
        top_ov = None
        if i > 0 and (gf(tubes[i - 1], 'lap_length') or 0.0) == 0:
            d_up = gf(tubes[i - 1], 'tube_bot_diameter')
            d_me = gf(t, 'tube_top_diameter')
            if d_up is not None and d_me is not None and abs(d_me - d_up) > 0.005:
                top_ov = d_me
        segs.append(Segment(length=gf(t, 'length'), thickness=gf(t, 'thickness'),
                            fy=gf(t, 'yield_stress') or 65.0,
                            joint_type='slip' if lap > 0 else 'flange',
                            lap_override=lap if lap > 0 else None,
                            top_diameter_override=top_ov))
    return PoleSpec(label=prop.get('steel_pole_property_label', ''),
                    tip_diameter=gf(prop, 'tip_diameter'),
                    taper=gf(tubes[0], 'calculated_taper'),
                    segments=segs, embedment=emb,
                    slip_clearance=2.0 * xml_lap_gap(tubes))

@st.cache_resource(show_spinner=False)
def run_candidate(path, br, shear, lap):
    from strength import evaluate_candidate
    p = load_parsed(path)
    return evaluate_candidate(build_spec(p), load_baseline(path),
                              bend_radius_factor=br, shear_mode=shear,
                              lap_stiffness=lap, spacing=1.0)

#: rows kept in the live "All candidates" table (the newest ones); the full
#: log is shown after the run
LIVE_LOG_ROWS = 20000
LOG_COLS = {
    "#": st.column_config.NumberColumn("#", format="%d", width="small"),
    "Top D (in)": st.column_config.NumberColumn(format="%.2f"),
    "Bot D (in)": st.column_config.NumberColumn(format="%.2f"),
    "Taper (in/ft)": st.column_config.NumberColumn(format="%.4f"),
    "Weight (lb)": st.column_config.NumberColumn(format="localized"),
    "vs baseline (lb)": st.column_config.NumberColumn(format="%+.0f",
        help="Candidate weight minus the seed XML shaft weight (base plate removed)"),
    "vs baseline (%)": st.column_config.NumberColumn(format="%+.2f"),
    "vs best so far (lb)": st.column_config.NumberColumn(format="%+.0f",
        help="Passing candidates only: weight minus the lightest screened pass found before it"),
    "Strength %": st.column_config.NumberColumn(format="%.1f"),
    "Defl %": st.column_config.NumberColumn(format="%.1f"),
    "Result": st.column_config.TextColumn(help="Pass / Fail = analysed (screening cases, or all "
        "cases for a Full check). Rejected = failed a pre-check (taper, w/t, tube length, "
        "thickness order, base plate) and was never analysed."),
    "Best": st.column_config.TextColumn("★", width="small",
        help="★ = new lightest screened passing design at the time it was tried"),
}
_RES_ICON = {"Pass": "✅ Pass", "Fail": "❌ Fail", "Rejected": "⛔ Rejected"}


def cand_log_df(rows, w_base):
    """Optimizer log rows -> display frame with weight differences vs baseline."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    w = pd.to_numeric(df["Weight (lb)"], errors="coerce")
    df["Weight (lb)"] = w.round(0)
    df.insert(df.columns.get_loc("Weight (lb)") + 1, "vs baseline (lb)", (w - w_base).round(0))
    df.insert(df.columns.get_loc("vs baseline (lb)") + 1, "vs baseline (%)",
              ((w / w_base - 1.0) * 100.0).round(2))
    df["Result"] = df["Result"].map(_RES_ICON).fillna(df["Result"])
    first = ["#", "Result", "Best", "Weight (lb)", "vs baseline (lb)", "vs baseline (%)",
             "vs best so far (lb)", "Top D (in)", "Bot D (in)", "Taper (in/ft)", "Tubes",
             "Tube lengths (ft)", "Thickness (in)", "Strength %", "Defl %",
             "Tube usage % (top to bottom)", "Governs / reason"]
    cols = [c for c in first if c in df.columns] + [c for c in df.columns if c not in first]
    return df[cols]


def log_counts(rows) -> str:
    n_p = sum(1 for r in rows if r["Result"] == "Pass")
    n_f = sum(1 for r in rows if r["Result"] == "Fail")
    n_r = sum(1 for r in rows if r["Result"] == "Rejected")
    return f"{len(rows):,} candidates tried · ✅ {n_p:,} pass · ❌ {n_f:,} fail · ⛔ {n_r:,} rejected before analysis"


# ── Optimizer runs: background worker + tracer (run_tracker.py) ───────────
import run_tracker as RT


def _session_id():
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        c_ = get_script_run_ctx()
        return c_.session_id if c_ else None
    except Exception:
        return None


@st.fragment(run_every=3.0)
def live_run_panel(run_id):
    """Live view of a background run. Only this fragment refreshes (every
    3 s); the run itself does not depend on the page being open."""
    import time as _t
    run = RT.get(run_id)
    if run is None:
        st.warning("This run is no longer in the server's memory -- the server process restarted. "
                   "Its last heartbeat is in **Run tracker & error log** below.")
        return
    RT.note_session(run, _session_id())
    if not run.alive:
        st.rerun()                    # finished: full rerun shows the results
        return
    o = run.opt
    w_base = run.meta.get("w_base") or 0.0
    tl = run.meta.get("time_limit_s") or 0.0
    el = _t.time() - run.started
    st.progress(min(max(run.frac, 0.0), 1.0), text=run.msg or run.phase)
    c = st.columns(5)
    c[0].metric("Phase", run.phase)
    c[1].metric("Elapsed", f"{el / 60:.1f} / {tl / 60:.0f} min")
    c[2].metric("Evaluations", f"{getattr(o, 'n_evals', 0):,}")
    c[3].metric("Passing designs found", f"{len(getattr(o, 'found', {}) or {}):,}")
    bw = getattr(o, "best_weight", float("inf")) if o is not None else float("inf")
    if bw < float("inf") and w_base:
        d = bw - w_base
        c[4].metric("Best weight (screened, not yet verified)", f"{bw:,.0f} lb",
                    f"{d:+,.0f} lb ({d / w_base * 100:+.1f}%) vs baseline", delta_color="inverse")
    else:
        c[4].metric("Best weight (screened)", "—")
    snap = run.snapshot()
    idle = snap["since_progress_s"]
    st.caption(f"Run **{run.id}** runs in the background on the server: you can switch windows, "
               "use other tabs or reload the page and it keeps going (re-open this page or "
               f"re-upload the same XML to see it again). Memory {snap.get('rss_mb', '—')} MB "
               f"(peak {snap.get('peak_rss_mb') or '—'}) · last progress {idle:.0f} s ago.")
    if idle >= RT.STALL_S:
        st.warning(f"No progress for {idle:.0f} s. The worker's current position is being "
                   "logged; see Run tracker & error log.")
    dg = getattr(o, "diag", None) if o is not None else None
    if dg and dg.get("pairs_built"):
        import diagnostics as _Dl
        try:                                 # the worker updates these counters live
            _snap = {k: (dict(v) if isinstance(v, dict) else v) for k, v in dict(dg).items()}
            st.caption("Pre-screen so far: " + " · ".join(_Dl.summary_lines(_snap)))
        except RuntimeError:
            pass
    if st.button("■ Stop run (keep the designs found so far)", key=f"stop_{run.id}"):
        RT.stop(run.id)
        st.toast("Stop requested -- ranking the designs found so far")
    if run.meta.get("log_on") and o is not None:
        rows = list(o.log)
        st.markdown("**Candidates as they are tried** — refreshes every 3 s. Click a column header "
                    "to sort.")
        st.caption(log_counts(rows) + (
            f" · table shows the newest {LIVE_LOG_ROWS:,}" if len(rows) > LIVE_LOG_ROWS else ""))
        lt_all, lt_pass = st.tabs(["All candidates (in order tried)", "Passing — lightest first"])
        with lt_all:
            st.dataframe(cand_log_df(rows[-LIVE_LOG_ROWS:], w_base), height=460, hide_index=True,
                         width="stretch", column_config=LOG_COLS)
        with lt_pass:
            dp = cand_log_df([r for r in rows if r["Result"] == "Pass"], w_base)
            if not dp.empty:
                dp = dp.sort_values(["Weight (lb)", "#"]).head(2000)
            st.dataframe(dp, height=460, hide_index=True, width="stretch", column_config=LOG_COLS)


_STATUS_ICON = {"running": "⏳ running", "starting": "⏳ starting", "done": "✅ done",
                "stopped": "■ stopped", "error": "❌ error", "orphaned": "💀 orphaned"}


def run_tracker_panel():
    """Every optimizer run (this server process and earlier ones): status,
    trace, memory, where it stopped, error log, downloads."""
    hist = RT.history()
    bad = [h for h in hist[:5] if h.get("status") in ("error", "orphaned")]
    with st.expander("🛰 Run tracker & error log", expanded=bool(bad)):
        pi = RT.process_info()
        st.caption(f"Server process {pi['pid']} up {pi['uptime_min']:.0f} min (since {pi['started']}) · "
                   f"memory {pi.get('rss_mb', '—')} MB · free on host {pi.get('sys_avail_mb', '—')} MB. "
                   "A short uptime with an 'orphaned' run below means the server restarted during "
                   "that run (usually out of memory, a redeploy, or app sleep).")
        if not hist:
            st.info("No optimizer runs yet on this server.")
            return
        st.button("↻ Refresh", key="rt_refresh")
        cols = ["id", "status", "file_name", "started", "phase", "elapsed_s", "n_evals", "n_found",
                "log_rows", "best_weight", "rss_mb", "peak_rss_mb", "since_progress_s", "error"]
        df = pd.DataFrame([{k: h.get(k) for k in cols} for h in hist])
        df["status"] = df["status"].map(lambda v: _STATUS_ICON.get(v, v))
        df["elapsed_s"] = (pd.to_numeric(df["elapsed_s"], errors="coerce") / 60).round(1)
        df = df.rename(columns={"elapsed_s": "elapsed (min)", "n_evals": "evals", "n_found": "passing",
                                "log_rows": "log rows", "best_weight": "best (lb)",
                                "rss_mb": "RSS (MB)", "peak_rss_mb": "peak RSS (MB)",
                                "since_progress_s": "s since progress"})
        st.dataframe(df, hide_index=True, width="stretch", height=min(38 * (len(df) + 1), 300))

        ids = [h["id"] for h in hist]
        by_id = {h["id"]: h for h in hist}
        sel = st.selectbox("Inspect run", ids, key="rt_sel",
                           format_func=lambda i: f"{i} · {_STATUS_ICON.get(by_id[i].get('status'), '')} · "
                                                 f"{by_id[i].get('file_name') or ''}")
        h = by_id[sel]
        if h.get("error"):
            st.error(h["error"])
        err = RT.file_bytes(sel, "error.log")
        if err:
            st.markdown("**Error log**")
            st.code(err.decode("utf-8", "replace")[-10000:])
        tr = RT.read_trace(sel, last=2000)
        if tr:
            last = next((e for e in reversed(tr) if e.get("where")), None)
            if last:
                st.markdown(f"**Last known position** ({last.get('t')}, {last.get('elapsed_s', 0) / 60:.1f} min, "
                            f"{last.get('phase')}): `{last['where']}`")
            hb = [e for e in tr if e.get("event") == "heartbeat" and e.get("rss_mb") is not None]
            if len(hb) >= 2:
                st.markdown("**Memory (RSS, MB) over the run**")
                st.line_chart(pd.DataFrame({"min": [e["elapsed_s"] / 60 for e in hb],
                                            "RSS (MB)": [e["rss_mb"] for e in hb]}).set_index("min"),
                              height=180)
            for e in [e for e in tr if e.get("event") == "stall"][-3:]:
                with st.expander(f"Stall at {e.get('t')} — {e.get('idle_s')} s without progress: worker stack"):
                    st.code("".join(e.get("stack") or []))
            quiet = st.checkbox("Hide progress / heartbeat events", value=True, key="rt_quiet")
            ev = [e for e in tr if not (quiet and e.get("event") in ("progress", "heartbeat"))]
            show = ["t", "elapsed_s", "event", "phase", "msg", "n_evals", "n_found", "best_weight",
                    "rss_mb", "where", "error", "note", "status", "trunc_reason"]
            tdf = pd.DataFrame([{k: e.get(k) for k in show} for e in ev[-500:]])
            tdf = tdf.dropna(axis=1, how="all")
            st.markdown("**Trace events** (newest last)")
            st.dataframe(tdf, hide_index=True, width="stretch", height=300)
        d = st.columns(4)
        for i_, (nm, mime) in enumerate((("trace.jsonl", "application/json"), ("status.json", "application/json"),
                                         ("error.log", "text/plain"))):
            b = RT.file_bytes(sel, nm)
            if b:
                d[i_].download_button(f"⬇ {nm}", b, file_name=f"{sel}_{nm}", mime=mime, key=f"rt_dl_{nm}")
        r_ = RT.get(sel)
        if r_ is not None and r_.opt is not None and getattr(r_.opt, "log", None):
            csv = pd.DataFrame(list(r_.opt.log)).to_csv(index=False).encode()
            d[3].download_button("⬇ candidate log (CSV)", csv, file_name=f"{sel}_candidates.csv",
                                 mime="text/csv", key="rt_dl_cand")
        fl = RT.faults_log()
        if fl and "Thread" in fl:
            with st.expander("Server crash / shutdown stack dumps (faults.log)"):
                st.code(fl)


def show_error(e):
    st.error(f"Error: {e}")
    st.code(traceback.format_exc())

def gov_index(cases, name):
    return cases.index(name) if name in cases else 0

tmp_path = save_xml(uploaded.getvalue()) if uploaded else None


# ── Pole diagram helper ────────────────────────────────────────────────────
def _draw_pole_diagram(spec, base, SB, clamp_names=None, keepout=None, arms=None):
    """Return a matplotlib figure replicating the PLS-POLE elevation view.
    clamp_names: {XML joint label: display name}, e.g. {'P:C1': 'C1'}.
    keepout: list of keepout.Result -- bracket/vang bands and clashes."""
    clamp_names = clamp_names or {}
    keepout = keepout or []
    arms = arms or []
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    lay = spec.layout()
    gl_rd = spec.groundline_rel
    agl   = spec.agl_height

    WX = 1.6  # width exaggeration (matches PLS-POLE standard view)

    # ---- coordinate helpers ------------------------------------------------
    def y(rd):
        """Height AGL for a rel_dist (0 at GL, + is up)."""
        return gl_rd - rd

    def face_half(y_agl):
        """Half the exaggerated flat-to-flat width at a given AGL height (ft)."""
        rd = gl_rd - y_agl
        rd = max(0.0, min(rd, spec.total_length))
        return spec.diameter_at(rd) / 24.0 * WX

    # ---- 12-sided polygon edge projections ---------------------------------
    # Circumradius factor relative to D_ff/2 = 1.0
    R12 = 1.0 / (2.0 * np.cos(np.radians(15.0)))
    # Four visible column lines per half (right side), normalised to D_ff/2
    v_factors = sorted([
        R12 * np.sin(np.radians(15)),   # ≈ 0.268
        R12 * np.sin(np.radians(45)),   # ≈ 0.732
        R12 * np.sin(np.radians(75)),   # ≈ 0.998
        R12,                             # ≈ 1.035  (vertex = outermost)
    ])

    # ---- attachment points (sorted tip → base) -----------------------------
    attach_pts = sorted(base.attach.values(), key=lambda ap: ap.s_pole)
    # Filter to above-ground attachments only
    attach_pts = [ap for ap in attach_pts if ap.s_pole <= gl_rd + 0.01]

    # ---- figure geometry ---------------------------------------------------
    # arms point to +Y (right), as in PLS-POLE's transverse view; the blue
    # dimension chains sit beyond the longest arm
    max_arm = max((ap.extra_horz for ap in attach_pts), default=0.0)
    for a in arms:
        for pt in a.points:
            rd_ = max(0.0, min(gl_rd - pt.agl, spec.total_length))
            max_arm = max(max_arm, pt.h - spec.diameter_at(rd_) / 24.0)
    x_pole_half_base = spec.base_diameter / 24.0 * WX
    arm_pad    = 3.0 if max_arm > 0 else 0.0
    right_pad  = 18.0
    x_left  = -(x_pole_half_base + 16.0)
    x_right =   x_pole_half_base + max_arm + arm_pad + right_pad

    y_top = agl + 2.5
    y_bot = -spec.embedment - 1.5

    span_x = x_right - x_left
    span_y = y_top - y_bot
    fig_w = min(18, max(12, span_x * 0.40))
    fig_h = min(22, max(14, span_y * 0.30))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(x_left, x_right)
    ax.set_ylim(y_bot, y_top)
    ax.set_aspect('equal')
    ax.axis('off')
    fig.patch.set_facecolor(SB.get('bg', '#FFFFFF'))

    # ---- colours -----------------------------------------------------------
    C_POLE  = '#8B2500'   # dark red  – pole frame
    C_DIM   = '#1565C0'   # blue      – right-side dimension chain
    C_CHAIN = '#C62828'   # red       – left attachment chain
    C_LAP   = '#FFE082'   # amber     – lap fill
    C_ARM   = '#546E7A'   # blue-grey – arms
    C_DOT   = '#1565C0'   # blue      – wire attachment dot

    lw_outer = 1.5
    lw_inner = 0.8

    # ========================================================================
    # 1. POLE WIREFRAME
    # ========================================================================
    for tb in lay:
        y_t = y(tb['start'])
        y_b = y(tb['end'])
        n   = max(4, int(abs(y_t - y_b) * 6))
        y_ln = np.linspace(y_t, y_b, n)
        rds  = gl_rd - y_ln
        for side in (-1.0, 1.0):
            for k, vf in enumerate(v_factors):
                D_vals = np.array([spec.diameter_at(float(r)) for r in rds])
                x_vals = side * vf * D_vals / 24.0 * WX
                lw = lw_outer if k == len(v_factors) - 1 else lw_inner
                ax.plot(x_vals, y_ln, color=C_POLE, linewidth=lw, alpha=0.9,
                        solid_capstyle='butt', zorder=3)

    # ========================================================================
    # 2. SLIP-LAP SHADED BANDS
    # ========================================================================
    for tb in lay:
        if tb['lap'] <= 0:
            continue
        y_lap_t = y(tb['end'] - tb['lap'])
        y_lap_b = y(tb['end'])
        n_b = 60
        y_band = np.linspace(y_lap_b, y_lap_t, n_b)
        x_r = np.array([face_half(yi) for yi in y_band])
        ax.fill_betweenx(y_band, -x_r, x_r, color=C_LAP, alpha=0.65, zorder=2)
        # dashed boundary lines
        for yi in (y_lap_t, y_lap_b):
            xf = face_half(yi) * 1.55
            ax.plot([-xf, xf], [yi, yi], color=C_DIM, lw=0.9,
                    linestyle='--', alpha=0.7, zorder=4)

    # ---- 2b. bracket / vang bands and clearance clashes ---------------------
    bad_joints = set().union(*[r.bad_joints for r in keepout]) if keepout else set()
    sj_no = 0
    for tb in lay:
        if tb['lap'] <= 0 or tb is lay[-1]:
            continue
        sj_no += 1
        if sj_no in bad_joints:
            y_lap_t = y(tb['end'] - tb['lap']); y_lap_b = y(tb['end'])
            xf = max(face_half(y_lap_t), face_half(y_lap_b)) * 1.25
            ax.add_patch(mpatches.Rectangle((-xf, y_lap_b), 2 * xf, y_lap_t - y_lap_b,
                         fill=False, edgecolor='#D50000', lw=2.0, zorder=7))
    # clearance zones: band + clearance above / below = no slip joint here
    for r in keepout:
        s = r.station
        if not s.checked or s.zone_bot - s.zone_top < 0.01:
            continue
        zt = max(s.zone_top, 0.0); zb = min(s.zone_bot, spec.total_length)
        y_zt, y_zb = y(zt), y(zb)
        xz = max(face_half(y_zt), face_half(y_zb)) * 1.45
        zc = '#D50000' if r.ok is False else '#1565C0'
        ax.add_patch(mpatches.Rectangle((-xz, y_zb), 2 * xz, y_zt - y_zb, facecolor=zc,
                     alpha=0.12, edgecolor=zc, lw=0.9, linestyle='--', hatch='///', zorder=1))
        _zl = (f'{s.label}\nno joint {zt:.2f}–{zb:.2f}' if getattr(s, 'span', None)
               else f'{s.label} clear zone\n{zt:.2f}–{zb:.2f}')
        ax.text(-xz - 0.3, (y_zt + y_zb) / 2 - 1.6, _zl, fontsize=6.5, ha='right', va='top', color=zc)
    for r in keepout:
        s = r.station
        if (not s.checked and s.source == 'XML') or getattr(s, 'span', None):
            continue                       # same-shaft span: drawn as a zone only
        y_pt = y(s.from_top)
        y_bt, y_bb = y(s.band_top), y(s.band_bot)
        xf = face_half(y_pt)
        col = '#D50000' if r.ok is False else '#546E7A'
        if y_bt - y_bb > 0.01:
            ax.add_patch(mpatches.Rectangle((-xf - 1.2, y_bb), 1.2, y_bt - y_bb,
                         facecolor=col, alpha=0.35, edgecolor=col, lw=1.0, zorder=6))
        if s.source == 'user':
            ax.plot(-xf, y_pt, 's', color=col, ms=5, zorder=6)
            ax.text(-xf - 1.4, y_pt, s.label, fontsize=8, ha='right', va='center',
                    color=col, fontweight='bold')
        if r.ok is False:
            ax.text(-xf - 1.4, y_pt - 1.2, r.reason,
                    fontsize=7.5, ha='right', va='top', color='#D50000')

    # ========================================================================
    # 3. GROUND LINE
    # ========================================================================
    gl_w = x_pole_half_base * 2.2
    ax.plot([-gl_w, gl_w], [0, 0], color='#212121', linewidth=2.0, zorder=5)
    ax.text(x_left * 0.15, -0.4, 'GL', fontsize=8, ha='right', va='top',
            color='#212121')

    # ========================================================================
    # 4. ARMS
    # ========================================================================
    # arms from the XML geometry (brackets + davits), drawn to the right (+Y);
    # horizontal distances are true ft measured out from the drawn face
    for a in arms:
        if not a.points:
            continue
        xs_, ys_ = [], []
        for pt in a.points:
            yi = pt.agl
            rd_ = gl_rd - yi
            face_true = spec.diameter_at(max(0.0, min(rd_, spec.total_length))) / 24.0
            xs_.append(face_half(yi) + (pt.h - face_true))
            ys_.append(yi)
        ax.plot(xs_, ys_, color=C_POLE if a.is_bracket else C_ARM,
                lw=3.0 if a.is_bracket else 1.8, solid_capstyle='butt', zorder=5)
        if not a.is_bracket:
            ax.text((xs_[0] + xs_[-1]) / 2, max(ys_) + 0.6, f'{a.attach} arm {a.length:.2f}',
                    fontsize=7.5, ha='center', va='bottom', color=C_ARM)
            for v, pt in a.vangs:
                i_ = a.points.index(pt)
                ax.plot(xs_[i_], ys_[i_] - 0.3, 'o', color=C_DOT, ms=4, zorder=6)
                ax.text(xs_[i_], ys_[i_] - 0.9, v, fontsize=6.5, ha='center', va='top', color=C_DOT)
    arm_roots = {a.attach for a in arms}

    for ap in attach_pts:
        yi = y(ap.s_pole)
        xf = face_half(yi)
        arm_len = ap.extra_horz
        if arms and arm_len > 0:
            continue                       # drawn from the arm geometry above
        if arm_len <= 0:
            # clamp on the pole face (no arm): mark + label on the left face
            ax.plot(-xf, yi, 's', color=C_CHAIN, ms=5, zorder=6)
            ax.text(-xf - 0.6, yi, clamp_names.get(ap.label, ap.label.split(':', 1)[-1]),
                    fontsize=8, ha='right', va='center', color=C_CHAIN, fontweight='bold')
            continue
        x_wire = xf + arm_len      # arms extend right (+Y)
        # bracket on pole face
        bh = 0.35
        ax.plot([xf, xf], [yi - bh, yi + bh], color=C_POLE, lw=2.5, zorder=5)
        # arm line (tapered hint: 3 sub-lines)
        for dx in (0.0, 0.15, -0.15):
            ax.plot([xf, x_wire], [yi + dx * 0.5, yi + dx * 0.5],
                    color=C_ARM, lw=0.9, alpha=0.8, zorder=4)
        # wire attachment dot
        ax.plot(x_wire, yi, 'o', color=C_DOT, ms=5, zorder=6)
        # label: arm length (above arm midpoint)
        ax.text((x_wire + xf) / 2, yi + 0.6, f'{arm_len:.2f}',
                fontsize=7.5, ha='center', va='bottom', color=C_ARM)
        # label: attachment name (right of dot)
        ax.text(x_wire + 0.4, yi, ap.label, fontsize=8,
                ha='left', va='center', color=C_CHAIN,
                fontweight='bold')

    # ========================================================================
    # 5. LEFT ATTACHMENT CHAIN  (red, from tip downward)
    # ========================================================================
    chain_x = x_left + 4.0
    # vertical spine
    ax.plot([chain_x, chain_x], [0.0, agl], color=C_CHAIN, lw=1.0, zorder=4)
    # tip mark
    ax.plot(chain_x, agl, 's', color=C_CHAIN, ms=4, zorder=5)

    prev_y_c = agl
    prev_rd  = 0.0
    for ap in attach_pts:
        yi = y(ap.s_pole)
        # x-mark
        dm = 0.28
        ax.plot([chain_x - dm, chain_x + dm], [yi + dm, yi - dm],
                color=C_CHAIN, lw=1.5, zorder=5)
        ax.plot([chain_x - dm, chain_x + dm], [yi - dm, yi + dm],
                color=C_CHAIN, lw=1.5, zorder=5)
        # connector line from chain to pole-face label
        ax.annotate('', xy=(-face_half(yi) * 0.9, yi),
                    xytext=(chain_x + 0.3, yi),
                    arrowprops=dict(arrowstyle='-', color=C_CHAIN,
                                   lw=0.6, linestyle='dotted'))
        # gap dimension (skip the zero gap of a tip attachment)
        gap = ap.s_pole - prev_rd
        mid = (yi + prev_y_c) / 2
        if gap > 0.01:
            ax.text(chain_x - 1.3, mid, f'{gap:.2f}',
                    fontsize=8, ha='right', va='center', color=C_CHAIN)
        prev_y_c = yi
        prev_rd  = ap.s_pole

    # gap from last attachment to GL
    if attach_pts:
        last_ap = attach_pts[-1]
        gap_gl  = gl_rd - last_ap.s_pole
        mid_gl  = y(last_ap.s_pole) / 2.0
        ax.text(chain_x - 1.3, mid_gl, f'{gap_gl:.2f}',
                fontsize=8, ha='right', va='center', color=C_CHAIN)
    # GL mark on chain
    ax.plot(chain_x, 0, 's', color=C_CHAIN, ms=4, zorder=5)

    # ========================================================================
    # 6. RIGHT DIMENSION CHAIN  (blue: inner clear-spans + laps + overall)
    # ========================================================================
    # Column x positions
    x_c1 = x_pole_half_base + max_arm + arm_pad + 2.5   # inner clear-spans + laps
    x_c2 = x_c1 + 5.5               # tube fabricated lengths
    x_c3 = x_c2 + 5.0               # overall

    def _dim_arrow(ax, x, y0, y1, color, lw=0.9):
        ax.annotate('', xy=(x, y1), xytext=(x, y0),
                    arrowprops=dict(arrowstyle='<->', color=color, lw=lw,
                                   mutation_scale=8))

    # ---- inner column: clear spans and laps --------------------------------
    # Boundaries: tip, clear spans between laps, laps, GL
    boundaries = [agl]   # start at tip
    for tb in lay:
        if tb['lap'] > 0:
            boundaries.append(y(tb['end'] - tb['lap']))  # lap top
            boundaries.append(y(tb['end']))               # lap bottom
    boundaries.append(0.0)   # GL
    boundaries.sort(reverse=True)   # top → bottom

    for i in range(len(boundaries) - 1):
        y1 = boundaries[i]
        y0 = boundaries[i + 1]
        if abs(y1 - y0) < 0.05:
            continue
        span = y1 - y0
        _dim_arrow(ax, x_c1, y0, y1, C_DIM)
        # lap or clear?
        is_lap = any(
            abs(y(tb['end'] - tb['lap']) - y1) < 0.05 and
            abs(y(tb['end']) - y0) < 0.05
            for tb in lay if tb['lap'] > 0
        )
        txt = f'lap {span:.2f}' if is_lap else f'{span:.2f}'
        fc  = '#E65100' if is_lap else C_DIM
        ax.text(x_c1 + 0.6, (y0 + y1) / 2, txt,
                fontsize=7.5, ha='left', va='center', color=fc)

    # ---- middle column: per-tube fabricated lengths ------------------------
    for tb in lay:
        y_t = y(tb['start'])
        y_b = y(tb['end'])
        # clamp to above-ground
        if y_t < 0 and y_b < 0:
            continue
        y_t_vis = min(y_t, agl)
        y_b_vis = max(y_b, -spec.embedment)
        _dim_arrow(ax, x_c2, y_b_vis, y_t_vis, C_DIM, lw=0.9)
        ax.text(x_c2 + 0.6, (y_t_vis + y_b_vis) / 2,
                f'tube {tb["tube_no"]} · {tb["length"]:.2f}',
                fontsize=7.5, ha='left', va='center', color=C_DIM, rotation=90,
                rotation_mode='anchor')

    # ---- outer column: overall AGL height ----------------------------------
    _dim_arrow(ax, x_c3, 0.0, agl, C_DIM, lw=1.1)
    ax.text(x_c3 + 0.7, agl / 2, f'{agl:.2f}',
            fontsize=8, ha='left', va='center', color=C_DIM, rotation=90,
            rotation_mode='anchor')

    # ========================================================================
    # 7. LABELS: tip, base, tube thicknesses
    # ========================================================================
    # Tip diameter
    tip_xf = face_half(agl)
    ax.text(0, agl + 0.8, f'tip {spec.tip_diameter:.2f} in',
            fontsize=8, ha='center', va='bottom', color='#212121')

    # Base diameter + embedment
    base_note = 'no embedment' if spec.embedment == 0 else f'{spec.embedment:.2f} ft embed'
    ax.text(0, y_bot + 0.2,
            f'base {spec.base_diameter:.2f} in · {base_note}',
            fontsize=8, ha='center', va='bottom', color='#212121')

    # Wall thickness labels (one per tube, right side just outside pole)
    for tb in lay:
        y_mid = (y(tb['start']) + y(tb['end'])) / 2.0
        y_mid = max(0.1, min(y_mid, agl - 0.1))
        xf = face_half(y_mid) * 1.12
        ax.text(xf + 0.25, y_mid, f't {tb["thickness"]:.3f}',
                fontsize=7.5, ha='left', va='center', color='#424242')

    # ========================================================================
    # 8. LEGEND
    # ========================================================================
    leg_y = y_bot + 0.6
    patches = [
        mpatches.Patch(facecolor=C_CHAIN, label='attachment chain from top (ft)'),
        mpatches.Patch(facecolor=C_DIM,   label='sections, laps and overall (ft)'),
        mpatches.Patch(facecolor=C_LAP,   label='slip lap'),
        mpatches.Patch(facecolor=C_DOT,   label='wire attachment', linestyle='none'),
    ]
    if any(r.station.checked for r in keepout):
        patches.append(mpatches.Patch(facecolor='#1565C0', alpha=0.25, hatch='///',
                                      label='clear zone (no slip joint)'))
    # ---- axis triad (PLS-POLE convention): Z up, +Y transverse (right),
    #      +X longitudinal toward the viewer
    tax = fig.add_axes([0.015, 0.035, 0.075, 0.075 * fig.get_figwidth() / fig.get_figheight()])
    tax.set_xlim(-0.35, 1.6); tax.set_ylim(-0.45, 1.25); tax.axis('off')
    tax.add_patch(mpatches.Rectangle((-0.3, -0.4), 1.85, 1.6, fill=False, ec='#212121', lw=0.8))
    tax.annotate('', xy=(0, 1.0), xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color='#212121', lw=1.0))
    tax.annotate('', xy=(1.0, 0), xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color='#212121', lw=1.0))
    tax.plot(0, 0, 'o', mfc='none', mec='#212121', ms=7, mew=0.9)
    tax.plot(0, 0, '.', color='#212121', ms=3)
    tax.text(0.08, 1.02, 'Z', fontsize=8, fontweight='bold', va='center')
    tax.text(1.05, 0.0, 'Y', fontsize=8, fontweight='bold', va='center')
    tax.text(1.05, -0.22, 'trans', fontsize=6, va='center', color='#455A64')
    tax.text(0.12, -0.25, 'X long', fontsize=6, va='center', color='#455A64')

    ax.legend(handles=patches, loc='lower center', bbox_to_anchor=(0.5, -0.04),
              ncol=len(patches), fontsize=7, framealpha=0.4, edgecolor='none')

    plt.tight_layout(pad=0.5)
    return fig


@st.fragment
def _view3d(L, res, fkey):
    """3D pole with stepped focus / zoom / view controls. A fragment, so
    changing the view re-draws only this chart. Wheel zoom is off (Plotly's
    wheel step is fixed and too coarse); drag rotates as a turntable."""
    from pole_3d import build_figure
    st.markdown("**3D model** (true scale)")
    opts = [("Full pole", None)]
    opts += [(f"{a.label} · {a.from_top:.2f} ft from top", a.agl) for a in L.attachments]
    opts += [(f"Slip joint {j.no} · {j.top_from_top:.2f}–{j.bot_from_top:.2f} ft",
              (j.top_agl + j.bot_agl) / 2) for j in L.slip_joints]
    opts += [(f"{r.station.label} clear zone", L.agl_of((r.station.zone_top + r.station.zone_bot) / 2))
             for r in (res or []) if r.station.checked and r.station.zone_bot - r.station.zone_top > 0.01]
    opts += [("Base / ground line", 1.0)]
    c = st.columns([2.2, 1.6, 1.2])
    lab = c[0].selectbox("Focus on", [o[0] for o in opts], key=f"v3_focus_{fkey}")
    zoom = c[1].select_slider("Zoom", options=[1, 1.5, 2, 3, 4, 6, 8, 12], value=1,
                              key=f"v3_zoom_{fkey}",
                              format_func=lambda v: f"{v:g}×")
    view = c[2].selectbox("View", ["Iso", "Transverse", "Longitudinal", "Top"], key=f"v3_view_{fkey}")
    focus = dict(opts)[lab]
    if focus is not None and zoom == 1:
        st.caption("Pick a zoom above 1× to close in on the focus point.")
    st.plotly_chart(build_figure(L, SB, results=res, focus_agl=focus, zoom=float(zoom),
                                 view=view.lower()),
                    width="stretch",
                    config={"displaylogo": False, "scrollZoom": False,
                            "modeBarButtonsToRemove": ["resetCameraLastSave3d"]})
    st.caption("Left-drag = rotate (pole stays upright). Right-drag or the pan tool = move. "
               "Mouse wheel is off: use Focus / Zoom / View. Double-click resets to the "
               "chosen view.")


KO_COLS = ["Item", "from_top", "Bracket / vang", "Height (in)",
           "Clear to joint above (ft)", "Clear to joint below (ft)", "Source"]


def ko_stations(L, path):
    """Checked clearance rows of the Tab 8 table plus the same-shaft group
    (keepout.GROUP span from the members' clear zones), for checks and the
    optimizer. Group members are used with their own heights / clearances."""
    from keepout import stations_from_df, group_station
    sts = stations_from_df(ko_table(L, path))
    calc_h = ac_heights(path)          # arm connection heights, if chosen in Tab 8
    for s_ in sts:
        if s_.label in calc_h:
            s_.height_in = calc_h[s_.label]
            if s_.kind == "None":
                s_.kind = "Bracket"
            s_.source = "arm connection"
    out = [s_ for s_ in sts if s_.checked]
    names = st.session_state.get(f"ko_grp_{os.path.basename(path)}") or []
    g = group_station(" + ".join(names) + " same shaft", [s_ for s_ in sts if s_.label in names])
    if g is not None:
        out.append(g)
    return out, sts


def ko_table(L, path):
    """Bracket / vang clearance table for this XML (canonical: 'from_top' in ft).
    Shared by Tab 8 (edit) and Tab 6 (optimizer). Defaults are all 0."""
    k = f"ko_{os.path.basename(path)}"
    if k not in st.session_state:
        st.session_state[k] = pd.DataFrame([{
            "Item": a.label, "from_top": a.from_top, "Bracket / vang": "None",
            "Height (in)": 0.0, "Clear to joint above (ft)": 0.0,
            "Clear to joint below (ft)": 0.0, "Source": "XML"} for a in L.attachments],
            columns=KO_COLS)
        st.session_state[f"ko_ver_{os.path.basename(path)}"] = 0
    return st.session_state[k]


AC_COLS = ["Item", "Attach", "Arm", "from_top", "Azimuth (deg)", "Bracket type", "Arm AF (in)",
           "Arm flats", "Orientation", "t arm (in)", "t bracket (in)", "Bend", "Vang reduction (in)",
           "t legs (in)", "t face (in)", "Bolt d (in)", "Bolts per vang", "Bolt spacing (in)",
           "Clearance c (in)", "Source"]
AC_HMODES = ["Typed in the table above", "From the arm connection (calculated)"]


def ac_table(L, path, parsed):
    """Arm connection table for this XML (canonical, 'from_top' in ft). One row per
    arm off a pole attachment; bracket type 'None' until the user sets it."""
    from arm_connection import inputs_from_layout
    k = f"ac_{os.path.basename(path)}"
    if k not in st.session_state:
        nan = float("nan")
        st.session_state[k] = pd.DataFrame([{
            "Item": i.label, "Attach": i.label.split(" (")[0], "Arm": i.arm_label,
            "from_top": i.from_top, "Azimuth (deg)": i.azimuth, "Bracket type": "None",
            "Arm AF (in)": i.d_arm_af, "Arm flats": i.arm_flats, "Orientation": "F-F",
            "t arm (in)": i.t_arm or nan, "t bracket (in)": nan, "Bend": "Hot",
            "Vang reduction (in)": 0.0, "t legs (in)": nan, "t face (in)": nan,
            "Bolt d (in)": nan, "Bolts per vang": nan, "Bolt spacing (in)": nan,
            "Clearance c (in)": nan, "Source": "XML"} for i in inputs_from_layout(L, parsed)],
            columns=AC_COLS)
        st.session_state[f"ac_ver_{os.path.basename(path)}"] = 0
    return st.session_state[k]


def ac_inputs(path):
    """ArmConnInput list from the stored table (empty list before Tab 8 builds it).
    Pole clearance c is fixed per bracket type (engineer 2026-12-03): 1.0 in bent, 1.5 in 3-piece."""
    from arm_connection import ArmConnInput
    df = st.session_state.get(f"ac_{os.path.basename(path)}")
    if df is None:
        return []

    def f(v, d=0.0):
        try:
            v = float(v)
            return d if v != v else v
        except (TypeError, ValueError):
            return d
    out = []
    for _, r in df.iterrows():
        bt = str(r["Bracket type"])
        out.append(ArmConnInput(
            label=str(r["Item"]), from_top=f(r["from_top"]), bracket=bt,
            azimuth=f(r["Azimuth (deg)"]), d_arm_af=f(r["Arm AF (in)"]),
            arm_flats=int(f(r["Arm flats"], 8)), orientation=str(r["Orientation"]),
            t_arm=f(r["t arm (in)"]), t_brkt=f(r["t bracket (in)"]), bend=str(r["Bend"]),
            vang_red=f(r["Vang reduction (in)"]), t_legs=f(r["t legs (in)"]),
            t_face=f(r["t face (in)"]),
            clearance=None,
            d_bolt=f(r["Bolt d (in)"]), n_bolts=int(f(r["Bolts per vang"])),
            sp=f(r["Bolt spacing (in)"]), arm_label=str(r["Arm"])))
    return out


def ac_heights(path):
    """{attach label: calculated connection height (in)} when the user chose
    calculated heights for the clearance check; {} otherwise."""
    if st.session_state.get(f"ac_hmode_{os.path.basename(path)}") != AC_HMODES[1]:
        return {}
    from arm_connection import connection_geometry
    df = st.session_state.get(f"ac_{os.path.basename(path)}")
    out = {}
    for i, (_, r) in zip(ac_inputs(path), (df.iterrows() if df is not None else [])):
        g = connection_geometry(i)
        h_ = g.height if g.ok else None
        if h_:
            k_ = str(r["Attach"])
            out[k_] = max(out.get(k_, 0.0), h_)
    return out


tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
    "1 · XML Parser", "2 · Geometry & Weight", "3 · Loads",
    "4 · Strength Check", "5 · Deflection", "6 · Optimizer",
    "7 · Base Plate", "8 · Pole View", "9 · Arm Connections",
])

# Base plate / anchor bolt settings: edited in Tab 7, also used by the
# Tab 6 feasibility screen.
BP_FINISHES = ["Auto (from XML texture)", "Weathering / Corten (46 ksi above 4 in)",
               "Galvanized / standard (42 ksi above 4 in)"]
for _k, _v in dict(bp_tcap=220.0, bp_fc=3.0, bp_proj=12.0, bp_finish=BP_FINISHES[0]).items():
    st.session_state.setdefault(_k, _v)


def xml_texture(p_) -> str:
    """Pole texture from Steel Pole Properties (e.g. 'Galvanized Steel', 'Corten Steel')."""
    for inst in p_['tables'].get('steel_pole_properties', []):
        for r_ in inst['rows']:
            v = r_.get('texture')
            v = v.get('value') if isinstance(v, dict) else v
            if v:
                return str(v).strip()
    return ""


def bp_weathering(p_) -> tuple:
    """(weathering?, how it was decided) for the plate Fy rule."""
    from baseplate import is_weathering_texture
    f_ = st.session_state.get("bp_finish", BP_FINISHES[0])
    tex = xml_texture(p_)
    if f_ == BP_FINISHES[1]:
        return True, "set by user"
    if f_ == BP_FINISHES[2]:
        return False, "set by user"
    w_ = is_weathering_texture(tex)
    return w_, (f"XML texture '{tex}'" if tex else "no texture in the XML -> standard")


def bp_fy_note(p_) -> str:
    w_, how = bp_weathering(p_)
    return (f"Base plate Fy: 50 ksi for t ≤ 4 in; **{46 if w_ else 42} ksi above 4 in** "
            f"({'weathering / Corten' if w_ else 'standard'} finish — {how}).")


def bp_rules_from_state(p_, target=100.0):
    """BasePlateRules from the Tab 7 settings; bolt orientation from the XML."""
    from baseplate import BasePlateRules
    rows_ = [r_ for inst in p_['tables'].get('base_plate', []) for r_ in inst['rows']
             if 'bolt_angle' in r_]
    start = float(rows_[0]['bolt_angle']['value']) if rows_ else 0.0
    S_ = st.session_state
    return BasePlateRules(tension_cap=float(S_.bp_tcap), start_deg=start,
                          fc_ksi=float(S_.bp_fc) or None,
                          projection_in=float(S_.bp_proj) or None, target=target,
                          weathering=bp_weathering(p_)[0])

# ── TAB 1: XML PARSER ──────────────────────────────────────────────────────
with tab1:
    st.header("PLS-POLE XML Parser")
    if not tmp_path:
        st.info("Upload a PLS-POLE XML file in the sidebar to begin.")
    else:
        try:
            from pls_pole_xml_parser import get_single_table, get_field, LOAD_CASE_TAGNAMES
            p = load_parsed(tmp_path)

            st.subheader("File metadata")
            st.json(p['creator'])

            st.subheader("Table inventory")
            inv = []
            for tagname, instances in sorted(p['tables'].items()):
                kind = ("per-load-case" if tagname in LOAD_CASE_TAGNAMES
                        else "repeated" if any(i['titledetail'] for i in instances)
                        else "single")
                inv.append({"table": tagname, "instances": len(instances),
                            "total rows": sum(i['nrows_actual'] for i in instances),
                            "kind": kind})
            st.dataframe(pd.DataFrame(inv), width="stretch", hide_index=True)

            st.subheader("Pole properties")
            prop1 = get_single_table(p, 'steel_pole_properties')
            if prop1:
                st.json({k: v for k, v in prop1[0].items()})

            st.subheader("Tube properties")
            tubes1 = get_single_table(p, 'steel_tubes_properties')
            if tubes1:
                st.dataframe(pd.DataFrame([{
                    "tube #": get_field(t, 'tube_no'),
                    "length (ft)": get_field(t, 'length'),
                    "thickness (in)": get_field(t, 'thickness'),
                    "D top (in)": get_field(t, 'tube_top_diameter'),
                    "D bot (in)": get_field(t, 'tube_bot_diameter'),
                    "taper (in/ft)": get_field(t, 'calculated_taper'),
                    "lap (ft)": get_field(t, 'lap_length') or 0.0,
                    "weight (lb)": get_field(t, 'tube_weight'),
                    "Fy (ksi)": get_field(t, 'yield_stress'),
                } for t in tubes1]), width="stretch", hide_index=True)

            st.subheader("Load cases")
            lcs1 = get_single_table(p, 'vector_load_cases')
            if lcs1:
                st.dataframe(pd.DataFrame([{
                    "load case": r.get('load_case_description'),
                    "DLF": get_field(r, 'dead_load_factor'),
                    "q_trans (psf)": get_field(r, 'trans_wind_pressure'),
                    "q_long (psf)": get_field(r, 'longit_wind_pressure'),
                    "ice t (in)": get_field(r, 'ice_thick') or 0.0,
                    "defl check": r.get('pole_deflection_check'),
                    "defl limit": get_field(r, 'pole_deflection_limit_or'),
                } for r in lcs1]), width="stretch", hide_index=True)

            st.subheader("Governing usage summary")
            summ1 = get_single_table(p, 'summary_of_steel_pole_usages')
            if summ1:
                st.json({k: v for k, v in summ1[0].items()})
        except Exception as e:
            show_error(e)

# ── TAB 2: GEOMETRY & WEIGHT ───────────────────────────────────────────────
with tab2:
    st.header("Geometry & Weight")
    if not tmp_path:
        st.info("Upload a PLS-POLE XML file in the sidebar to begin.")
    else:
        try:
            from geometry import DesignLimits, build_sections, validate, describe
            from weight import pole_weight

            spec2 = build_spec(load_parsed(tmp_path))
            limits = DesignLimits(bend_radius_factor=BR)
            lay2 = spec2.layout()

            st.subheader("Pole summary")
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Total length", f"{spec2.total_length:.2f} ft")
            c2.metric("AGL height", f"{spec2.agl_height:.2f} ft")
            c3.metric("Tip D", f"{spec2.tip_diameter:.2f} in")
            c4.metric("Base D", f"{spec2.base_diameter:.2f} in")
            c5.metric("Taper", f"{spec2.taper:.5f} in/ft")

            st.subheader("Tube layout")
            st.dataframe(pd.DataFrame([{
                "tube #": tb['tube_no'], "start (ft)": round(tb['start'], 3),
                "end (ft)": round(tb['end'], 3), "length (ft)": round(tb['length'], 3),
                "thickness (in)": tb['thickness'], "D top (in)": round(tb['d_top'], 3),
                "D bot (in)": round(tb['d_bot'], 3), "joint": tb['joint_type'],
                "lap (ft)": round(tb['lap'], 3),
            } for tb in lay2]), width="stretch", hide_index=True)

            st.subheader("Weight breakdown")
            w2 = pole_weight(spec2)
            wc1, wc2, wc3 = st.columns(3)
            wc1.metric("Total shaft weight", f"{w2['total_weight']:,.0f} lb")
            wc2.metric("Above ground", f"{w2['above_ground_weight']:,.0f} lb")
            wc3.metric("Embedded steel", f"{w2['embedded_weight']:,.0f} lb")
            st.dataframe(pd.DataFrame([{
                "tube #": pt['tube_no'], "length (ft)": round(pt['length'], 3),
                "thickness (in)": pt['thickness'], "D top (in)": round(pt['d_top'], 3),
                "D bot (in)": round(pt['d_bot'], 3), "lap (ft)": round(pt['lap'], 3),
                "weight (lb)": round(pt['weight'], 1),
            } for pt in w2['per_tube']]), width="stretch", hide_index=True)

            st.subheader("Section properties table")
            spacing_val = st.slider("Section spacing (ft)", 1.0, 10.0, 5.0, 0.5)
            secs2 = build_sections(spec2, spacing=spacing_val, bend_radius_factor=BR)
            st.caption(f"w/t computed with inside bend radius = {BR}t")
            st.dataframe(pd.DataFrame([{
                "rel_dist (ft)": round(s['rel_dist'], 3), "ht AGL (ft)": round(s['height_agl'], 3),
                "tube #": s['tube_no'], "in lap": s['in_lap'], "D (in)": round(s['D'], 3),
                "t (in)": s['t'], "w/t": round(s['w_over_t'], 2), "Ag (in²)": round(s['Ag'], 3),
                "I (in⁴)": round(s['I'], 1), "C (in)": round(s['C'], 3),
                "S (in³)": round(s['S'], 3), "below GL": s['below_groundline'],
            } for s in secs2]), width="stretch", hide_index=True)

            hgts2 = [spec2.groundline_rel - s['rel_dist'] for s in secs2]
            cA, cB = st.columns(2)
            with cA:
                fig, ax = plt.subplots(figsize=(6, 5))
                ax.plot([s['D'] for s in secs2], hgts2, color=SB['primary'], linewidth=2)
                ax.axhline(0, color=SB['text_muted'], linestyle='--', linewidth=1, label='Ground line')
                first = True
                for tb in lay2:
                    if tb['lap'] > 0:
                        ax.axhspan(spec2.groundline_rel - tb['end'],
                                   spec2.groundline_rel - (tb['end'] - tb['lap']),
                                   color=SB['warning'], alpha=0.3, label='Slip lap' if first else None)
                        first = False
                ax.set_xlabel("Flat-to-flat diameter (in)"); ax.set_ylabel("Height AGL (ft)")
                ax.set_title("Diameter vs height"); ax.legend(); ax.grid(True, alpha=0.3)
                st.pyplot(fig); plt.close(fig)
            with cB:
                fig2, ax2 = plt.subplots(figsize=(6, 5))
                ax2.plot([s['w_over_t'] for s in secs2], hgts2, color=SB['warning'], linewidth=2)
                ax2.axvline(limits.max_wt, color=SB['danger'], linestyle='--', linewidth=1,
                            label=f'Limit = {limits.max_wt}')
                ax2.axhline(0, color=SB['text_muted'], linestyle='--', linewidth=1, label='Ground line')
                ax2.set_xlabel(f"w/t (BR = {BR}t)"); ax2.set_ylabel("Height AGL (ft)")
                ax2.set_title("w/t vs height"); ax2.legend(); ax2.grid(True, alpha=0.3)
                st.pyplot(fig2); plt.close(fig2)

            st.subheader("Geometry constraint check")
            viols = validate(spec2, limits)
            if viols:
                for v in viols:
                    st.warning(v)
            else:
                st.success("All geometry constraints satisfied.")
            with st.expander("Full pole description (text)"):
                st.text(describe(spec2))
        except Exception as e:
            show_error(e)

# ── TAB 3: LOAD MODEL ─────────────────────────────────────────────────────
with tab3:
    st.header("Load Model")
    if not tmp_path:
        st.info("Upload a PLS-POLE XML file in the sidebar to begin.")
    else:
        try:
            from pls_pole_xml_parser import get_single_table as _gst3
            from loads import build_load_model, first_order_forces

            p3 = load_parsed(tmp_path)
            spec3 = build_spec(p3)
            base3 = load_baseline(tmp_path)
            gov_case3 = _gst3(p3, 'summary_of_steel_pole_usages')[0].get('load_case')
            cases3 = list(base3.load_cases.keys())
            sel_case3 = st.selectbox("Load case", cases3, index=gov_index(cases3, gov_case3),
                                     key="lc3")
            st.caption(f"Governing case per PLS-POLE: **{gov_case3}**")

            m3 = build_load_model(spec3, base3, sel_case3, ds=0.25)
            lc3 = m3.case

            st.subheader("Load case parameters")
            lp = st.columns(5)
            lp[0].metric("DLF", f"{lc3.dlf:.2f}")
            lp[1].metric("q trans (psf)", f"{lc3.q_trans:.1f}")
            lp[2].metric("q long (psf)", f"{lc3.q_long:.1f}")
            lp[3].metric("Ice t (in)", f"{lc3.ice_t:.3f}")
            lp[4].metric("Ice density", f"{lc3.ice_density:.0f} pcf")

            st.subheader("Base reactions — first-order (no P-delta)")
            fo3 = first_order_forces(m3, spec3.groundline_rel - 1e-9)
            br_ = st.columns(6)
            for col, (k, u) in zip(br_, [('P', 'kips'), ('Vx', 'kips'), ('Vy', 'kips'),
                                         ('Mx', 'ft-k'), ('My', 'ft-k'), ('T', 'ft-k')]):
                col.metric(f"{k} ({u})", f"{fo3[k]:+.2f}")
            st.caption("Second-order (P-delta) forces are in Tab 5 · Deflection.")

            st.subheader("Point loads at attachment points")
            if m3.points:
                st.dataframe(pd.DataFrame([{
                    "label": pl.label, "s (ft)": round(pl.s, 3),
                    "ht AGL (ft)": round(m3.z_of(pl.s), 3),
                    "dx (ft)": round(pl.dx, 3), "dy (ft)": round(pl.dy, 3), "dz (ft)": round(pl.dz, 3),
                    "Fx (kips)": round(pl.Fx, 4), "Fy (kips)": round(pl.Fy, 4), "Fz (kips)": round(pl.Fz, 4),
                } for pl in sorted(m3.points, key=lambda x: x.s)]),
                    width="stretch", hide_index=True)
                tc = st.columns(3)
                tc[0].metric("∑ Fx (kips)", f"{sum(pl.Fx for pl in m3.points):+.3f}")
                tc[1].metric("∑ Fy (kips)", f"{sum(pl.Fy for pl in m3.points):+.3f}")
                tc[2].metric("∑ Fz (kips)", f"{sum(pl.Fz for pl in m3.points):+.3f}")
            else:
                st.info("No attachment point loads for this load case.")

            st.subheader("Shaft element loads")
            st.dataframe(pd.DataFrame([{
                "s_top (ft)": round(e.s_top, 3), "s_bot (ft)": round(e.s_bot, 3),
                "ht AGL (ft)": round(m3.z_of(e.s_mid), 3), "above GL": e.above_ground,
                "D_wind (in)": round(e.D_wind, 3), "D_out (in)": round(e.D_out, 3),
                "Fy wind (k)": round(e.fy, 5), "Fx wind (k)": round(e.fx, 5),
                "Fz DL+ice (k)": round(e.fz, 5),
            } for e in m3.elements]), width="stretch", hide_index=True)
            sc = st.columns(3)
            sc[0].metric("∑ Fy shaft wind (kips)", f"{sum(e.fy for e in m3.elements):+.3f}")
            sc[1].metric("∑ Fx shaft wind (kips)", f"{sum(e.fx for e in m3.elements):+.3f}")
            sc[2].metric("∑ Fz shaft DL+ice (kips)", f"{sum(e.fz for e in m3.elements):+.3f}")

            st.subheader("Load distribution along shaft")
            above3 = [e for e in m3.elements if e.above_ground]
            hts3 = [m3.z_of(e.s_mid) for e in above3]
            fig3, (a3, b3) = plt.subplots(1, 2, figsize=(10, 5))
            a3.barh(hts3, [e.fy * 1000 for e in above3], height=0.2, color=SB['primary'])
            a3.set_xlabel("Transverse wind per element (lb)"); a3.set_ylabel("Height AGL (ft)")
            a3.set_title("Shaft transverse wind"); a3.grid(True, alpha=0.3)
            b3.barh(hts3, [e.fz * 1000 for e in above3], height=0.2, color=SB['warning'])
            b3.set_xlabel("Vertical load per element (lb)"); b3.set_ylabel("Height AGL (ft)")
            b3.set_title("Shaft self-weight + ice"); b3.grid(True, alpha=0.3)
            plt.tight_layout(); st.pyplot(fig3); plt.close(fig3)
        except Exception as e:
            show_error(e)

# ── TAB 4: ASCE 48-19 STRENGTH CHECK ──────────────────────────────────────
with tab4:
    st.header("ASCE 48-19 Strength Check")
    if not tmp_path:
        st.info("Upload a PLS-POLE XML file in the sidebar to begin.")
    else:
        try:
            from pls_pole_xml_parser import (get_single_table as _gst4, get_field as _gf4,
                                             get_load_case_instances as _glci4)
            from geometry import w_over_t as _wot4
            from mechanics_engine import perimeter_stress_check

            p4 = load_parsed(tmp_path)
            spec4 = build_spec(p4)
            cand4 = run_candidate(tmp_path, BR, SHEAR, LAP)
            summ4 = _gst4(p4, 'summary_of_steel_pole_usages')[0]
            gov_case4 = summ4.get('load_case')
            cases4 = list(cand4.cases.keys())
            pls_by_case = {r['load_case']: _gf4(r, 'maximum_usage')
                           for r in _gst4(p4, 'summary_of_steel_pole_usages_by_load_case')}

            # ---- all-cases summary
            st.subheader("All load cases — max strength usage")
            k = st.columns(3)
            k[0].metric("Engine max usage", f"{cand4.max_strength:.2f}%")
            k[1].metric("PLS-POLE max usage", f"{_gf4(summ4, 'maximum_usage'):.2f}%")
            k[2].metric("Governing case (engine)", cand4.gov_strength_case)
            st.dataframe(pd.DataFrame([{
                "load case": c,
                "engine max %": round(cr.max_strength, 2),
                "PLS max %": pls_by_case.get(c),
                "diff (pts)": round(cr.max_strength - pls_by_case[c], 2) if c in pls_by_case else None,
                "at ht AGL (ft)": round(cr.gov_row.get('height_agl', float('nan')), 2),
            } for c, cr in cand4.cases.items()]), width="stretch", hide_index=True)

            st.divider()
            col_a, col_b = st.columns([2, 1])
            with col_a:
                sel_case4 = st.selectbox("Load case (detail)", cases4,
                                         index=gov_index(cases4, gov_case4), key="lc4")
                st.caption(f"Governing case per PLS-POLE: **{gov_case4}**")
            with col_b:
                section_mode = st.radio("Section points", ["PLS-POLE points", "Engine points (1 ft)"],
                                        key="secmode4")
                force_src = st.radio("Forces", ["Engine (P-delta)", "PLS-POLE reported"],
                                     key="force4", disabled=(section_mode != "PLS-POLE points"))

            cr4 = cand4.cases[sel_case4]
            lay4 = spec4.layout()

            def tube_for(rd):
                for i, tb in enumerate(lay4):
                    lo = max(tb['start'], lay4[i - 1]['end'] if i > 0 else tb['start'])
                    hi = min(tb['end'], lay4[i + 1]['start'] if i + 1 < len(lay4) else tb['end'])
                    if lo - 1e-6 <= rd <= hi + 1e-6:
                        return tb
                return lay4[-1]

            rows4 = []
            if section_mode == "PLS-POLE points":
                pls_rows = sorted(_glci4(p4, 'detailed_steel_pole_usages').get(sel_case4, []),
                                  key=lambda r: _gf4(r, 'rel_dist'))
                for r in pls_rows:
                    rd = _gf4(r, 'rel_dist')
                    if rd > spec4.groundline_rel + 1e-6:
                        continue
                    tb = tube_for(rd)
                    D = tb['d_top'] + spec4.taper * (rd - tb['start'])
                    t = tb['thickness']
                    wt = _wot4(D, t, BR)
                    if force_src.startswith("Engine"):
                        f = cr4.defl.section_forces(rd, r.get('joint_position') != 'End')
                        F = (f['axial_local'], f['Mx'], f['My'], f['Vy_local'], f['Vx_local'], f['T'])
                    else:
                        F = tuple(_gf4(r, k) or 0.0 for k in ('axial_force', 'trans_mom_local_mx',
                                  'long_mom_local_my', 'tran_shear', 'long_shear', 'tors_mom'))
                    c = perimeter_stress_check(*F, D, t, tb['fy'], wt, SHEAR)
                    pu = _gf4(r, 'max_usage')
                    rows4.append({
                        'rel_dist (ft)': round(rd, 3), 'ht AGL (ft)': round(spec4.groundline_rel - rd, 3),
                        'side': r.get('joint_position'), 'tube': tb['tube_no'],
                        'D (in)': round(D, 3), 't (in)': t, 'w/t': round(wt, 2),
                        'P (k)': round(F[0], 3), 'Mx (ft-k)': round(F[1], 1), 'My (ft-k)': round(F[2], 1),
                        'PLS Mx': _gf4(r, 'trans_mom_local_mx'),
                        'Fa (ksi)': round(c['Fa'], 2) if c['Fa'] else None, 'Fa eq': c['Fa_equation'],
                        'p_a': round(c['p_a'], 3), 'PLS p_a': _gf4(r, 'p_a'),
                        'm_s': round(c['m_s'], 3), 'PLS m_s': _gf4(r, 'm_s'),
                        'v_q': round(c['v_q'], 3), 'PLS v_q': _gf4(r, 'v_q'),
                        'res': round(c['res'], 3), 'PLS res': _gf4(r, 'res'),
                        'calc usage %': round(c['usage'], 2) if c['usage'] else None,
                        'PLS usage %': pu,
                        'diff (pts)': round(c['usage'] - pu, 2) if (c['usage'] is not None and pu is not None) else None,
                    })
            else:
                for x in cr4.rows:
                    rows4.append({
                        'rel_dist (ft)': round(x['s'], 3), 'ht AGL (ft)': round(x['height_agl'], 3),
                        'side': x['side'], 'tube': x['tube_no'], 'D (in)': round(x['D'], 3),
                        't (in)': x['t'], 'w/t': round(x['w_over_t'], 2), 'P (k)': round(x['P'], 3),
                        'Mx (ft-k)': round(x['Mx'], 1), 'My (ft-k)': round(x['My'], 1),
                        'Fa (ksi)': round(x['Fa'], 2) if x['Fa'] else None, 'Fa eq': x['Fa_equation'],
                        'p_a': round(x['p_a'], 3), 'm_s': round(x['m_s'], 3),
                        'v_q': round(x['v_q'], 3), 'res': round(x['res'], 3),
                        'calc usage %': round(x['usage'], 2) if x['usage'] else None,
                    })

            df4 = pd.DataFrame(rows4)
            if df4.empty:
                st.warning("No check points for this case.")
            else:
                valid4 = df4[df4['calc usage %'].notna()]
                gov4 = valid4.loc[valid4['calc usage %'].idxmax()]
                st.subheader(f"Governing section — {sel_case4}")
                g_ = st.columns(5)
                g_[0].metric("Max usage", f"{gov4['calc usage %']:.2f}%")
                g_[1].metric("At ht AGL", f"{gov4['ht AGL (ft)']:.2f} ft")
                g_[2].metric("D / t", f"{gov4['D (in)']:.2f} / {gov4['t (in)']:.4f}")
                g_[3].metric("Fa (ksi)", f"{gov4['Fa (ksi)']:.2f}")
                g_[4].metric("Fa equation", str(gov4['Fa eq']))

                st.subheader("Section check results")
                st.dataframe(df4, width="stretch", hide_index=True)

                cA, cB = st.columns(2)
                with cA:
                    fig4a, ax4a = plt.subplots(figsize=(6, 6))
                    ax4a.plot(valid4['calc usage %'], valid4['ht AGL (ft)'], color=SB['primary'],
                              linewidth=2, label='Engine')
                    if 'PLS usage %' in valid4 and valid4['PLS usage %'].notna().any():
                        ax4a.plot(valid4['PLS usage %'], valid4['ht AGL (ft)'], color=SB['warning'],
                                  linewidth=1.5, linestyle='--', label='PLS-POLE')
                    ax4a.axvline(100, color=SB['danger'], linestyle='--', linewidth=1, label='100%')
                    ax4a.set_xlabel("Usage (%)"); ax4a.set_ylabel("Height AGL (ft)")
                    ax4a.set_title("Usage vs height"); ax4a.legend(); ax4a.grid(True, alpha=0.3)
                    st.pyplot(fig4a); plt.close(fig4a)
                with cB:
                    fig4b, ax4b = plt.subplots(figsize=(6, 6))
                    for col in ('p_a', 'm_s', 'v_q'):
                        ax4b.plot(valid4[col].abs(), valid4['ht AGL (ft)'], label=f'|{col}|', linewidth=1.5)
                    ax4b.plot(valid4['res'], valid4['ht AGL (ft)'], label='res', linewidth=2,
                              color=SB['text'], linestyle='--')
                    ax4b.set_xlabel("Stress at governing point (ksi)"); ax4b.set_ylabel("Height AGL (ft)")
                    ax4b.set_title("Stress components"); ax4b.legend(fontsize=8); ax4b.grid(True, alpha=0.3)
                    st.pyplot(fig4b); plt.close(fig4b)

                if 'diff (pts)' in df4 and df4['diff (pts)'].notna().any():
                    d = df4[df4['diff (pts)'].notna()]
                    st.subheader("Engine vs PLS-POLE usage difference")
                    s_ = st.columns(4)
                    s_[0].metric("Mean diff", f"{d['diff (pts)'].mean():+.3f} pts")
                    s_[1].metric("Max |diff|", f"{d['diff (pts)'].abs().max():.3f} pts")
                    s_[2].metric("Std dev", f"{d['diff (pts)'].std():.3f} pts")
                    s_[3].metric("Points > ±2", f"{int((d['diff (pts)'].abs() > 2).sum())}")
                    fig4c, ax4c = plt.subplots(figsize=(7, 4))
                    ax4c.barh(d['ht AGL (ft)'], d['diff (pts)'], height=0.6,
                              color=[SB['danger'] if abs(v) > 2 else SB['primary'] for v in d['diff (pts)']])
                    ax4c.axvline(0, color=SB['text'], linewidth=0.8)
                    ax4c.set_xlabel("Engine − PLS (usage pts)"); ax4c.set_ylabel("Height AGL (ft)")
                    ax4c.grid(True, alpha=0.3)
                    st.pyplot(fig4c); plt.close(fig4c)
        except Exception as e:
            show_error(e)

# ── TAB 5: DEFLECTION ─────────────────────────────────────────────────────
with tab5:
    st.header("Deflection — second-order (P-delta) solver")
    if not tmp_path:
        st.info("Upload a PLS-POLE XML file in the sidebar to begin.")
    else:
        try:
            from pls_pole_xml_parser import (get_single_table as _gst5, get_field as _gf5,
                                             get_load_case_instances as _glci5)
            from loads import build_load_model as _blm5
            from deflection import solve_deflection

            p5 = load_parsed(tmp_path)
            spec5 = build_spec(p5)
            base5 = load_baseline(tmp_path)
            cand5 = run_candidate(tmp_path, BR, SHEAR, LAP)

            tips = {r['load_case']: r for r in _gst5(p5, 'summary_of_tip_deflections_for_all_load_cases')}
            pdu = ({r['load_case']: r for r in _gst5(p5, 'pole_deflection_usages_for_all_load_cases')}
                   if 'pole_deflection_usages_for_all_load_cases' in p5['tables'] else {})

            st.subheader("Deflection limit check")
            k = st.columns(3)
            if cand5.max_defl_usage is not None:
                pls_max = max((_gf5(r, 'usage') for r in pdu.values()), default=None)
                k[0].metric("Engine max deflection usage", f"{cand5.max_defl_usage:.2f}%")
                k[1].metric("PLS-POLE max deflection usage", f"{pls_max:.2f}%" if pls_max is not None else "—")
                k[2].metric("Governing case", cand5.gov_defl_case)
            else:
                st.info("No load case in this XML has a deflection limit.")
            dc5 = cand5.cases.get(cand5.gov_defl_case).defl_check if cand5.gov_defl_case else None
            basis5 = (f"pole length = {spec5.total_length:.2f} ft"
                      if dc5 and 'length' in str(dc5.get('check', '')).lower()
                      else f"above-ground height = {spec5.agl_height:.2f} ft")
            st.caption(f"Deflection limit basis: {basis5}. "
                       f"Lap stiffness: {LAP}.")

            st.subheader("All load cases — tip deflection")
            rows5 = []
            for c, cr in cand5.cases.items():
                r = cr.defl
                T = tips.get(c)
                pt = _gf5(T, 'tran_defl') if T else None
                dc = cr.defl_check
                rows5.append({
                    "load case": c,
                    "trans (in)": round(r.tip_trans_in, 2), "PLS trans": pt,
                    "diff %": round((r.tip_trans_in / pt - 1) * 100, 2) if (pt and abs(pt) > 1) else None,
                    "long (in)": round(r.tip_long_in, 2), "PLS long": _gf5(T, 'long_defl') if T else None,
                    "vert (in)": round(r.tip_vert_in, 2), "PLS vert": _gf5(T, 'vert_defl') if T else None,
                    "limit": f"{dc['limit']} {dc['check']}" if dc else "No Limit",
                    "usage %": round(dc['usage'], 2) if dc and dc.get('usage') is not None else None,
                    "PLS usage %": _gf5(pdu[c], 'usage') if c in pdu else None,
                    "iter": r.iterations, "converged": r.converged,
                })
            st.dataframe(pd.DataFrame(rows5), width="stretch", hide_index=True)

            st.divider()
            cases5 = list(cand5.cases.keys())
            default5 = cand5.gov_defl_case or _gst5(p5, 'summary_of_steel_pole_usages')[0].get('load_case')
            sel5 = st.selectbox("Load case (detail)", cases5, index=gov_index(cases5, default5), key="lc5")
            r5 = cand5.cases[sel5].defl
            gl5 = spec5.groundline_rel

            m_ = st.columns(4)
            m_[0].metric("Tip transverse", f"{r5.tip_trans_in:.2f} in")
            m_[1].metric("Tip longitudinal", f"{r5.tip_long_in:.2f} in")
            m_[2].metric("Tip vertical", f"{r5.tip_vert_in:.2f} in")
            m_[3].metric("Tip from vertical axis", f"{r5.tip_horiz_ft:.3f} ft")

            pls5 = sorted(_glci5(p5, 'detailed_steel_pole_usages').get(sel5, []),
                          key=lambda q: _gf5(q, 'rel_dist'))
            fo5 = solve_deflection(_blm5(spec5, base5, sel5, ds=0.25), lap_stiffness=LAP,
                                   second_order=False)

            cA, cB = st.columns(2)
            with cA:
                fig5, ax5 = plt.subplots(figsize=(6, 6))
                h = gl5 - r5.s
                ax5.plot(r5.y * 12, h, color=SB['primary'], linewidth=2, label='Engine transverse')
                if np.any(np.abs(r5.x) > 1e-4):
                    ax5.plot(r5.x * 12, h, color=SB['success'], linewidth=1.5, label='Engine longitudinal')
                if pls5:
                    ax5.scatter([_gf5(q, 'trans_defl') for q in pls5],
                                [gl5 - _gf5(q, 'rel_dist') for q in pls5],
                                s=12, color=SB['warning'], zorder=3, label='PLS-POLE transverse')
                ax5.axvline(0, color=SB['text_muted'], linewidth=0.5)
                ax5.set_xlabel("Deflection (in)"); ax5.set_ylabel("Height AGL (ft)")
                ax5.set_title("Deflected shape"); ax5.legend(fontsize=8); ax5.grid(True, alpha=0.3)
                st.pyplot(fig5); plt.close(fig5)
            with cB:
                fig6, ax6 = plt.subplots(figsize=(6, 6))
                ax6.plot(r5.Mx, gl5 - r5.s, color=SB['primary'], linewidth=2, label='Engine 2nd-order Mx')
                ax6.plot(fo5.Mx, gl5 - fo5.s, color=SB['text_muted'], linewidth=1, linestyle=':', label='1st-order Mx')
                if pls5:
                    ax6.scatter([_gf5(q, 'trans_mom_local_mx') for q in pls5],
                                [gl5 - _gf5(q, 'rel_dist') for q in pls5],
                                s=12, color=SB['warning'], zorder=3, label='PLS-POLE Mx')
                ax6.set_xlabel("Mx (ft-k)"); ax6.set_ylabel("Height AGL (ft)")
                ax6.set_title("Transverse moment: P-delta effect"); ax6.legend(fontsize=8)
                ax6.grid(True, alpha=0.3)
                st.pyplot(fig6); plt.close(fig6)

            mb2, mb1 = r5.Mx[-1], fo5.Mx[-1]
            st.caption(f"Base Mx: 2nd-order {mb2:.1f} ft-k vs 1st-order {mb1:.1f} ft-k "
                       f"→ P-delta adds {((mb2 / mb1 - 1) * 100) if abs(mb1) > 1e-6 else 0:+.2f}%.")

            with st.expander("Deflected shape table"):
                idx = np.arange(0, len(r5.s), 4)
                st.dataframe(pd.DataFrame({
                    "rel_dist (ft)": np.round(r5.s[idx], 2), "ht AGL (ft)": np.round(gl5 - r5.s[idx], 2),
                    "trans (in)": np.round(r5.y[idx] * 12, 3), "long (in)": np.round(r5.x[idx] * 12, 3),
                    "vert (in)": np.round(r5.dz[idx] * 12, 3),
                    "Mx 2nd (ft-k)": np.round(r5.Mx[idx], 1), "My 2nd (ft-k)": np.round(r5.My[idx], 1),
                    "P (k, +comp)": np.round(r5.P[idx], 3),
                }), width="stretch", hide_index=True)

            if spec5.embedment:
                st.warning("Embedded pole: solver assumes the pole is FIXED at the ground line "
                           "(rigid foundation). Not yet validated against an embedded PLS-POLE model.")
        except Exception as e:
            show_error(e)

# ── TAB 6: OPTIMIZER ───────────────────────────────────────────────────────
with tab6:
    st.header("Minimum-Weight Optimizer")
    if not tmp_path:
        st.info("Upload a PLS-POLE XML file in the sidebar to begin.")
    else:
        try:
            import json, math as _m, time as _time, importlib
            import plotly.graph_objects as go
            from pls_pole_xml_parser import get_single_table as _gst6, get_field as _gf6
            import optimizer as _opt_mod
            importlib.reload(_opt_mod)
            from optimizer import Optimizer, OptConstraints, summarize, length_class
            from weight import pole_weight as _pw

            p6 = load_parsed(tmp_path)
            spec6 = build_spec(p6)
            base6 = load_baseline(tmp_path)
            lay6 = spec6.layout()
            n_j6 = len(lay6) - 1
            half = lambda v: _m.floor(v * 2) / 2
            base_joints = {n_j6 - k: lay6[k]['joint_type'] for k in range(n_j6)}
            base_flange = ",".join(str(k) for k, v in sorted(base_joints.items()) if v == 'flange')

            # ---- baseline (seed) weights -------------------------------------
            w_base = _pw(spec6)['total_weight']
            pls_total = _gf6(_gst6(p6, 'summary_of_steel_pole_usages')[0], 'weight')
            plate_w, plate_note = 0.0, "no base plate"
            if 'base_plate_properties' in p6['tables']:
                lab = _gst6(p6, 'steel_pole_properties')[0].get('steel_pole_property_label')
                rows_bp = [r for inst in p6['tables']['base_plate_properties'] for r in inst['rows']]
                match = [r for r in rows_bp if r.get('pole_property') == lab] or rows_bp[:1]
                if match and str(_gst6(p6, 'steel_pole_properties')[0].get('base_plate', '')).lower() == 'yes':
                    plate_w = _gf6(match[0], 'plate_weight') or 0.0
                    plate_note = f"base plate {plate_w:,.0f} lb removed"
            pls_shaft = (pls_total - plate_w) if pls_total else None

            xml_len6 = _gf6(_gst6(p6, 'steel_pole_properties')[0], 'length')
            if xml_len6 and abs(spec6.total_length - xml_len6) > 0.01:
                st.warning(f"Rebuilt baseline is {spec6.total_length:.2f} ft but the XML reports "
                           f"{xml_len6:.2f} ft. Candidates are held to {spec6.total_length:.2f} ft. "
                           "Check the tube lengths and lap lengths in the model.")

            st.subheader("Starting point (baseline XML, shaft only)")
            b_ = st.columns(3)
            b_[0].metric("Engine shaft weight", f"{w_base:,.0f} lb",
                         help="Steel in all tubes including laps and embedded length. Base plate excluded.")
            b_[1].metric("PLS-POLE shaft weight", f"{pls_shaft:,.0f} lb" if pls_shaft else "—",
                         help=f"PLS-reported pole weight {pls_total:,.1f} lb; {plate_note}." if pls_total else None)
            b_[2].metric("Engine vs PLS", f"{(w_base / pls_shaft - 1) * 100:+.2f}%" if pls_shaft else "—")
            st.caption(f"PLS-POLE reported {pls_total:,.1f} lb; {plate_note}. "
                       "All savings below are measured against the engine shaft weight." if pls_total else "")

            @st.cache_data(show_spinner=False)
            def _baseline_case_rows(path_, mtime_, br_, shear_, lap_):
                from strength import evaluate_candidate as _ev
                import diagnostics as _Db
                r_ = _ev(build_spec(load_parsed(path_)), load_baseline(path_), bend_radius_factor=br_,
                         shear_mode=shear_, lap_stiffness=lap_)
                return _Db.baseline_cases(r_, None)

            try:
                _bc_rows = _baseline_case_rows(tmp_path, os.path.getmtime(tmp_path), BR, SHEAR, LAP)
            except Exception as e_:
                _bc_rows = []
                st.caption(f"Per-load-case starting point unavailable: {e_}")
            if _bc_rows:
                _dfb = pd.DataFrame(_bc_rows)
                _smax = _dfb['Strength %'].max()
                _dmax = _dfb['Deflection %'].max() if _dfb['Deflection %'].notna().any() else None
                _dfb.insert(0, 'Governs', [
                    ('strength' if r_['Strength %'] == _smax else '') +
                    (' deflection' if _dmax is not None and r_['Deflection %'] == _dmax else '')
                    for r_ in _bc_rows])
                _over = (_smax or 0) > 100 or (_dmax or 0) > 100
                with st.expander(f"Starting point by load case — max strength {_smax:.1f}%"
                                 + (f", max deflection {_dmax:.1f}%" if _dmax is not None else "")
                                 + (" ⚠️ over 100%" if _over else ""), expanded=_over):
                    st.dataframe(_dfb, width="stretch", hide_index=True)
                    st.caption("Deflection limits come from each load case in the XML (% of pole height "
                               "or length). The cases with the highest usage usually drive the design: "
                               "if a deflection case is far over 100%, expect larger diameters, not "
                               "just thicker walls.")

            def _parse_thick_len(txt):
                out = {}
                if not txt or not str(txt).strip():
                    return out, None
                for part in str(txt).replace(";", ",").split(","):
                    part = part.strip()
                    if not part:
                        continue
                    delim = ':' if ':' in part else ('=' if '=' in part else None)
                    if not delim:
                        return {}, f"Invalid rule format '{part}'. Use 'thickness: max_length' (e.g. '0.75: 50')."
                    lhs, rhs = part.split(delim, 1)
                    try:
                        t = float(lhs.strip().replace('"', '').replace("in", ""))
                        ml = float(rhs.strip().replace("'", "").replace("ft", ""))
                        if t <= 0 or ml <= 0:
                            return {}, f"Thickness and length must be positive numbers in '{part}'."
                        out[round(t, 4)] = round(ml, 2)
                    except ValueError:
                        return {}, f"Could not parse numeric values in '{part}'. Use format '0.75: 50'."
                return out, None

            DEF = dict(
                tip_min=10.0, tip_max=half(spec6.tip_diameter + 7), tip_inc=0.5,
                base_min=half(max(spec6.base_diameter - 15, 20)), base_max=half(spec6.base_diameter + 10),
                base_inc=0.5, t_mode="Min / max / increment", t_min=0.1875, t_max=1.0, t_inc=0.0625,
                t_list="0.1875, 0.25, 0.3125, 0.375, 0.4375, 0.5", taper_min=0.15, taper_max=0.50,
                max_wt=38.0, max_segments=6, len_preferred=53.0, len_normal_max=57.0,
                len_special_max=60.0, min_tube=15.0,
                thick_len_mode="Thickness and heavier (>=)",
                rule_t_1=0.0, rule_l_1=0.0,
                rule_t_2=0.0, rule_l_2=0.0,
                rule_t_3=0.0, rule_l_3=0.0,
                rule_t_4=0.0, rule_l_4=0.0,
                fix_bottom=False, bottom_length=40.0, bottom_mode="exactly L", joint_default="slip",
                flange_at=base_flange, slip_at="", lap_factor=1.65, lap_round=0.25,
                slip_clearance=xml_lap_gap(_gst6(p6, 'steel_tubes_properties')),
                min_slip_above_gl=0.0, fy=65.0,
                strength_target=100.0, defl_target=100.0, tolerance_pct=0.0,
                fab_penalty_pct=2.0,
                n_alternates=10, log_all=True, time_limit_min=15.0, max_evals=200000,
                bp_on=True, bp_noxml="Yes", ko_on=False, ac_on=True, cs_on=False, fixn_on=False, fixn=4)
            for k, v in DEF.items():
                st.session_state.setdefault(f"o_{k}", v)
            if st.button("↺ Reset all constraints to defaults"):
                for k, v in DEF.items():
                    st.session_state[f"o_{k}"] = v
                st.rerun()

            with st.form("opt_form"):
                st.markdown("**Diameters and thickness** (tip and base stay on the grid; taper is derived)")
                h = st.columns([1.3, 1, 1, 1])
                h[1].markdown("Minimum"); h[2].markdown("Maximum"); h[3].markdown("Increment")
                r = st.columns([1.3, 1, 1, 1]); r[0].markdown("Top diameter (in)")
                r[1].number_input("tmin", key="o_tip_min", step=0.5, label_visibility="collapsed")
                r[2].number_input("tmax", key="o_tip_max", step=0.5, label_visibility="collapsed")
                r[3].number_input("tinc", key="o_tip_inc", step=0.5, label_visibility="collapsed")
                r = st.columns([1.3, 1, 1, 1]); r[0].markdown("Bottom diameter (in)")
                r[1].number_input("bmin", key="o_base_min", step=0.5, label_visibility="collapsed")
                r[2].number_input("bmax", key="o_base_max", step=0.5, label_visibility="collapsed")
                r[3].number_input("binc", key="o_base_inc", step=0.5, label_visibility="collapsed")
                st.radio("Plate thicknesses to try", ["Min / max / increment", "User list only"],
                         key="o_t_mode", horizontal=True)
                r = st.columns([1.3, 1, 1, 1]); r[0].markdown("Thickness (in)")
                r[1].number_input("thmin", key="o_t_min", step=0.0625, format="%.4f", label_visibility="collapsed")
                r[2].number_input("thmax", key="o_t_max", step=0.0625, format="%.4f", label_visibility="collapsed")
                r[3].number_input("thinc", key="o_t_inc", step=0.0625, format="%.4f", label_visibility="collapsed")
                st.text_input("User thickness list (in, comma separated)", key="o_t_list")
                r = st.columns(4)
                r[0].number_input("Min taper (in/ft)", key="o_taper_min", step=0.01, format="%.4f")
                r[1].number_input("Max taper (in/ft)", key="o_taper_max", step=0.01, format="%.4f")
                r[2].number_input("Max w/t", key="o_max_wt", step=0.5)
                r[3].number_input("Fy (ksi)", key="o_fy", step=5.0)

                st.markdown("**Sections and joints**")
                r = st.columns(5)
                r[0].number_input("Max segments", key="o_max_segments", min_value=1, max_value=10, step=1)
                r[1].number_input("Preferred length (ft)", key="o_len_preferred", step=0.25)
                r[2].number_input("Normal max length (ft)", key="o_len_normal_max", step=0.25)
                r[3].number_input("Long-tube max length (ft)", key="o_len_special_max", step=0.25)
                r[4].number_input("Min tube length (ft)", key="o_min_tube", step=0.25)

                has_rules = any(float(st.session_state.get(f"o_rule_t_{i}", 0.0) or 0.0) > 0 for i in range(1, 5))
                with st.expander("⚙️ Optional: Thickness-dependent section length limits (press-brake rules)", expanded=has_rules):
                    st.radio("Rule mode", ["Thickness and heavier (>=)", "Exact thickness only (=)"],
                             key="o_thick_len_mode", horizontal=True,
                             help="'Thickness and heavier (>=)' is recommended: capping 0.75\" plate also caps 0.875\" and 1.0\" unless a stricter rule is set.")
                    st.caption(
                        "Press-brake forming capacity drops for heavy plates. Specify the maximum fabricated "
                        "section length allowed for specific plate thicknesses (e.g. 0.75\" shaft capped at 50 ft). "
                        "Leave a slot at 0 to leave it inactive."
                    )
                    c_h = st.columns([1, 2, 2])
                    c_h[0].markdown("**Rule**")
                    c_h[1].markdown("**Wall Thickness (in)**")
                    c_h[2].markdown("**Max Section Length (ft)**")

                    for i in range(1, 5):
                        c_r = st.columns([1, 2, 2])
                        c_r[0].markdown(f"**Rule {i}**")
                        c_r[1].number_input(f"Thickness {i}", key=f"o_rule_t_{i}", min_value=0.0, max_value=2.0,
                                            step=0.0625, format="%.4f", label_visibility="collapsed")
                        c_r[2].number_input(f"Length {i}", key=f"o_rule_l_{i}", min_value=0.0, max_value=100.0,
                                            step=0.25, format="%.2f", label_visibility="collapsed")

                    active_rules = {}
                    for i in range(1, 5):
                        ti = st.session_state.get(f"o_rule_t_{i}", 0.0)
                        li = st.session_state.get(f"o_rule_l_{i}", 0.0)
                        if ti and li and float(ti) > 0 and float(li) > 0:
                            active_rules[round(float(ti), 4)] = round(float(li), 2)

                    if active_rules:
                        sym_ = "≥" if st.session_state.get("o_thick_len_mode") == "Thickness and heavier (>=)" else "="
                        badges_ = "  |  ".join(f"t {sym_} {t_:g}\" → max {ml_:g} ft" for t_, ml_ in sorted(active_rules.items()))
                        st.info(f"🎯 **Active thickness constraints:** {badges_}")
                    else:
                        st.caption("No thickness-specific length limits active. Standard length limits apply to all thicknesses.")

                r2 = st.columns([1, 1, 1.4])
                r2[0].checkbox("Fix bottom tube length", key="o_fix_bottom")
                r2[1].number_input("Bottom tube length L (ft)", key="o_bottom_length", step=0.25,
                                   min_value=1.0)
                r2[2].radio("L means", ["exactly L", "at most L"], key="o_bottom_mode", horizontal=True)
                st.caption(
                    "**Fixed bottom tube (off by default).** Some customers require the base section at a "
                    "set length. L is the **fabricated length of the bottom tube, embedment included** - "
                    "on a pole with 20 ft embedment, L = 40 ft means 40 ft of steel with 20 ft above ground. "
                    "The tube directly above then absorbs the remaining height on the 0.25 ft grid and is "
                    "not held to the preferred 53 / 57 ft lengths. If that tube would fall outside the min / "
                    "max tube length, the segment count is infeasible and the optimizer moves to the next "
                    "one automatically. *Example (003, 110 ft, base plate): L = 40 ft has no 2-segment "
                    "solution, so the result is 3 segments, 53 / 27 / 40 ft at 13,379 lb versus 12,798 lb "
                    "unconstrained.*")
                st.number_input("Minimum saving to accept a fabrication penalty "
                                "(extra segment or 57–60 ft tube) X (%)", key="o_fab_penalty_pct",
                                min_value=0.0, max_value=50.0, step=0.5)
                st.caption(
                    "**How tube lengths and segments are chosen.** The lightest passing pole wins, with "
                    "two fabrication penalties that must each be paid for by a saving of **at least X%**:  \n"
                    "• **Extra segment** — a design with more segments is used only if it is ≥ X% lighter "
                    "(per extra segment) than the best design with fewer segments. This also applies when a "
                    "57–60 ft tube is what removes a segment: fewer segments wins unless the extra segment "
                    "saves X%.  \n"
                    "• **57–60 ft tube** (longer than the *normal max*) — at the same segment count, used "
                    "only if ≥ X% lighter than the best design *without* a long tube.  \n"
                    "Non-bottom tubes **shorter than the preferred length** carry no penalty: the search "
                    "places splices wherever they save steel, and a short-tube layout replaces the best "
                    "standard layout (preferred → normal max) whenever it is lighter by more than the "
                    f"engine's weight accuracy ({_opt_mod.NOISE_PCT:g}%). The seed XML's own tube lengths "
                    "are always tried as well.  \n"
                    "*Example (illustrative), X = 2%: 3 segments standard 48,750 lb, short-tube 47,680 lb, "
                    "with a 59 ft tube 47,300 lb, 4 segments 46,900 lb → the short-tube design wins: the "
                    "59 ft tube saves only 0.8% over it and the 4th segment only 1.6%.*")
                r = st.columns(3)
                r[0].radio("Default joint type", ["slip", "flange"], key="o_joint_default", horizontal=True)
                r[1].text_input("Force FLANGE at joints (1 = lowest)", key="o_flange_at",
                                help="Comma-separated positions counted from the bottom joint. "
                                     "Pre-filled from the baseline.")
                r[2].text_input("Force SLIP at joints (1 = lowest)", key="o_slip_at")
                r = st.columns(4)
                r[0].number_input("Lap factor (× female ID)", key="o_lap_factor", step=0.05, format="%.3f",
                                  help="1.65 = 1.1 × 1.5")
                r[1].number_input("Lap rounding up to (ft)", key="o_lap_round", step=0.25)
                r[2].number_input("Lap gap / butt offset (in, per side)", key="o_slip_clearance",
                                  step=0.0625, format="%.4f",
                                  help="Same quantity as PLS-POLE's 'Lap Gap or Butt Offset' column: the "
                                       "gap on ONE side between the male outside face and the female "
                                       "inside face. The diameter step at a slip joint is "
                                       "2 x t_female + 2 x gap. Default is read from the uploaded XML.")
                r[3].number_input("Lowest slip joint above GL (ft)", key="o_min_slip_above_gl", step=1.0,
                                  help="Clearance from the ground line up to the BOTTOM OF THE LAP of the lowest slip joint (the female tube's lower end), not the joint itself. Default 0 = no requirement. Example (011): joint at 15.0 ft AGL, lap bottom at 7.5 ft AGL.")

                st.markdown("**Acceptance and ranking**")
                r = st.columns(3)
                r[0].selectbox("Strength usage target (%)", [100.0, 95.0, 90.0, 85.0], key="o_strength_target")
                r[1].number_input("Deflection target (% of XML limit)", key="o_defl_target",
                                  min_value=0.0, step=5.0,
                                  help="Percent of each load case's own deflection limit from the XML. "
                                       "100 = use the limit as written. Set to 0 to switch the deflection "
                                       "check OFF entirely (designs are then accepted on strength alone).")
                r[2].number_input("Acceptance tolerance (% of target)", key="o_tolerance_pct",
                                  min_value=0.0, max_value=1.0, step=0.1,
                                  help="Relative. Applies to strength AND deflection. Accept if usage ≤ "
                                       "target × (1 + tolerance/100). E.g. target 100%, tolerance 1 → 101%; "
                                       "target 90%, tolerance 1 → 90.9%. Designs accepted above target are "
                                       "flagged 'within tolerance'.")
                r = st.columns(3)
                r[0].number_input("Alternates to report", key="o_n_alternates", min_value=0, max_value=30, step=1)
                r[1].number_input("Search time limit (min)", key="o_time_limit_min", min_value=1.0, step=1.0,
                                  help="The search stops here and the result is flagged as truncated. "
                                       "Final all-case verification is never cut short.")
                r[2].number_input("Evaluation cap", key="o_max_evals", min_value=500, step=1000,
                                  help="Hard stop on the number of screening analyses. Leave high and let "
                                       "the time limit govern; lower it only to force a quick run.")
                st.checkbox("Require a feasible base plate / anchor bolt layout "
                            "(base-plate poles only)", key="o_bp_on",
                            help="Constraint inside the search; ranking stays shaft-weight based. "
                                 "A shaft is only considered if its base across-flats and bottom wall "
                                 "allow a layout that passes: rule bolt circle, #18J bolts at 2.67d "
                                 "spacing, anchor bolt checks, 6.4.2. The search thickens the bottom "
                                 "tube or moves to a larger base when needed. Uses the Tab 7 settings and "
                                 "the baseline base reactions; every reported design is then re-checked "
                                 "with its own reactions. Compare plate options in Tab 7.")
                st.caption(bp_fy_note(p6) + " Change the finish in Tab 7.")
                _xml_bp6 = str(_gst6(p6, 'steel_pole_properties')[0].get('base_plate', '')).lower() == 'yes'
                if not _xml_bp6 and not spec6.embedment:
                    st.radio("This XML has **no base plate**, but the pole is not embedded "
                             "(foundation pole). Size a base plate in the search?",
                             ["Yes", "No"], key="o_bp_noxml", horizontal=True,
                             help="Yes: the search requires a feasible plate / 2.25 in anchor bolt "
                                  "layout (Tab 7 settings) exactly as for a base-plate pole. No: "
                                  "shaft only, no base plate rule.")
                st.markdown("**Special: bracket / vang clearance to slip joints**")
                from pole_layout import build_layout as _bl6
                _L6 = _bl6(spec6, base6, p6)
                _ko6, _ = ko_stations(_L6, tmp_path)
                st.checkbox("Enforce bracket / vang clearances in the search", key="o_ko_on",
                            help="Hard rule. Every candidate's slip joints (top of male to bottom of "
                                 "female) must clear each checked row of the table in Tab 8 · Pole "
                                 "View: no overlap, and at least the required distance to the slip "
                                 "joint above and below. The splice-height search skips splice "
                                 "positions that break a row. Edit the rows in Tab 8, click Update "
                                 "there, then run.")
                if _ko6:
                    st.dataframe(pd.DataFrame([{
                        "Item": s_.label, "From top (ft)": round(s_.from_top, 2),
                        "Above GL (ft)": round(_L6.agl_of(s_.from_top), 2), "Type": s_.kind,
                        "Height (in)": s_.height_in, "Clear above (ft)": s_.clr_above,
                        "Clear below (ft)": s_.clr_below} for s_ in _ko6]),
                        width="stretch", hide_index=True)
                else:
                    st.caption("No checked rows yet: set brackets/vangs or clearances in "
                               "Tab 8 · Pole View and click Update there. With no rows, enforcing "
                               "changes nothing.")
                st.markdown("**Arm connection width fit (thru-vangs)**")
                from arm_connection import rules_from_inputs as _ac_rules
                ac_table(_L6, tmp_path, p6)
                _ac6, _ac6_err = _ac_rules(ac_inputs(tmp_path))
                st.checkbox("Reject designs where an arm connection does not fit the pole", key="o_ac_on",
                            help="Hard rule. At each checked arm in Tab 8 · Pole View the candidate's "
                                 "pole across flats must be at least w_vang_outer + 2 × (wall + c), "
                                 "using that candidate's own diameter and wall at the arm (both walls "
                                 "inside a slip-joint lap). Set the bracket type and plates in Tab 8 "
                                 "and click Update there.")
                if _ac6:
                    st.dataframe(pd.DataFrame([{
                        "Item": r_.label, "From top (ft)": round(r_.from_top, 2),
                        "Above GL (ft)": round(_L6.agl_of(r_.from_top), 2),
                        "w vang outer (in)": r_.w_vang_outer, "c (in)": r_.c} for r_ in _ac6]),
                        width="stretch", hide_index=True)
                else:
                    st.caption("No arm connections checked yet: set a bracket type in Tab 8 · Pole View "
                               "and click Update there. With no rows, this changes nothing.")
                for e_ in _ac6_err:
                    st.warning(f"Not enforced — {e_}")
                st.markdown("**Special: custom shaft layout**")
                from custom_layout import default_from_spec as _cs_def
                _cs6 = st.session_state.get(f"cs_{os.path.basename(tmp_path)}") or _cs_def(spec6)
                st.checkbox("Optimize the custom shaft layout from Tab 8 (fixed count and joints; "
                            "exact lengths or flexible ranges)",
                            key="o_cs_on",
                            help="Only this layout is searched: the shaft count, the fabricated "
                                 "lengths of tubes 1..n-1 and each joint's slip/flange type are "
                                 "fixed; the bottom tube takes the rest of the height. The optimizer "
                                 "still chooses tip/base diameters, taper and wall thicknesses. "
                                 "Overrides the fixed-bottom option and the joint settings above. "
                                 "Edit it in Tab 8 · Pole View and click Update layout there.")
                _flex6 = _cs6.get("mode") == "Flexible ranges"
                if _flex6:
                    _rng6 = [((L, L) if lk else (mn_, mx_)) for L, mn_, mx_, lk in
                             zip(_cs6["lengths"], _cs6.get("mins", []), _cs6.get("maxs", []),
                                 _cs6.get("locks", []))]
                    st.caption(f"Tab 8 layout (flexible): {_cs6['n']} shafts · " + " / ".join(
                        (f"{a_:g} ft locked" if a_ == b_ else f"{a_:g}–{b_:g} ft") + f" ({j.lower()})"
                        for (a_, b_), j in zip(_rng6, _cs6["joints"])) + " / bottom = rest")
                else:
                    st.caption(f"Tab 8 layout (exact): {_cs6['n']} shafts · " + (" / ".join(
                        f"{L:g} ft ({j.lower()})" for L, j in zip(_cs6["lengths"], _cs6["joints"]))
                        + " / bottom = rest" if _cs6["n"] > 1 else "single shaft"))
                st.markdown("**Shaft count**")
                _fc = st.columns([1.4, 1])
                _fc[0].checkbox("Fix the number of shafts", key="o_fixn_on",
                                help="Search only this shaft count (the 2% extra-segment rule no "
                                     "longer applies). Ignored when the custom layout is used, which "
                                     "sets the count itself.")
                _fc[1].number_input("Shafts", min_value=1, max_value=6, step=1, key="o_fixn")
                st.checkbox("Live candidate log", key="o_log_all",
                            help="Show every candidate in a scrollable table while the search runs "
                                 "(pass / fail / rejected, weight vs baseline, tube usages).")
                _bc6 = st.columns([1, 1, 2])
                go_run = _bc6[0].form_submit_button("▶ Run optimizer", type="primary")
                go_feas = _bc6[1].form_submit_button(
                    "🔎 Check feasibility",
                    help="Sweeps the tip/base grid with the fast pre-screen (seconds, no analysis): "
                         "which pairs can work, what blocks the rest, and the values each rule "
                         "needs. Also runs automatically when you press Run; if no pair can work "
                         "the run is not started.")

            def _pos(txt):
                out = []
                for x in str(txt).replace(";", ",").split(","):
                    x = x.strip()
                    if x:
                        out.append(int(float(x)))
                return out

            def _bp_rules(p_, S_):
                return bp_rules_from_state(p_)

            def _make_C6():
                """OptConstraints from the submitted Tab 6 form (+ Tab 7 / Tab 8 rows)."""
                S = st.session_state
                ov = {k: 'flange' for k in _pos(S.o_flange_at)}
                ov.update({k: 'slip' for k in _pos(S.o_slip_at)})
                tl_map = {}
                for i in range(1, 5):
                    ti = S.get(f"o_rule_t_{i}", 0.0)
                    li = S.get(f"o_rule_l_{i}", 0.0)
                    if ti and li and float(ti) > 0 and float(li) > 0:
                        tl_map[round(float(ti), 4)] = round(float(li), 2)
                # (o_thick_len_rules was removed in favour of the structured
                # rule_t_1..4 / rule_l_1..4 inputs — no fallback needed)

                # ── Coarse tube-length grid ───────────────────────────────
                # The default coarse_len_values (53–60 ft) suit tall poles
                # where each tube is ~53–60 ft. For shorter poles (e.g.
                # 110 ft) two 53 ft uppers already leave only 4 ft for the
                # bottom tube — below min_tube — so no 3-tube layouts exist.
                #
                # Fix: span coarse values from just above min_tube all the
                # way to min(len_special_max, H − min_tube). Short values
                # enable multi-tube layouts on short poles; long values keep
                # 2-tube layouts feasible.  The optimizer's _layouts() then
                # combines them — e.g. (55 ft, 20 ft) upper pair on a 110 ft
                # pole is valid: bottom = 35 ft ≥ min_tube.
                _H6  = spec6.total_length
                _mt6 = float(S.o_min_tube)
                _ls6 = float(S.o_len_special_max)
                # Hard upper bound: leave at least min_tube for the bottom tube
                _max_c = min(_ls6, _H6 - _mt6)
                _min_c = max(_mt6 + 2.5, 15.0)
                if _max_c > _min_c:
                    _span = _max_c - _min_c
                    # ~6 steps; round step to nearest 2.5 ft
                    _step = max(5.0, round(_span / 6 / 2.5) * 2.5)
                    _cv = []
                    _v = _min_c
                    while _v <= _max_c + 1e-6:
                        _cv.append(round(_v, 2))
                        _v += _step
                    # always include len_preferred and len_special_max
                    for _extra in (float(S.o_len_preferred), _ls6):
                        if _min_c <= _extra <= _max_c:
                            _cv.append(_extra)
                    _coarse6 = tuple(sorted(set(_cv)))
                else:
                    _coarse6 = (round(_max_c, 2),)

                C6 = OptConstraints(
                    tip_min=S.o_tip_min, tip_max=S.o_tip_max, tip_inc=S.o_tip_inc,
                    base_min=S.o_base_min, base_max=S.o_base_max, base_inc=S.o_base_inc,
                    t_min=S.o_t_min, t_max=S.o_t_max, t_inc=S.o_t_inc,
                    t_list=([float(x) for x in S.o_t_list.split(",") if x.strip()]
                            if S.o_t_mode == "User list only" else None),
                    taper_min=S.o_taper_min, taper_max=S.o_taper_max, max_wt=S.o_max_wt,
                    bend_radius_factor=BR, fy=S.o_fy, max_segments=int(S.o_max_segments),
                    len_preferred=S.o_len_preferred, len_normal_max=S.o_len_normal_max,
                    len_special_max=S.o_len_special_max, min_tube=S.o_min_tube,
                    max_len_by_thick=tl_map,
                    thick_len_mode=('gte' if S.o_thick_len_mode == "Thickness and heavier (>=)" else 'exact'),
                    fix_bottom=bool(S.o_fix_bottom), bottom_length=float(S.o_bottom_length),
                    bottom_mode=('exact' if S.o_bottom_mode == 'exactly L' else 'max'),
                    joint_default=S.o_joint_default, joint_overrides=ov,
                    lap_factor=S.o_lap_factor, lap_round=S.o_lap_round,
                    slip_clearance=2.0 * S.o_slip_clearance, min_slip_above_gl=S.o_min_slip_above_gl,
                    strength_target=float(S.o_strength_target), defl_target=S.o_defl_target,
                    tolerance_pct=float(S.o_tolerance_pct),
                    fab_penalty_pct=float(S.o_fab_penalty_pct),
                    n_alternates=int(S.o_n_alternates),
                    shear_mode=SHEAR, lap_stiffness=LAP,
                    time_limit_s=float(S.o_time_limit_min) * 60.0,
                    max_evaluations=int(S.o_max_evals),
                    coarse_len_values=_coarse6,
                    bp_rules=(_bp_rules(p6, S) if (S.o_bp_on and (_xml_bp6 or spec6.embedment or
                                                                  S.get("o_bp_noxml", "Yes") == "Yes"))
                              else None),
                    keepout=(_ko6 if S.get("o_ko_on") else []),
                    arm_fit=(_ac6 if S.get("o_ac_on") else []))
                if S.get("o_fixn_on"):
                    C6.n_segments_fixed = int(S.o_fixn)
                    C6.max_segments = max(C6.max_segments, int(S.o_fixn))
                if S.get("o_cs_on"):
                    # custom layout: fixed count / joints (joint k below tube k, counted
                    # from the bottom as 1 = lowest joint for joint_overrides); exact
                    # lengths, or per-tube ranges in flexible mode
                    _n6 = int(_cs6["n"])
                    C6.n_segments_fixed = _n6
                    if _flex6:
                        C6.custom_uppers = None
                        C6.tube_len_ranges = tuple((float(a_), float(b_)) for a_, b_ in _rng6)
                    else:
                        C6.custom_uppers = tuple(float(x) for x in _cs6["lengths"])
                    C6.joint_overrides = {_n6 - 1 - k: ("flange" if j.lower().startswith("f") else "slip")
                                          for k, j in enumerate(_cs6["joints"])}
                    C6.max_segments = max(C6.max_segments, _n6)
                    C6.fix_bottom = False
                return C6

            def _launch(C6):
                S = st.session_state

                # Run in a background worker owned by the server (run_tracker):
                # switching windows, a dropped websocket, reloading the page or
                # clicking other controls no longer kills the run.
                _busy = [r_ for r_ in RT.active_runs() if r_.meta.get("file") == tmp_path]
                if _busy:
                    st.warning(f"A run on this XML is already going ({_busy[0].id}). Stop it below "
                               "before starting another.")
                else:
                    _log_on = bool(S.o_log_all)

                    def _factory(run_, _b=base6, _s=spec6, _c=C6, _l=_log_on, _O=Optimizer):
                        return _O(_b, _s, _c, run_.progress, log_all=_l)

                    def _finish(run_, opt_, res_, _c=C6, _f=tmp_path, _w=w_base, _b=base6, _s=spec6):
                        out_ = dict(res=res_, C=_c, log=opt_.log, file=_f, w_base=_w, run_id=run_.id)
                        if res_.get("winner") is None and not run_.stop_event.is_set():
                            # no design: diagnose in the worker (map, needed values,
                            # rule-by-rule test, closest design) -- about 15-90 s
                            import diagnostics as _D
                            try:
                                out_["nodesign"] = _D.no_design_report(
                                    _b, _s, _c, diag=res_.get("diag"),
                                    progress=lambda f_, m_: run_.progress(0.99, m_))
                            except Exception as e_:
                                out_["nodesign_err"] = f"{type(e_).__name__}: {e_}"
                        return out_

                    _settings = {k_: S[k_] for k_ in list(S.keys()) if str(k_).startswith("o_")
                                 and isinstance(S[k_], (int, float, str, bool))}
                    _run = RT.start(
                        label=f"{uploaded.name} · {spec6.total_length:g} ft",
                        meta=dict(file=tmp_path, file_name=uploaded.name, w_base=w_base,
                                  time_limit_s=C6.time_limit_s, log_on=_log_on),
                        factory=_factory, finish=_finish, settings=_settings)
                    S["opt_run_id"] = _run.id
                    st.query_params["run"] = _run.id
                    for k_ in ("opt_result", "opt_pick", "opt_pickable", "opt_collected"):
                        S.pop(k_, None)

            if go_run or go_feas:
                S = st.session_state
                C6 = _make_C6()
                import diagnostics as _D6
                with st.spinner("Checking which tip/base pairs can work (fast pre-screen, no analysis)…"):
                    try:
                        _rep6 = _D6.pre_run_report(base6, spec6, C6)
                    except Exception as e_:
                        _rep6 = None
                        st.warning(f"Feasibility check failed ({type(e_).__name__}: {e_}); "
                                   "the run is started anyway.")
                S["opt_feas"] = dict(file=tmp_path, rep=_rep6, C=C6, blocked=False, show=True)
                if go_run:
                    if _rep6 is not None and _rep6["fmap"]["n_ok"] == 0:
                        S["opt_feas"]["blocked"] = True
                    else:
                        S["opt_feas"]["show"] = bool(go_feas)
                        _launch(C6)

            # ── feasibility check result (Check feasibility, or Run blocked) ──
            import diag_ui as _DU
            _F6 = st.session_state.get("opt_feas")
            if st.session_state.get("opt_applied_note"):
                st.info(st.session_state.pop("opt_applied_note"))
            if _F6 and _F6.get("file") == tmp_path and _F6.get("rep"):
                _fm6 = _F6["rep"]["fmap"]
                if _F6.get("blocked"):
                    st.subheader("Run not started: no design can pass")
                    _DU.feasibility_panel(_F6["rep"], key="feas_blk", blocked=True)
                    _rb = st.columns([1, 1, 2])
                    if _rb[0].button("Run anyway", key="feas_run_anyway",
                                     help="The pre-screen tries a few representative tube layouts per "
                                          "pair; the search tries many more. Run anyway if you think a "
                                          "layout it did not try could work."):
                        _F6["blocked"] = False
                        _launch(_F6["C"])
                        st.rerun()
                    if _rb[1].button("Dismiss", key="feas_dismiss"):
                        st.session_state.pop("opt_feas", None)
                        st.rerun()
                elif _F6.get("show"):
                    with st.expander(f"Feasibility check: {_fm6['n_ok']} of {_fm6['n_pairs']} tip/base "
                                     "pairs can work", expanded=True):
                        _DU.feasibility_panel(_F6["rep"], key="feas_chk")
                else:
                    st.caption(f"Feasibility check before the run: {_fm6['n_ok']} of {_fm6['n_pairs']} "
                               f"tip/base pairs can work ({_F6['rep']['seconds']:.1f} s).")

            with st.expander("🛠 Troubleshoot", expanded=False):
                st.caption("Uses the settings last submitted with Run or Check feasibility. Nothing "
                           "here changes your settings unless you click an Apply button.")
                _tc = st.columns([1, 1.4, 1])
                if _tc[0].button("Which rule blocks?", key="ts_relax",
                                 help="Switches off ONE rule at a time and repeats the fast "
                                      "pre-screen (about 5-15 s)."):
                    import diagnostics as _D7
                    with st.spinner("Testing each rule on its own…"):
                        _C7 = _make_C6()
                        _m7 = _D7.feasibility_map(base6, spec6, _C7)
                        st.session_state["ts_relax_rows"] = dict(
                            file=tmp_path, rows=_D7.rule_relaxation(base6, spec6, _C7, _m7),
                            n_ok=_m7["n_ok"], n_pairs=_m7["n_pairs"])
                import diagnostics as _D8
                _rules8 = _D8.active_rules(_make_C6())
                _sel8 = _tc[1].selectbox("Relax this rule", _rules8, key="ts_rule",
                                         format_func=lambda r_: _D8.RULES.get(r_, r_))
                if _tc[2].button("Find the closest design", key="ts_closest",
                                 help="A short search (about 1-2 min) with only the selected rule "
                                      "relaxed: the lightest design that breaks just that rule, and "
                                      "by how much."):
                    with st.spinner("Short search with one rule relaxed…"):
                        st.session_state["ts_closest_res"] = dict(
                            file=tmp_path, c=_D8.closest_design(base6, spec6, _make_C6(), _sel8))
                _tr = st.session_state.get("ts_relax_rows")
                if _tr and _tr.get("file") == tmp_path:
                    st.markdown(f"**Which rule blocks?** (now {_tr['n_ok']} of {_tr['n_pairs']} pairs pass)")
                    _DU.relax_table(_tr["rows"])
                _tcl = st.session_state.get("ts_closest_res")
                if _tcl and _tcl.get("file") == tmp_path:
                    _DU.closest_view(_tcl["c"])
                _Rl = st.session_state.get("opt_result")
                if _Rl and _Rl.get("file") == tmp_path and (_Rl["res"].get("diag") or {}):
                    st.markdown("**Last run: pre-screen rejections**")
                    st.markdown("\n".join(f"- {x}" for x in _D8.summary_lines(_Rl["res"]["diag"])))
                    _ex = (_Rl["res"]["diag"] or {}).get("examples") or {}
                    if _ex:
                        st.dataframe(pd.DataFrame([{
                            "Reason": _DU._label(k_), "Example tip / base (in)": f"{v_['tip']:g} / {v_['base']:g}",
                            "Layout": v_.get("layout") or "—", "Detail": v_.get("detail", "")}
                            for k_, v_ in _ex.items()]), width="stretch", hide_index=True)

            # ── attach to this file's run (new, still going, or finished) ──
            S = st.session_state
            _rid = S.get("opt_run_id") or st.query_params.get("run")
            _run = RT.get(_rid)
            if _run is not None and _run.meta.get("file") != tmp_path:
                _run = None
            if _run is None:
                # re-attach after a session reset: newest run on this same XML
                # that is still going, or finished and not yet loaded here
                for r_ in RT.runs_for_file(tmp_path):
                    if r_.alive or (r_.result is not None and not S.get("opt_result")):
                        _run = r_
                        break
            if _run is not None:
                S["opt_run_id"] = _run.id
                if _run.alive:
                    st.subheader("Running")
                    live_run_panel(_run.id)
                else:
                    if _run.result is not None and S.get("opt_collected") != _run.id:
                        S["opt_result"] = _run.result
                        S["opt_collected"] = _run.id
                        S.pop("opt_pick", None)
                        S.pop("opt_pickable", None)
                    if _run.status == "error" and S.get("opt_err_seen") != _run.id:
                        st.error(f"Run {_run.id} failed in phase **{_run.phase}** after "
                                 f"{((_run.ended or _time.time()) - _run.started) / 60:.1f} min: "
                                 f"{_run.error}. Full traceback and trace below in **Run tracker & "
                                 "error log**.")
                        with st.expander("Traceback", expanded=True):
                            st.code(_run.tb or "")
                        if st.button("Dismiss error", key="opt_err_dismiss"):
                            S["opt_err_seen"] = _run.id
                            st.rerun()
                    elif _run.status == "stopped" and S.get("opt_collected") == _run.id:
                        st.info(f"Run {_run.id} was stopped by you after "
                                f"{((_run.ended or _time.time()) - _run.started) / 60:.1f} min; the "
                                "designs below are the ones found and verified before the stop.")

            R = st.session_state.get("opt_result")
            if R and R["file"] == tmp_path:
                res, C6 = R["res"], R["C"]
                B = res["baseline"]
                if res.get("truncated"):
                    st.warning(f"⚠️ Search stopped early — {res.get('trunc_reason') or 'limit reached'} — before all candidate "
                               "combinations were examined. The designs below passed full verification, "
                               "but a lighter design may exist. Raise the limit, or narrow the diameter "
                               "ranges around the best result and re-run.")
                    if res.get("lb_remaining") and res.get("winner"):
                        lbw, ww = res["lb_remaining"], res["winner"].weight
                        if lbw < ww:
                            st.info(f"Bound on what was missed: combinations are searched in lower-bound "
                                    f"order, so no unexamined design can weigh less than **{lbw:,.0f} lb**. "
                                    f"The recommended design is {ww:,.0f} lb, so an unexamined design could "
                                    f"at best be {(1 - lbw / ww) * 100:.1f}% lighter.")
                        else:
                            st.info(f"No unexamined combination can weigh less than {lbw:,.0f} lb, which is "
                                    f"heavier than the recommended {ww:,.0f} lb — the result is optimal for "
                                    "these constraints despite the early stop.")
                elif res.get("winner") is None:
                    st.caption(f"Search finished in {res['elapsed']:.0f} s ({res['n_evals']:,} screening "
                               "evaluations).")
                else:
                    st.success(f"Search completed in {res['elapsed']:.0f} s ({res['n_evals']:,} screening "
                               "evaluations): every combination in the ranges was sized or ruled out.")
                st.caption(f"Screening cases: {', '.join(res['screen_cases'])}. Every reported design "
                           "was re-checked on ALL load cases, full mesh.")

                st.subheader("Baseline and seed")
                k = st.columns(4)
                k[0].metric("Baseline shaft weight (engine)", f"{B['weight']:,.0f} lb")
                k[1].metric("Baseline max strength / deflection",
                            f"{B['strength']:.2f}% / " + (f"{B['defl']:.2f}%" if B['defl'] is not None else "—"))
                if B['seed_weight'] is not None:
                    k[2].metric("Seed after sizing", f"{B['seed_weight']:,.0f} lb",
                                f"{B['seed_weight'] - B['weight']:+,.0f} lb", delta_color="inverse")
                k[3].metric("Acceptance limit", f"{C6.strength_limit():.2f}% strength")
                st.caption(f"Seed: {B['seed_note']}.")

                if C6.defl_target <= 0:
                    st.error("Deflection target is 0, so the deflection check was DISABLED for this run. "
                             "Designs below were accepted on strength alone and may exceed the deflection "
                             "limits in the XML. Set the target to 100 to enforce them.")
                win = res["winner"]
                if win is None:
                    if res.get("bp_rejected"):
                        st.error(f"All {len(res['bp_rejected'])} verified shaft designs were rejected by the "
                                 "base plate check with their own reactions: their base is too small to fit "
                                 "enough anchor bolts on the rule bolt circle.")
                    # warnings about the XML itself (shown only when they apply)
                    _xw = []
                    if not _xml_bp6 and not spec6.embedment:
                        _xw.append("The XML has **no base plate** although the pole is not embedded. The base "
                                   "plate rule was " + ("**on** for this run (you answered Yes)."
                                                        if C6.bp_rules is not None else "**off** for this run."))
                    if (B.get('strength') or 0) > 100 or (B.get('defl') or 0) > 100:
                        _xw.append(f"The XML design itself is at {B['strength']:.1f}% strength / "
                                   + (f"{B['defl']:.1f}%" if B.get('defl') is not None else "—")
                                   + " deflection, so its geometry is not a usable starting point.")
                    try:
                        from geometry import w_over_t as _wot
                        _wmax = max((_wot(tb['d_bot'], tb['thickness'], BR), tb['tube_no']) for tb in lay6)
                        if _wmax[0] > C6.max_wt + 1e-9:
                            _xw.append(f"The XML design has w/t {_wmax[0]:.1f} in tube {_wmax[1]} "
                                       f"(limit {C6.max_wt:g}).")
                    except Exception:
                        pass
                    if getattr(C6, "keepout", None):
                        from keepout import zone_conflict as _zc
                        for tb in lay6[:-1]:
                            if tb['joint_type'] == 'slip':
                                _zt, _zb = tb['lap_top'], tb['lap_bottom']
                            elif tb['joint_type'] == 'flange':
                                _zt = _zb = tb['end']
                            else:
                                continue
                            for st_ in C6.keepout:
                                _w = _zc(_zt, _zb, st_)
                                if _w:
                                    _xw.append(f"The XML design's {tb['joint_type']} joint below tube "
                                               f"{tb['tube_no']} ({_zt:.2f}–{_zb:.2f} ft from top) is inside "
                                               f"the {st_.label} clearance zone: {_w}.")
                    _DU.nodesign_view(res, R.get("nodesign"), key="nd", xml_warnings=_xw)
                    if R.get("nodesign_err"):
                        st.caption(f"The detailed diagnosis failed: {R['nodesign_err']}. Use 🛠 Troubleshoot.")
                else:
                    sw = summarize(win, C6)
                    st.subheader("Recommended design")
                    k = st.columns(5)
                    k[0].metric("Shaft weight", f"{win.weight:,.0f} lb",
                                f"{win.weight - B['weight']:+,.0f} lb vs baseline", delta_color="inverse")
                    k[1].metric("Saving vs baseline", f"{(1 - win.weight / B['weight']) * 100:.1f}%")
                    k[2].metric("Max strength", f"{win.strength:.2f}%")
                    k[3].metric("Max deflection", f"{win.defl:.2f}%" if win.defl is not None else "—")
                    k[4].metric("Governs", win.gov_check)
                    if win.baseplate:
                        bb = win.baseplate['best']
                        st.info(f"Base plate feasible: lightest layout {bb['n']} × #18J, {bb['t']:g} in plate, "
                                f"{(bb['total_wt'] or bb['plate_wt']):,.0f} lb plate + bolts. "
                                "**Go to Tab 7 · Base Plate** to compare all plate / anchor bolt options "
                                "for this or any other design.")
                    if res.get('bp_rejected'):
                        st.warning(f"{len(res['bp_rejected'])} lighter shaft(s) rejected: no feasible base plate / "
                                   "anchor bolt layout within the spacing rule.")
                    if sw["acceptance"] == "within tolerance":
                        st.info(f"Accepted within the {C6.tolerance_pct:g}% tolerance (usage above the "
                                f"{C6.strength_target:g}% target).")
                    if getattr(C6, "keepout", None):
                        from pole_layout import build_layout as _blw
                        from keepout import check as _kchk
                        _Lw = _blw(win.spec)
                        from keepout import all_joints as _aj
                        _rw = _kchk(C6.keepout, _aj(_Lw))
                        _nb = sum(r_.ok is False for r_ in _rw)
                        (st.success if _nb == 0 else st.error)(
                            f"Bracket / vang clearances enforced ({len(C6.keepout)} rows): "
                            + ("recommended design clears all of them." if _nb == 0
                               else f"{_nb} row(s) fail — please report this."))
                        with st.expander("Clearance check of the recommended design"):
                            st.dataframe(pd.DataFrame([{
                                "Item": r_.station.label, "From top (ft)": r_.station.from_top,
                                "Gap to joint above (ft)": r_.gap_above,
                                "Need above (ft)": r_.station.clr_above,
                                "Gap to joint below (ft)": r_.gap_below,
                                "Need below (ft)": r_.station.clr_below,
                                "Result": "✓ OK" if r_.ok else "✗ " + r_.reason,
                            } for r_ in _rw]).round(2), width="stretch", hide_index=True)
                            st.caption("Slip joints of this design (from top): " + ", ".join(
                                f"#{j_.no} {j_.top_from_top:.2f}–{j_.bot_from_top:.2f}"
                                for j_ in _Lw.slip_joints))
                    if getattr(C6, "arm_fit", None):
                        from arm_connection import check_all as _ac_chk
                        _arw = [r_ for r_ in _ac_chk(ac_inputs(tmp_path), win.spec) if r_.ok is not None]
                        _anb = sum(r_.ok is False for r_ in _arw)
                        (st.success if _anb == 0 else st.error)(
                            f"Arm connection width fit enforced ({len(C6.arm_fit)} arms): "
                            + ("every thru-vang fits the recommended design." if _anb == 0
                               else f"{_anb} arm(s) fail — please report this."))
                        with st.expander("Arm connection width fit of the recommended design"):
                            st.dataframe(pd.DataFrame([{
                                "Item": r_.inp.label, "From top (ft)": r_.inp.from_top,
                                "Pole section": r_.sec.tube, "Pole AF (in)": r_.sec.d_af,
                                "Wall (in)": r_.sec.t_eff, "AF needed (in)": r_.d_min,
                                "Margin (in)": r_.margin,
                                "Result": "✓ OK" if r_.ok else "✗ " + r_.reason} for r_ in _arw]).round(3),
                                width="stretch", hide_index=True)
                    with st.expander("What limits this design (rules at or near their limit)"):
                        from pole_layout import build_layout as _blb
                        _Lb = _blb(win.spec)
                        _lb_rows = []

                        def _lim(rule, value, limit, margin, unit, near):
                            _lb_rows.append({"Rule": rule, "Value": value, "Limit": limit,
                                             "Margin": f"{margin:+.2f} {unit}",
                                             "At limit": "●" if margin <= near else ""})
                        _lim("Taper (in/ft)", f"{win.spec.taper:.4f}", f"≤ {C6.taper_max:g}",
                             C6.taper_max - win.spec.taper, "in/ft", 0.005)
                        _lim("Strength usage", f"{win.strength:.2f}%", f"≤ {C6.strength_target:g}%",
                             C6.strength_target - win.strength, "%", 0.5)
                        if win.defl is not None:
                            _lim("Deflection usage", f"{win.defl:.2f}%", f"≤ {C6.defl_target:g}%",
                                 C6.defl_target - win.defl, "%", 0.5)
                        _lay_b = win.spec.layout()
                        _rngs = list(getattr(C6, "tube_len_ranges", None) or [])
                        for k_, tb_ in enumerate(_lay_b):
                            last_ = k_ == len(_lay_b) - 1
                            lo_, hi_ = ((_rngs[k_] if k_ < len(_rngs) else (C6.min_tube, C6.len_special_max))
                                        if not last_ else (C6.min_tube, C6.len_special_max))
                            m_ = min(tb_["length"] - lo_, hi_ - tb_["length"])
                            _lim(f"Tube {tb_['tube_no']} length" + (" (bottom)" if last_ else ""),
                                 f"{tb_['length']:.2f} ft", f"{lo_:g}–{hi_:g} ft", m_, "ft", 0.25)
                        if getattr(C6, "arm_fit", None):
                            from arm_connection import section_at as _ac_sec, d_af_min as _ac_dmin
                            for r_ in C6.arm_fit:
                                sc_ = _ac_sec(win.spec, r_.from_top)
                                need_ = _ac_dmin(r_.w_vang_outer, sc_.t_eff, r_.c)
                                _lim(f"{r_.label} thru-vang width", f"{sc_.d_af:.2f} in AF",
                                     f"≥ {need_:.2f} in", sc_.d_af - need_, "in", 0.25)
                        if getattr(C6, "keepout", None):
                            from keepout import all_joints as _ajb, check as _kcb
                            for r_ in _kcb(C6.keepout, _ajb(_Lb)):
                                s_ = r_.station
                                if s_.span:
                                    ms = []
                                    for j_ in _ajb(_Lb):
                                        if j_.bot_from_top <= s_.span[0] + 1e-9:
                                            ms.append(s_.span[0] - j_.bot_from_top)
                                        elif j_.top_from_top >= s_.span[1] - 1e-9:
                                            ms.append(j_.top_from_top - s_.span[1])
                                    if ms:
                                        _lim(s_.label, f"span {s_.span[0]:.2f}–{s_.span[1]:.2f} ft",
                                             "no joint inside", min(ms), "ft", 0.25)
                                    continue
                                if r_.gap_above is not None and s_.clr_above > 0:
                                    _lim(f"{s_.label}: joint above", f"{r_.gap_above:.2f} ft",
                                         f"≥ {s_.clr_above:g} ft", r_.gap_above - s_.clr_above, "ft", 0.25)
                                if r_.gap_below is not None and s_.clr_below > 0:
                                    _lim(f"{s_.label}: joint below", f"{r_.gap_below:.2f} ft",
                                         f"≥ {s_.clr_below:g} ft", r_.gap_below - s_.clr_below, "ft", 0.25)
                        st.dataframe(pd.DataFrame(_lb_rows), hide_index=True, width="stretch")
                        st.caption("● = at or within a small margin of its limit (taper 0.005 in/ft, "
                                   "usage 0.5%, lengths and clearances 0.25 ft): these are the rules "
                                   "stopping a lighter design.")
                    for f_, v_ in (("tip", sw["D tip (in)"]), ("base", sw["D base (in)"])):
                        lim = (C6.tip_min, C6.tip_max) if f_ == "tip" else (C6.base_min, C6.base_max)
                        if abs(v_ - lim[0]) < 1e-6 or abs(v_ - lim[1]) < 1e-6:
                            st.warning(f"{f_.capitalize()} diameter {v_} in is at the edge of the search "
                                       f"range {lim}. A lighter design may exist outside it.")
                    cols = [{
                        "tube #": t['tube_no'], "length (ft)": t['length'], "thickness (in)": t['thickness'],
                        "D top (in)": round(t['d_top'], 3), "D bot (in)": round(t['d_bot'], 3),
                        "joint below": t['joint_type'], "lap (ft)": t['lap'],
                        "height AGL of tube top (ft)": round(win.spec.groundline_rel - t['start'], 2),
                    } for t in win.spec.layout()]
                    if C6.max_len_by_thick:
                        for row in cols:
                            cap_val = C6.max_length_for_thickness(row["thickness (in)"])
                            row["max allowed length (ft)"] = f"{cap_val:g}" if cap_val is not None else "—"
                    st.dataframe(pd.DataFrame(cols), width="stretch", hide_index=True)
                    if C6.max_len_by_thick:
                        sym_ = "≥" if C6.thick_len_mode == 'gte' else "="
                        st.caption(f"**Enforced thickness-length constraints:** " +
                                   ", ".join(f"t {sym_} {tk:g}\" ≤ {ml:g} ft" for tk, ml in sorted(C6.max_len_by_thick.items())))
                    st.caption(
                        f"**Total pole length {win.spec.total_length:.2f} ft — identical to the baseline "
                        f"({spec6.total_length:.2f} ft).** The tube lengths sum to "
                        f"{sum(t['length'] for t in win.spec.layout()):.2f} ft against "
                        f"{sum(t['length'] for t in lay6):.2f} ft for the baseline; the difference is lap "
                        "steel, which changes with the number and size of the slip joints.")
                    lc_w = length_class(win.spec, C6)
                    st.caption(f"Taper {win.spec.taper:.5f} in/ft (derived). Length class: "
                               f"**{lc_w['label']}**. {res.get('winner_variants', 0)} other tube-length "
                               "arrangements of the same diameters and walls also pass; the one shown ranks "
                               "first under the fabrication rules.")

                # ---- fabrication rule table
                st.subheader(f"Fabrication rules (X = {C6.fab_penalty_pct:g}%)")
                _ft = pd.DataFrame(res.get("fab_table", []))
                st.dataframe(_ft.astype(object).where(_ft.notna(), "—"), width="stretch", hide_index=True)
                st.caption("Per segment count: lightest verified standard, short-tube and long-tube design, "
                           f"and which one is used (short-tube needs ≥ {_opt_mod.NOISE_PCT:g}% saving over "
                           "standard, long tube ≥ X% over the best design without one). The last column "
                           "applies the extra-segment rule (≥ X% per extra segment). — = no verified design of that "
                           "class (none possible, or outside the search margin of the best design).")

                # ---- design scatter
                kept = sorted(res.get("kept", []), key=lambda e: e.weight)
                if win is not None:
                    alts = [a for a, _, _ in res["alternates"]]
                    ranked = [win] + alts
                    others = [e for e in kept if all(e is not r_ for r_ in ranked)]
                    labels = {id(win): "Recommended"}
                    for i, a in enumerate(alts):
                        labels[id(a)] = f"Rank {i + 2}"
                    for e in others:
                        labels[id(e)] = f"Other · {e.weight:,.0f} lb · D {e.design.tip}/{e.design.base}"
                    pickable = ranked + others
                    for e in res.get("dropped", []):
                        labels[id(e)] = f"Not used (long-tube rule) · {e.weight:,.0f} lb"
                    pickable += list(res.get("dropped", []))
                    st.session_state["opt_pickable"] = dict(
                        file=tmp_path, items=[(labels[id(e_)], e_) for e_ in pickable])
                    gu = lambda e: max(e.strength, e.defl or 0.0)

                    st.subheader("Design map — every fully verified design")
                    fig = go.Figure()
                    fig.add_vline(x=C6.strength_target, line_dash="dash", line_color=SB["danger"],
                                  annotation_text="target")
                    if C6.tolerance_pct > 0:
                        fig.add_vline(x=C6.strength_limit(), line_dash="dot", line_color=SB["warning"],
                                      annotation_text="tolerance")
                    colors = {1: "#8399a3", 2: "#3d98d3", 3: "#1ea23c", 4: "#e08d17", 5: "#ed352c", 6: "#6cb8e6"}
                    symbols = {"standard": "circle", "short": "triangle-up", "long": "circle-open"}
                    idx_of = {id(e): i for i, e in enumerate(pickable)}
                    def hover(e):
                        s_ = summarize(e, C6)
                        return (f"<b>{labels[id(e)]}</b><br>{e.weight:,.0f} lb "
                                f"({(e.weight / B['weight'] - 1) * 100:+.1f}% vs baseline)<br>"
                                f"D {s_['D tip (in)']} / {s_['D base (in)']} in, taper {s_['taper (in/ft)']}<br>"
                                f"tubes {s_['tube lengths (ft)']} ft<br>t {s_['thickness (in)']} in<br>"
                                f"strength {e.strength:.2f}%, defl "
                                + (f"{e.defl:.2f}%" if e.defl is not None else "—")
                                + f"<br>governs: {e.gov_check}")
                    for n_ in sorted({e.design.n for e in kept}):
                        for lcls in ("standard", "short", "long"):
                            grp = [e for e in kept if e.design.n == n_ and
                                   length_class(e.spec, C6)['cls'] == lcls]
                            if not grp:
                                continue
                            lng = lcls == "long"
                            fig.add_trace(go.Scatter(
                                x=[gu(e) for e in grp], y=[e.weight for e in grp], mode="markers",
                                name=f"{n_} seg · {lcls}",
                                marker=dict(size=9, color=colors.get(n_, SB["text_muted"]),
                                            symbol=symbols[lcls],
                                            line=dict(width=2 if lng else 0.5, color=colors.get(n_, SB["text_muted"]))),
                                customdata=[idx_of[id(e)] for e in grp],
                                hovertext=[hover(e) for e in grp], hoverinfo="text"))
                    drp = list(res.get("dropped", []))
                    if drp:
                        fig.add_trace(go.Scatter(
                            x=[gu(e) for e in drp], y=[e.weight for e in drp], mode="markers",
                            name="not used (long-tube rule)",
                            marker=dict(size=8, color="#8399a3", symbol="x"),
                            customdata=[idx_of[id(e)] for e in drp],
                            hovertext=[hover(e) for e in drp], hoverinfo="text"))
                    fig.add_trace(go.Scatter(
                        x=[gu(a) for a in alts], y=[a.weight for a in alts], mode="text",
                        text=[str(i + 2) for i in range(len(alts))], textposition="top center",
                        showlegend=False, hoverinfo="skip"))
                    fig.add_trace(go.Scatter(
                        x=[gu(win)], y=[win.weight], mode="markers+text", name="Recommended",
                        marker=dict(size=18, color="#f26526", symbol="diamond", line=dict(width=1.5, color=SB["text"])),
                        text=["1"], textposition="middle center", customdata=[idx_of[id(win)]],
                        hovertext=[hover(win)], hoverinfo="text"))
                    fig.add_trace(go.Scatter(
                        x=[max(B['strength'], B['defl'] or 0)], y=[B['weight']], mode="markers",
                        name="Baseline (XML)", marker=dict(size=18, color=SB["danger"], symbol="star"),
                        hovertext=[f"<b>Baseline</b><br>{B['weight']:,.0f} lb<br>strength "
                                   f"{B['strength']:.2f}%"], hoverinfo="text"))
                    fig.update_layout(height=520, xaxis_title="Governing usage (%) — max of strength and deflection",
                                      yaxis_title="Shaft weight (lb)", legend=dict(orientation="h", y=-0.2),
                                      margin=dict(t=30))
                    ev = st.plotly_chart(fig, on_select="rerun", selection_mode="points", key="design_map",
                                         width="stretch")
                    st.caption("Click a point to load it into the detail check below. Circles: standard "
                               "lengths; triangles: a tube shorter than the preferred length; hollow circles: "
                               "a 57–60 ft tube; grey ×: verified but not used under the long-tube rule.")
                    try:
                        pts = ev.selection.points if ev and ev.selection else []
                    except Exception:
                        pts = []
                    opts = [labels[id(e)] for e in pickable]
                    if pts and pts[0].get("customdata") is not None:
                        cd = pts[0]["customdata"]
                        cd = cd[0] if isinstance(cd, (list, tuple)) else cd
                        st.session_state["opt_pick"] = opts[int(cd)]

                    # ---- convergence
                    st.subheader("Convergence")
                    hist = res.get("history", [])
                    if hist:
                        fig2 = go.Figure()
                        xs = [h_[0] for h_ in hist] + [res["n_evals"]]
                        ys = [h_[2] for h_ in hist] + [hist[-1][2]]
                        fig2.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", line_shape="hv",
                                                  name="best screened weight",
                                                  hovertext=[f"{h_[2]:,.0f} lb at eval {h_[0]} ({h_[1]:.0f} s)"
                                                             for h_ in hist] + [""], hoverinfo="text"))
                        fig2.add_hline(y=B['weight'], line_dash="dash", line_color=SB["danger"],
                                       annotation_text="baseline")
                        fig2.add_hline(y=win.weight, line_dash="dot", line_color=SB["success"],
                                       annotation_text="recommended (verified)")
                        fig2.update_layout(height=360, xaxis_title="Screening evaluations",
                                           yaxis_title="Shaft weight (lb)", margin=dict(t=30), showlegend=False)
                        st.plotly_chart(fig2, width="stretch")
                        st.caption("Best weight found during screening (5 governing cases) vs work done. "
                                   "The recommended design can differ: ranking applies the fabrication rules "
                                   "(extra segment, long tube, short-tube noise tolerance), and only fully "
                                   "verified designs are eligible.")

                    # ---- alternates table
                    st.subheader(f"Next {len(res['alternates'])} designs and why they are not recommended")
                    st.dataframe(pd.DataFrame([{
                        "rank": i + 2, **{k_: v_ for k_, v_ in summarize(a, C6).items() if k_ != "gov case"},
                        "Δ weight (lb)": round(a.weight - win.weight),
                        "why not preferred": why, "length variants": nv,
                    } for i, (a, why, nv) in enumerate(res["alternates"])]), width="stretch", hide_index=True)

                    # ---- baseline vs recommended
                    st.subheader("Baseline vs recommended")
                    st.dataframe(pd.DataFrame([
                        {"design": "Baseline (XML)", "total length (ft)": round(spec6.total_length, 3),
                         "fabricated steel (ft)": round(sum(t['length'] for t in lay6), 2),
                         "segments": len(lay6), "D tip": spec6.tip_diameter,
                         "D base": round(spec6.base_diameter, 2), "taper": round(spec6.taper, 5),
                         "tubes (ft)": " / ".join(f"{t['length']:g}" for t in lay6),
                         "thickness (in)": " / ".join(f"{t['thickness']:g}" for t in lay6),
                         "weight (lb)": round(B['weight'])},
                        {"design": "Recommended", "total length (ft)": sw["total length (ft)"],
                         "fabricated steel (ft)": sw["fabricated steel (ft)"],
                         "segments": sw["segments"], "D tip": sw["D tip (in)"], "D base": sw["D base (in)"],
                         "taper": sw["taper (in/ft)"], "tubes (ft)": sw["tube lengths (ft)"],
                         "thickness (in)": sw["thickness (in)"], "weight (lb)": sw["weight (lb)"]},
                    ]), width="stretch", hide_index=True)

                    # ---- detail
                    st.subheader("Detail check")
                    if st.session_state.get("opt_pick") not in opts:
                        st.session_state["opt_pick"] = opts[0]
                    pick = st.selectbox("Design", opts, key="opt_pick")
                    e = pickable[opts.index(pick)]
                    rr = e.result
                    st.dataframe(pd.DataFrame([summarize(e, C6)]), width="stretch", hide_index=True)
                    st.dataframe(pd.DataFrame([{
                        "load case": c, "max strength %": round(x.max_strength, 2),
                        "at ht AGL (ft)": round(x.gov_row.get('height_agl', float('nan')), 2),
                        "tip trans (in)": round(x.defl.tip_trans_in, 2),
                        "defl usage %": (round(x.defl_check['usage'], 2)
                                         if x.defl_check and x.defl_check.get('usage') is not None else None),
                    } for c, x in rr.cases.items()]), width="stretch", hide_index=True)
                    cg = rr.cases[rr.gov_strength_case]
                    fig7, ax7 = plt.subplots(figsize=(7, 5))
                    for c, x in rr.cases.items():
                        ax7.plot([q['usage'] for q in x.rows], [q['height_agl'] for q in x.rows],
                                 linewidth=2 if c == cg.case else 0.6,
                                 color=SB['primary'] if c == cg.case else SB['text_muted'])
                    ax7.axvline(C6.strength_target, color=SB['danger'], linestyle='--', linewidth=1)
                    ax7.set_xlabel("Strength usage (%)"); ax7.set_ylabel("Height AGL (ft)")
                    ax7.set_title(f"All load cases (bold = {cg.case[:35]})"); ax7.grid(True, alpha=0.3)
                    st.pyplot(fig7); plt.close(fig7)

                    st.subheader("Export")
                    tube_csv = pd.DataFrame([{
                        "tube": t['tube_no'], "length_ft": t['length'], "thickness_in": t['thickness'],
                        "d_top_in": round(t['d_top'], 3), "d_bot_in": round(t['d_bot'], 3),
                        "joint_below": t['joint_type'], "lap_ft": t['lap'], "fy_ksi": t['fy'],
                    } for t in e.spec.layout()]).assign(
                        total_length_ft=round(e.spec.total_length, 3),
                        embedment_ft=e.spec.embedment,
                        taper_in_per_ft=round(e.spec.taper, 5)).to_csv(index=False)
                    ce = st.columns(2)
                    ce[0].download_button("Tube table (CSV) for PLS-POLE re-verification", tube_csv,
                                          file_name=f"{pick.split(' ')[0]}_tubes.csv")
                    cons = {k_: (v_ if not isinstance(v_, tuple) else list(v_))
                            for k_, v_ in C6.__dict__.items()}
                    ce[1].download_button("Constraint set used (JSON)", json.dumps(cons, indent=2, default=str),
                                          file_name="constraints.json")
                    with st.expander("Constraint set used for this run"):
                        st.json(cons)
                if R["log"]:
                    with st.expander(f"Every candidate tried ({len(R['log']):,})"):
                        lg = R["log"]
                        wb = R.get("w_base") or w_base
                        st.caption(log_counts(lg))
                        import diagnostics as _Dlg
                        _pl = _Dlg.summary_lines(res.get("diag") or {})
                        if _pl:
                            st.caption("Pre-screen (not in the table, no analysis): " + " · ".join(_pl))
                        f_ = st.radio("Show", ["All", "Pass", "Fail", "Rejected"], horizontal=True,
                                      key="o_log_filter", label_visibility="collapsed")
                        sel = lg if f_ == "All" else [r for r in lg if r["Result"] == f_]
                        dl = cand_log_df(sel, wb)
                        if f_ == "Pass" and not dl.empty:
                            dl = dl.sort_values(["Weight (lb)", "#"])
                        st.dataframe(dl, height=460, width="stretch", hide_index=True,
                                     column_config=LOG_COLS)
                        st.download_button("Candidate log (CSV)", cand_log_df(lg, wb).to_csv(index=False),
                                           file_name="candidate_log.csv")
        except Exception as e:
            show_error(e)


# ── TAB 7: BASE PLATE & ANCHOR BOLTS ───────────────────────────────────────
with tab6:
    run_tracker_panel()

with st.sidebar:
    for r_ in RT.active_runs():
        st.info(f"⏳ Optimizer running: {r_.meta.get('file_name')} · {r_.phase} · "
                f"{(__import__('time').time() - r_.started) / 60:.1f} min · "
                f"{getattr(r_.opt, 'n_evals', 0):,} evals")

with tab7:
    st.header("Base Plate & Anchor Bolt Options")
    with st.expander("ℹ️ How to use this tab", expanded=True):
        st.markdown("""
1. **Upload** a base-plate pole XML in the sidebar. Embedded poles have no base plate.
2. **Optional:** run the optimizer in **Tab 6**. Without a run, only the baseline XML design is available here.
3. **Pick the pole design** below. It defaults to the design selected in Tab 6
   (the recommended design unless you clicked another one in the design map or detail check).
   You can choose any ranked, other verified, or baseline design.
4. **Check the anchor bolt settings.** The usage target follows Tab 6 unless you change it.
5. **Compare the options.** Each row is one bolt count (multiples of 4, up to the 2.67d spacing limit)
   with the thinnest plate (¼ in steps) that passes. Plate weight, anchor bolt weight and their sum
   are listed; ★ marks the lightest.
6. **Select an option** to see its workbook rule check, per-load-case results, and to export it.

**Fixed by your rules (not options):** bolt circle, plate OD and center hole follow from the base
across-flats and the bottom-tube wall; anchor bolts are always A615 Gr 75 #18J; plates are round.
Re-verify the chosen layout in PLS-POLE.
""")
    if not tmp_path:
        st.info("Upload a PLS-POLE XML file in the sidebar to begin.")
    else:
        try:
            from baseplate import (size_baseplate, base_reactions, option_detail,
                                   workbook_rules_check, check_existing, bolt_circle,
                                   pls_bolt_angles, detect_pls_orientation, fmt_pls_value,
                                   pls_angles_text, pls_angle_rows_text, RHO_PCF)
            from pls_pole_xml_parser import get_single_table as _gst7, get_field as _gf7
            p7 = load_parsed(tmp_path)
            spec7 = build_spec(p7)
            S = st.session_state
            if spec7.embedment > 0:
                st.info("This is an embedded pole — no base plate to design.")
            else:
                # ---- 1. pole design
                st.subheader("1 · Pole design")
                items = []
                pk = S.get("opt_pickable")
                if pk and pk.get("file") == tmp_path:
                    items = list(pk["items"])
                BASE_LBL = "Baseline (XML design)"
                items.append((BASE_LBL, None))
                opts7 = [l_ for l_, _ in items]
                o6 = S.get("opt_pick")
                if o6 in opts7 and S.get("bp_synced") != o6:
                    S["bp_pick"] = o6
                    S["bp_synced"] = o6
                if S.get("bp_pick") not in opts7:
                    S["bp_pick"] = opts7[0]
                if len(items) == 1:
                    st.caption("No optimizer result for this file yet — run Tab 6 to size base plates for "
                               "optimized designs.")
                pick7 = st.selectbox("Pole design to size the base plate for", opts7, key="bp_pick")
                e7 = dict(items)[pick7]
                if e7 is None:
                    spec_sel = spec7
                    with st.spinner("Analysing baseline…"):
                        cr7 = run_candidate(tmp_path, BR, SHEAR, LAP)
                    shaft_wt = None
                    from weight import pole_weight
                    shaft_wt = pole_weight(spec7)['total_weight']
                else:
                    spec_sel, cr7, shaft_wt = e7.spec, e7.result, e7.weight
                if cr7 is None:
                    raise ValueError("This design has no full all-case analysis stored; pick a verified design.")
                bot = spec_sel.segments[-1]
                D_af = spec_sel.base_diameter

                # ---- 2. settings
                st.subheader("2 · Anchor bolt settings")
                R6 = S.get("opt_result")
                tgt_default = (R6["C"].strength_target if R6 and R6.get("file") == tmp_path else 100.0)
                S.setdefault("bp_target", tgt_default)
                c = st.columns(4)
                c[0].selectbox("Usage target (%)", [100.0, 95.0, 90.0, 85.0], key="bp_target",
                               help="Applies to plate bending and all anchor bolt checks, including the axial cap.")
                c[1].number_input("Max anchor bolt axial, T or C (kips)", key="bp_tcap", min_value=1.0, step=5.0,
                                  help="Effective limit = value × usage target.")
                c[2].number_input("f'c (ksi)", key="bp_fc", min_value=0.0, step=0.5,
                                  help="Development length, ASCE 48-19 Eq. 9.3-5. 0 = bolt weight not computed.")
                c[3].number_input("Bolt projection (in)", key="bp_proj", min_value=0.0, step=1.0,
                                  help="Above top of concrete. Bolt length = development length + projection.")
                st.selectbox("Plate steel finish", BP_FINISHES, key="bp_finish",
                             help="Plates thicker than 4 in: 42 ksi standard, 46 ksi for weathering "
                                  "(Corten) finish. Auto reads the pole texture in the XML (Steel Pole "
                                  "Properties); a texture containing 'Corten' or 'weathering' selects 46 ksi. "
                                  "Also used by the Tab 6 base plate screen.")
                st.caption(bp_fy_note(p7))
                RR = bp_rules_from_state(p7, target=float(S.bp_target))

                out = size_baseplate(D_af, bot.thickness, bot.fy, base_reactions(cr7.cases), RR,
                                     bend_radius_factor=BR)
                k = st.columns(5)
                k[0].metric("Base AF / wall", f"{D_af:.2f} in / {bot.thickness:g} in")
                k[1].metric("Bolt circle (rule)", f"{out['bc']:g} in")
                k[2].metric("Plate OD / hole (rule)", f"{out['od']:g} / {out['hole']:g} in")
                k[3].metric("Max bolts (2.67d)", f"{out['n_max']}")
                k[4].metric("50% M_cap (6.4.2)", f"{0.5 * out['M_cap']:,.0f} ft-k",
                            help=f"Override active on {out['n_overridden']} of {len(cr7.cases)} load cases.")

                # ---- 3. options
                st.subheader("3 · Base plate options")
                rows = out["table"]
                if not rows:
                    st.error("No feasible layout: even the maximum bolt count fails the anchor bolt checks. "
                             "This shaft needs a larger base diameter or thicker bottom tube.")
                else:
                    has_bw = rows[0]["total_wt"] is not None
                    keyf = (lambda r_: r_["total_wt"]) if has_bw else (lambda r_: r_["plate_wt"])
                    rows = sorted(rows, key=keyf)
                    w0 = keyf(rows[0])
                    gov = lambda r_: max((("tension", r_["u_tension"]), ("compression", r_["u_compression"]),
                                          ("shear", r_["u_shear"]), ("axial cap", r_["u_cap"])),
                                         key=lambda z: z[1])[0]
                    tbl = []
                    for i, r_ in enumerate(rows):
                        tbl.append({
                            "": "★" if i == 0 else "",
                            "anchor bolts": r_["n"], "spacing (in)": round(r_["spacing"], 3),
                            "plate t (in)": r_["t"], "plate Fy (ksi)": r_["Fy"],
                            "plate usage %": round(r_["plate_usage"], 1), "bend line": r_["bend_line"],
                            "bolt usage %": round(r_["bolt_usage"], 1), "bolt governs": gov(r_),
                            "max T / C (k)": f"{r_['T_max']:.0f} / {r_['C_max']:.0f}",
                            "bolt length (in)": round(r_["bolt_len"], 1) if r_["bolt_len"] else None,
                            "plate wt (lb)": round(r_["plate_wt"]),
                            "anchor bolt wt (lb)": round(r_["bolt_wt"]) if r_["bolt_wt"] else None,
                            "plate + bolts (lb)": round(keyf(r_)),
                            "Δ vs ★ (lb)": round(keyf(r_) - w0),
                            "shaft + plate + bolts (lb)": round(shaft_wt + keyf(r_)),
                        })
                    st.dataframe(pd.DataFrame(tbl), width="stretch", hide_index=True)
                    if not has_bw:
                        st.warning("f'c or projection is 0, so anchor bolt weight is not included; "
                                   "options are ranked on plate weight only.")
                    if out["rejected"]:
                        st.caption("Bolt counts that fail the anchor bolt checks: " +
                                   ", ".join(f"{n_} ({why.split(' ')[-1]})" for n_, why in out["rejected"]) + ".")
                    st.caption("Plate thickness is the thinnest ¼ in step passing on all 12 bend lines and all "
                               "load cases (Fy 50 ksi ≤ 4 in, 42 ksi > 4 in). Bolt weight = gross area × "
                               "(development length + projection); nuts and washers excluded.")

                    # ---- 4. selected option
                    st.subheader("4 · Selected option")
                    lbl = lambda r_: (f"{r_['n']} bolts · {r_['t']:g} in plate · {keyf(r_):,.0f} lb"
                                      + ("  ★ lightest" if r_ is rows[0] else ""))
                    labels7 = [lbl(r_) for r_ in rows]
                    if S.get("bp_option") not in labels7:
                        S["bp_option"] = labels7[0]
                    sel = st.selectbox("Option", labels7, key="bp_option")
                    ro = rows[[lbl(r_) for r_ in rows].index(sel)]
                    m = st.columns(5)
                    m[0].metric("Layout", f"{ro['n']} × #18J on {out['bc']:g} in")
                    m[1].metric("Plate", f"Ø{out['od']:g} × {ro['t']:g} in", f"hole Ø{out['hole']:g} in",
                                delta_color="off")
                    m[2].metric("Plate usage", f"{ro['plate_usage']:.1f}%", f"BL {ro['bend_line']}",
                                delta_color="off")
                    m[3].metric("Bolt usage", f"{ro['bolt_usage']:.1f}%", gov(ro), delta_color="off")
                    m[4].metric("Plate + bolts", f"{keyf(ro):,.0f} lb",
                                f"{ro['plate_wt']:,.0f} + {(ro['bolt_wt'] or 0):,.0f}", delta_color="off")

                    # ---- PLS-POLE Base Plate dialog export (display only)
                    orient7 = detect_pls_orientation(p7)
                    angs7 = pls_bolt_angles(int(ro["n"]), orient7)
                    txt_ang7 = pls_angles_text(angs7)
                    bpp7 = _gst7(p7, 'base_plate_properties')
                    fy_xml7 = _gf7(bpp7[0], 'steel_yield_stress') if bpp7 else None
                    if fy_xml7 is not None and abs(float(fy_xml7) - float(ro["Fy"])) > 1e-9:
                        st.warning(f"The uploaded XML's base plate steel yield stress is "
                                   f"{fmt_pls_value(fy_xml7)} ksi, but this option "
                                   f"(plate t = {fmt_pls_value(ro['t'])} in) requires "
                                   f"Fy = {fmt_pls_value(ro['Fy'])} ksi. Enter "
                                   f"{fmt_pls_value(ro['Fy'])} ksi in PLS-POLE for this option.")
                    st.markdown("**PLS-POLE Base Plate input**")
                    pls_rows7 = [
                        ("Plate shape", 0),
                        ("Plate diameter (in)", out["od"]),
                        ("Hole shape", 0),
                        ("Hole diameter (in)", out["hole"]),
                        ("Plate thickness (in)", ro["t"]),
                        ("Steel density (lbs/ft^3)", RHO_PCF),
                        ("Bolt pattern diameter (in)", out["bc"]),
                        ("Bolt diameter (in)", RR.bolt_d),
                        ("Plate steel yield stress (ksi)", ro["Fy"]),
                        ("Bend line length override (in)", 0),
                        ("Number of bolts (info only, not a PLS field)", int(ro["n"])),
                    ]
                    st.dataframe(pd.DataFrame([{"Field": f_, "Value": fmt_pls_value(v_)}
                                               for f_, v_ in pls_rows7]),
                                 width="stretch", hide_index=True)
                    st.caption("Enter these values in PLS-POLE > Base Plate dialog. Thickness must be "
                               "entered (not 0) so PLS checks this plate instead of designing one.")
                    st.markdown("**Bolt angles (single quadrant, PLS-POLE format)**")
                    st.caption("Orientation detected from the uploaded XML: "
                               + ("on-axis — a bolt sits at 0°." if orient7 == "on_axis" else
                                  "straddle — bolts are offset half a spacing from the axes."))
                    st.dataframe(pd.DataFrame({
                        "#": list(range(1, len(angs7) + 1)),
                        "Bolt X Coord.": [0] * len(angs7),
                        "Bolt Y Coord.": [0] * len(angs7),
                        "Bolt Angle (deg)": angs7}),
                        width="stretch", hide_index=True)
                    st.markdown("Copy angles → paste into PLS 'Bolt Angle (deg)' column starting at row 1")
                    st.code(txt_ang7, language=None)
                    st.markdown("Copy full rows → paste with row 1 / Bolt X Coord. cell selected")
                    # text_area, not st.code: a textarea's value is the exact
                    # string, so the tab separators survive copy-paste.
                    st.text_area("Copy full rows", pls_angle_rows_text(angs7),
                                 height=min(60 + 22 * len(angs7), 460),
                                 label_visibility="collapsed")
                    st.download_button("Bolt angles (TXT)", txt_ang7,
                                       file_name=f"bolt_angles_{int(ro['n'])}b.txt")
                    st.caption("PLS-POLE mirrors these into all 4 quadrants: N/4+1 angles (on-axis) or "
                               "N/4 angles (straddle) reproduce N bolts. Clear any leftover rows in PLS "
                               "before pasting.")

                    st.markdown("**Workbook rule check**")
                    st.dataframe(pd.DataFrame(workbook_rules_check(D_af, bot.thickness, ro["n"], out["bc"],
                                                                   out["od"], out["hole"], RR)),
                                 width="stretch", hide_index=True)
                    det = option_detail(D_af, bot.thickness, bot.fy, base_reactions(cr7.cases), RR,
                                        ro["n"], ro["t"], bend_radius_factor=BR)
                    with st.expander("Per-load-case results"):
                        st.dataframe(pd.DataFrame(det), width="stretch", hide_index=True)
                    exp = pd.DataFrame([{
                        "pole design": pick7, "base AF (in)": round(D_af, 3), "bottom wall (in)": bot.thickness,
                        "anchor bolts": ro["n"], "bolt": "A615 Gr 75 #18J", "bolt circle (in)": out["bc"],
                        "plate OD (in)": out["od"], "center hole (in)": out["hole"], "plate t (in)": ro["t"],
                        "plate Fy (ksi)": ro["Fy"], "plate usage %": round(ro["plate_usage"], 2),
                        "bolt usage %": round(ro["bolt_usage"], 2),
                        "bolt length (in)": round(ro["bolt_len"], 1) if ro["bolt_len"] else None,
                        "plate wt (lb)": round(ro["plate_wt"]),
                        "anchor bolt wt (lb)": round(ro["bolt_wt"]) if ro["bolt_wt"] else None,
                        "usage target %": float(S.bp_target), "axial cap (k)": float(S.bp_tcap),
                        "f'c (ksi)": float(S.bp_fc), "projection (in)": float(S.bp_proj)}])
                    import io as _io, csv as _csv
                    _buf = _io.StringIO()
                    _w = _csv.writer(_buf, lineterminator="\n")
                    _w.writerow([])
                    _w.writerow(["PLS-POLE Base Plate input"])
                    _w.writerow(["Field", "Value"])
                    for f_, v_ in pls_rows7:
                        _w.writerow([f_, fmt_pls_value(v_)])
                    _w.writerow([])
                    _w.writerow(["Bolt angles (deg) - single quadrant"])
                    for a_ in angs7:
                        _w.writerow([fmt_pls_value(a_)])
                    st.download_button("Selected option (CSV)",
                                       exp.to_csv(index=False) + _buf.getvalue(),
                                       file_name=f"base_plate_{ro['n']}b_{ro['t']:g}in.csv")

                # ---- baseline: compare with the PLS-POLE design
                if e7 is None:
                    bp7 = _gst7(p7, 'base_plate_properties')
                    if bp7:
                        b0 = bp7[0]
                        n0, t0, bc0 = int(_gf7(b0, 'num_of_bolts')), _gf7(b0, 'plate_thick'), _gf7(b0, 'bolt_pattern_diam')
                        ex = check_existing(D_af, bot.thickness, bot.fy, base_reactions(cr7.cases), RR,
                                            n=n0, t=t0, bc=bc0, bend_radius_factor=BR)
                        st.subheader("Baseline XML base plate, checked here")
                        st.dataframe(pd.DataFrame([{
                            "anchor bolts": n0, "bolt circle (in)": bc0, "plate t (in)": t0,
                            "plate usage % (here)": round(ex["plate_usage"], 2), "bend line": ex["bend_line"],
                            "governing case": ex["plate_case"], "bolt usage %": round(ex["bolt"]["usage"], 2),
                            "max T / C (k)": f"{ex['bolt']['T_max']:.1f} / {ex['bolt']['C_max']:.1f}",
                            "plate wt, PLS (lb)": round(_gf7(b0, 'plate_weight') or 0)}]),
                            width="stretch", hide_index=True)
                        st.caption("Plate usage here uses this tool's base reactions; compare with PLS-POLE's "
                                   "'Summary of Base Plate Usages' to confirm the match.")
        except Exception as e:
            show_error(e)

# ── TAB 8: POLE VIEW ──────────────────────────────────────────────────────
# ── TAB 9: ARM CONNECTIONS (full design, all load cases) ───────────────────
AD_MODES = ["Auto-size", "Check"]
AD_FINISH = ["Auto (from XML texture)", "Weathering (W)", "Galvanized (G)"]
AD_FORCES = ["XML — every load case", "Manual — Intact + Deadend/Broken (as the Mathcad sheet)"]
AD_FCOLS = ["M vert (ft-k)", "M horz (ft-k)", "M tors (ft-k)", "Axial (k)", "V vert (k)", "V horz (k)"]


def _ad_extras(fkey, canon):
    """Per-row design-only inputs (Mathcad: No_circuits, Bolt_Grade, bolt_threads_inc)."""
    from arm_design import default_sides
    k = f"ad_{fkey}"
    df = st.session_state.get(k)
    if df is None or list(df["Item"]) != list(canon["Item"]):
        df = pd.DataFrame({"Item": canon["Item"].values, "Mode": "Auto-size", "Bolt grade": "A325",
                           "Threads in shear plane": "NO",
                           "Vang sides": [default_sides() for _ in canon["Attach"]]})
        st.session_state[k] = df
    return df


def _ad_manual_forces(fkey, inputs, p9):
    """Two Mathcad load cases per arm, pre-filled from the XML: Intact = the case
    with the largest |M vert|, Deadend/Broken = the case with the largest |M horz|."""
    from arm_connection import arm_end_forces
    k = f"ad_mf_{fkey}"
    df = st.session_state.get(k)
    labels = [i.label for i in inputs if i.checked]
    if df is None or sorted(set(df["Item"])) != sorted(labels):
        rows = []
        for i in inputs:
            if not i.checked:
                continue
            fl = arm_end_forces(p9, i.arm_label)
            for case, key in (("Intact", "m_vert"), ("Deadend/Broken", "m_horz")):
                x = max(fl, key=lambda f_: abs(getattr(f_, key))) if fl else None
                vals = ([abs(x.m_vert), abs(x.m_horz), abs(x.m_tors), abs(x.axial), abs(x.v_vert),
                         abs(x.v_horz)] if x else [0.0] * 6)
                rows.append({"Item": i.label, "Case": case, **dict(zip(AD_FCOLS, vals)),
                             "From XML case": x.load_case if x else ""})
        df = pd.DataFrame(rows)
        st.session_state[k] = df
    return df


def _ad_settings(S):
    from arm_design import DesignSettings
    return DesignSettings(finish=S.get("ad_finish_eff", "G"), target=float(S.get("ad_target", 100.0)),
                          fexx=float(S.get("ad_fexx", 80.0)))


def _ad_plan_svg(R, T):
    """Plan view at the arm, to scale: pole 12-gon (flats facing the arm),
    thru-vangs, bracket and arm."""
    g = R.geo
    W, H, cx, cy = 440, 300, 145, 150
    s = 200.0 / max(g["pole_af"], 30.0)
    Rr = g["pole_af"] / 2 / math.cos(math.pi / 12) * s
    pts = " ".join(f"{cx + Rr * math.cos(math.pi / 12 + k * math.pi / 6):.1f},"
                   f"{cy + Rr * math.sin(math.pi / 12 + k * math.pi / 6):.1f}" for k in range(12))
    af, vw = g["pole_af"] / 2 * s, g["w_vang_outer"] / 2 * s
    tv = max(g["t_vang"] * s, 3)
    bo, arm = g["w_brkt_outer"] / 2 * s, g["d_arm"] / 2 * s
    x0, x1 = cx - af - 8, cx + af + 40
    tb = max((g["w_brkt_outer"] - g["w_brkt_inner"]) / 2 * s, 3)
    ok = T["success"] if R.fit_ok else T["danger"]
    return f"""<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:560px">
<polygon points="{pts}" fill="{T['bg_thead']}" stroke="{T['text_secondary']}" stroke-width="1.4"/>
<rect x="{x0}" y="{cy - vw}" width="{x1 - x0}" height="{tv}" fill="{T['primary']}"/>
<rect x="{x0}" y="{cy + vw - tv}" width="{x1 - x0}" height="{tv}" fill="{T['primary']}"/>
<path d="M{x1 - 24} {cy - bo} H{x1 + 4} V{cy + bo} H{x1 - 24}" fill="none" stroke="{T['warning']}" stroke-width="{tb}"/>
<rect x="{x1 + 4 + tb / 2}" y="{cy - arm}" width="{W - x1 - 14}" height="{2 * arm}" fill="none" stroke="{T['text']}" stroke-dasharray="5 3"/>
<g font-size="11" font-family="Roboto,sans-serif" fill="{T['text_secondary']}">
<text x="{cx}" y="{cy - Rr - 10}" text-anchor="middle">Pole {g['pole_af']:.2f} in AF · wall {g['t_pole']:g} in ({g['tube']})</text>
<text x="{cx}" y="{cy + 4}" text-anchor="middle" fill="{T['primary']}">vangs {g['w_vang_outer']:g} in out-to-out · t {g['t_vang']:g}</text>
<text x="{x1}" y="{cy + bo + 16}" text-anchor="middle" fill="{T['warning']}">bracket {g['w_brkt_outer']:g} in</text>
<text x="{W - 6}" y="{cy - arm - 6}" text-anchor="end">arm {g['d_arm']:g} in</text>
<text x="{cx}" y="{H - 8}" text-anchor="middle" fill="{ok}">fit: need {g['d_min']:.3f} in · have {g['pole_af']:.3f} in</text>
</g></svg>"""


def _ad_calc_md(R, i, T):
    """Calc sheet for one load case, in Mathcad order and with the sheet's names."""
    from arm_design import frac
    st_, g, z, u = R.steps, R.geo, R.sizes, R.usage
    tgt = float(st.session_state.get("ad_target", 100.0))

    def U(x):
        c = T["danger"] if x > tgt + 1e-9 else (T["warning"] if x > 0.9 * tgt else T["success"])
        return f"<b style='color:{c}'>{x:.1f}%</b>"
    lines = []
    H = lambda t: lines.append(f"<div style='margin:10px 0 2px;font-weight:700;font-size:12px;"
                               f"text-transform:uppercase;color:{T['thead_text']}'>{t}</div>")
    Rw = lambda k, v: lines.append(
        f"<div style='display:flex;justify-content:space-between;gap:16px;border-bottom:1px dashed "
        f"{T['divider']};font-family:Roboto Mono,monospace;font-size:12.5px'><span>{k}</span><span>{v}</span></div>")
    H("Inputs")
    Rw("no_bolts × d_bolt, Bolt_Grade, sp", f"{z.n_bolts} × {frac(z.d_bolt)} in {z.grade} @ {z.sp:g} in")
    Rw("bolt_threads_inc", "YES" if z.threads else "NO")
    Rw("t_brkt (= t_vang)" if R.bracket == "Bent" else "t_legs (= t_vang) / t_face",
       frac(z.t_brkt) if R.bracket == "Bent" else f"{frac(z.t_legs)} / {frac(z.t_face)}")
    H("Geometry")
    Rw("d_arm", f"{g['d_arm']:.4g} in")
    if g.get("rad_brkt"):
        Rw("rad_brkt / e_brkt", f"{g['rad_brkt']:g} / {g['e_brkt']:.4f} in")
    Rw("w_brkt_outer / w_brkt_inner / w_vang_outer", f"{g['w_brkt_outer']:g} / {g['w_brkt_inner']:g} / {g['w_vang_outer']:g} in")
    if g.get("w_face"):
        Rw("w_brkt_face × h_brkt_face", f"{g['w_face']:g} × {g['h_face']:g} in")
    Rw(f"dia_pole_AF_min = w_vang_outer + 2(t_pole {g['t_pole']:g} + {g['c']:g})",
       f"{g['d_min']:.3f} ≤ {g['pole_af']:.3f} in {'OKAY' if R.fit_ok else 'CHANGE POLE TOP DIA'}")
    H("Bolts")
    Rw("I_x = 2Σsp_bolt² / I_y = 2n(w/2)²", f"{st_['Ix_b']:.1f} / {st_['Iy_b']:.1f} in²")
    Rw("v_z / v_y → v_res", f"{st_['v_z'][i]:.3f} / {st_['v_y'][i]:.3f} → {st_['V'][i]:.3f} k")
    Rw(f"V / A_g ≤ F_v ({st_['Fv']:.1f})", f"{st_['f_v'][i]:.2f} ksi → {U(u['bolt_shear'][i])}")
    Rw(f"T_s / A_s ≤ F_t ({st_['Ft']:.1f})", f"{st_['f_t'][i]:.2f} ksi → {U(u['bolt_tension'][i])}")
    Rw("f_combined_bolt ≤ F_t√(1−(f_v/F_v)²)", f"{st_['f_cb'][i]:.2f} / {st_['F_tv'][i]:.2f} ksi → {U(u['bolt_comb'][i])}")
    H("Edge distance and vang height")
    Rw("L_c (this case) / L_e_design (all cases)", f"{st_['Lc'][i]:.4f} / {g['L_e']:g} in")
    Rw("h_vang = max(2 max(sp_bolt) + 2 L_e, Ceil(d_arm + 2 max(t_arm, 0.5), 0.5))",
       f"max({g['h_vang_bolts']:g}, {g['h_vang_arm']:g}) = {g['h_vang']:g} in")
    H("Thru-vangs")
    Rw(f"f_br = P_comb / (d t_vang) ≤ 1.65 F_y ({st_['vfy']:g})",
       f"{st_['f_br'][i]:.2f} ksi → {U(u['bearing'][i])} (sheet ratio f_br/F_y {st_['br_sheet'][i]:.1f}%)")
    Rw("f_ax / f_x_bending / f_y_bending", f"{st_['fa'][i]:.3f} / {st_['fbx'][i]:.3f} / {st_['fby'][i]:.4f} ksi")
    Rw("f_x_shear / f_y_shear (VQ / It)", f"{st_['fxs'][i]:.3f} / {st_['fys'][i]:.3f} ksi")
    Rw(f"f_comb_vang ≤ 0.9 F_y ({0.9 * st_['vfy']:.1f})", f"{st_['f_vang'][i]:.3f} ksi → {U(u['vang'][i])}")
    H("Bracket")
    Rw("P_couple = M_horz / d_arm; M = max(Pab²/L², Pa²b/L²)",
       f"{st_['Pb'][i]:.3f} k; {st_['Mb'][i]:.3f} in-k (a {g['a']:.4g}, L {g['span']:g})")
    Rw("f_y_bending_brkt / f_ax_brkt", f"{st_['f_b'][i]:.3f} / {st_['f_axb'][i]:.4f} ksi")
    Rw(f"torsion t / T_a (no_flats_eff {g['n_eff']}) / τ_max",
       f"{st_['tq'][i]:.3f} k / {st_['T_a'][i]:.2f} in-k / {st_['tau'][i]:.3f} ksi")
    Rw(f"f_comb_brkt ≤ F_y ({st_['fy_b']:g})", f"{st_['f_brk'][i]:.3f} ksi → {U(u['bracket'][i])}")
    H("Welds")
    Rw(f"Vang → pole: f_z / f_x / f_y (ecc {g['ecc_pole_brkt']:g} in)",
       f"{st_['fz'][i]:.3f} / {st_['fx'][i]:.3f} / {st_['fy'][i]:.3f} k/in")
    Rw(f"w = f_r / {st_['allow_v']:.1f} ksi ({R.welds['vang_pole_type']})",
       f"{st_['need_v'][i]:.4f} in → size (all cases) {frac(R.welds['vang_pole'])} in")
    if R.welds["doubler"]:
        Rw("Doubler plate (weld > t_pole)", f"{frac(R.welds['doubler_t'])} in")
    Rw("Arm → face TP-4: tension / shear", f"{st_['fte'][i]:.3f} / {float(np.hypot(st_['fsx'][i], st_['fsy'][i])):.3f} k/in")
    Rw(f"throat = f_r / {st_['allow_a']:.1f} ksi", f"{st_['need_E'][i]:.4f} in → E / S (all cases) "
       f"{frac(R.welds['arm_E'])} / {frac(R.welds['arm_S'])} in{'' if R.arm_weld_ok else ' ✗ calc > 5/16'}")
    return "".join(lines)


def render_arm_tab():
    st.header("Arm Connections")
    from arm_design import FUTURE_REVIEW
    with st.expander(f"⚑ Flagged for future review ({len(FUTURE_REVIEW)}) — kept as the Mathcad sheet for now"):
        for t_, txt in FUTURE_REVIEW:
            st.markdown(f"- **{t_}** — {txt}")
        st.caption("Also in FUTURE_REVIEW.md in the repo.")
    st.caption("Thru-vang + bent or 3-piece bracket design per the Arm Connection Design Mathcad sheets. The bent "
               "bracket reproduces Arm_Connection_Design_v2.0.2 exactly (regression-tested on SW_ARM_9.5, "
               "COND_ARM_23.25, COND_ARM_27); the 3-piece bracket follows v1.0.6 notes and is not verified yet. "
               "**Check** a design with your own inputs (as in the sheet) or **Auto-size** the lightest one.")
    if not tmp_path:
        st.info("Upload a PLS-POLE XML file in the sidebar to begin.")
        return
    from arm_connection import (BRACKET_TYPES, BEND_TYPES, ORIENTATIONS, DEFAULT_CLEARANCE,
                                section_at, arm_end_forces, ArmEndForces)
    from arm_design import (ForceSet, Sizes, design, auto_size, GROUPS, CHECKS, BOLT_GRADES, frac,
                            T_MIN_AUTO)
    from baseplate import is_weathering_texture
    from pole_layout import build_layout
    S = st.session_state
    p9 = load_parsed(tmp_path)
    spec9 = build_spec(p9)
    base9 = load_baseline(tmp_path)
    fkey = os.path.basename(tmp_path)
    T = style_b.tokens()

    # ---- 1. pole design and material
    st.subheader("1 · Pole design and material")
    items = []
    pk = S.get("opt_pickable")
    if pk and pk.get("file") == tmp_path:
        items = list(pk["items"])
    items.append(("Baseline (XML design)", None))
    opts = [l_ for l_, _ in items]
    if S.get("ad_pick") not in opts:
        S["ad_pick"] = opts[-1] if len(opts) == 1 else opts[0]
    c = st.columns(4)
    pick = c[0].selectbox("Pole design to check against", opts, key="ad_pick",
                          help="Sets the pole across flats and wall at each vang.")
    e9 = dict(items)[pick]
    spec_sel = spec9 if e9 is None else e9.spec
    tex = xml_texture(p9)
    S.setdefault("ad_finish", AD_FINISH[0])
    fin = c[1].selectbox("Finish", AD_FINISH, key="ad_finish", help="Mathcad 'Finish' (G / W).")
    S["ad_finish_eff"] = ("W" if (fin == AD_FINISH[1] or (fin == AD_FINISH[0] and is_weathering_texture(tex)))
                          else "G")
    c[1].caption(f"{'W — weathering' if S['ad_finish_eff'] == 'W' else 'G — galvanized'}"
                 + (f" (XML texture '{tex}')" if fin == AD_FINISH[0] else " (set by user)"))
    S.setdefault("ad_target", 100.0)
    c[2].selectbox("Usage target (%)", [100.0, 95.0, 90.0, 85.0], key="ad_target")
    S.setdefault("ad_fexx", 80.0)
    c[3].number_input("F_EXX (ksi)", min_value=60.0, step=10.0, key="ad_fexx")
    S.setdefault("ad_fsrc", AD_FORCES[0])
    st.radio("Arm-end forces", AD_FORCES, key="ad_fsrc", horizontal=True,
             help="XML: every load case at the arm base (Detailed Tubular Davit Arm Usages, Origin). "
                  "Manual: the two load cases of the Mathcad sheet, typed below (pre-filled from the XML).")
    manual = S.ad_fsrc == AD_FORCES[1]

    # ---- 2. inputs
    st.subheader("2 · Connection inputs")
    L9 = build_layout(spec9, base9, p9)
    canon = ac_table(L9, tmp_path, p9)
    if canon.empty:
        st.info("No davit arms on pole attachments in this XML (e.g. a deadend with clamps only) — "
                "nothing to design here.")
        return
    extras = _ad_extras(fkey, canon)
    view = canon.merge(extras, on="Item", how="left")
    view.insert(4, "Elev AGL (ft)", L9.agl_height - view["from_top"])
    cols = ["Item", "Elev AGL (ft)", "Bracket type", "Mode", "Arm AF (in)", "Arm flats", "Orientation",
            "t arm (in)", "Vang sides", "t bracket (in)", "Bend", "Vang reduction (in)", "t legs (in)",
            "t face (in)", "Bolt d (in)", "Bolts per vang", "Bolt spacing (in)", "Bolt grade",
            "Threads in shear plane"]
    st.caption("Inputs per arm, as in the Mathcad sheet (d_arm_AF, no_flats, Arm_orientation, t_arm, "
               "No_circuits = Vang sides, t_brkt, Brkt_Bend_Radius, w_vang_red, d_bolt, no_bolts, sp, "
               "Bolt_Grade, bolt_threads_inc). **Check** uses the typed sizes; **Auto-size** finds the lightest "
               f"passing design (plates ≥ {frac(T_MIN_AUTO)} in, A325 and A354 BC; bolts may set the vang "
               "height when that is lighter; the typed bolt spacing is the minimum, never below 2.67 d). "
               "Vang sides default to 2. "
               f"Pole clearance c is fixed: {DEFAULT_CLEARANCE['Bent']:g} in bent, "
               f"{DEFAULT_CLEARANCE['3-piece']:g} in 3-piece. Edits apply when you click **Update**.")
    num = lambda **kw: st.column_config.NumberColumn(format="%.4g", min_value=0.0, **kw)
    ver = S.get(f"ac_ver_{fkey}", 0)
    inputs0 = ac_inputs(tmp_path)
    with st.form(f"ad_form_{fkey}"):
        ed = st.data_editor(
            view[cols], num_rows="fixed", hide_index=True, width="stretch",
            key=f"ad_editor_{fkey}_{ver}_{S.get('ad_ver', 0)}",
            column_config={
                "Item": st.column_config.TextColumn(disabled=True),
                "Elev AGL (ft)": st.column_config.NumberColumn(format="%.2f", disabled=True),
                "Bracket type": st.column_config.SelectboxColumn(options=BRACKET_TYPES, required=True),
                "Mode": st.column_config.SelectboxColumn(options=AD_MODES, required=True),
                "Arm AF (in)": num(help="d_arm_AF — arm base across flats (pre-filled from the XML davit)"),
                "Arm flats": st.column_config.NumberColumn(min_value=4, max_value=12, step=1, help="no_flats"),
                "Orientation": st.column_config.SelectboxColumn(options=ORIENTATIONS, required=True),
                "t arm (in)": num(), "Vang sides": st.column_config.NumberColumn(
                    min_value=1, max_value=2, step=1, help="No_circuits: 1 = single-sided vang, 2 = double"),
                "t bracket (in)": num(help="t_brkt (bent) = vang thickness"),
                "Bend": st.column_config.SelectboxColumn(options=BEND_TYPES, required=True),
                "Vang reduction (in)": num(help="w_vang_red (bent)"),
                "t legs (in)": num(help="3-piece legs = vang thickness"), "t face (in)": num(),
                "Bolt d (in)": num(), "Bolts per vang": num(step=1, help="no_bolts per vang (2-10)"),
                "Bolt spacing (in)": num(help="sp (blank = 4 in)"),
                "Bolt grade": st.column_config.SelectboxColumn(options=BOLT_GRADES, required=True),
                "Threads in shear plane": st.column_config.SelectboxColumn(options=["NO", "YES"], required=True,
                    help="bolt_threads_inc: NO → F_v = 0.45 F_u, YES → 0.35 F_u"),
            })
        mf_ed = None
        if manual:
            st.markdown("**Manual arm-end forces** (magnitudes, as entered in the Mathcad sheet)")
            mf = _ad_manual_forces(fkey, inputs0, p9)
            mf_ed = st.data_editor(mf, num_rows="fixed", hide_index=True, width="stretch",
                                   key=f"ad_mf_ed_{fkey}_{S.get('ad_mfver', 0)}",
                                   column_config={"Item": st.column_config.TextColumn(disabled=True),
                                                  "Case": st.column_config.TextColumn(disabled=True),
                                                  "From XML case": st.column_config.TextColumn(disabled=True),
                                                  **{c_: num() for c_ in AD_FCOLS}})
        go = st.form_submit_button("Update arm connection design", type="primary")
    if go:
        nc = canon.copy()
        for c_ in cols:
            if c_ in nc.columns and c_ != "Item":
                nc[c_] = ed[c_].values
        S[f"ac_{fkey}"] = nc
        S[f"ac_ver_{fkey}"] = ver + 1                         # refresh Tab 8's editor
        S[f"ad_{fkey}"] = ed[["Item", "Mode", "Bolt grade", "Threads in shear plane",
                              "Vang sides"]].reset_index(drop=True)
        if mf_ed is not None:
            S[f"ad_mf_{fkey}"] = mf_ed.reset_index(drop=True)
        st.rerun()

    # ---- compute (memoised on the inputs)
    Sx = _ad_settings(S)
    inputs = ac_inputs(tmp_path)
    ex = S[f"ad_{fkey}"].set_index("Item")
    mfx = S.get(f"ad_mf_{fkey}") if manual else None
    memo_key = repr((fkey, pick, Sx, manual, None if mfx is None else mfx.to_csv(),
                     [(i, ex.loc[i.label].to_dict()) for i in inputs]))
    memo = S.get("ad_memo")
    if not memo or memo[0] != memo_key:
        seg_fy = {f"tube {k + 1}": sg.fy for k, sg in enumerate(spec_sel.segments)}
        so = lambda s_: section_at(spec_sel, s_)
        res, skipped = [], []
        for i in inputs:
            if not i.checked:
                continue
            e_ = ex.loc[i.label]
            if manual:
                sub = mfx[mfx["Item"] == i.label]
                fl = [ArmEndForces(r_["Case"], i.arm_label, *[float(r_[c_] or 0) for c_ in AD_FCOLS])
                      for _, r_ in sub.iterrows()]
            else:
                fl = arm_end_forces(p9, i.arm_label)
            F = ForceSet.from_list(fl, Sx)
            if not len(F):
                skipped.append(f"{i.label}: no arm-end forces for {i.arm_label}")
                continue
            sec = so(i.from_top)
            fy_p = seg_fy.get(sec.tube)
            sides = int(e_["Vang sides"]) if pd.notna(e_["Vang sides"]) else 1
            thr = str(e_.get("Threads in shear plane", "NO")) == "YES"
            if e_["Mode"] == "Auto-size":
                r = auto_size(i, F, sec, so, Sx, sp_default=(i.sp or 4.0), fy_pole=fy_p, sides=sides,
                              threads=thr)
            else:
                z = Sizes(i.d_bolt, i.n_bolts, i.sp or 4.0, str(e_["Bolt grade"]), i.t_brkt, i.t_legs,
                          i.t_face, thr)
                if z.d_bolt <= 0 or z.n_bolts <= 0 or (i.bracket == "Bent" and z.t_brkt <= 0) or \
                        (i.bracket == "3-piece" and (z.t_legs <= 0 or z.t_face <= 0)):
                    skipped.append(f"{i.label}: Check needs bolt d, bolts per vang and the plate "
                                   "thicknesses — or switch the row to Auto-size")
                    continue
                r = design(i, z, F, sec, so, Sx, fy_p, sides)
            res.append(r)
        S["ad_memo"] = (memo_key, res, skipped)
    _, res, skipped = S["ad_memo"]
    for m_ in skipped:
        st.warning(m_)
    if not res:
        st.info("Set a **Bracket type** (Bent or 3-piece) on at least one row and click Update.")
        return

    if any(r.auto and r.ok_conn for r in res):
        if st.button("Copy auto-sized bolts and plates into the table (those rows switch to Check)",
                     key="ad_apply"):
            nc = S[f"ac_{fkey}"].copy()
            exn = S[f"ad_{fkey}"].copy()
            for r in res:
                if not (r.auto and r.ok_conn) or r.error:
                    continue
                m = nc["Item"] == r.label
                z = r.sizes
                nc.loc[m, ["Bolt d (in)", "Bolts per vang", "Bolt spacing (in)"]] = [z.d_bolt, z.n_bolts, z.sp]
                if r.bracket == "Bent":
                    nc.loc[m, "t bracket (in)"] = z.t_brkt
                else:
                    nc.loc[m, ["t legs (in)", "t face (in)"]] = [z.t_legs, z.t_face]
                me = exn["Item"] == r.label
                exn.loc[me, "Mode"] = "Check"
                exn.loc[me, "Bolt grade"] = z.grade
            S[f"ac_{fkey}"] = nc
            S[f"ad_{fkey}"] = exn
            S[f"ac_ver_{fkey}"] = S.get(f"ac_ver_{fkey}", 0) + 1
            st.rerun()

    # ---- 3. results
    st.subheader("3 · Results — " + ("manual Intact + Deadend/Broken" if manual else "all load cases"))
    names = res[0].names
    tgt = Sx.target
    good = [r for r in res if not r.error]
    n_fail = sum(1 for r in res if r.error or not r.ok)
    top = max(good, key=lambda r: r.max_usage) if good else None
    fit_rs = [r for r in good if r.fit_ok is not None]
    k = st.columns(5)
    import inspect as _insp
    _arrow = "delta_arrow" in _insp.signature(st.metric).parameters

    def _met(col, label, value, sub=None):
        kw = dict(delta_color="off")
        if _arrow:
            kw["delta_arrow"] = "off"
        col.metric(label, value, sub, **kw)
    _met(k[0], "Arms checked", f"{len(res)}", f"× {len(names)} load cases")
    _met(k[1], "Result", "All pass" if not n_fail else f"{n_fail} fail{'s' if n_fail > 1 else ''}",
         ", ".join(r.label.split(" (")[0] for r in res if r.error or not r.ok) or None)
    if top:
        gi = int(np.argmax(top.lc_max))
        _met(k[2], "Highest usage", f"{top.max_usage:.1f}%", f"{top.label.split(' (')[0]} · {top.names[gi][:30]}")
    if fit_rs:
        mm = min(fit_rs, key=lambda r: r.geo["pole_af"] - r.geo["d_min"])
        _met(k[3], "Pole width fit", "All OK" if all(r.fit_ok for r in fit_rs) else "Fails",
             f"min margin {mm.geo['pole_af'] - mm.geo['d_min']:.2f} in ({mm.label.split(' (')[0]})")
    _met(k[4], "Connection steel", f"{sum(r.steel_weight for r in good):,.0f} lb", "vangs + brackets")

    def sz(r):
        z = r.sizes
        b = f"{z.n_bolts}×{frac(z.d_bolt)} {z.grade}" + (" (thr. incl.)" if z.threads else "")
        p_ = f"t {frac(z.t_brkt)}" if r.bracket == "Bent" else f"legs {frac(z.t_legs)} / face {frac(z.t_face)}"
        return b, p_
    rows = []
    for r in res:
        if r.error:
            rows.append({"Arm": r.label, "Bracket": r.bracket, "Result": "✗ " + r.error})
            continue
        gu = {g_: r.group_max(g_) for g_ in ("Bolts", "Vang bearing", "Vang stress", "Bracket")}
        gname, (gv, gidx) = max(gu.items(), key=lambda kv: kv[1][0])
        b, p_ = sz(r)
        rows.append({
            "Arm": r.label, "Bracket": r.bracket, "Mode": "Auto-size" if r.auto else "Check",
            "Bolts": b, "Plates (in)": p_, "h_vang (in)": r.geo["h_vang"],
            "Pole AF / wall (in)": f"{r.geo['pole_af']:.2f} / {r.geo['t_pole']:g}",
            "Fit need (in)": round(r.geo["d_min"], 3),
            "Bolts %": round(gu["Bolts"][0], 1), "Vang bearing %": round(gu["Vang bearing"][0], 1),
            "Vang stress %": round(gu["Vang stress"][0], 1), "Bracket %": round(gu["Bracket"][0], 1),
            "Weld vang–pole": f"{frac(r.welds['vang_pole'])} {r.welds['vang_pole_type']}"
                              + (f" + {frac(r.welds['doubler_t'])} doubler" if r.welds["doubler"] else ""),
            "Weld arm–face E / S": f"{frac(r.welds['arm_E'])} / {frac(r.welds['arm_S'])}"
                                    + ("" if r.arm_weld_ok else " ✗"),
            "Steel (lb)": round(r.steel_weight),
            "Governs": f"{gname} · {r.names[gidx]}",
            "Result": "✓ OK" if r.ok else ("✗ arm weld only" if r.ok_conn else "✗ FAIL"),
        })
    pct = lambda: st.column_config.NumberColumn(format="%.1f")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={c_: pct() for c_ in ("Bolts %", "Vang bearing %", "Vang stress %", "Bracket %")})
    st.caption(f"Worst usage per check group over all {len(names)} load cases, target {tgt:g}%. Welds are "
               "sized for the governing case with the sheet's size tables (vang–pole to 3/4 in, arm–face TP-4 "
               "throat to 5/16 in); a calculated size above the table's top size is flagged ✗ (the sheet "
               "would cap it). The arm–face weld is reported but no bracket size changes it.")

    # ---- 4. arm detail
    ok_res = [r for r in res if not r.error]
    if not ok_res:
        return
    st.subheader("4 · Arm detail")
    labs = [r.label for r in ok_res]
    lab = st.selectbox("Arm", labs, key="ad_arm", index=labs.index(top.label) if top else 0)
    R = next(r for r in ok_res if r.label == lab)
    for n_ in R.notes:
        st.warning(n_)
    t_lc, t_calc, t_geo = st.tabs(["Load-case matrix", "Calc sheet (one load case)", "Geometry & sizes"])
    i_sel = next(i for i in inputs if i.label == lab)
    if manual:
        sub = mfx[mfx["Item"] == lab]
        fl = [ArmEndForces(r_["Case"], i_sel.arm_label, *[float(r_[c_] or 0) for c_ in AD_FCOLS])
              for _, r_ in sub.iterrows()]
    else:
        fl = arm_end_forces(p9, i_sel.arm_label)
    with t_lc:
        mx = pd.DataFrame({
            "Load case": R.names, "M vert (ft-k)": [x.m_vert for x in fl], "M horz (ft-k)": [x.m_horz for x in fl],
            "M tors (ft-k)": [x.m_tors for x in fl], "Axial (k)": [x.axial for x in fl],
            "V vert (k)": [x.v_vert for x in fl], "V horz (k)": [x.v_horz for x in fl],
            "Bolt shear": R.usage["bolt_shear"], "Bolt tension": R.usage["bolt_tension"],
            "Bolt comb.": R.usage["bolt_comb"], "Vang bearing": R.usage["bearing"],
            "Vang stress": R.usage["vang"], "Bracket": R.usage["bracket"],
            "Weld vang–pole (of 3/4)": R.usage["weld_vang"], "Weld arm–face (of 5/16)": R.usage["weld_arm"],
        })
        mx["Max"] = R.lc_max
        mx["Result"] = np.where(mx["Max"] <= tgt + 1e-9, "✓", "✗")

        def colr(v):
            try:
                v = float(v)
            except (TypeError, ValueError):
                return ""
            return (f"color:{T['danger']};font-weight:700" if v > tgt + 1e-9 else
                    f"color:{T['warning']}" if v > 0.9 * tgt else f"color:{T['success']}")
        usage_cols = ["Bolt shear", "Bolt tension", "Bolt comb.", "Vang bearing", "Vang stress", "Bracket",
                      "Weld vang–pole (of 3/4)", "Weld arm–face (of 5/16)", "Max"]
        sty = mx.style.format({c_: "{:.2f}" for c_ in mx.columns if c_ not in ("Load case", "Result")}) \
                      .map(colr, subset=usage_cols)
        st.dataframe(sty, hide_index=True, width="stretch", height=min(40 + 35 * len(mx), 600))
        st.caption("Forces at the arm base, signed as in the XML (manual: as typed); the checks use magnitudes. "
                   "Usage in %. Click a header to sort.")
    with t_calc:
        gi = int(np.argmax(R.lc_max))
        lci = st.selectbox("Load case", list(range(len(R.names))), index=gi,
                           format_func=lambda j: R.names[j], key=f"ad_lc_{lab}_{len(R.names)}")
        cc = st.columns([1.25, 1])
        cc[0].markdown(f"<div style='background:{T['bg_surface']};border:1px solid {T['border']};"
                       f"border-radius:6px;padding:12px 16px'><b>{lab} · {R.names[lci]}</b>"
                       f"{_ad_calc_md(R, lci, T)}</div>", unsafe_allow_html=True)
        with cc[1]:
            st.markdown(_ad_plan_svg(R, T), unsafe_allow_html=True)
            st.caption("Plan view at the arm, to scale. Flats face the arm.")
            st.caption("Materials: " + " · ".join(f"{k_} {v_}" for k_, v_ in R.mats.items()))
    with t_geo:
        g = R.geo
        gc = st.columns(2)
        gtab = [("Bracket", R.bracket), ("d_arm", f"{g['d_arm']:.4g} in"),
                ("t_vang", f"{frac(g['t_vang'])} in"), ("w_vang_outer", f"{g['w_vang_outer']:g} in"),
                ("w_brkt_inner / outer", f"{g['w_brkt_inner']:g} / {g['w_brkt_outer']:g} in")]
        if g.get("w_face"):
            gtab.append(("w_brkt_face × h_brkt_face", f"{g['w_face']:g} × {g['h_face']:g} in"))
        if g.get("rad_brkt"):
            gtab.append(("rad_brkt", f"{g['rad_brkt']:g} in"))
        gtab += [("h_vang (bolts / arm)", f"{g['h_vang']:g} in ({g['h_vang_bolts']:g} / {g['h_vang_arm']:g})"),
                 ("L_e_design (max L_c)", f"{g['L_e']:g} in ({g['L_c']:.3f})"),
                 ("sp_bolt", ", ".join(f"{o:+g}" for o in g["bolt_offsets"]) + " in"),
                 ("L_brkt_2A / 2B", f"{g['L_brkt_2A']:g} / {g['L_brkt_2B']:g} in")]
        if g.get("L_brkt_drafting"):
            gtab.append(("L_brkt_drafting", f"{g['L_brkt_drafting']:g} in"))
        gtab += [("Pole at arm", f"{g['pole_af']:.3f} AF · {g['t_pole']:g} wall · {g['tube']}"),
                 ("Pole AF at vang bottom", f"{g['pole_af_bot']:.3f} in"),
                 ("L_vang", f"{g['vang_length']:g} in ({g['sides']}-sided)"),
                 ("dia_pole_AF_min / dia_pole", f"{g['d_min']:.3f} / {g['pole_af']:.3f} in"),
                 ("Thru-vang weld", f"{frac(R.welds['vang_pole'])} in {R.welds['vang_pole_type']} "
                                    f"(calc {R.welds['vang_pole_calc']:.4f}, min {frac(R.welds['vang_pole_min'])})"),
                 ("Doubler plate", f"{frac(R.welds['doubler_t'])} in" if R.welds["doubler"] else "not required"),
                 ("Arm weld E / S", f"{frac(R.welds['arm_E'])} / {frac(R.welds['arm_S'])} in "
                                    f"(calc {R.welds['arm_E_calc']:.4f})")]
        gc[0].dataframe(pd.DataFrame(gtab, columns=["Item", "Value"]), hide_index=True, width="stretch")
        wt = pd.DataFrame([(k_.capitalize(), round(v_)) for k_, v_ in R.weights.items()] +
                          [("Total", round(R.steel_weight))], columns=["Part", "Weight (lb)"])
        gc[1].dataframe(wt, hide_index=True, width="stretch")
        gc[1].caption("Density 0.28356 lb/in³. Bracket weight × vang sides. Vang length uses the pole AF at the "
                      "vang bottom, clr 3 in. Bolts not weighed.")
        if R.alternatives:
            gc[1].markdown("**Auto-size: lightest passing options**")
            gc[1].dataframe(pd.DataFrame([{
                "Bolts": f"{z.n_bolts}×{frac(z.d_bolt)} {z.grade}",
                "Plates": (f"t {frac(z.t_brkt)}" if R.bracket == "Bent" else f"{frac(z.t_legs)} / {frac(z.t_face)}"),
                "Steel (lb)": round(w_), "Max usage %": round(u_, 1)} for z, w_, u_ in R.alternatives]),
                hide_index=True, width="stretch")

    # ---- 5. export
    st.subheader("5 · Export")
    allrows = []
    for r in ok_res:
        for j, n_ in enumerate(r.names):
            d_ = {"Arm": r.label, "Load case": n_}
            d_.update({c_: round(float(r.usage[c_][j]), 2) for c_ in CHECKS})
            d_["Max"] = round(float(r.lc_max[j]), 2)
            allrows.append(d_)
    bom = []
    for r in ok_res:
        z = r.sizes
        bom.append({"Arm": r.label, "Bracket": r.bracket,
                    "Bolts": f"{2 * z.n_bolts * r.geo['sides']} × {frac(z.d_bolt)} {z.grade}",
                    "Vangs": f"2 × PL {frac(r.geo['t_vang'])} × {r.geo['h_vang']:g} × {r.geo['vang_length']:g}",
                    "Bracket plates": sz(r)[1], **{f"{k_} (lb)": round(v_) for k_, v_ in r.weights.items()},
                    "Total steel (lb)": round(r.steel_weight)})
    e = st.columns(2)
    e[0].download_button("Results — all arms × load cases (CSV)", pd.DataFrame(allrows).to_csv(index=False),
                         file_name=f"arm_connections_{fkey}.csv")
    e[1].download_button("Connection BOM (CSV)", pd.DataFrame(bom).to_csv(index=False),
                         file_name=f"arm_connection_bom_{fkey}.csv")


with tab9:
    try:
        render_arm_tab()
    except Exception as e:
        show_error(e)



with tab8:
    st.header("Pole View")
    if not tmp_path:
        st.info("Upload a PLS-POLE XML file in the sidebar to begin.")
    else:
        try:
            from pole_layout import build_layout, location_rows
            from pole_3d import build_figure
            p8    = load_parsed(tmp_path)
            spec8 = build_spec(p8)
            base8 = load_baseline(tmp_path)
            fkey  = os.path.basename(tmp_path)

            # ---- custom shaft layout (count, fabricated lengths, joints) -----
            from custom_layout import JOINTS, default_from_spec, preview_spec
            from weight import pole_weight
            st.subheader("Custom shaft layout")
            st.caption(
                "Set the number of shafts, the **fabricated length** of each tube (lap included; "
                "embedment included for the bottom tube) and **slip or flange** for each joint. The "
                "bottom tube takes the rest of the pole height, with laps recomputed "
                "(1.1 × 1.5 × female ID, rounded up). Starts as a copy of the XML layout. Tick "
                "**Show in views** to draw it and run the clearance check on it (XML tip diameter, "
                "taper and wall thicknesses — a preview). The Optimizer tab can optimize this exact "
                "layout (Special: custom shaft layout).")
            cs_key, csv_key = f"cs_{fkey}", f"cs_ver_{fkey}"
            if cs_key not in st.session_state:
                st.session_state[cs_key] = default_from_spec(spec8)
                st.session_state[csv_key] = 0
                st.session_state[f"cs_n_{fkey}"] = st.session_state[cs_key]["n"]
            cs = st.session_state[cs_key]
            k1 = st.columns([1, 1.7, 1])
            n_new = int(k1[0].number_input("Number of shafts", min_value=1, max_value=6, step=1,
                                           key=f"cs_n_{fkey}"))
            if n_new != cs["n"]:
                L_, J_ = list(cs["lengths"]), list(cs["joints"])
                while len(L_) < n_new - 1:
                    L_.append(53.0); J_.append("Slip")
                cs = dict(n=n_new, lengths=L_[:n_new - 1], joints=J_[:n_new - 1],
                          mins=(list(cs.get("mins", [])) + [15.0] * 6)[:n_new - 1],
                          maxs=(list(cs.get("maxs", [])) + [60.0] * 6)[:n_new - 1],
                          locks=(list(cs.get("locks", [])) + [False] * 6)[:n_new - 1],
                          mode=cs.get("mode", "Exact lengths"))
                st.session_state[cs_key] = cs
                st.session_state[csv_key] += 1
            show_cs = k1[1].checkbox("Show in views and clearance check", key=f"cs_show_{fkey}")
            if k1[2].button("Reset to XML layout", key=f"cs_reset_{fkey}"):
                del st.session_state[cs_key]
                st.rerun()
            nm1 = cs["n"] - 1
            cs.setdefault("mins", [15.0] * nm1); cs.setdefault("maxs", [60.0] * nm1)
            cs.setdefault("locks", [False] * nm1); cs.setdefault("mode", "Exact lengths")
            for k_, v_ in (("mins", 15.0), ("maxs", 60.0), ("locks", False)):
                cs[k_] = (list(cs[k_]) + [v_] * nm1)[:nm1]
            with st.form(f"cs_form_{fkey}"):
                cs_mode = st.radio(
                    "Optimizer uses", ["Exact lengths", "Flexible ranges"], horizontal=True,
                    index=0 if cs["mode"] == "Exact lengths" else 1, key=f"cs_mode_{fkey}",
                    help="Exact: the optimizer keeps these lengths. Flexible: it keeps the shaft count "
                         "and joint types, and may move each tube's length within Min–Max (Lock keeps "
                         "the length); the splice search, clearances and same-shaft rule decide.")
                df_cs = pd.DataFrame({"Tube": [f"Tube {k + 1}" for k in range(nm1)],
                                      "Fabricated length (ft)": [float(x) for x in cs["lengths"]],
                                      "Min (ft)": [float(x) for x in cs["mins"]],
                                      "Max (ft)": [float(x) for x in cs["maxs"]],
                                      "Lock": [bool(x) for x in cs["locks"]],
                                      "Joint below": list(cs["joints"])})
                ed_cs = st.data_editor(
                    df_cs, hide_index=True, num_rows="fixed", width="stretch",
                    key=f"cs_ed_{fkey}_{st.session_state[csv_key]}",
                    column_config={
                        "Tube": st.column_config.TextColumn(disabled=True),
                        "Fabricated length (ft)": st.column_config.NumberColumn(
                            format="%.2f", min_value=1.0, max_value=200.0, step=0.25, required=True),
                        "Joint below": st.column_config.SelectboxColumn(options=JOINTS, required=True),
                        "Min (ft)": st.column_config.NumberColumn(format="%.2f", min_value=1.0,
                                                                  step=0.25, help="Flexible mode only"),
                        "Max (ft)": st.column_config.NumberColumn(format="%.2f", min_value=1.0,
                                                                  step=0.25, help="Flexible mode only"),
                        "Lock": st.column_config.CheckboxColumn(help="Flexible mode: keep this length"),
                    })
                st.caption(f"Tube {cs['n']} (bottom) takes the rest of the height. Min / Max / Lock "
                           "apply in Flexible mode; the length column is the preview and start point.")
                if st.form_submit_button("Update layout", type="primary"):
                    cs = dict(n=cs["n"],
                              lengths=[round(float(x), 2) for x in ed_cs["Fabricated length (ft)"]],
                              joints=[str(x) for x in ed_cs["Joint below"]],
                              mins=[round(float(x), 2) for x in ed_cs["Min (ft)"].fillna(15.0)],
                              maxs=[round(float(x), 2) for x in ed_cs["Max (ft)"].fillna(60.0)],
                              locks=[bool(x) for x in ed_cs["Lock"].fillna(False)],
                              mode=cs_mode)
                    st.session_state[cs_key] = cs
                    st.session_state[csv_key] += 1
                    st.rerun()
            sp_cs, bot_cs, warn_cs = preview_spec(spec8, cs["lengths"], cs["joints"])
            lay_cs = sp_cs.layout()
            w_xml = pole_weight(spec8)["total_weight"]
            w_cs = pole_weight(sp_cs)["total_weight"]
            st.dataframe(pd.DataFrame([{
                "Tube": tb["tube_no"], "Fabricated length (ft)": tb["length"],
                "Joint below": ("base" if i == len(lay_cs) - 1 else tb["joint_type"]),
                "Lap (ft)": tb["lap"] if tb["lap"] > 0 else float("nan"),
                "t (in, from XML)": tb["thickness"],
                "D top (in)": tb["d_top"], "D bot (in)": tb["d_bot"]}
                for i, tb in enumerate(lay_cs)]), hide_index=True, width="stretch",
                column_config={c_: st.column_config.NumberColumn(format="%.2f") for c_ in
                               ("Fabricated length (ft)", "Lap (ft)", "D top (in)", "D bot (in)")}
                | {"t (in, from XML)": st.column_config.NumberColumn(format="%.4f")})
            st.caption(f"Bottom tube {bot_cs:.2f} ft · total {sp_cs.total_length:.2f} ft · preview "
                       f"weight {w_cs:,.0f} lb (XML {w_xml:,.0f} lb; thicknesses borrowed from the XML, "
                       "the optimizer sizes them).")
            for w_ in warn_cs:
                st.warning(w_)
            spec_v = sp_cs if show_cs else spec8
            if show_cs:
                st.info("Views and clearance check below show the **custom layout**.")
            L8    = build_layout(spec_v, base8, p8)

            m = st.columns(5)
            m[0].metric("Height", f"{L8.total_length:.2f} ft")
            m[1].metric("Above GL", f"{L8.agl_height:.2f} ft")
            m[2].metric("Tubes", f"{len(L8.tubes)}")
            m[3].metric("Slip joints", f"{len(L8.slip_joints)}")
            m[4].metric("Base plate" if L8.base_plate else "Embedded", f"Ø{L8.base_plate.diameter:.1f} in" if L8.base_plate else f"{L8.embedment:.2f} ft")

            # ---- brackets / vangs and clearance to slip joints -------------
            from keepout import TYPES, check, stations_from_df
            st.subheader("Brackets, vangs and clearance to slip joints")
            st.caption(
                "One row per elevation: clamps come from the XML; add rows for other brackets or "
                "vangs. Set **Bracket** or **Vang** and its **overall height (in)** — it is split "
                "half above and half below the elevation. Then set the clear distance you need from "
                "the bracket/vang **top to the slip joint above** and from its **bottom to the slip "
                "joint below** (ft). Slip joint = top of male to bottom of female. A row is checked "
                "when it has a bracket/vang or a clearance > 0; defaults are 0 (nothing assumed). "
                "**Edits apply when you click Update.** The Optimizer tab can enforce these rows.")
            ver_key = f"ko_ver_{fkey}"
            canon = ko_table(L8, tmp_path)
            ref_used = st.session_state.get(f"ko_ref_used_{fkey}", "From pole top")
            from_gl = ref_used == "Above ground line"
            ecol = "Elevation above GL (ft)" if from_gl else "Elevation from top (ft)"
            show = canon.copy()
            show.insert(1, ecol, (L8.agl_height - show["from_top"]) if from_gl else show["from_top"])
            show = show.drop(columns=["from_top"])

            with st.form(f"ko_form_{fkey}"):
                f1 = st.columns([1.4, 1, 1])
                ref_new = f1[0].radio("Enter elevations as", ["From pole top", "Above ground line"],
                                      index=1 if from_gl else 0, horizontal=True,
                                      key=f"ko_ref_{fkey}",
                                      help="Switches the elevation column on Update.")
                fa = f1[1].number_input("Fill: clear to joint above (ft)", min_value=0.0, step=0.25,
                                        value=0.0, key=f"ko_fa_{fkey}")
                fb = f1[2].number_input("Fill: clear to joint below (ft)", min_value=0.0, step=0.25,
                                        value=0.0, key=f"ko_fb_{fkey}")
                edited = st.data_editor(
                    show, num_rows="dynamic", hide_index=True, width="stretch",
                    key=f"ko_editor_{fkey}_{st.session_state[ver_key]}",
                    column_config={
                        "Item": st.column_config.TextColumn(required=True),
                        ecol: st.column_config.NumberColumn(
                            format="%.2f", step=0.25, required=True,
                            min_value=-L8.embedment if from_gl else 0.0),
                        "Bracket / vang": st.column_config.SelectboxColumn(options=TYPES, required=True),
                        "Height (in)": st.column_config.NumberColumn(format="%.2f", min_value=0.0,
                                                                     step=0.5,
                                                                     help="Overall height; half above, half below"),
                        "Clear to joint above (ft)": st.column_config.NumberColumn(
                            format="%.2f", min_value=0.0, step=0.25,
                            help="Bracket/vang top to the bottom of the slip joint above"),
                        "Clear to joint below (ft)": st.column_config.NumberColumn(
                            format="%.2f", min_value=0.0, step=0.25,
                            help="Bracket/vang bottom to the top of the slip joint below"),
                        "Source": st.column_config.TextColumn(disabled=True),
                    })
                grp_key = f"ko_grp_{fkey}"
                grp_new = st.multiselect(
                    "Keep on one shaft (no slip or flange joint between these)",
                    options=[str(x) for x in canon["Item"]],
                    default=[x for x in (st.session_state.get(grp_key) or [])
                             if x in set(str(y) for y in canon["Item"])],
                    help="E.g. C2 + C3. No joint may sit between the top of the highest member's "
                         "clear zone and the bottom of the lowest member's clear zone (each member "
                         "uses its own height and clearances from the table).")
                b1 = st.columns([1, 1, 3])
                do_update = b1[0].form_submit_button("Update check & views", type="primary")
                do_fill = b1[1].form_submit_button("Fill all rows + update")

            if st.button("Reset table to XML", key=f"ko_reset_{fkey}"):
                del st.session_state[f"ko_{fkey}"]
                st.session_state[ver_key] = st.session_state.get(ver_key, 0) + 1
                st.rerun()

            if do_update or do_fill:
                nc = edited.copy()
                nc["Source"] = nc["Source"].fillna("user")
                for c_ in ["Height (in)", "Clear to joint above (ft)", "Clear to joint below (ft)"]:
                    nc[c_] = pd.to_numeric(nc[c_], errors="coerce").fillna(0.0)
                nc["Bracket / vang"] = nc["Bracket / vang"].fillna("None")
                nc["Item"] = nc["Item"].fillna("")
                elev = pd.to_numeric(nc[ecol], errors="coerce")
                nc = nc[elev.notna()].copy()
                elev = elev[elev.notna()]
                nc.insert(1, "from_top", ((L8.agl_height - elev) if from_gl else elev).round(4))
                nc = nc.drop(columns=[ecol])[KO_COLS].reset_index(drop=True)
                if do_fill:
                    nc["Clear to joint above (ft)"] = float(fa)
                    nc["Clear to joint below (ft)"] = float(fb)
                st.session_state[f"ko_{fkey}"] = nc
                st.session_state[grp_key] = list(grp_new)
                st.session_state[f"ko_ref_used_{fkey}"] = ref_new
                st.session_state[ver_key] += 1
                st.rerun()

            from keepout import all_joints, GROUP
            _ko8, _all8 = ko_stations(L8, tmp_path)
            _J8 = all_joints(L8)
            # every table row (checked or not) + the same-shaft group
            res8 = check(_all8 + [x for x in _ko8 if x.kind == GROUP], _J8)
            n_chk = sum(r_.ok is not None for r_ in res8)
            n_bad = sum(r_.ok is False for r_ in res8)
            if n_chk == 0:
                st.info("No rows checked yet. Set a bracket/vang or a clearance on a row, then Update.")
            elif n_bad:
                st.error(f"✗ {n_bad} of {n_chk} checked elevations are too close to a slip joint.")
            else:
                st.success(f"✓ All {n_chk} checked elevations clear the slip joints.")

            _jmap8 = {j_.no: j_ for j_ in _J8}

            def _jtxt(no):
                if no is None or no not in _jmap8:
                    return "—"
                j_ = _jmap8[no]
                return (f"#{no} ({j_.top_from_top:.2f}–{j_.bot_from_top:.2f})" if j_.kind == "slip"
                        else f"flange {no} ({j_.top_from_top:.2f})")
            st.dataframe(pd.DataFrame([{
                "Item": r_.station.label, "Type": r_.station.kind,
                "From top (ft)": r_.station.from_top,
                "Above GL (ft)": L8.agl_of(r_.station.from_top),
                "Band from top (ft)": f"{r_.station.band_top:.2f}–{r_.station.band_bot:.2f}",
                "Joint above": _jtxt(r_.above_no),
                "Gap above (ft)": r_.gap_above, "Need above (ft)": r_.station.clr_above,
                "Joint below": _jtxt(r_.below_no),
                "Gap below (ft)": r_.gap_below, "Need below (ft)": r_.station.clr_below,
                "Result": {True: "✓ OK", False: "✗ " + r_.reason, None: "not checked"}[r_.ok],
            } for r_ in res8]).round(2), width="stretch", hide_index=True)

            # ---- arm connections: thru-vang width fit -----------------------
            from arm_connection import (BRACKET_TYPES, BEND_TYPES, ORIENTATIONS, DEFAULT_NOTE, DEFAULT_CLEARANCE,
                                        check_all as _ac_check)
            st.subheader("Arm connections — thru-vang width fit")
            st.caption(
                "One row per davit arm from the XML. Pick **Bent** or **3-piece** to check a row (None = "
                "not checked). The thru-vangs pass through the pole, so the pole across flats at the "
                "arm must be at least **w_vang_outer + 2 × (wall + c)** — the Arm Connection Design "
                "Mathcad sheets (bent v2.0.2, 3-piece v1.0.6). Wall and diameter are the actual tube's "
                "at that elevation; inside a slip-joint lap both walls count. Bent needs t arm, "
                "t bracket and bend; 3-piece needs t legs (t face is only checked against the "
                "t legs ≥ t face − 3/4 in note). Bolts are optional: they set the vang height. "
                "Width fit only — bolt, vang, bracket and weld strength are not checked yet. "
                "**Edits apply when you click Update.**")
            ac_ver = f"ac_ver_{fkey}"
            ac_canon = ac_table(L8, tmp_path, p8)
            if ac_canon.empty:
                st.info("No davit arms on pole attachments in this XML.")
            else:
                ac_show = ac_canon.copy()
                ac_show.insert(4, ecol, (L8.agl_height - ac_show["from_top"]) if from_gl
                               else ac_show["from_top"])
                ac_show = ac_show.drop(columns=["from_top", "Clearance c (in)"])
                st.session_state.setdefault(f"ac_hmode_{fkey}", AC_HMODES[0])
                num = lambda **kw: st.column_config.NumberColumn(format="%.4g", min_value=0.0, **kw)
                with st.form(f"ac_form_{fkey}"):
                    g1 = st.columns([1, 1, 2])
                    g1[0].caption(f"Pole clearance c (fixed): {DEFAULT_CLEARANCE['Bent']:g} in bent · "
                                  f"{DEFAULT_CLEARANCE['3-piece']:g} in 3-piece — {DEFAULT_NOTE}")
                    g1[2].radio("Bracket / vang height used by the slip-joint clearance check",
                                AC_HMODES, key=f"ac_hmode_{fkey}",
                                help="Calculated: vang height from the bolts (2 × outermost bolt offset "
                                     "+ 2 × edge distance, at least arm AF + 2 × max(t arm, 0.5 in)); "
                                     "3-piece uses its face height. Replaces the typed height of the row "
                                     "with the same Item above. Rows without bolts keep the typed height.")
                    ac_ed = st.data_editor(
                        ac_show, num_rows="fixed", hide_index=True, width="stretch",
                        key=f"ac_editor_{fkey}_{st.session_state.get(ac_ver, 0)}",
                        column_config={
                            "Item": st.column_config.TextColumn(disabled=True),
                            "Attach": st.column_config.TextColumn(disabled=True),
                            "Arm": st.column_config.TextColumn(disabled=True),
                            ecol: st.column_config.NumberColumn(format="%.2f", disabled=True),
                            "Azimuth (deg)": st.column_config.NumberColumn(format="%.1f", disabled=True),
                            "Bracket type": st.column_config.SelectboxColumn(options=BRACKET_TYPES,
                                                                              required=True),
                            "Arm AF (in)": num(help="Arm base across flats. From the XML davit outer "
                                                    "diameter (taken as across flats) — check it."),
                            "Arm flats": st.column_config.NumberColumn(min_value=4, max_value=12, step=1),
                            "Orientation": st.column_config.SelectboxColumn(
                                options=ORIENTATIONS, required=True,
                                help="F-F uses the arm AF; P-P uses its corner-to-corner width."),
                            "t arm (in)": num(help="From the XML davit property"),
                            "t bracket (in)": num(help="Bent bracket plate (= vang thickness)"),
                            "Bend": st.column_config.SelectboxColumn(options=BEND_TYPES, required=True),
                            "Vang reduction (in)": num(help="Bent only: w_vang_red — arm shaft welds on "
                                                            "the bracket radius. Vang width may not drop "
                                                            "below the arm AF."),
                            "t legs (in)": num(help="3-piece legs (= vang thickness)"),
                            "t face (in)": num(help="3-piece face plate"),
                            "Bolt d (in)": num(), "Bolts per vang": num(step=1),
                            "Bolt spacing (in)": num(),
                            "Source": st.column_config.TextColumn(disabled=True),
                        })
                    ac_do = st.form_submit_button("Update arm connection check", type="primary")
                if st.button("Reset arm table to XML", key=f"ac_reset_{fkey}"):
                    del st.session_state[f"ac_{fkey}"]
                    st.session_state[ac_ver] = st.session_state.get(ac_ver, 0) + 1
                    st.rerun()
                if ac_do:
                    nc = ac_ed.copy()
                    nc.insert(3, "from_top", ac_canon["from_top"].values)
                    nc["Clearance c (in)"] = ac_canon["Clearance c (in)"].values      # fixed (not edited)
                    nc = nc.drop(columns=[ecol])[AC_COLS].reset_index(drop=True)
                    st.session_state[f"ac_{fkey}"] = nc
                    st.session_state[ac_ver] = st.session_state.get(ac_ver, 0) + 1
                    st.rerun()

                ac_res8 = _ac_check(ac_inputs(tmp_path), spec_v)
                n_ac = sum(r_.ok is not None for r_ in ac_res8)
                n_acb = sum(r_.ok is False for r_ in ac_res8)
                if n_ac == 0:
                    st.info("No arm connections checked yet. Set a bracket type on a row, then Update.")
                elif n_acb:
                    st.error(f"✗ {n_acb} of {n_ac} arm connections do not fit the pole.")
                else:
                    st.success(f"✓ All {n_ac} checked arm connections fit the pole.")
                if n_ac:
                    st.dataframe(pd.DataFrame([{
                        "Item": r_.inp.label, "Bracket": r_.inp.bracket,
                        "From top (ft)": r_.inp.from_top, "Above GL (ft)": L8.agl_of(r_.inp.from_top),
                        "Pole section": r_.sec.tube if r_.sec else "—",
                        "Pole AF (in)": r_.sec.d_af if r_.sec else None,
                        "Wall (in)": r_.sec.t_eff if r_.sec else None,
                        "w vang outer (in)": r_.geom.w_vang_outer if r_.geom.ok else None,
                        "w bracket outer (in)": r_.geom.w_brkt_outer if r_.geom.ok else None,
                        "Bend r (in)": r_.geom.rad_brkt,
                        "c (in)": r_.inp.c,
                        "AF needed (in)": r_.d_min, "Margin (in)": r_.margin,
                        "Height (in)": r_.geom.height if r_.geom.ok else None,
                        "Result": {True: "✓ OK", False: "✗ " + r_.reason}[r_.ok],
                        "Notes": "; ".join(r_.geom.notes),
                    } for r_ in ac_res8 if r_.ok is not None]).round(3), width="stretch",
                        hide_index=True)

            # ---- one view panel: 3D (three.js / Plotly) and 2D, switched by tabs ----
            from pole_viewer import pole_viewer, scene_from, svg_viewer, fig_to_svg
            st.markdown("**Pole views**")
            vt_smooth, vt_basic, vt_2d = st.tabs(["3D · smooth (three.js)", "3D · basic (Plotly)",
                                                  "2D elevation"])
            with vt_smooth:
                pole_viewer(scene_from(L8, res8, SB, token=fkey,
                                       conns=(ac_res8 if not ac_canon.empty else None)),
                            height=820, key=f"pv_{fkey}")
                st.caption("Left-drag rotate · right-drag pan · wheel zoom to cursor · double-click "
                           "a part to focus. Amber = slip joint (male top to female bottom). "
                           "See-through sleeve = clear zone (blue clear, red clash). Blue diamonds = "
                           "elevations on one face. Arms and brackets from the XML at their real "
                           "length and taper. Hover any part for details.")
            with vt_basic:
                _view3d(L8, res8, fkey)
                st.caption("Fallback view in case the smooth one does not load. Amber = slip joint "
                           "zone; see-through sleeves = clear zones (blue clear, red clash).")
            with vt_2d:
                names8 = {a.joint: a.label for a in L8.attachments}
                fig8 = _draw_pole_diagram(spec_v, base8, SB, clamp_names=names8, keepout=res8,
                                          arms=L8.arms)
                svg_viewer(fig_to_svg(fig8), SB, height=820, token=fkey, key=f"sv_{fkey}")
                plt.close(fig8)
                st.caption("Vector drawing (stays sharp at any zoom): wheel zoom to cursor · drag to "
                           "pan · double-click to zoom in · Fit / Fit width. Dimensions in ft; pole "
                           "width drawn 1.6× for clarity, arm lengths true.")

            with st.expander("All locations on the pole"):
                st.dataframe(pd.DataFrame(location_rows(L8)).round(2), width="stretch",
                             hide_index=True)
        except Exception as e:
            show_error(e)
