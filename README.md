# Pole Shaft Optimizer

A Streamlit web app for minimum-weight design and ASCE 48-19 strength verification of 12-sided tapered polygonal steel transmission poles. Reads a PLS-POLE XML export file and finds the lightest shaft that passes all load cases.

---

## What it does

Upload a PLS-POLE XML export and the app will:

1. **Parse** the XML — pole geometry, tube layout, load cases, and usage results
2. **Reconstruct geometry & weight** — reproduces PLS-POLE's per-tube weights to ~0.15%
3. **Build the load model** — shaft wind, self-weight, ice, and insulator attachment loads, all recomputed for the candidate geometry
4. **Run a second-order (P-delta) deflection solver** — geometrically nonlinear cantilever, iterates to convergence, validated against PLS-POLE's own deflection output
5. **Check ASCE 48-19 strength** — local buckling (Fa), bending (Fb), combined stress, and shear at section points along the shaft, matching PLS-POLE's perimeter-point stress checks
6. **Search for the minimum-weight shaft** — enumerates (tip diameter, base diameter, tube layout, wall thickness) combinations, screens on governing load cases, then fully verifies the best candidates on all load cases

---

## App tabs

| Tab | Description |
|-----|-------------|
| **PLS-POLE XML Parser** | Raw data browser — file metadata, table inventory, pole properties, load case list, governing usage summary |
| **Geometry & Weight** | Tube layout, section properties (w/t, I, S), weight breakdown, geometry constraint check, taper/diameter plots |
| **Load Model** | Load case parameters, first-order base reactions, point loads at attachments, shaft element loads, load distribution plots |
| **ASCE 48-19 Strength Check** | Max usage per load case, governing section detail, engine vs PLS-POLE usage comparison |
| **Deflection — P-delta solver** | Deflection limit check, tip deflection across all load cases, deflection profile plots |
| **Minimum-Weight Optimizer** | Full shaft optimization: baseline summary, recommended design, design map, convergence log, export results |

---

## Architecture

```
app.py                   Streamlit UI — all seven tabs
style_b.py               Style B (Light Command Center) layer: header, pill tabs, cards, chart colours
.streamlit/config.toml   Style B light + dark theme (switch: ⋮ menu → Settings → Theme)
pls_pole_xml_parser.py   XML parser (windows-1252 encoding, per-load-case tables)
geometry.py              PoleSpec, Segment, section properties, fabrication limits
loads.py                 Baseline (from XML) + LoadModel (recomputed per candidate)
deflection.py            P-delta cantilever solver (large-displacement)
strength.py              ASCE 48-19 section checks — calls mechanics_engine
mechanics_engine.py      Perimeter stress check (Fa, Fb, combined, shear)
weight.py                Steel weight from geometry (490 lb/ft³)
optimizer.py             Minimum-weight search (coarse screen → fine refine → verify)
arm_connection.py        Arm-to-pole thru-vang connection (bent / 3-piece bracket, per the Arm
                         Connection Design Mathcad sheets): pole width fit at each arm; framework
                         for the full design (arm-end forces per load case from the XML)
extract_dataset.py       Utility to extract training/validation data from XML exports
check_all.py             Batch validation script against a set of reference XML files
```

---

## Getting started

### Requirements

```
streamlit
numpy
lxml
matplotlib
pandas
openpyxl
plotly
```

Install with:

```bash
pip install -r requirements.txt
```

### Run the app

```bash
streamlit run app.py
```

Then open the URL shown in the terminal (usually `http://localhost:8501`).

### Input file

Export your model from PLS-POLE via **File → Export XML**. The parser expects the standard PLS-POLE XML format (PLS-POLE Version 21.01+, windows-1252 encoding).

---

## Analysis settings (sidebar)

| Setting | Options | Notes |
|---------|---------|-------|
| **Inside bend radius** | 4.5t (matches PLS-POLE) / 4.0t (ASCE 48-19 cap) | Affects flat width `w` and the w/t → local buckling Fa calculation |
| **Shear for stress check** | resultant / transverse_only | Transverse-only reproduces PLS-POLE on tangent structures; resultant is conservative |
| **Slip-joint lap stiffness** | midpoint / outer / inner / sum | Controls which tube wall carries bending stiffness through a lap. `midpoint` (default) is conservative by +0.1% to +0.6% vs PLS-POLE tip deflection |

---

## Tube lengths, segments and ranking (optimizer)

- **Splice heights are searched directly.** Besides the standard-length grid, every (tip, base) pair gets the layout whose splice heights minimise estimated weight (dynamic programme over 0.5 ft splice positions, non-bottom tubes from the min tube length to the normal max). The seed XML's own tube lengths are also tried at every pair. All candidates are then sized, screened and fully verified as before.
- **Lightest passing design wins**, subject to one setting, *Minimum saving to accept a fabrication penalty (extra segment or 57–60 ft tube)*, X = 2% by default, test ≥ X%:
  - an extra segment is used only if it saves ≥ X% per extra segment over the best design with fewer segments (also when a 57–60 ft tube is what removes the segment);
  - a 57–60 ft tube is used only if it saves ≥ X% over the best design at the same segment count *without* a long tube.
- Non-bottom tubes shorter than the preferred length carry no penalty; a short-tube layout replaces the best standard layout when it is ≥ 0.5% lighter (fixed noise tolerance, `optimizer.NOISE_PCT`).

---

## Scope and assumptions

- **12-sided (dodecagonal) tapered poles only** — round poles are not supported
- **Slip joints and flange joints** — both modelled; taper is single and continuous
- **Embedment** — fixed input, not optimized; embedded poles taken as fixed at the ground line (rigid foundation)
- **Shaft wind and self-weight** recomputed for each candidate; wire and insulator loads carried over unchanged from the baseline XML
- **Davit arm self-weight and arm wind** are not modelled (minor residual per validation)
- **Base plate** weight is not included in the optimizer objective

---

## Validation

The engine has been verified against real PLS-POLE exports:

- Moment profiles agree to **< 1% mean error** on the governing load case
- Per-tube weights reproduced to **< 0.15%**; total shaft weight to **< 0.4 lb**
- Tip deflection reproduced to within **< 2%** (midpoint lap stiffness, base-plate pole)
- ASCE 48-19 Fa (local buckling) matches PLS-POLE when using the same bend radius factor

---

## Arm connection width fit (Tab 8 · Pole View, enforced in Tab 6)

Thru-vangs pass through the pole, so at every checked arm the pole across flats must satisfy
`D_AF >= w_vang_outer + 2 × (wall + c)` (Arm Connection Design Mathcad sheets: bent bracket v2.0.2,
3-piece bracket v1.0.6). The app uses the actual tube diameter and wall at the arm elevation (both
walls inside a slip-joint lap). The bracket type is chosen per arm; a blank clearance uses the
per-type setting (sheet values: bent 1.0 in, 3-piece 1.5 in). Optional bolt inputs give the vang
height, which the slip-joint clearance check can use instead of the typed height. Scope: width fit
only — bolt, vang, bracket and weld strength are not checked yet. Regression against the sheets:
`pytest tests/test_arm_connection.py`.

## Optimizer runs: background worker + run tracker

Optimizer runs execute in a background worker on the server (`run_tracker.py`), not inside the
browser session, so switching windows, reloading or clicking other controls no longer stops them.
Re-open the page (URL keeps `?run=<id>`) or re-upload the same XML to re-attach. **Stop run**
ranks the designs found so far.

**Tab 6 → Run tracker & error log** lists every run: status (running / done / stopped / error /
orphaned), phase, evaluations, memory, the last code position, stall stacks, the full traceback
and downloadable `trace.jsonl` / `status.json` / `error.log` / candidate CSV. Heartbeats also go to
stdout as `[opt-trace]` lines (Streamlit Cloud "Manage app" log). A run marked **orphaned** means
the server process restarted during it (out of memory, redeploy or sleep); its last heartbeat shows
how far it got and the memory it was using.

## Feasibility check, no-design diagnosis, Troubleshoot (Tab 6)

- **🔎 Check feasibility** (also runs automatically on **▶ Run**): sweeps the tip/base grid with
  the optimizer's fast pre-screen (layout-independent checks + the lower bound on a few
  representative tube layouts; seconds, no analysis). Shows a tip × base map coloured by the
  first check each pair fails, what each blocking rule needs in numbers (base plate: minimum
  base with 2.25 in anchor bolts; taper; w/t per wall; deflection/strength from a wider sweep),
  and suggested ranges with an **Apply** button. If no pair can work the run is not started
  (**Run anyway** is offered). Bracket / vang clearances depend on joint positions, so they are
  checked in the search, not on the map.
- **Rejection counts**: every pair ruled out before analysis is counted by reason
  (`Optimizer.diag`, `res['diag']`), shown live, in the candidate log and on the no-design screen.
- **No-design screen**: what happened in one sentence, counts and timings, XML warnings
  (no base plate on a foundation pole, baseline over 100%, w/t over limit, joints in a clearance
  zone), what each rule needs, the closest design (lightest design breaking only the blocking
  rule, and by how much), and the rule-by-rule test.
- **🛠 Troubleshoot** (collapsed): "Which rule blocks?" (one rule relaxed at a time) and "Find the
  closest design" for any rule.
- Base plate screen uses first-order base moments (the baseline's P-delta made it too strict
  when the baseline was far over its limits); every reported design is still checked with its
  own reactions. XML without a base plate on a non-embedded pole: Tab 6 asks whether to size one
  (default Yes).
- Starting point by load case (strength %, deflection % and each case's deflection limit) at the
  top of Tab 6.
- Code: `diagnostics.py` (computation), `diag_ui.py` (views), tests in `tests/test_diagnostics.py`.
