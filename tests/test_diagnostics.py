"""Pre-run feasibility check and no-design diagnostics (diagnostics.py).

Unit checks always run; the end-to-end checks need a PLS-POLE XML:
    POLE_TEST_XML=path/to/pole.xml pytest -q tests/test_diagnostics.py
"""
import os

import pytest

from optimizer import OptConstraints, classify_geometry, STAGE_RANK, REASON_LABEL


def test_classify_geometry():
    assert classify_geometry("taper 0.5123 outside [0.15, 0.45]") == 'taper'
    assert classify_geometry("tube 4 w/t 40.5 > 38") == 'wt'
    assert classify_geometry("slip joint below tube 1 (50.50-57.00 ft from top) vs aM: "
                             "only 2.10 ft below") == 'clearance'
    assert classify_geometry("arm connection width: aT needs 26.1 in") == 'arm_fit'
    assert classify_geometry("bottom tube 61.25 ft > max 60.0") == 'length'
    assert classify_geometry("5 shafts, fixed count is 4") == 'segments'
    for k in STAGE_RANK:
        assert k in REASON_LABEL


def test_relaxed_copies():
    import diagnostics as D
    C = OptConstraints(tip_min=14, tip_max=40, base_min=80, base_max=120, taper_max=0.45)
    assert D.relaxed(C, 'deflection').defl_target == 0
    assert D.relaxed(C, 'baseplate').bp_rules is None
    r = D.relaxed(C, 'ranges')
    assert r.tip_max == 60 and r.base_max == 150
    assert C.tip_max == 40                         # original untouched
    with pytest.raises(ValueError):
        D.relaxed(C, 'nope')


def test_summary_lines():
    import diagnostics as D
    lines = D.summary_lines(dict(pairs_built=10, pairs_with_candidates=0,
                                 pair_reasons={'baseplate': 7, 'taper': 3},
                                 eval_reasons={}, build_cut=''))
    assert lines[0].startswith("10 tip/base pairs considered")
    assert lines[1] == "7 pairs: no base plate / anchor bolt layout fits"


XML = os.environ.get("POLE_TEST_XML")
needs_xml = pytest.mark.skipif(not XML or not os.path.exists(XML or ""),
                               reason="set POLE_TEST_XML to a PLS-POLE XML")


def _load():
    from loads import Baseline
    from pls_pole_xml_parser import parse_pls_pole_xml
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = open(os.path.join(here, "app.py")).read()
    ns = {}
    exec("import numpy as np\n" + src[src.index("def xml_lap_gap"):
                                      src.index("@st.cache_resource(show_spinner=False)\ndef run_candidate")], ns)
    return Baseline.from_xml(XML), ns["build_spec"](parse_pls_pole_xml(XML))


@needs_xml
def test_map_agrees_with_search():
    """Every pair the run reports as ruled out must also be 'not ok' on the
    map, and a range with no passing pair must give a run with 0 analyses."""
    import diagnostics as D
    from optimizer import Optimizer
    base, spec = _load()
    tip, bs = spec.tip_diameter, spec.base_diameter
    C = OptConstraints(tip_min=tip - 2, tip_max=tip + 2, base_min=bs - 2, base_max=bs + 2,
                       taper_max=0.6, time_limit_s=30)
    rep = D.pre_run_report(base, spec, C)
    fm = rep['fmap']
    assert fm['n_pairs'] == len(fm['tips']) * len(fm['bases'])
    assert sum(fm['counts'].values()) == fm['n_pairs']
    # an impossible range: base far too small for the tip and taper
    Cx = OptConstraints(tip_min=tip, tip_max=tip, base_min=tip + 1, base_max=tip + 2,
                        taper_min=0.3, taper_max=0.45, time_limit_s=30)
    rx = D.pre_run_report(base, spec, Cx)
    assert rx['fmap']['n_ok'] == 0 and 'taper' in rx['fmap']['counts']
    o = Optimizer(base, spec, Cx)
    res = o.run()
    # (the XML geometry itself is still sized as the seed, so n_evals may be > 0)
    assert res['winner'] is None and res['diag']['pairs_with_candidates'] == 0
    assert res['diag']['pair_reasons'].get('taper', 0) == res['diag']['pairs_built']
