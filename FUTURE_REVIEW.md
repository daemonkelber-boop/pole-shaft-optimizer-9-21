# Future review — items flagged by Jainesh (2026-12-03)

Items kept as the Mathcad sheet (or as noted) for now, to be looked at later. The same list is shown at the top of **Tab 9 · Arm Connections** (`arm_design.FUTURE_REVIEW` — keep both in sync).

## Arm connections (Tab 9)

1. **Vang bearing limit** — Sheet checks f_br <= 1.65 Fy but its text cites Eq. 6.2-5 (1.9 Fy) and it prints the usage ratio as f_br / Fy. The app follows the sheet check (1.65 Fy) and shows usage against that limit; the sheet's f_br / Fy ratio is shown in the calc sheet. Look up the governing limit.
2. **Edge distance L_c trigger** — L_e_min switches on the L_c (bearing) term when P > 0.24 Fu_BOLT t d, while P_check just above uses Fu_VANG. Kept as the sheet; confirm which Fu is intended.
3. **Arm-to-bracket weld section** — Sheet uses octagon constants (w_flat = 0.414(d - t - 2BR), I = 0.438 d^3, 8 sides) for every arm, also 4-, 6- and 12-sided arms. Kept; an 'actual flats' option exists in the engine (it reproduces 0.438 d^3 for octagons).
4. **V_horz carried as bolt tension** — Sheet takes the arm's horizontal shear V_horz as bolt TENSION (T_s = V_horz / 2n), on top of the bolt shear from the moments. To review: the vang bolts run through both vangs, i.e. horizontally across the arm; V_horz (horizontal, perpendicular to the arm in PLS-POLE davit axes) therefore loads them along their axis only if that axis convention holds. Confirm the PLS-POLE davit force axes against the bracket, and whether V_horz should be bolt shear (combined with v_y) instead of, or as well as, tension.
5. **Arm-to-bracket weld allowable** — The arm weld reuses f_allow_shear_brkt = 0.58 min(Fy_vang, Fy_pole) from the vang weld block instead of min(Fy_arm, Fy_brkt). Same numbers for the sheets checked (65/50 ksi); differs when the arm or bracket grade differs. Kept as the sheet.
6. **Arm weld: M_horz counted as shear** — Arm-to-bracket weld puts M_horz into f_brkt_weld_shear_y (M_horz c / I) and only M_vert into tension. M_horz bends the arm sideways, so it is a normal (push-pull) stress on the weld like M_vert. Treated as shear, the arm wall looks overloaded (27ft C2 broken: 13.7 k/in on 1/4 in = 55 ksi vs 0.58 Fy = 37.7); treated as normal it is 54 ksi vs Fy 65 (84%), consistent with PLS-POLE's own arm usage of 91.3% at the base. Also review whether a CJP groove weld with matching filler should be checked on the base metal instead of the 0.5 F_EXX throat check.
7. **Weld sizes silently capped** — Sheet caps the arm weld throat at 5/16 in and the vang weld at 3/4 in without failing. The app keeps the sheet sizes but FLAGS a connection whose calculated size exceeds the cap.
8. **Arm TP-4 effective throat** — Sheet computes t_eff_throat = t_arm - 1/8 (0.125 in for a 1/4 in arm) but never compares it with the required throat E (often 1/4 in). Review the PJP prep vs the required throat.
9. **Doubler for 3-piece brackets** — Bent sheet adds a doubler when the vang weld exceeds the pole wall; the 3-piece sheet has no such provision, so the app does not flag it for 3-piece. Engineering need not confirmed -- the same through-wall weld condition exists.
10. **Bent bracket thickness above 1-1/4 in** — Sheet note says to use a 3-piece bracket above 1-1/4 in, but your conductor-arm sheets use 1-1/2 in bent brackets (Hot bend table goes to 2 in). The app allows bent up to 2 in.
11. **Vang length elevation** — Sheet sizes every vang of a type with the pole AF at the BOTTOM arm (Elev_arm_bot). The app uses the pole AF at the bottom of each vang (shorter, lighter vangs for upper arms).
12. **Pole section at the arm** — Sheet: one taper from the pole top and one t_pole. App: actual tube AF and wall at the arm (including slip-joint laps).
13. **A325 strength on the 3-piece sheet** — The 3-piece sheet (v1.0.6) still uses A325 81/105 ksi above 1 in; the app uses the published 92/120 ksi (decision 2026-12-03), so bolt usages are lower than the sheet for 1-1/8 to 1-1/2 in bolts (27ft C2 sheet: shear 74.3% sheet vs 65.0% app). Update the sheet's Bolt_capacity table.
14. **3-piece verified on one sheet only** — 3-piece checked against 27ft_Arm_Connection_Design_3PIECE_BRKT_v1.0.6 (C2, Deadend/Broken case) -- every value matches except the bolt strength above. The fillet vang weld, face size and bracket bending follow that sheet.
15. **3-piece stiffener** — Not designed (not used at the moment) -- flag only.
16. **Bolt weight in auto-size** — Auto-size ranks by vang + bracket steel; bolts are not weighed.

## Decisions already made (2026-12-03, not for review)

- Pole clearance c fixed: 1.0 in bent, 1.5 in 3-piece (not user-editable).
- A325 bolts: published ASTM F3125 strengths 92/120 ksi for 1/2–1-1/2 in on both bracket types; A354 BC 109/125 ksi to 2-1/2 in, 99/115 above.
- Vang bearing: as the Mathcad sheet (check 1.65 Fy) — see item 1.
- Weathering plate > 4 in: A588 Gr46, 46/67 ksi (bracket / vang plates and base plates).
- Vang-to-pole weld and bracket stress terms: as the sheets (bent verified line by line on SW_ARM_9.5, COND_ARM_23.25, COND_ARM_27; 3-piece on 27ft C2 broken case; tests/test_arm_design_mathcad.py).
- Arm-end forces: the arm's own Origin row (C2_ARM at joint C2_BRKT:T), not the bracket stub (C2_BRKT) rows.
- No doubler check for 3-piece (no provision in that sheet) — see item 8.
- Auto-size: vang / bracket / legs / face not below 5/8 in; the bolt group may set the bracket (vang) height when that gives the lighter design; A325 and A354 BC are both searched.
- Arm base AF: from the XML davit (the 26 in on the COND_ARM sheets was a typo; 22 in is correct).
- Vang sides (No_circuits): 2-sided by default.
- 3-piece stiffener: not used at the moment — flag only.
