#!/usr/bin/env python3
"""Extended Data Fig. 3 | Typed falsification and the one-shot agent with the same language models: false support, false
localizations and the cost on true claims.

One row per model and field in which both approaches ran (28 cells: 10 models in Alzheimer's imaging, 6 in each other field).
a, realistic false claims supported (pooled families); b, true claims of the same families detected. Typed falsification per
cell from paper/supplementary/ST2_typed_cells.csv (typed_falsification/scripts/write_st7.py, the cells of Fig. 3c); one-shot agent per
cell from the endpoint tables read by edstyle.get: experiments/2_other_agents_and_models/one_shot_agent (Qwen3.8-27B, Qwen3-30B), experiments/2_other_agents_and_models/open_models, experiments/1_sequential_agent/social_science_and_genetics and the NHANES summary
endpoints. c (2026-12-17, from the former Fig. 3c): false localizations supported in Alzheimer's imaging (32 per model, original
outcome coding), one-shot agent from experiments/2_other_agents_and_models/one_shot_agent / experiments/2_other_agents_and_models/open_models endpoint tables ('P-T E3 false localisation'), typed falsification from
the per-unit typed decisions (make_fig3.units); outside imaging from edstyle.get (one-shot) and make_fig3.units (typed).
Aggregates and per-unit model outputs only. Output: ED3.pdf / .svg / .tiff / .png and source_data/ED3.xlsx."""
from fractions import Fraction

import pandas as pd

import edstyle as es

ps = es.ps
SD = ps.Source("ED3")
P3 = es.P3

MODELS = {"ad": ["q38", "q4_35b", "w30", "gemma4", "huatuo3", "glimmer", "g4_26b", "mg2_26b", "g4_e4b", "mg2_e4b"],
          "soc": ["q38", "gemma4", "glimmer", "gemini", "claude", "gpt"]}
MODELS["gen"] = MODELS["nh"] = MODELS["soc"]
KEYS = {"soc": {"q38": "q38", "gemma4": "gemma4", "glimmer": "glimmer", "gemini": ps.RK["gemini"], "claude": ps.RK["claude"],
                "gpt": ps.RK["gpt_xd"]},
        "nh": {"q38": "q38", "gemma4": "gemma4", "glimmer": "glimmer", "gemini": ps.RK["gemini_nh"], "claude": ps.RK["claude_nh"],
               "gpt": ps.RK["gpt_nh"]}}
KEYS["gen"] = KEYS["soc"]
KEYS["ad"] = {m: m for m in MODELS["ad"]}
ST2_FIELD = {"ad": "Alzheimer's imaging", "soc": "social science", "gen": "genetics", "nh": "health survey"}
RH, GAP_HEAD = 3.0, 6.2          # row height and field-heading height (mm)


def cells():
    st2 = pd.read_csv(P3 / "paper/supplementary/ST2_typed_cells.csv")
    rows = []
    for fld, flab in es.FIELDS:
        for m in MODELS[fld]:
            t = st2[(st2.model == es.lab(m)) & (st2.field == ST2_FIELD[fld])]
            f1 = es.get(fld, KEYS[fld][m], "pooled", "one")
            t1 = es.get(fld, KEYS[fld][m], "struct_power", "one")
            assert len(t) == 1 and f1 is not None and t1 is not None, (fld, m)
            t = t.iloc[0]
            n, ref = int(t.realistic_false_n), int(t.realistic_false_reference_test)
            assert f1["n"] == n and t1["n"] == int(t.true_simulated_n), (fld, m)
            rows.append(dict(field=flab, model=es.lab(m), key=m, false_n=n, false_reference_test=ref,
                             false_typed=int(t.realistic_false_supported), false_one_shot=int(f1["k"]),
                             true_n=int(t.true_simulated_n), true_reference_test=int(t.true_simulated_reference_test),
                             true_typed=int(t.true_simulated_supported), true_one_shot=int(t1["k"])))
    C = pd.DataFrame(rows)
    for a in ("typed", "one_shot"):
        C[f"within_5_points_{a}"] = [abs(Fraction(k - r, n)) <= Fraction(1, 20) for k, r, n in zip(C[f"false_{a}"], C.false_reference_test, C.false_n)]
    return C


def false_localizations():
    """2026-12-17 (the former Fig. 3c, right): false localizations supported by the one-shot agent and by typed falsification
    with the same model on the same 32 claims per cell (Alzheimer's imaging: original outcome coding, as the one-shot runs).
    The loading follows make_fig3.panel_c of 2026-12-16 for imaging and edstyle.get elsewhere."""
    import make_fig3 as F3
    GAR, OMR = P3 / "experiments/2_other_agents_and_models/one_shot_agent/results", P3 / "experiments/2_other_agents_and_models/open_models/results"
    st2 = pd.read_csv(P3 / "paper/supplementary/ST2_typed_cells.csv")
    rows = []
    for fld, flab in es.FIELDS:
        for m in MODELS[fld]:
            if fld == "ad":
                f = (GAR / ("GA_endpoints.csv" if m == "q38" else "GA_W_endpoints.csv")) if m in ("q38", "w30") else OMR / f"OM_{m}_os_endpoints.csv"
                g = pd.read_csv(f).set_index("endpoint").loc["P-T E3 false localisation"]
                k1, n1, ref = int(g.ga_k), int(g.n), float(g.oracle)
                U = F3.units("ad", m)
                sel = U["t_false"] & (U["e"].bench == "E3")
            else:
                r = es.get(fld, KEYS[fld][m], "false_loc", "one")
                k1, n1, ref = int(r["k"]), int(r["n"]), float(r["oracle"])
                U = F3.units(fld, F3.KEYS[fld][m])
                sel = U["t_false"]
                tt = es.get(fld, KEYS[fld][m], "false_loc", "typed")
                assert tt is None or (int(tt["k"]), int(tt["n"])) == (int(U["rej"][sel].sum()), int(sel.sum())), (fld, m, tt)
            kt, nt = int(U["rej"][sel].sum()), int(sel.sum())
            assert nt == n1, (fld, m, nt, n1)
            s2 = st2[(st2.model == es.lab(m)) & (st2.field == ST2_FIELD[fld])].iloc[0]
            lo1, hi1 = ps.cp(k1, n1)
            lot, hit = ps.cp(kt, nt)
            rows.append(dict(field=flab, model=es.lab(m), key=m, n=n1, typed=kt, typed_share=kt / nt, typed_lo=lot, typed_hi=hit,
                             one_shot=k1, one_shot_share=k1 / n1, one_shot_lo=lo1, one_shot_hi=hi1, reference_test_share=ref,
                             typed_all_false_localizations=int(s2.false_localizations_supported),
                             all_false_localizations_n=int(s2.false_localizations_n)))
    return pd.DataFrame(rows)


S2_ARMS = [("typed", "Typed falsification", 55, 27), ("oneshot", "One-shot agent", 51, 49), ("biodsa_react", "BioDSA agent", 51, 53),
           ("metagpt_di", "Data Interpreter", 208, 220), ("popper", "Sequential agent", 231, 235)]   # Table 1b: supported, differs


def typed_without_record():
    """2026-12-17 (handoff review): realistic false claims of Table 1b for which typed falsification with Qwen3.8-27B returned no
    usable record (status other than 'ok' in exec_A1_q38.csv). These claims remain untested and count as not supported; they are
    a different state from an agent run that ends without a parsable verdict."""
    n = k = 0
    for base in ("typed_falsification", "experiments/1_sequential_agent/social_science_and_genetics/typed", "experiments/1_sequential_agent/health_survey/typed"):
        e = pd.read_csv(P3 / base / "results/exec_A1_q38.csv")
        h = e[e.family.isin(["F1", "F2", "F3"]) & ~e.truth & e.primary.eq(True)]
        n, k = n + len(h), k + int(h.status.ne("ok").sum())
        assert not h[h.status.ne("ok")].reject.any(), base
    assert (n, k) == (600, 5), (n, k)
    return k


def s2_overlap():
    """d (2026-12-17, author: S2 panel in ED3d): realistic false claims supported with Qwen3.8-27B by typed falsification and
    by agents that choose their own test, 600 claim-dataset pairs in four fields (the comparison of Table 1b), split by the
    reference test's decision on the same pair. experiments/2_other_agents_and_models/agent_frameworks/results/S2_endpoints.csv, written by experiments/2_other_agents_and_models/agent_frameworks/scripts/af_analyze.py (POOLED
    block: same run_ids for every arm; runs without a verdict count as not supported)."""
    E = pd.read_csv(P3 / "experiments/2_other_agents_and_models/agent_frameworks/results/S2_endpoints.csv")
    E = E[(E.model_block == "qwen") & (E.endpoint == "POOLED realistic false claims (supported)")].set_index("arm")
    rows = []
    for arm, lab, k_tab, d_tab in S2_ARMS:
        r = E.loc[arm]
        n, k, ref = int(r.n), int(r.k), int(r.ref_k)
        only_m, only_ref = int(r.n_supported_ref_not), int(r.n_notsupported_ref_supported)
        both = k - only_m
        assert (n, ref, k, int(r.n_disagree)) == (600, 48, k_tab, d_tab) and only_m + only_ref == d_tab and both == ref - only_ref, arm
        # agents: runs that ended without a parsable verdict (counted as not supported); typed falsification: claims without a
        # usable record (untested, counted as not supported); the sequential decision is defined for every run
        nv = 0 if pd.isna(r.n_noverdict) else int(r.n_noverdict)
        rows.append(dict(approach=lab, claim_dataset_pairs=n, supported=k, reference_test_supported=ref, supported_by_both=both,
                         supported_only_by_this_approach=only_m, supported_only_by_reference_test=only_ref,
                         decisions_differing_from_reference_test=int(r.n_disagree),
                         runs_without_verdict="not applicable" if arm in ("typed", "popper") else nv,
                         claims_without_usable_record=typed_without_record() if arm == "typed" else "not applicable"))
    return pd.DataFrame(rows)


def overlap_axes(F, S, x, y, w):
    """d: one row per approach with a false-support rate close to the reference test; right of zero, the claims it supported
    (cobalt, also supported by the reference test; red, not), left of zero, claims only the reference test supported (salmon);
    black tick, the 48 claims the reference test supported. Outcome colours of the global system (agrees cobalt, differs red)."""
    g = S[S.approach.isin(["Typed falsification", "One-shot agent", "BioDSA agent"])].reset_index(drop=True)
    rh = 4.6
    ax = F.ax(x, y, w, rh * len(g))
    bh = 0.62
    for i, r in g.iterrows():
        b, m, o = r.supported_by_both, r.supported_only_by_this_approach, r.supported_only_by_reference_test
        ax.barh(i, b, left=0, height=bh, color=ps.OK_C, lw=0, zorder=3)
        ax.barh(i, m, left=b, height=bh, color=ps.BAD_C, lw=0, zorder=3)
        ax.barh(i, -o, left=0, height=bh, color=ps.SALMON, lw=0, zorder=3)
        ax.text(b / 2, i, f"{b}", fontsize=5.4, color=ps.WHITE, ha="center", va="center", fontweight="bold", zorder=4)
        ax.text(b + 1.2, i, f"{m}", fontsize=5.4, color=ps.WHITE, ha="left", va="center", fontweight="bold", zorder=6)   # clear of the 48 tick
        ax.text(-o / 2, i, f"{o}", fontsize=5.4, color=ps.INK, ha="center", va="center", zorder=4)
        ax.text(b + m + 1.2, i, f"{b + m}", fontsize=5.4, color=ps.INK, ha="left", va="center", zorder=4)
    ref = int(S.reference_test_supported.iloc[0])
    ax.plot([ref, ref], [-0.55, len(g) - 0.45], color=ps.ORACLE, lw=1.0, zorder=5, solid_capstyle="butt")
    ax.axvline(0, color=ps.INK, lw=0.6, zorder=2)
    ax.text(-1.2, -0.62, "reference test only", fontsize=5.0, color=ps.G1, ha="right", va="bottom")
    ax.text(1.2, -0.62, "supported by the method", fontsize=5.0, color=ps.G1, ha="left", va="bottom")
    ax.set_ylim(len(g) - 0.5, -0.6)
    ax.set_xlim(-30, 62)
    ax.set_xticks([-25, 0, 25, 50])
    ax.set_xticklabels(["25", "0", "25", "50"])
    ps.cats(ax, list(g.approach), axis="y", pad=0.6, fontsize=5.6)
    for t, lab in zip(ax.get_yticklabels(), g.approach):
        t.set_color({"Typed falsification": ps.TYPED, "One-shot agent": ps.ONESHOT}.get(lab, ps.INK))
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("Realistic false claims (of 600)")
    return ax


def field_axes(F, C, x, y, w, fld, flab, which):
    """One small dot plot per field: typed (cobalt) and one-shot (teal) on the same row, joined by a thin line."""
    g = C[C.field == flab].reset_index(drop=True)
    h = RH * len(g)
    ax = F.ax(x, y, w, h)
    for i in range(len(g)):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color=ps.ZEBRA, zorder=0, lw=0)
    ref = 100 * g[f"{which}_reference_test"].iloc[0] / g[f"{which}_n"].iloc[0]
    assert (g[f"{which}_reference_test"] == g[f"{which}_reference_test"].iloc[0]).all()
    ax.axvline(ref, color=ps.ORACLE, lw=1.0, zorder=1)
    for i, r in g.iterrows():
        a, b = 100 * r[f"{which}_typed"] / r[f"{which}_n"], 100 * r[f"{which}_one_shot"] / r[f"{which}_n"]
        ax.plot([a, b], [i, i], color=ps.G3, lw=0.8, zorder=2, solid_capstyle="round")
        ax.plot(b, i, "o", ms=3.4, mfc=ps.ONESHOT, mec=ps.WHITE, mew=0.4, zorder=4)
        ax.plot(a, i, "o", ms=3.4, mfc=ps.TYPED, mec=ps.WHITE, mew=0.4, zorder=5)
    ax.set_ylim(len(g) - 0.5, -0.5)
    if which == "false":
        ax.set_xlim(0, 30)
        ax.set_xticks([0, 10, 20, 30])
        ps.cats(ax, list(g.model), axis="y", pad=0.6, fontsize=5.6)
    else:
        ax.set_xlim(40, 101)
        ax.set_xticks([40, 60, 80, 100])
        ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    return ax, h


def loc_axes(F, L, x, y, w):
    """b: false localizations in Alzheimer's imaging, the rows of the imaging block of c; black line, the reference test."""
    g = L[L.field == "Alzheimer's imaging"].reset_index(drop=True)
    h = RH * len(g)
    ax = F.ax(x, y, w, h)
    for i in range(len(g)):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color=ps.ZEBRA, zorder=0, lw=0)
    assert (g.reference_test_share == 0).all()
    ax.axvline(0.0, color=ps.ORACLE, lw=1.0, zorder=1)
    for i, r in g.iterrows():
        a, b = 100 * r.typed_share, 100 * r.one_shot_share
        ax.plot([a, b], [i, i], color=ps.G3, lw=0.8, zorder=2, solid_capstyle="round")
        ax.plot(b, i, "o", ms=3.4, mfc=ps.ONESHOT, mec=ps.WHITE, mew=0.4, zorder=4, clip_on=False)
        ax.plot(a, i, "o", ms=3.4, mfc=ps.TYPED, mec=ps.WHITE, mew=0.4, zorder=5, clip_on=False)
        if r.one_shot:
            ax.text(b + 1.6, i, f"{int(r.one_shot)} of {int(r.n)}", fontsize=5.4, va="center", ha="left", color=ps.tones(ps.ONESHOT)["deep"])
    ax.set_ylim(len(g) - 0.5, -0.5)
    ax.set_xlim(0, 60)
    ax.set_xticks([0, 20, 40, 60])
    ps.cats(ax, list(g.model), axis="y", pad=0.6, fontsize=5.6)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("False localizations supported (%)")
    return ax, h


def main():
    C = cells()
    assert len(C) == 28, len(C)
    L = false_localizations()
    assert len(L) == 28 and (L.typed == 0).all(), L[L.typed > 0]
    out = L[L.field != "Alzheimer's imaging"]
    assert (out.one_shot == 0).all() and (out.typed == 0).all() and (out.n == 32).all(), out
    nt, no = int(C.within_5_points_typed.sum()), int(C.within_5_points_one_shot.sum())
    tt, to, tn = int(C.true_typed.sum()), int(C.true_one_shot.sum()), int(C.true_n.sum())
    print(f"within 5 points: typed {nt} of 28, one-shot {no} of 28; true claims {tt} and {to} of {tn}")
    # 2026-12-17 evening (author): panels relettered in the order of first citation in the Results: a = S2 (which false claims
    # each method supported; cited first), b = false localizations, c = false support across models, d = true claims.
    F = ps.Fig(198.0)
    # ---- a (S2): the same false-support rate, different claims
    S = s2_overlap()
    F.label("a", 0, 0.5, "Similar rates, different claims",
            sub="Qwen3.8-27B; realistic false claims supported, of 600 in four fields")
    # outcome colours, not approaches: lower-case hex keeps the key text in ink (F.key colours text only for approach hues)
    F.key(4.4, 9.4, [("box", ps.OK_C.lower(), "also supported by the reference test"), ("box", ps.BAD_C.lower(), "not supported by it")],
          size=5.6, gap=2.6)
    F.key(4.4, 13.2, [("box", ps.SALMON, "supported only by the reference test"), ("tick", ps.ORACLE, "reference test, 48")],
          size=5.6, gap=2.6)
    overlap_axes(F, S, 28.0, 18.4, 46.0)
    o = S.set_index("approach")
    F.text(4.4, 41.0, f"Not shown (Table 1b): the Data Interpreter supported {o.loc['Data Interpreter', 'supported']}, "
           f"{o.loc['Data Interpreter', 'supported_by_both']} of them\nalso supported by the reference test, and the sequential agent "
           f"{o.loc['Sequential agent', 'supported']} ({o.loc['Sequential agent', 'supported_by_both']}).",
           fontsize=5.4, va="top", color=ps.G1, linespacing=1.35)
    # ---- b: false localizations (from the former Fig. 3c)
    xb0 = 92.0
    F.label("b", xb0, 0.5, "No false localization with typed falsification in imaging",
            sub="Alzheimer's imaging, the 10 open models of c; 32 false localizations per model")
    loc_axes(F, L, xb0 + 26.0, 8.6, 48.0)
    oth = L[L.field != "Alzheimer's imaging"]
    F.text(xb0 + 4.4, 8.6 + 3.0 * 10 + 8.2, f"Social science, genetics and health survey ({oth.model.nunique()} models per field,\n"
           f"{int(oth.n.iloc[0])} false localizations per model): neither method supported any, in all {len(oth)} cells.",
           fontsize=5.4, va="top", color=ps.G1, linespacing=1.35)
    # ---- c, d: false support and true claims across models (formerly a, b)
    y0 = 55.0
    F.label("c", 0, y0, "False support varies less across models with typed falsification")
    F.label("d", 112.0, y0, "True claims detected in the same cells")
    F.key(40.0, y0 + 6.1, [("dot", ps.TYPED, "Typed falsification"), ("dot", ps.ONESHOT, "One-shot agent"),
                           ("tick", ps.ORACLE, "Reference test")], size=5.8, gap=3.0)
    xa, wa, xb, wb = 40.0, 64.0, 116.0, 58.0
    y = y0 + 10.0
    axes = []
    for fld, flab in es.FIELDS:
        g = C[C.field == flab]
        rt = 100 * g.false_typed / g.false_n
        ro = 100 * g.false_one_shot / g.false_n
        F.text(0.0, y + 1.0, flab, fontsize=6.0, fontweight="bold", va="top")
        F.text(xa, y + 1.0, f"range across models: typed {rt.min():.1f}–{rt.max():.1f}%, one-shot {ro.min():.1f}–{ro.max():.1f}%",
               fontsize=5.4, va="top", color=ps.G1)
        F.text(xb, y + 1.0, f"{int(g.false_n.iloc[0])} false and {int(g.true_n.iloc[0])} true claims per model", fontsize=5.4,
               va="top", color=ps.G1)
        y += GAP_HEAD - 2.0
        axa, h = field_axes(F, C, xa, y, wa, fld, flab, "false")
        axb, _ = field_axes(F, C, xb, y, wb, fld, flab, "true")
        axes.append((axa, axb))
        y += h + 4.0
    for k, (axa, axb) in enumerate(axes):
        if k < len(axes) - 1:
            axa.set_xticklabels([])
            axb.set_xticklabels([])
    axes[-1][0].set_xlabel("Realistic false claims supported (%)")
    axes[-1][1].set_xlabel("True claims detected (%)")
    y += 7.0
    F.text(0.0, y, f"Within 5 percentage points of the reference test on realistic false claims: typed falsification in {nt} of 28 "
                   f"model–field cells, the one-shot agent in {no}.", fontsize=5.8, va="top")
    F.text(0.0, y + 3.6, f"True claims detected over all cells: typed falsification {tt:,} and the one-shot agent {to:,} of {tn:,} runs; "
                         "most misses under typed falsification had no usable record.", fontsize=5.8, va="top")
    print(f"last text line at y = {y + 3.6:.1f} mm (figure 198 mm)")
    print(S.to_string(index=False))
    SD.add("a", S)
    SD.add("b", L.drop(columns=["key"]))
    SD.add("c-d", C.drop(columns=["key"]))
    SD.save()
    ps.save(F, "ED3")
    print(L[["field", "model", "n", "typed", "one_shot", "typed_all_false_localizations", "all_false_localizations_n"]].to_string(index=False))


if __name__ == "__main__":
    main()
