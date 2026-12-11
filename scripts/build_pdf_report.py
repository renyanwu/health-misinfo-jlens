"""PDF report for the team on the FakeHealth pilot (1,108 HealthStory stories, prompts 1-3),
organised by the project's three questions:
  1. classification by reasoning level (off / low / medium / high),
  2. the J-space readout: is the verdict present before reasoning, or does it emerge during it,
  3. false positives and false negatives per condition.
Figures and tables come from the result files (results/metrics, results/jspace); the text is
written here after reading them, like report_text/findings.html for the HTML report. The
page is HTML with print CSS, printed to PDF by headless Chrome or Chromium, which embeds the
fonts (Noto, including CJK for the J-lens tokens).

Also writes discordant_jspace.csv next to the PDF: one row per output that disagrees with the
ground truth, with its J-space readouts and the path of its J-space page.

Usage: python build_pdf_report.py [--out results/report/pdf/fakehealth_pilot_report.pdf]
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import re
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import build_report as br
from common import MODEL_DIR, RESULTS_DIR, user_message
from jspace_report import bands

TH = br.THEMES["light"]
RC = {"text.color": TH["ink"], "axes.titlecolor": TH["ink"], "axes.labelcolor": TH["ink2"], "font.size": 7.5,
      "xtick.color": TH["ink2"], "ytick.color": TH["ink2"], "legend.labelcolor": TH["ink2"]}
PROMPTS = br.PROMPTS
COND = br.COND_ORDER
NAME = {"fakehealth": "Prompt 1 · zero-shot", "fakehealth_p2": "Prompt 2 · + criteria",
        "fakehealth_p3": "Prompt 3 · + expert notes"}
LEVEL = {"off": "off (no thinking)", "low": "low (1,024)", "medium": "medium (4,096)", "high": "high (16,384)"}
TICK = {"off": "off", "low": "low\n1k", "medium": "medium\n4k", "high": "high\n16k"}  # budgets in the captions
WIDTH = 7.2  # inches; the printed text column is 7.0 in, so figure fonts print at about their nominal size


# --------------------------------------------------------------------------- #
# Figures (light theme, print sizes)
# --------------------------------------------------------------------------- #

def img(plotfn, *args, **kw) -> str:
    with plt.rc_context(RC):
        fig = plotfn(TH, *args, **kw)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return f"<img alt='' src='data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}'>"


def axes_grid(th, ncols, nrows, h, **kw):
    fig, axes = br.new_fig(th, WIDTH, h, ncols=ncols, nrows=nrows, **kw)
    for ax in axes.flat:
        ax.tick_params(labelsize=6.5)
    return fig, axes


def legend_below(fig, handles, names):
    fig.legend(handles, names, loc="lower center", ncol=len(handles), frameon=False, fontsize=6.8,
               labelcolor=TH["ink2"], bbox_to_anchor=(0.5, 0.0))


def print_pdf(html_path: Path, pdf_path: Path) -> None:
    """Print an HTML file to PDF with headless Chrome / Chromium."""
    chrome = next((b for b in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser") if shutil.which(b)), None)
    if chrome is None:
        raise SystemExit(f"Chrome or Chromium is needed to print {html_path.name} to PDF (the HTML file is written)")
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
                    "--virtual-time-budget=20000", f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri()],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)


def fig_q1(th, summaries):
    """Precision, recall, F1, accuracy by reasoning level; one row per prompt."""
    metrics = [("precision", "Precision (MISLEADING)"), ("recall", "Recall (MISLEADING)"), ("f1", "F1 (MISLEADING)"),
               ("accuracy", "Accuracy")]
    fig, axes = axes_grid(th, len(metrics), len(PROMPTS), 5.4, sharey=True)
    x = np.arange(len(COND))
    for r, ds in enumerate(PROMPTS):
        s = summaries[ds].set_index("condition").loc[COND]
        for c_i, (m, title) in enumerate(metrics):
            ax = axes[r, c_i]
            y = s[m].to_numpy()
            ax.vlines(x, s[f"{m}_lo"], s[f"{m}_hi"], color=th["muted"], lw=1.2)
            ax.plot(x, y, color=th["ramp"][2], lw=1.5)
            for xi, yi, c in zip(x, y, COND):
                ax.plot(xi, yi, "o", ms=5, color=br.cc(th, c), mec=th["surface"], mew=1.5, zorder=3)
            ax.annotate(f"{y[0]:.2f}", (x[0], y[0]), xytext=(-5, 0), textcoords="offset points", fontsize=6.3,
                        color=th["ink2"], va="center", ha="right")
            ax.annotate(f"{y[-1]:.2f}", (x[-1], y[-1]), xytext=(5, 0), textcoords="offset points", fontsize=6.3,
                        color=th["ink2"], va="center")
            ax.set_xticks(x, [TICK[c] for c in COND], fontsize=6)
            ax.set_xlim(-0.7, len(COND) - 0.3)
            ax.set_ylim(0, 1)
            if r == 0:
                ax.set_title(title, fontsize=7.8, loc="left")
            if c_i == 0:
                ax.set_ylabel(NAME[ds].replace(" · ", "\n"), fontsize=7.2)
    fig.tight_layout(h_pad=1.0)
    return fig


def fig_q3(th, summaries):
    """FP and FN rates by reasoning level, one panel per prompt."""
    fig, axes = axes_grid(th, len(PROMPTS), 1, 2.45, sharey=True)
    x = np.arange(len(COND))
    for ax, ds in zip(axes[0], PROMPTS):
        s = summaries[ds].set_index("condition").loc[COND]
        for key, other, col, lab in (("fnr", "fpr", th["true"], "FN rate: poorly rated stories accepted as TRUE"),
                                     ("fpr", "fnr", th["mis"], "FP rate: well-rated stories flagged MISLEADING")):
            y = s[key].to_numpy()
            ax.plot(x, y, color=col, lw=1.8, label=lab)
            ax.plot(x, y, "o", ms=5, color=col, mec=th["surface"], mew=1.5)
            for xi, yi, yo in zip(x, y, s[other].to_numpy()):
                up = yi >= yo  # the higher rate's label above its point, the lower one's below: they never collide
                ax.annotate(f"{yi:.0%}", (xi, yi), xytext=(0, 5 if up else -6), textcoords="offset points", fontsize=6,
                            ha="center", va="bottom" if up else "top", color=th["ink2"])
        ax.set_xticks(x, [TICK[c] for c in COND], fontsize=6)
        ax.set_xlim(-0.4, len(COND) - 0.6)
        ax.set_ylim(0, 0.9)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_title(NAME[ds], fontsize=7.8, loc="left")
    axes[0, 0].set_ylabel("error rate", fontsize=7.2)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    legend_below(fig, handles, names)
    return fig


def fig_pre_layers(th, aucs):
    """AUC of the J-space verdict score by layer at the last prompt token, one panel per prompt."""
    fig, axes = axes_grid(th, len(PROMPTS), 1, 2.55, sharey=True)
    ws = bands(64)["workspace"]
    for ax, ds in zip(axes[0], PROMPTS):
        a = aucs[ds]
        a = a[(a.position == "think:think_open") & (a.lens == "jlens")]
        a = a[pd.to_numeric(a.layer, errors="coerce").notna()].assign(layer=lambda d: d.layer.astype(int))
        ax.axvspan(ws[0], ws[-1], color=th["band"], lw=0, zorder=0)
        ax.axhline(0.5, color=th["muted"], lw=0.8)
        for c in COND:
            d = a[a.target == f"verdict_{c}"].sort_values("layer")
            ax.plot(d.layer, d.auc, color=br.cc(th, c), lw=1.3, label=f"final answer, {c}")
        d = a[a.target == "gold"].sort_values("layer")
        ax.plot(d.layer, d.auc, color=th["ref"], lw=1.3, ls=(0, (4, 2)), label="ground truth")
        ax.set_title(NAME[ds], fontsize=7.8, loc="left")
        ax.set_xlabel("layer (shaded: workspace, 24–59)", fontsize=6.8)
        ax.set_ylim(0, 1)
    axes[0, 0].set_ylabel("AUC of the verdict score V", fontsize=7.2)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    legend_below(fig, handles, names)
    return fig


def fig_percentiles(th, cases):
    """Where each outcome sits on the pre-reasoning J-space scale (percentile among all stories)."""
    groups = [("TN", "TN\nright"), ("FP", "FP\nwrong"), ("TP", "TP\nright"), ("FN", "FN\nwrong")]  # colour + headers carry the rest
    fig, axes = axes_grid(th, len(PROMPTS), 1, 2.6, sharey=True)
    for ax, ds in zip(axes[0], PROMPTS):
        cs = cases[ds]
        ax.axhline(50, color=th["muted"], lw=0.8)
        ax.axvline(1.5, color=th["grid"], lw=0.8)
        for j, c in enumerate(("off", "high")):
            d = cs[cs.condition == c]
            for i, (st, _) in enumerate(groups):
                v = 100 * d.loc[d.status == st, "V_pre_pct"]
                m, half = v.mean(), 1.96 * v.std() / np.sqrt(len(v))
                col = th["mis"] if st in ("FP", "TP") else th["true"]
                face = col if st in ("TP", "TN") else th["surface"]  # open marker = wrong output
                ax.errorbar(i + (j - 0.5) * 0.3, m, yerr=half, fmt="o" if c == "high" else "s", ms=4.5, color=col,
                            mfc=face, mew=1.4, elinewidth=1, capsize=0, alpha=1 if c == "high" else 0.55)
        ax.text(0.5, 97, "TRUE stories", ha="center", va="top", fontsize=6.3, color=th["ink2"])
        ax.text(2.5, 97, "MISLEADING stories", ha="center", va="top", fontsize=6.3, color=th["ink2"])
        ax.set_xticks(range(len(groups)), [g[1] for g in groups], fontsize=6.2)
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.set_ylim(0, 100)
        ax.set_title(NAME[ds], fontsize=7.8, loc="left")
    axes[0, 0].set_ylabel("V before reasoning, percentile\n(100 = most MISLEADING-leaning)", fontsize=6.8)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="s", ls="", color=th["muted"], alpha=0.55, ms=4.5, label="grouped by the answer without thinking"),
               Line2D([], [], marker="o", ls="", color=th["ink2"], ms=4.5, label="grouped by the answer after high reasoning"),
               Line2D([], [], marker="o", ls="", color=th["ink2"], mfc=th["surface"], ms=4.5, label="open marker: wrong output")]
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    legend_below(fig, handles, [h.get_label() for h in handles])
    return fig


def fig_reasoning(th, taucs, comms):
    """Top: AUC of V for the final answer along the reasoning. Bottom: mean V by outcome (high)."""
    cols = ["V_pre"] + [f"dec{k}" for k in range(10)] + ["V_answer"]
    ticks = {0: "before", 3: "25", 5: "45", 7: "65", 9: "85", 11: "answer"}
    fig, axes = axes_grid(th, len(PROMPTS), 2, 4.9, sharey="row")
    for j, ds in enumerate(PROMPTS):
        ax = axes[0, j]
        ax.axhline(0.5, color=th["muted"], lw=0.8)
        for c in ("low", "medium", "high"):
            d = taucs[ds][taucs[ds].condition == c].set_index("point").reindex(cols)
            ax.plot(range(len(cols)), d.auc_verdict, color=br.cc(th, c), lw=1.5, label=br.COND_LABEL[c].replace("\n", " "))
        ax.set_ylim(0.3, 1.02)
        ax.set_title(NAME[ds], fontsize=7.8, loc="left")
        ax.set_xticks(list(ticks), list(ticks.values()), fontsize=6)
        ax = axes[1, j]
        d = comms[ds][comms[ds].condition == "high"].dropna(subset=["dec0"])
        ax.axhline(0, color=th["muted"], lw=0.8)
        for grp, verdict, col, ls, lab in (("discordant", "MISLEADING", th["mis"], "-", "FP: wrong, said MISLEADING"),
                                           ("discordant", "TRUE", th["true"], "-", "FN: wrong, said TRUE"),
                                           ("concordant", "MISLEADING", th["mis"], (0, (4, 2)), "TP: right, said MISLEADING"),
                                           ("concordant", "TRUE", th["true"], (0, (4, 2)), "TN: right, said TRUE")):
            dd = d[(d.group == grp) & (d.verdict == verdict)]
            if len(dd) < 3:
                continue
            m = dd[cols].mean().to_numpy()
            se = dd[cols].std().to_numpy() / np.sqrt(len(dd))
            ax.plot(range(len(cols)), m, color=col, ls=ls, lw=1.6 if grp == "discordant" else 1.2, label=lab)
            ax.fill_between(range(len(cols)), m - se, m + se, color=col, alpha=0.12, lw=0)
        ax.set_xticks(list(ticks), list(ticks.values()), fontsize=6)
        ax.set_xlabel("share of the thinking (%)", fontsize=6.8)
    axes[0, 0].set_ylabel("AUC of V for the final answer", fontsize=7)
    axes[1, 0].set_ylabel("mean V, high reasoning\n(> 0 leans MISLEADING)", fontsize=7)
    br.legend(axes[0, 0], th, loc="lower right", fontsize=6, title="thinking budget", title_fontsize=6)
    handles, names = axes[1, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=1.2)
    legend_below(fig, handles, names)
    return fig


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #

def ci(v, lo, hi):
    return br.Raw(f"{v:.2f} <span class='ci'>[{lo:.2f}, {hi:.2f}]</span>")


def p_fmt(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def t_cover(s):
    s = s.set_index("condition").loc[COND]
    rows = [{"reasoning": LEVEL[c], "precision": ci(r.precision, r.precision_lo, r.precision_hi),
             "recall": ci(r.recall, r.recall_lo, r.recall_hi), "F1": f"{r.f1:.2f}",
             "accuracy": ci(r.accuracy, r.accuracy_lo, r.accuracy_hi), "macro-F1": f"{r.macro_f1:.2f}",
             "false positives": int(r.fp), "false negatives": int(r.fn)} for c, r in s.iterrows()]
    return br.table(pd.DataFrame(rows), raw=("precision", "recall", "accuracy"))


def t_metrics(summaries, mcn):
    rows = []
    for ds in PROMPTS:
        s = summaries[ds].set_index("condition").loc[COND]
        m = mcn[ds][mcn[ds].a == "off"].set_index("b")  # each level against no thinking
        for c, r in s.iterrows():
            p = m.loc[c, "p_value"] if c in m.index else np.nan
            rows.append({"prompt": NAME[ds] if c == "off" else "", "reasoning": c, "precision": f"{r.precision:.3f}",
                         "recall": f"{r.recall:.3f}", "F1": f"{r.f1:.3f}", "accuracy": f"{r.accuracy:.3f}",
                         "macro-F1": f"{r.macro_f1:.3f}", "flagged MISLEADING": f"{r.pred_misleading_rate:.0%}",
                         "thinking tokens (median)": "–" if c == "off" else f"{r.think_tokens_median:,.0f}",
                         "hit budget": "–" if c == "off" else f"{r.budget_hit_rate:.0%}",
                         "vs off: McNemar p": "–" if pd.isna(p) else p_fmt(p)})
    return br.table(pd.DataFrame(rows), cls="grouped")


def t_prompts(summaries, pm):
    rows = []
    for c in COND:
        row = {"reasoning": c}
        for ds in PROMPTS:
            r = summaries[ds].set_index("condition").loc[c]
            row[NAME[ds].split(" · ")[0]] = ci(r.macro_f1, r.macro_f1_lo, r.macro_f1_hi)
        for a, b in zip(PROMPTS, PROMPTS[1:]):
            x = pm[(pm.condition == c) & (pm.a == a) & (pm.b == b)].iloc[0]
            row[f"{NAME[b].split(' · ')[0]} − {NAME[a].split(' · ')[0]}"] = br.Raw(
                f"{x.macro_f1_diff:+.3f} <span class='ci'>[{x.macro_f1_diff_lo:+.2f}, {x.macro_f1_diff_hi:+.2f}]; "
                f"p {p_fmt(x.p_value)}</span>")
        rows.append(row)
    return br.table(pd.DataFrame(rows), raw=tuple(k for k in rows[0] if k != "reasoning"))


def t_paper(summaries):
    rows = [{"model, data": f"{m}, Singla et al. (press releases)", **{f"prompt {i + 1}": f"{v:.2f}" for i, v in enumerate(vals)}}
            for m, vals in br.PAPER_MACRO_F1.items()]
    for c in ("off", "high"):
        rows.append({"model, data": f"Qwen3.6-27B, {c} (this pilot, news stories)",
                     **{f"prompt {i + 1}": f"{summaries[ds].set_index('condition').loc[c, 'macro_f1']:.2f}"
                        for i, ds in enumerate(PROMPTS)}})
    return br.table(pd.DataFrame(rows))


def t_fpfn(summaries):
    rows = []
    for ds in PROMPTS:
        s = summaries[ds].set_index("condition").loc[COND]
        for c, r in s.iterrows():
            err = int(r.fp + r.fn)
            hc = int(r.highconf_fp + r.highconf_fn)
            rows.append({"prompt": NAME[ds] if c == "off" else "", "reasoning": c, "FP": int(r.fp), "FN": int(r.fn),
                         "FP rate": f"{r.fpr:.0%}", "FN rate": f"{r.fnr:.0%}",
                         "errors with confidence ≥ 0.9": f"{hc} of {err} ({hc / err:.0%})",
                         "ECE": f"{r.ece:.2f}", "AUC of p(MISLEADING)": f"{r.auc_p_misleading:.2f}"})
    return br.table(pd.DataFrame(rows), cls="grouped")


def t_jspace(extras, summaries):
    ws = bands(64)["workspace"]
    rows, text = [], {}
    for ds in PROMPTS:
        e = extras[ds]
        pa = e["prereason_primary_auc"]
        pa = pa[pa.lens == "jlens"]
        v = pa[pa.target.str.startswith("verdict_")].auc
        a = e["prereason_auc"]
        a = a[(a.position == "think:think_open") & (a.lens == "jlens")]
        a = a[pd.to_numeric(a.layer, errors="coerce").notna()].assign(layer=lambda d: d.layer.astype(int))
        mid = a[a.layer.between(33, 45)].groupby("target").auc.mean()
        pb = e["probe_auc"]
        probe = pb[(pb.position == "think:last") & pb.layer.isin(ws)].groupby("target").auc.median()
        for pos in ("claim_text_tfidf", "evidence_text_tfidf"):
            x = pb[(pb.position == pos) & (pb.target == "gold")].auc
            if len(x):
                text[pos] = float(x.iloc[0])
        auc_p = summaries[ds].auc_p_misleading
        rows.append({"prompt": NAME[ds],
                     "V, workspace → final answer (4 levels)": f"{v.min():.2f}–{v.max():.2f}",
                     "V, workspace → truth": f"{pa[pa.target == 'gold'].auc.iloc[0]:.2f}",
                     "V, layers 33–45 → answer (high) / truth": f"{mid['verdict_high']:.2f} / {mid['gold']:.2f}",
                     "probe → answer (high) / truth": f"{probe['verdict_high']:.2f} / {probe['gold']:.2f}",
                     "model's p(MISLEADING) → truth": f"{auc_p.min():.2f}–{auc_p.max():.2f}"})
    return br.table(pd.DataFrame(rows)), text


def t_commit(extras):
    rows = []
    for ds in PROMPTS:
        cm = extras[ds]["commitment"]
        h = cm[cm.condition == "high"]
        for g, label in (("discordant", "wrong"), ("concordant", "right")):
            x = h[h.group == g]
            rows.append({"prompt": NAME[ds] if g == "discordant" else "", "outputs": label, "n": len(x),
                         "J-space lean settles at (median share of thinking)": f"{x.jspace_commit_frac.median():.0%}",
                         "text first states the verdict at (median)": f"{x.verbal_commit_frac.median():.0%}",
                         "explicit verdict in the text": f"{x.verbal_commit_frac.notna().mean():.0%}"})
    return br.table(pd.DataFrame(rows), cls="grouped")


# --------------------------------------------------------------------------- #
# The wrong outputs: one row each with its J-space readouts
# --------------------------------------------------------------------------- #

def discordant_csv(path: Path) -> int:
    out = []
    for ds in PROMPTS:
        rep = RESULTS_DIR / "jspace" / ds / "report"
        idx = pd.read_csv(rep / "discordant_index.csv")
        cases = pd.read_csv(rep / "prereason_cases.csv").drop(columns=["discordant", "error_type", "status"])
        comm = pd.read_csv(rep / "commitment.csv")
        comm = comm[comm.group == "discordant"].drop(columns=["group", "gold", "verdict", "V_pre", "jspace_commit_decile"])
        d = idx.merge(cases, on=["uid", "condition"], how="left").merge(comm, on=["uid", "condition"], how="left")
        d["page"] = f"results/jspace/{ds}/report/cases/" + d.file
        d.insert(0, "prompt", NAME[ds])
        out.append(d)
    d = pd.concat(out, ignore_index=True)
    d["condition"] = pd.Categorical(d.condition, COND, ordered=True)
    d = d.sort_values(["prompt", "condition", "type", "uid"])
    names = {"condition": "reasoning_level", "type": "error_type", "claim": "headline", "gold": "ground_truth",
             "verdict": "answer", "off_verdict": "answer_without_thinking", "p_mis": "p_misleading",
             "V_pre": "V_before_reasoning", "V_pre_pct": "V_before_reasoning_percentile",
             "lean": "lean_before_reasoning", "origin": "origin", "T_think": "thinking_tokens",
             "think_end": "thinking_end", **{f"dec{k}": f"V_at_{10 * k + 5}pct_of_thinking" for k in range(10)},
             "V_answer": "V_at_answer", "jspace_commit_frac": "jspace_lean_settles_at",
             "verbal_commit_frac": "text_states_verdict_at", "verbal_commit_text": "text_verdict_phrase",
             "top_L36": "top_jlens_tokens_L36", "top_L48": "top_jlens_tokens_L48", "top_L56": "top_jlens_tokens_L56"}
    d = d[["prompt", "uid", *names, "page"]].rename(columns=names)
    path.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(path, index=False, encoding="utf-8-sig")  # BOM: Excel then reads the CJK tokens correctly
    return len(d)


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #

CSS = """
@page { size: Letter; margin: 0.75in 0.75in 0.8in 0.75in;
  @top-left { content: "Qwen3.6-27B on FakeHealth · pilot report"; font-family: "Noto Sans"; font-size: 7.5pt; color: #8a8984; }
  @top-right { content: "6 November 2026"; font-family: "Noto Sans"; font-size: 7.5pt; color: #8a8984; }
  @bottom-center { content: counter(page) " / " counter(pages); font-family: "Noto Sans"; font-size: 7.5pt; color: #8a8984; } }
@page :first { @top-left { content: none; } @top-right { content: none; } }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: "Noto Sans", "Noto Sans CJK SC", sans-serif; font-size: 9.2pt; line-height: 1.42; color: #0b0b0b; margin: 0; }
h1, h2, h3 { font-family: "Noto Serif", "Noto Serif CJK SC", serif; line-height: 1.2; break-after: avoid; }
h1 { font-size: 21pt; margin: 2pt 0 6pt; }
h2 { font-size: 14.5pt; margin: 0 0 6pt; padding-bottom: 3pt; border-bottom: 0.6pt solid #c3c2b7; break-before: page; }
h3 { font-size: 10.8pt; margin: 11pt 0 3pt; }
p { margin: 0 0 5pt; }
ul, ol { margin: 2pt 0 6pt; padding-left: 14pt; } li { margin: 0 0 3.5pt; }
.kicker { font-size: 7.5pt; letter-spacing: .06em; text-transform: uppercase; color: #52514e; }
.meta { font-size: 8.2pt; color: #52514e; }
.sub { font-size: 8pt; color: #52514e; }
figure { margin: 6pt 0 8pt; break-inside: avoid; }
figure img { width: 100%; display: block; }
figcaption { font-size: 7.8pt; color: #52514e; margin-top: 3pt; }
.tablewrap { break-inside: avoid; margin: 4pt 0 6pt; }
.tbl { break-inside: avoid; }
h2.cont { break-before: auto; margin-top: 14pt; }
table { border-collapse: collapse; font-size: 7.6pt; font-variant-numeric: tabular-nums; }
th, td { padding: 2.2pt 5pt; border-bottom: 0.5pt solid #e2e1dc; text-align: left; vertical-align: top; }
th { background: #f4f3f0; color: #52514e; font-weight: 600; }
table.grouped td:first-child { font-weight: 600; color: #1c5cab; white-space: nowrap; }
table.glance td:first-child { font-weight: 600; white-space: nowrap; }
table.glance { font-size: 8pt; }
.ci { color: #8a8984; font-size: 6.6pt; }
.mis { color: #c2511f; font-weight: 600; } .tru { color: #1f63b4; font-weight: 600; }
.only-dark { display: none; }
.cards { display: grid; grid-template-columns: 1fr 1fr; gap: 7pt; margin-top: 4pt; }
.case { background: #f4f3f0; padding: 6pt 8pt; border-radius: 3pt; font-size: 7.6pt; break-inside: avoid; }
.case .kicker { font-size: 6.8pt; }
.case .claim { font-family: "Noto Serif", serif; font-size: 8.8pt; font-weight: 700; margin: 2pt 0 3pt; line-height: 1.25; }
.case figure { margin: 3pt 0; }
.case .sub { font-size: 7pt; }
.toks { font-family: "DejaVu Sans Mono", "Noto Sans CJK SC", monospace; font-size: 6.4pt; color: #52514e; word-break: break-word; }
details summary { color: #52514e; font-size: 7pt; list-style: none; }
details summary::-webkit-details-marker { display: none; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 7.6pt; }
pre.prompt { white-space: pre-wrap; font-family: "DejaVu Sans Mono", "Noto Sans CJK SC", monospace; font-size: 6.8pt;
  line-height: 1.38; background: #f4f3f0; padding: 6pt 8pt; margin: 4pt 0 8pt; }
"""


def build(out_pdf: Path) -> None:
    summaries = {ds: pd.read_csv(RESULTS_DIR / "metrics" / ds / "summary.csv") for ds in PROMPTS}
    mcn = {ds: pd.read_csv(RESULTS_DIR / "metrics" / ds / "mcnemar.csv") for ds in PROMPTS}
    pm = pd.read_csv(RESULTS_DIR / "metrics" / "fakehealth_prompts" / "prompt_mcnemar.csv")
    extras = {}
    for ds in PROMPTS:
        rep = RESULTS_DIR / "jspace" / ds / "report"
        extras[ds] = {n: pd.read_csv(rep / f"{n}.csv") for n in ("prereason_auc", "prereason_primary_auc", "probe_auc",
                                                               "prereason_cases", "trajectory_auc", "commitment")}
    n_csv = discordant_csv(out_pdf.parent / "discordant_jspace.csv")
    from transformers import AutoTokenizer
    cards = br.make_examples("fakehealth", AutoTokenizer.from_pretrained(MODEL_DIR))
    cards = re.sub(r"^<h3>.*?</h3><p class='sub read'>.*?</p>", "", cards, flags=re.S).replace("<details>", "<details open>")
    t_js, text_auc = t_jspace(extras, summaries)
    fig_n = iter(range(1, 20))

    def fig(plotfn, *args, caption):
        return f"<figure>{img(plotfn, *args)}<figcaption><b>Figure {next(fig_n)}.</b> {caption}</figcaption></figure>"

    tab_n = iter(range(1, 20))

    def tab(caption, body):
        return f"<div class='tbl'><p class='sub'><b>Table {next(tab_n)}.</b> {caption}</p>{body}</div>"

    glance = pd.DataFrame([
        {"question": "1 · Does reasoning improve classification?",
         "result": "No. Accuracy off vs high: 0.636 vs 0.627 zero-shot (p = 0.38); 0.706 vs 0.671 with criteria "
                   "(p = 0.006); 0.709 vs 0.708 with notes (p = 1.0). Prompt effect, macro-F1 (off): 0.57 → 0.69 → 0.69."},
        {"question": "2 · Is the verdict in J-space before reasoning?",
         "result": "Zero-shot: yes, AUC 0.84–0.90 for the final answer. Criteria / notes: no, 0.54–0.58 / 0.39–0.45; "
                   "it forms during reasoning (peak 0.91–0.94 mid-trace)."},
        {"question": "3 · False positives or false negatives?",
         "result": "False negatives: zero-shot FN rate 68–77% vs FP rate 9–16%. After medium/high reasoning, 2,193 of "
                   "2,195 errors have confidence ≥ 0.9."},
    ])
    setup = pd.DataFrame([
        {"item": "Data", "value": "FakeHealth HealthStory, 1,108 stories: TRUE = 4–5 stars (651), MISLEADING = 0–2 stars (457); "
                                  "3-star stories excluded"},
        {"item": "Model", "value": "Qwen3.6-27B, BF16 (vLLM); answer constrained to TRUE / MISLEADING (structured output)"},
        {"item": "Reasoning", "value": "off; low 1,024, medium 4,096, high 16,384 thinking tokens (unconstrained median "
                                       "1,380–1,710)"},
        {"item": "Prompts", "value": "1 zero-shot; 2 + the 10 reviewer criteria; 3 + summaries of reviewer notes "
                                     "(Singla et al. 2025); Appendix A"},
        {"item": "Statistics", "value": "positive class = MISLEADING; 95% bootstrap intervals; exact McNemar tests on the same stories"},
        {"item": "J-space", "value": f"J-lens verdict score V = MISLEADING-word minus TRUE-word logits, layers 24–59; read before "
                                     f"reasoning (all stories) and along the transcript of all {n_csv:,} wrong outputs"},
    ])
    parts = [f"""
<div class='kicker'>Qwen3.6-27B · FakeHealth pilot · 6 November 2026</div>
<h1>Does reasoning help Qwen3.6-27B spot misleading health news?</h1>
<p class='meta'>1,108 news stories · reasoning off / low / medium / high · 3 prompts · 13,296 answers</p>
{tab("Results at a glance.", br.table(glance, cls="glance"))}
{tab("Prompt 1 (zero-shot) by reasoning level; 95% bootstrap intervals in grey.", t_cover(summaries["fakehealth"]))}
{tab("Set-up.", br.table(setup, cls="glance"))}
""",
             f"""
<h2>1 · Classification by reasoning level</h2>
{fig(fig_q1, summaries, caption="Precision, recall, F1 and accuracy (low, medium, high = 1,024, 4,096, 16,384 thinking "
     "tokens). Whiskers: 95% bootstrap interval.")}
<ul>
<li>Accuracy, off vs reasoning: zero-shot 0.636 vs 0.627–0.633 (p ≥ 0.38); criteria 0.706 vs 0.671–0.677
(p ≤ 0.018); notes 0.709 vs 0.698–0.708 (p ≥ 0.41).</li>
<li>Macro-F1 (off): 0.57 zero-shot → 0.69 criteria (+0.12 [0.10, 0.15]) → 0.69 notes (+0.004). Notes add
+0.06–0.07 over criteria only at medium/high (p ≤ 0.006).</li>
<li>Medium vs high: budgets not reached; accuracy differs by ≤ 0.006, single answers by 8–12%.</li>
</ul>
{tab("All prompts and levels. Flagged = share called MISLEADING (true share 41%). Last column: McNemar p vs off.",
     t_metrics(summaries, mcn))}
{tab("Macro-F1 by prompt; change to the next prompt (paired bootstrap interval; McNemar p on accuracy).",
     t_prompts(summaries, pm))}
{tab("Macro-F1 vs Singla et al. (2025). Not like for like: press releases, 3-star counted as true, prompt-3 notes from "
     "the evaluated set.", t_paper(summaries))}
""",
             f"""
<h2>2 · J-space: before or during reasoning?</h2>
{fig(fig_pre_layers, {ds: extras[ds]["prereason_auc"] for ds in PROMPTS},
     caption="AUC of V at the last prompt token (before reasoning), by layer, for the final answer and the ground truth.")}
<ul>
<li>AUC for the final answer before reasoning: zero-shot 0.84–0.90; criteria 0.54–0.58; notes 0.39–0.45. For the
ground truth: 0.73 / 0.58 / 0.49.</li>
<li>Linear probe, same position: final answer (high) 0.93–0.95, ground truth 0.86–0.87. Text-only TF-IDF:
{text_auc['evidence_text_tfidf']:.2f} (headline {text_auc['claim_text_tfidf']:.2f}).</li>
</ul>
{tab("J-space at the last prompt token. Probe: median over workspace layers.", t_js)}
{fig(fig_percentiles, {ds: extras[ds]["prereason_cases"] for ds in PROMPTS},
     caption="Percentile of V before reasoning by outcome (95% interval). Squares: grouped by the answer without "
     "thinking; circles: after high reasoning; open = wrong output.")}
<ul>
<li>Zero-shot: FP at percentile 70–82 (TP 81–85, TN 35–37), so FP are decided before reasoning; FN at 55–57.</li>
<li>Criteria / notes: all four groups at 42–60.</li>
</ul>
{fig(fig_reasoning, {ds: extras[ds]["trajectory_auc"] for ds in PROMPTS}, {ds: extras[ds]["commitment"] for ds in PROMPTS},
     caption="Top: AUC of V for the final answer along the thinking. Bottom: mean V for wrong and right outputs, high "
     "reasoning.")}
<ul>
<li>AUC before → peak → answer (high): 0.84 → 0.92 → 1.00 zero-shot; 0.53 → 0.94 → 1.00 criteria; 0.41 → 0.91 →
1.00 notes. Peak at 35–55% of the thinking.</li>
<li>Verdict settles: in the text at 73–75% of the thinking (median), in J-space at 97–100%.</li>
</ul>
{tab("When the verdict settles (high reasoning, median share of the thinking).", t_commit(extras))}
<h3>Wrong outputs: examples (zero-shot, high)</h3>
<p class='sub'>Chosen automatically (most pre-committed and most reasoning-induced FP and FN). Line: smoothed V; grey =
prompt; above zero = MISLEADING-leaning.</p>
{cards}
<p class='sub'>All {n_csv:,} wrong outputs with their J-space readouts: <code>discordant_jspace.csv</code> (Appendix B).</p>
""",
             f"""
<h2>3 · False positives and false negatives</h2>
{fig(fig_q3, summaries, caption="FN rate = share of the 457 MISLEADING stories called TRUE; FP rate = share of the 651 "
     "TRUE stories called MISLEADING.")}
<ul>
<li>FN rate vs FP rate: zero-shot 68–77% vs 9–16%; criteria 41–64% vs 11–23%; notes 28–49% vs 16–32%.</li>
<li>Criteria: reasoning raises the FN rate from 41% to 63–64%; 177 of 184 changed answers go MISLEADING → TRUE
(high).</li>
<li>Errors with confidence ≥ 0.9 after medium/high reasoning: 2,193 of 2,195. ECE: 0.16–0.26 (off) → 0.29–0.37
(high).</li>
<li>FN traces calling the story plausible or consistent: 82% vs 39% of TP traces (zero-shot, keyword tags).</li>
<li>Wrong at every level: 304 / 205 / 169 stories (zero-shot / criteria / notes).</li>
</ul>
{tab("FP and FN by prompt and level.", t_fpfn(summaries))}
<p class='sub'>Notes: one sample per story and level; labels rate reporting quality, not claim truth; low cuts 88–99%
of traces; medium and high are effectively the same setting. Detailed text: results/report/index.html.</p>
""",
             f"""
<h2>Appendix A · Prompts</h2>
<p class='sub'>Prompt 1 (zero-shot):</p>
<pre class='prompt'>{html.escape(user_message("<headline>", "<story>", "news"))}</pre>
<p class='sub'>Prompt 3 (prompt 2 = without the notes and the sentence introducing them). Notes written by Qwen3.6 from
reviewer notes on 3-star stories, which are not evaluated.</p>
<pre class='prompt'>{html.escape(user_message("<headline>", "<story>", "news_feedback"))}</pre>
<h2 class='cont'>Appendix B · Files</h2>
<ul>
<li><code>discordant_jspace.csv</code>: {n_csv:,} wrong outputs × 33 columns (answer, V before reasoning and percentile,
V at each tenth of the thinking, settling points, top J-lens tokens, page path).</li>
<li>J-space page per wrong output: <code>results/jspace/&lt;prompt&gt;/report/cases/</code>.</li>
<li>All outputs: <code>results/generations/</code>; metrics: <code>results/metrics/</code>; detailed report:
<code>results/report/index.html</code>.</li>
</ul>
"""]
    doc = ("<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
           "<title>Qwen3.6-27B on FakeHealth: pilot report</title>"
           f"<style>{CSS}</style></head><body>{''.join(parts)}</body></html>")
    out_html = out_pdf.with_suffix(".html")
    out_html.write_text(doc, encoding="utf-8")
    print_pdf(out_html, out_pdf)
    print("wrote", out_pdf, f"{out_pdf.stat().st_size / 1e6:.1f} MB;", out_html.name, ";", n_csv, "wrong outputs in discordant_jspace.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS_DIR / "report" / "pdf" / "fakehealth_pilot_report.pdf"))
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    build(out)


if __name__ == "__main__":
    main()
