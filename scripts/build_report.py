"""Build the meeting report (results/report/index.html) from the metric and
J-space outputs. Self-contained HTML: figures are embedded PNGs rendered in a
light and a dark variant (the page shows the one matching the viewer's theme),
and every chart has a table next to it.

Narrative text lives in report_text/findings.html and
report_text/next_steps.html (written after reading the results); this
script only assembles numbers, figures and examples.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CONDITIONS, RESULTS_DIR, ROOT, read_jsonl, user_message, with_final_verdict

TEXT_DIR = ROOT / "report_text"  # hand-written text of the report

COND_ORDER = ["off", "low", "medium", "high"]
COND_LABEL = {c: c if v["budget"] is None else f"{c}\n({v['budget']:,})" for c, v in CONDITIONS.items()}
DS_LABEL = {
    "scifact": "SciFact", "checkcovid": "Check-COVID", "pubhealthtab": "PubHealthTab (with table)",
    "pubmedqa": "PubMedQA-L", "bioasq": "BioASQ-7b", "fakehealth": "FakeHealth, prompt 1 (zero-shot)",
    "fakehealth_p2": "FakeHealth, prompt 2 (expert criteria)",
    "fakehealth_p3": "FakeHealth, prompt 3 (criteria + expert notes)",
}
PROMPTS = ["fakehealth", "fakehealth_p2", "fakehealth_p3"]  # the same stories with prompts 1-3
PROMPT_SHORT = {"fakehealth": "prompt 1\nzero-shot", "fakehealth_p2": "prompt 2\n+ criteria", "fakehealth_p3": "prompt 3\n+ expert notes"}
# Singla et al. 2025 (LLM-FAKE DETECTION-JULY 2025.pdf), macro-F1 on HealthRelease (606 press
# releases, 315 true / 291 fake), from the abstract and results.
PAPER_MACRO_F1 = {"GPT-4": (0.45, 0.37, 0.63), "Gemini 1.5 Pro": (0.49, 0.66, 0.96)}


def unit(ds: str) -> str:
    """What one item of the dataset is, for the page text."""
    return "stories" if ds.startswith("fakehealth") else "claims"

# Validated with the dataviz validator (ordinal ramp + verdict pair, both modes).
THEMES = {
    "light": {
        "surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#8a8984", "grid": "#e8e7e3",
        "ramp": ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"],
        "true": "#2a78d6", "mis": "#eb6834", "ref": "#52514e", "band": "#f1f0ec",
    },
    "dark": {
        "surface": "#1a1a19", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#8f8e86", "grid": "#2e2e2c",
        "ramp": ["#184f95", "#2a78d6", "#6da7ec", "#b7d3f6"],
        "true": "#3987e5", "mis": "#d95926", "ref": "#c3c2b7", "band": "#242423",
    },
}


def cc(th, cond: str) -> str:
    """Color follows the condition (fixed slot on the ordinal ramp)."""
    return th["ramp"][COND_ORDER.index(cond)]


def style(ax, th):
    ax.set_facecolor(th["surface"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(th["grid"])
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=th["ink2"], labelsize=8, length=0)
    ax.yaxis.grid(True, color=th["grid"], lw=0.6)
    ax.set_axisbelow(True)
    ax.title.set_color(th["ink"])
    ax.xaxis.label.set_color(th["ink2"])
    ax.yaxis.label.set_color(th["ink2"])


def new_fig(th, w, h, ncols=1, nrows=1, **kw):
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, h), facecolor=th["surface"], squeeze=False, **kw)
    for ax in axes.flat:
        style(ax, th)
    return fig, axes


def png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def both(plotfn, *args, **kw) -> dict:
    out = {}
    for mode, th in THEMES.items():
        rc = {"text.color": th["ink"], "axes.titlecolor": th["ink"], "axes.labelcolor": th["ink2"],
              "xtick.color": th["ink2"], "ytick.color": th["ink2"], "legend.labelcolor": th["ink2"]}
        with plt.rc_context(rc):
            out[mode] = png(plotfn(th, *args, **kw))
    return out


def legend(ax, th, **kw):
    kw.setdefault("fontsize", 7.5)
    if not ax.get_legend_handles_labels()[0]:
        return None
    return ax.legend(frameon=False, labelcolor=th["ink2"], **kw)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def fig_metrics(th, summaries: dict[str, pd.DataFrame]):
    metrics = [("precision", "Precision (MISLEADING)"), ("recall", "Recall (MISLEADING)"),
               ("f1", "F1 (MISLEADING)"), ("accuracy", "Accuracy")]
    dss = list(summaries)
    fig, axes = new_fig(th, 2.6 * len(metrics), 2.5 * len(dss), ncols=len(metrics), nrows=len(dss), sharey=True)
    for r, ds in enumerate(dss):
        s = summaries[ds].set_index("condition").loc[[c for c in COND_ORDER if c in set(summaries[ds].condition)]]
        x = np.arange(len(s))
        for c_i, (m, title) in enumerate(metrics):
            ax = axes[r, c_i]
            lo, hi = s[f"{m}_lo"].to_numpy(), s[f"{m}_hi"].to_numpy()
            y = s[m].to_numpy()
            ax.vlines(x, lo, hi, color=th["muted"], lw=1.6)
            ax.plot(x, y, color=th["ramp"][2], lw=2)
            for xi, yi, cond in zip(x, y, s.index):
                ax.plot(xi, yi, "o", ms=7, color=cc(th, cond), mec=th["surface"], mew=2, zorder=3)
            ax.annotate(f"{y[-1]:.2f}", (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                        fontsize=7.5, color=th["ink2"], va="center")
            ax.annotate(f"{y[0]:.2f}", (x[0], y[0]), xytext=(-6, 0), textcoords="offset points",
                        fontsize=7.5, color=th["ink2"], va="center", ha="right")
            ax.set_xticks(x, [COND_LABEL[c] for c in s.index], fontsize=7.5)
            ax.set_xlim(-0.6, len(s) - 0.4)
            ax.set_ylim(0, 1.0)
            if r == 0:
                ax.set_title(title, fontsize=9, loc="left")
            if c_i == 0:  # short row labels: the long names run into each other
                ax.set_ylabel(PROMPT_SHORT[ds].replace("\n", ", ") if ds in PROMPT_SHORT else DS_LABEL.get(ds, ds), fontsize=9)
    fig.tight_layout()
    return fig


def fig_fpfn(th, summaries):
    dss = list(summaries)
    ncols = min(3, len(dss))
    nrows = -(-len(dss) // ncols)
    fig, axes = new_fig(th, 3.6 * ncols, 2.8 * nrows, ncols=ncols, nrows=nrows, sharey=True)
    ymax = max(float(np.nanmax([s.fpr.max(), s.fnr.max()])) for s in summaries.values())
    for i, ds in enumerate(dss):
        ax = axes[i // ncols, i % ncols]
        s = summaries[ds].set_index("condition").loc[[c for c in COND_ORDER if c in set(summaries[ds].condition)]]
        x = np.arange(len(s))
        for key, col, lab in (("fpr", th["mis"], "FP rate: TRUE items flagged MISLEADING"),
                              ("fnr", th["true"], "FN rate: MISLEADING items accepted as TRUE")):
            y = s[key].to_numpy()
            ax.plot(x, y, color=col, lw=2, label=lab)
            ax.plot(x, y, "o", ms=7, color=col, mec=th["surface"], mew=2)
            ax.annotate(f"{y[-1]:.0%}", (x[-1], y[-1]), xytext=(7, 0), textcoords="offset points",
                        fontsize=7.5, color=th["ink2"], va="center")
        ax.set_xticks(x, [COND_LABEL[c] for c in s.index], fontsize=7.5)
        ax.set_xlim(-0.4, len(s) - 0.4)
        ax.set_title(DS_LABEL.get(ds, ds), fontsize=9, loc="left")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_ylim(0, max(0.05, ymax) * 1.3)  # shared axis: one limit for all panels
    for ax in axes.flat[len(dss):]:
        ax.set_visible(False)
    for r in range(nrows):
        axes[r, 0].set_ylabel("error rate")
    legend(axes[0, 0], th, loc="upper left")
    fig.tight_layout()
    return fig


def fig_calibration(th, calib: dict, ds: str):
    conds = [c for c in COND_ORDER if c in calib]
    fig, axes = new_fig(th, 2.5 * len(conds), 2.6, ncols=len(conds), sharey=True)
    for i, c in enumerate(conds):
        ax = axes[0, i]
        ax.plot([0.5, 1], [0.5, 1], color=th["muted"], lw=1)
        b = calib[c]["bins"]
        xs = [x["confidence"] for x in b]
        ys = [x["accuracy"] for x in b]
        ns = np.array([x["n"] for x in b], dtype=float)
        ax.plot(xs, ys, color=cc(th, c), lw=2)
        ax.scatter(xs, ys, s=12 + 120 * ns / ns.max(), color=cc(th, c), edgecolor=th["surface"], lw=1.5, zorder=3)
        ax.set_title(f"{c}   ECE {calib[c]['ece']:.3f}", fontsize=9, loc="left")
        ax.set_xlim(0.48, 1.02)
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel("stated confidence", fontsize=8)
    axes[0, 0].set_ylabel("observed accuracy", fontsize=8)
    fig.suptitle(f"{DS_LABEL.get(ds, ds)}: reliability of the answer-token probability (dot size = {unit(ds)})",
                 fontsize=9, color=th["ink"], x=0.01, ha="left")
    fig.tight_layout()
    return fig


def fig_prereason_auc(th, auc: pd.DataFrame, ds: str, n_layers: int = 64):
    claim = "headline" if ds.startswith("fakehealth") else "claim"
    pos_list = [("think:think_open", "Before reasoning: last prompt token"),
                ("think:claim_mean", f"Before reasoning: {claim} tokens (mean)"),
                ("nothink:answer_pos", "No thinking: position before the answer")]
    conds = [c for c in COND_ORDER if f"verdict_{c}" in set(auc.target)]
    fig, axes = new_fig(th, 4.2 * len(pos_list), 3.0, ncols=len(pos_list), sharey=True)
    ws0, ws1 = int(round(0.38 * n_layers)), int(round(0.92 * n_layers))
    for ax, (pos, title) in zip(axes[0], pos_list):
        ax.axvspan(ws0, ws1, color=th["band"], zorder=0, lw=0)
        ax.axhline(0.5, color=th["muted"], lw=0.8)
        for i, c in enumerate(conds):
            d = auc[(auc.position == pos) & (auc.lens == "jlens") & (auc.target == f"verdict_{c}")]
            d = d[pd.to_numeric(d.layer, errors="coerce").notna()].assign(layer=lambda x: x.layer.astype(int)).sort_values("layer")
            ax.plot(d.layer, d.auc, color=cc(th, c), lw=1.8, label=f"model's final verdict ({c})")
        d = auc[(auc.position == pos) & (auc.lens == "jlens") & (auc.target == "gold")]
        d = d[pd.to_numeric(d.layer, errors="coerce").notna()].assign(layer=lambda x: x.layer.astype(int)).sort_values("layer")
        ax.plot(d.layer, d.auc, color=th["ref"], lw=1.4, label="ground truth")
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlabel("layer (shaded: workspace band, 38–92% depth)", fontsize=8)
        ax.set_ylim(0.0, 1.0)
    axes[0, 0].set_ylabel("AUC of J-space verdict score", fontsize=8)
    legend(axes[0, -1], th, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    return fig


def fig_trajectory(th, tauc: pd.DataFrame, comm: pd.DataFrame, ds: str):
    conds = [c for c in COND_ORDER if c in set(tauc.condition)]
    cols = ["V_pre"] + [f"dec{k}" for k in range(10)] + ["V_answer"]
    labels = ["before"] + [f"{10*k+5}%" for k in range(10)] + ["answer"]
    fig, axes = new_fig(th, 4.0 * (1 + len(conds)), 3.0, ncols=1 + len(conds))
    ax = axes[0, 0]
    ax.axhline(0.5, color=th["muted"], lw=0.8)
    for i, c in enumerate(conds):
        d = tauc[tauc.condition == c].set_index("point").reindex(cols)
        ax.plot(range(len(cols)), d.auc_verdict, color=cc(th, c), lw=2, label=c)
    ax.set_xticks(range(len(cols)), labels, fontsize=6.5, rotation=45)
    ax.set_ylim(0.3, 1.02)
    ax.set_title("AUC for the final verdict, along the reasoning", fontsize=9, loc="left")
    ax.set_ylabel("AUC", fontsize=8)
    legend(ax, th, loc="lower right", title="thinking budget", title_fontsize=7)
    for ax, c in zip(axes[0, 1:], conds):
        d = comm[(comm.condition == c)].dropna(subset=["dec0"])
        ax.axhline(0, color=th["muted"], lw=0.8)
        for grp, verdict, col, ls, lw in (("discordant", "MISLEADING", th["mis"], "-", 2.0),
                                          ("discordant", "TRUE", th["true"], "-", 2.0),
                                          ("concordant", "MISLEADING", th["mis"], (0, (4, 2)), 1.4),
                                          ("concordant", "TRUE", th["true"], (0, (4, 2)), 1.4)):
            dd = d[(d.group == grp) & (d.verdict == verdict)]
            if len(dd) < 3:
                continue
            m = dd[cols].mean().to_numpy()
            se = dd[cols].std().to_numpy() / np.sqrt(len(dd))
            name = {("discordant", "MISLEADING"): "wrong, said MISLEADING (FP)", ("discordant", "TRUE"): "wrong, said TRUE (FN)",
                    ("concordant", "MISLEADING"): "right, said MISLEADING (TP)", ("concordant", "TRUE"): "right, said TRUE (TN)"}[(grp, verdict)]
            ax.plot(range(len(cols)), m, color=col, ls=ls, lw=lw, label=name)
            ax.fill_between(range(len(cols)), m - se, m + se, color=col, alpha=0.12, lw=0)
        ax.set_xticks(range(len(cols)), labels, fontsize=6.5, rotation=45)
        ax.set_title(f"{c}: mean J-space verdict score V", fontsize=9, loc="left")
    axes[0, 1].set_ylabel("V  (>0 leans MISLEADING)", fontsize=8)
    handles, names = axes[0, -1].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    if handles:  # one shared legend under the panels instead of one per panel over the lines
        fig.legend(handles, names, loc="lower center", ncol=len(handles), frameon=False, fontsize=7.5,
                   labelcolor=th["ink2"], bbox_to_anchor=(0.62, 0.0))
    return fig



def fig_probe_vs_jspace(th, auc: pd.DataFrame, probe: pd.DataFrame, ds: str):
    """Pre-reasoning position: J-space verdict score vs a linear probe on the raw residual."""
    targets = [t for t in ["verdict_off", "verdict_high", "gold"] if t in set(probe.target)]
    fig, axes = new_fig(th, 3.6 * len(targets), 2.8, ncols=len(targets), sharey=True)
    for ax, t in zip(axes[0], targets):
        ax.axhline(0.5, color=th["muted"], lw=0.8)
        d = auc[(auc.position == "think:think_open") & (auc.lens == "jlens") & (auc.target == t)]
        d = d[pd.to_numeric(d.layer, errors="coerce").notna()].assign(layer=lambda x: x.layer.astype(int)).sort_values("layer")
        col = cc(th, t.split("_")[1]) if t.startswith("verdict") else th["ref"]
        ax.plot(d.layer, d.auc, color=col, lw=1.8, label="J-space verdict score V (no training)")
        p = probe[(probe.position == "think:last") & (probe.target == t)].sort_values("layer")
        ax.plot(p.layer, p.auc, "o", ms=6, color=col, mfc=th["surface"], mew=1.8, label="linear probe on the residual (5-fold CV)")
        claim = "headline" if ds.startswith("fakehealth") else "claim"
        evidence = "headline + story" if ds.startswith("fakehealth") else "claim + evidence"
        for pos, ls, lab in (("claim_text_tfidf", (0, (2, 2)), f"{claim} wording only (TF-IDF, 5-fold CV)"),
                             ("evidence_text_tfidf", (0, (6, 2)), f"{evidence} wording (TF-IDF, 5-fold CV)")):
            tx = probe[(probe.position == pos) & (probe.target == t)]
            if len(tx):
                ax.axhline(float(tx.auc.iloc[0]), color=th["muted"], lw=1.2, ls=ls, label=lab)
        name = {"verdict_off": "final verdict, no thinking", "verdict_high": "final verdict, high reasoning", "gold": "ground truth"}[t]
        ax.set_title(name, fontsize=9, loc="left")
        ax.set_xlabel("layer", fontsize=8)
        ax.set_ylim(0.0, 1.0)
    axes[0, 0].set_ylabel("AUC at the last prompt token", fontsize=8)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    if handles:  # one shared legend under the panels instead of one over the lines
        fig.legend(handles, names, loc="lower center", ncol=len(handles), frameon=False, fontsize=7, labelcolor=th["ink2"])
    return fig


def fig_prompts(th, summaries: dict[str, pd.DataFrame]):
    """FakeHealth: the three prompts side by side, one line per reasoning level."""
    metrics = [("macro_f1", "Macro-F1"), ("recall", "Recall (MISLEADING)"),
               ("specificity", "Recall (TRUE)"), ("accuracy", "Accuracy")]
    dss = [ds for ds in PROMPTS if ds in summaries]
    conds = [c for c in COND_ORDER if all(c in set(summaries[ds].condition) for ds in dss)]
    fig, axes = new_fig(th, 2.7 * len(metrics), 3.0, ncols=len(metrics), sharey=True)
    x = np.arange(len(dss))
    for ax, (m, title) in zip(axes[0], metrics):
        for i, c in enumerate(conds):
            dx = (i - (len(conds) - 1) / 2) * 0.07  # small dodge so the whiskers do not overlap
            rows = [summaries[ds].set_index("condition").loc[c] for ds in dss]
            y = np.array([r[m] for r in rows])
            ax.vlines(x + dx, [r[f"{m}_lo"] for r in rows], [r[f"{m}_hi"] for r in rows], color=cc(th, c), lw=1.2, alpha=0.6)
            ax.plot(x + dx, y, color=cc(th, c), lw=1.8, label=COND_LABEL[c].replace("\n", " "))
            ax.plot(x + dx, y, "o", ms=6, color=cc(th, c), mec=th["surface"], mew=1.5, zorder=3)
        ax.set_xticks(x, [PROMPT_SHORT[ds] for ds in dss], fontsize=7.5)
        ax.set_xlim(-0.4, len(dss) - 0.6)
        ax.set_ylim(0, 1.0)
        ax.set_title(title, fontsize=9, loc="left")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles, names, loc="lower center", ncol=len(handles), frameon=False, fontsize=7.5,
               labelcolor=th["ink2"], title="reasoning level (thinking budget)", title_fontsize=7.5)
    return fig

# --------------------------------------------------------------------------- #
# HTML helpers
# --------------------------------------------------------------------------- #

def figure(imgs: dict, alt: str, caption: str = "") -> str:
    return (f"<figure><img class='only-light' alt='{html.escape(alt)}' src='data:image/png;base64,{imgs['light']}'>"
            f"<img class='only-dark' alt='{html.escape(alt)}' src='data:image/png;base64,{imgs['dark']}'>"
            + (f"<figcaption>{caption}</figcaption>" if caption else "") + "</figure>")


class Raw(str):
    """A table cell that already holds HTML."""


def table(df: pd.DataFrame, fmt: dict | None = None, cls: str = "", raw: tuple = ()) -> str:
    """HTML table; columns listed in ``raw`` already hold HTML (pandas 3 turns
    str subclasses into plain strings, so a marker type would be lost)."""
    fmt = fmt or {}
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            f = fmt.get(c)
            if isinstance(v, Raw) or c in raw:
                s = str(v)
            elif f and isinstance(v, (int, float, np.floating, np.integer)) and not pd.isna(v):
                s = f.format(v)
            elif isinstance(v, float) and pd.isna(v):
                s = "–"
            else:
                s = html.escape(str(v))
            cells.append(f"<td>{s}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<div class='tablewrap'><table class='{cls}'><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"


def ci(r, m):
    return Raw(f"{r[m]:.3f} <span class='ci'>[{r[m+'_lo']:.2f}, {r[m+'_hi']:.2f}]</span>")


CSS = """
:root{
  --surface:#fcfcfb; --panel:#f4f3f0; --ink:#0b0b0b; --ink2:#52514e; --muted:#8a8984; --rule:#e2e1dc;
  --accent:#1c5cab; --mis:#c2511f; --true:#1f63b4;
  --display:'Source Serif 4', Georgia, 'Times New Roman', serif;
  --body:'Source Sans 3', -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif;
  --mono:'Source Code Pro', ui-monospace, Menlo, monospace;
  /* layout: single reading column (~72ch) with wide figures/tables allowed to break out */
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){ color-scheme:dark;
    --surface:#1a1a19; --panel:#232322; --ink:#f0efec; --ink2:#c3c2b7; --muted:#8f8e86; --rule:#33332f;
    --accent:#6da7ec; --mis:#e3784a; --true:#6da7ec; }
}
:root[data-theme="dark"]{ color-scheme:dark;
  --surface:#1a1a19; --panel:#232322; --ink:#f0efec; --ink2:#c3c2b7; --muted:#8f8e86; --rule:#33332f;
  --accent:#6da7ec; --mis:#e3784a; --true:#6da7ec; }
*{box-sizing:border-box}
html{background:var(--surface)}
body{background:var(--surface);color:var(--ink);font-family:var(--body);font-size:16px;line-height:1.55;margin:0;padding:32px 20px 80px}
main{max-width:1180px;margin:0 auto;display:grid;gap:8px}
.read{max-width:74ch}
h1,h2,h3{font-family:var(--display);text-wrap:balance;line-height:1.2;margin:0}
h1{font-size:34px;font-weight:600;letter-spacing:-0.01em}
h2{font-size:24px;font-weight:600;margin-top:40px;padding-top:16px;border-top:1px solid var(--rule)}
h3{font-size:18px;font-weight:600;margin-top:22px}
p{margin:6px 0} .sub{color:var(--ink2);font-size:15px}
.kicker{font-size:13px;color:var(--ink2);letter-spacing:.04em;text-transform:uppercase}
.mis{color:var(--mis);font-weight:600} .tru{color:var(--true);font-weight:600}
.tablewrap{overflow-x:auto;margin:8px 0}
table{border-collapse:collapse;font-size:13.5px;font-variant-numeric:tabular-nums}
th,td{padding:5px 10px;border-bottom:1px solid var(--rule);text-align:left;vertical-align:top}
th{color:var(--ink2);font-weight:600;background:var(--panel)}
.ci{color:var(--muted);font-size:12px}
figure{margin:10px 0} figure img{max-width:100%;height:auto;display:block}
figcaption{color:var(--ink2);font-size:13.5px;margin-top:4px;max-width:90ch}
.only-dark{display:none}
@media (prefers-color-scheme: dark){ :root:not([data-theme="light"]) .only-dark{display:block} :root:not([data-theme="light"]) .only-light{display:none} }
:root[data-theme="dark"] .only-dark{display:block} :root[data-theme="dark"] .only-light{display:none}
.callout{background:var(--panel);border-left:3px solid var(--accent);padding:12px 16px;margin:10px 0}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px}
.case{background:var(--panel);padding:12px 14px;border-radius:6px;font-size:14px}
.case .claim{font-family:var(--display);font-size:15.5px;margin-bottom:6px}
.toks{font-family:var(--mono);font-size:12px;color:var(--ink2);word-break:break-word}
code{font-family:var(--mono);font-size:13px}
details{margin:6px 0} summary{cursor:pointer;color:var(--accent)}
pre.prompt{white-space:pre-wrap;font-family:var(--mono);font-size:12.5px;line-height:1.45;background:var(--panel);padding:12px 14px;border-radius:6px;max-width:100ch;margin:6px 0}
ul{margin:6px 0;padding-left:22px} li{margin:3px 0}
a{color:var(--accent)} a:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
@media (max-width:480px){ body{padding:20px 16px} h1{font-size:27px} }
"""



# --------------------------------------------------------------------------- #
# Illustrative discordant cases (automatic selection, rule stated in the page)
# --------------------------------------------------------------------------- #

def fig_case_traj(th, v: np.ndarray, seg: dict, verdict: str):
    fig, axes = new_fig(th, 5.2, 1.5)
    ax = axes[0, 0]
    P, Tt = seg["prompt"], seg["think"]
    k = max(16, len(v) // 80)  # wider window for long transcripts (news stories run to thousands of tokens)
    vs = np.convolve(v, np.ones(k) / k, mode="same")
    ax.axvspan(0, P, color=th["band"], lw=0)
    ax.axhline(0, color=th["muted"], lw=0.8)
    ax.plot(np.arange(len(v)), vs, color=th["mis"] if verdict == "MISLEADING" else th["true"], lw=1.6)
    ax.axvline(P + Tt, color=th["muted"], lw=0.8)
    ax.set_yticks([])
    ax.set_xticks([P, P + Tt], ["reasoning starts", "answer"], fontsize=7)
    ax.yaxis.grid(False)
    ax.set_ylabel("V", fontsize=7)
    fig.tight_layout()
    return fig


def make_examples(ds: str, tok, n_layers: int = 64) -> str:
    import torch

    from jspace_report import bands, vscore

    base = RESULTS_DIR / "jspace" / ds
    rep = base / "report"
    need = [rep / "prereason_cases.csv", base / "prompt_readouts.pt", base / "token_sets.json"]
    if not all(p.exists() for p in need):
        return ""
    tokset = json.loads((base / "token_sets.json").read_text())
    cases = pd.read_csv(rep / "prereason_cases.csv")
    pr = torch.load(base / "prompt_readouts.pt", weights_only=False)
    gens = {}
    for c in COND_ORDER:
        p = RESULTS_DIR / "generations" / ds / f"{c}.jsonl"
        if p.exists():
            gens[c] = {r["uid"]: r for r in with_final_verdict(read_jsonl(p))}
    cond = "high"
    d = cases[(cases.condition == cond) & cases.discordant].copy()
    if d.empty:
        return ""
    picks = []
    for et in ("FP", "FN"):
        dd = d[d.error_type == et]
        if dd.empty:
            continue
        wrong_sign = 1 if et == "FP" else -1  # FP = said MISLEADING: high V leans the wrong way
        # most strongly pre-committed, and most strongly reasoning-induced
        dd = dd.assign(lean_wrong=wrong_sign * (dd.V_pre - dd.V_pre.median()))
        tfile = lambda u: base / "transcripts" / f"{u}__{cond}.pt"  # noqa: E731
        dd = dd[[tfile(u).exists() for u in dd.uid]]
        if dd.empty:
            continue
        picks.append(("pre-committed", dd.sort_values("lean_wrong", ascending=False).iloc[0]))
        picks.append(("reasoning-induced", dd.sort_values("lean_wrong").iloc[0]))
    n_layers = next(iter(pr.values()))["think"]["last"]["jlens"]["agg"].shape[1]
    ws = bands(n_layers)["workspace"]
    show_layers = sorted({ws[0] + (ws[-1] - ws[0]) // 4, (ws[0] + ws[-1]) // 2, ws[-1] - 2})
    cards = []
    for kind, row in picks:
        u = row.uid
        rec = gens[cond][u]
        verdicts = " · ".join(
            f"{c}: <span class='{'mis' if gens[c][u]['verdict']=='MISLEADING' else 'tru'}'>{gens[c][u]['verdict']}</span>"
            for c in COND_ORDER if c in gens and u in gens[c])
        r = pr[u]["think"]
        top = r["top_ids"][-1]  # last prompt position, [L, K]
        toks = "".join(
            f"<div><b>L{l}</b> " + html.escape(" ".join(repr(tok.decode([int(t)]))[1:-1] for t in top[l][:8])) + "</div>"
            for l in show_layers)
        t = torch.load(base / "transcripts" / f"{u}__{cond}.pt", weights_only=False)
        v = vscore(t["agg"]["jlens"], tokset)[:, ws].mean(1)
        imgs = both(fig_case_traj, v, t["seg"], rec["verdict"])
        think = rec.get("think_text") or (tok.decode(rec["think_ids"]) if rec.get("think_ids") else "")
        tail = [line for line in think.strip().splitlines() if line.strip()][-3:] if think else []
        cards.append(
            "<div class='case'>"
            f"<div class='kicker'>{row.error_type} · {kind}</div>"
            f"<div class='claim'>{html.escape(rec['claim'])}</div>"
            f"<div>ground truth: <span class='{'mis' if rec['gold']=='MISLEADING' else 'tru'}'>{rec['gold']}</span></div>"
            f"<div>model: {verdicts}</div>"
            f"<div>J-space lean before reasoning: <b>{row.lean_pre}</b> (V = {row.V_pre:.2f}, median {cases.V_pre.median():.2f})</div>"
            + figure(imgs, f"verdict score trajectory for {u}")
            + f"<div class='sub'>Top J-lens tokens at the last prompt token (before reasoning):</div><div class='toks'>{toks}</div>"
            + (f"<details><summary>end of the thinking</summary><div class='toks'>{html.escape(chr(10).join(tail))}</div></details>" if tail else "")
            + f"<div class='sub'><code>{html.escape(u)}</code></div></div>")
    if not cards:
        return ""
    return (f"<h3>{DS_LABEL.get(ds, ds)} · examples (high reasoning, chosen automatically)</h3>"
            "<p class='sub read'>For each error type: the case whose pre-reasoning J-space lean pointed most strongly to the "
            "wrong answer (pre-committed) and the one pointing most strongly to the right answer (reasoning-induced). "
            "Trajectory line: smoothed V; grey = prompt; above zero = MISLEADING-leaning.</p>"
            f"<div class='cards'>{''.join(cards)}</div>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(PROMPTS + ["scifact", "checkcovid", "pubmedqa", "bioasq", "pubhealthtab"]))  # missing ones are skipped
    ap.add_argument("--out", default=None)
    ap.add_argument("--results-dir", default=None, help="override (testing)")
    args = ap.parse_args()
    global RESULTS_DIR
    if args.results_dir:
        RESULTS_DIR = Path(args.results_dir)
    args.out = args.out or str(RESULTS_DIR / "report" / "index.html")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    summaries, extras = {}, {}
    for ds in args.datasets.split(","):
        p = RESULTS_DIR / "metrics" / ds / "summary.csv"
        if p.exists():
            summaries[ds] = pd.read_csv(p)
            extras[ds] = {
                "mcnemar": pd.read_csv(RESULTS_DIR / "metrics" / ds / "mcnemar.csv"),
                "calib": json.loads((RESULTS_DIR / "metrics" / ds / "calibration.json").read_text()),
                "persist": json.loads((RESULTS_DIR / "metrics" / ds / "persistence.json").read_text()),
                "trans": pd.read_csv(RESULTS_DIR / "metrics" / ds / "transitions.csv"),
                "feat": pd.read_csv(RESULTS_DIR / "metrics" / ds / "feature_error_rates.csv"),
            }
            am = RESULTS_DIR / "metrics" / ds / "answer_modes.csv"  # compare_answer_modes.py
            if am.exists():
                extras[ds]["answer_modes"] = pd.read_csv(am)
            jr = RESULTS_DIR / "jspace" / ds / "report"
            for name in ("prereason_auc", "discordant_origin", "trajectory_auc", "commitment", "prereason_cases", "discordant_index", "probe_auc", "prereason_status_pct",
                         "prereason_primary_auc", "prereason_flips"):
                f = jr / f"{name}.csv"
                if f.exists():
                    extras[ds][name] = pd.read_csv(f)

    # Structured answers per dataset and condition: (answers constrained to TRUE / MISLEADING, all answers)
    n_structured = {}
    for ds in summaries:
        n_structured[ds] = {}
        for c in COND_ORDER:
            p = RESULTS_DIR / "generations" / ds / f"{c}.jsonl"
            if p.exists():
                modes = [json.loads(line).get("answer_mode") for line in open(p, encoding="utf-8") if line.strip()]
                n_structured[ds][c] = (sum(m == "choice" for m in modes), len(modes))
    is_structured = {ds: bool(v) and all(k == n for k, n in v.values()) for ds, v in n_structured.items()}
    structured = bool(is_structured) and all(is_structured.values())
    news_only = bool(summaries) and all(ds.startswith("fakehealth") for ds in summaries)
    parts = []
    findings = TEXT_DIR / "findings.html"
    next_steps = TEXT_DIR / "next_steps.html"

    if news_only:
        parts.append("<header class='read'><div class='kicker'>Misleading health information · Qwen3.6-27B · FakeHealth pilot "
                     "for the team meeting</div>"
                     "<h1>Does reasoning help Qwen3.6-27B spot misleading health news?</h1>"
                     "<p class='sub'>1,108 expert-rated news stories judged at four thinking budgets with the three prompts of "
                     "Singla et al. (2025): zero-shot, with the reviewers' ten criteria, and with the criteria plus summaries of "
                     "the reviewers' notes. Classification, the false-positive / false-negative breakdown, and Jacobian-lens "
                     "(J-space) readouts of the model's verdict before and during reasoning.</p></header>")
    else:
        parts.append("<header class='read'><div class='kicker'>Misleading-claims project · Qwen3.6-27B · results for the team meeting</div>"
                     "<h1>Does reasoning help Qwen3.6-27B spot misleading health claims?</h1>"
                     "<p class='sub'>Classification of labelled health claims and news stories at four thinking budgets, the "
                     "false-positive / false-negative breakdown, and Jacobian-lens (J-space) readouts of the model's verdict "
                     "before and during reasoning.</p></header>")
    if findings.exists():
        parts.append(findings.read_text())

    # ---- setup
    budgets = ", ".join(f"{k} = " + ("no thinking" if v["budget"] is None else f"{v['budget']:,} thinking tokens")
                        for k, v in CONDITIONS.items())
    pilot = json.loads((RESULTS_DIR / "pilot_thinking_lengths.json").read_text()) if (RESULTS_DIR / "pilot_thinking_lengths.json").exists() else {}
    ds_rows = []
    for ds, s in summaries.items():
        r0 = s.iloc[0]
        ds_rows.append({"dataset": DS_LABEL.get(ds, ds), "items": int(r0.n),
                        "TRUE": int(r0.tn + r0.fp), "MISLEADING": int(r0.tp + r0.fn)})
    claim_sets = {"scifact", "checkcovid", "pubmedqa", "bioasq"} & set(summaries)
    fh = [ds for ds in PROMPTS if ds in summaries]
    parts.append("<h2>Setup</h2><div class='read'>"
                 + ("<p>Each claim is shown on its own (no abstract or evidence) with one instruction: answer exactly "
                    "<b>TRUE</b> or <b>MISLEADING</b>. Ground truth: SUPPORT → TRUE, CONTRADICT/REFUTE → MISLEADING; "
                    "claims without a verdict (NOINFO) are left out. Positive class for precision and recall = MISLEADING, "
                    "so a <b>false positive</b> is a true claim flagged as misleading and a <b>false negative</b> is a "
                    "misleading claim accepted as true.</p>" if claim_sets else "")
                 + ("<p>PubMedQA-L and BioASQ-7b contain yes/no research questions rather than claims. Each question "
                    "was rewritten by the same model (thinking off, greedy decoding, a fixed instruction and examples) as "
                    "the sentence that states the \"yes\" answer, then checked automatically, by a same-model judgement "
                    "and by hand (22 of the 1,000 PubMedQA-L rewrites were corrected). yes → TRUE, no → MISLEADING; "
                    "maybe is left out. The label is how one article answered its own question.</p>"
                    if {"pubmedqa", "bioasq"} & set(summaries) else "")
                 + ("<p>PubHealthTab is the exception to the closed-book set-up. Crowd workers rewrote each of its claims "
                    "to fit one table, so the model sees the claim, then the table (page title, caption and the table's "
                    "HTML structure), and is asked whether the claim is TRUE or MISLEADING based on the table. "
                    "SUPPORTS → TRUE, REFUTES → MISLEADING; NOT ENOUGH INFO is left out. Its numbers are not comparable "
                    "with the closed-book datasets.</p>" if "pubhealthtab" in summaries else "")
                 + ("<p>FakeHealth (HealthStory) is news stories that HealthNewsReview.org rated from 0 to 5 stars on ten "
                    "reporting criteria: costs, benefits, harms, quality of evidence, disease-mongering, independent sources, "
                    "comparison with alternatives, availability, novelty and reliance on a news release. The stars follow "
                    "the share of criteria met. 0–2 stars → MISLEADING, 4–5 stars → TRUE. Stories with 3 stars (about half "
                    "the criteria met, the boundary of FakeHealth's own fake/real split) and stories whose text was not "
                    "saved are left out, which leaves 1,108. The model sees the headline and the story, and the prompt "
                    "defines MISLEADING as \"false, inaccurate, exaggerated, or missing information a reader needs to "
                    "judge the claims\". Positive class for precision and recall = MISLEADING, so a <b>false positive</b> "
                    "is a well-rated story flagged as misleading and a <b>false negative</b> is a poorly rated story "
                    "accepted as true. The labels rate the reporting, not whether one claim is true"
                    + (", so these numbers are not comparable with the claim datasets." if claim_sets else ".") + "</p>"
                    if fh else "")
                 + ("<p>Prompts 2 and 3 follow Singla et al. (2025), who gave GPT-4 and Gemini 1.5 Pro the HealthRelease "
                    "press releases of FakeHealth with no guidance (prompt 1), with the reviewers' criteria (prompt 2), and "
                    "with the criteria plus model-written summaries of the reviewers' notes on releases that failed them "
                    "(prompt 3). Here prompt 2 adds the ten HealthStory criteria after the story. Prompt 3 also adds eight "
                    "bullet points under each of four criteria (benefits, quality of evidence, disease-mongering, novelty), "
                    "which Qwen3.6 wrote (thinking off, greedy decoding, structured output) from the reviewers' notes on 50 "
                    "stories that failed the criterion. Those 50 are 3-star stories, which are not evaluated, so no "
                    "evaluated story's review reaches the prompt. The paper's fifth summarized criterion, sensational "
                    "language, is a press-release criterion that HealthStory does not have. In every prompt the answer is "
                    "one structured word; the stories, sampling and seeds are the same.</p>"
                    "<details><summary>Prompt 3 as the model sees it (prompt 2 is the same without the notes and the sentence that introduces them)</summary>"
                    "<pre class='prompt'>" + html.escape(user_message("<headline>", "<story>", "news_feedback"))
                    + "</pre></details>"
                    if {"fakehealth_p2", "fakehealth_p3"} & set(summaries) else "")
                 + f"<p>Qwen3.6 only has thinking on/off (its model card and chat template offer no reasoning-effort "
                 f"setting), so the reasoning levels are thinking budgets set by the team: {html.escape(budgets)}. When a "
                 "budget runs out, Qwen's documented early-stop text closes the thinking and the model answers. "
                 + (f"In a 40-claim SciFact pilot, unconstrained thinking had a median of {pilot.get('median', float('nan')):.0f} "
                    f"tokens (10th–90th percentile {pilot.get('p10', float('nan')):.0f}–{pilot.get('p90', float('nan')):.0f}). "
                    if "scifact" in summaries and pilot else "")
                 + "The tables in section 1 give the median thinking length and the share of traces that hit each budget. "
                 "Sampling uses the model-card defaults; one sample per item and condition.</p>"
                 + ("<p>The answer is generated with structured output: after the thinking, decoding is constrained to "
                    "exactly one of the two words TRUE and MISLEADING (vLLM structured outputs), so every run ends in a "
                    "label. "
                    + ("All numbers come from a run made from scratch this way. A first run let the model answer "
                       "freely and parsed the answer; when a budget cut the thinking short, the model sometimes kept "
                       "reasoning after <code>&lt;/think&gt;</code> instead of answering. The robustness table under "
                       "section 1 compares this run with the first one."
                       if any("run1_accuracy" in e.get("answer_modes", {}) for e in extras.values()) else
                       "Every answer on this page is one of the two words.")
                    + "</p></div>" if structured else
                    "<p>When a budget cuts the thinking short, the model sometimes keeps reasoning after <code>&lt;/think&gt;</code> "
                    "instead of answering with one word. Such answers count as MISLEADING when they say FALSE (the prompt's "
                    "definition of MISLEADING); otherwise the verdict is the more likely of the two label tokens at the first "
                    "answer position. The robustness table under section 1 shows the comparison does not depend on this rule.</p></div>"))
    if ds_rows:
        parts.append(table(pd.DataFrame(ds_rows)))

    # ---- Task 1
    if summaries:
        parts.append("<h2>1 · Classification by " + ("prompt and " if len(fh) >= 2 else "") + "reasoning level</h2>")
        if len(fh) >= 2:
            first = lambda ds: PROMPT_SHORT[ds].split("\n")[0]  # noqa: E731  "prompt 1"
            parts.append(f"<h3>FakeHealth: the {({2: 'two', 3: 'three'}).get(len(fh), len(fh))} prompts</h3>")
            parts.append(figure(both(fig_prompts, summaries), "macro-F1, recall and accuracy by prompt and reasoning level",
                                "The same 1,108 stories under each prompt. Dots: point estimate; whiskers: 95% bootstrap "
                                "interval (2,000 resamples over stories); one line per reasoning level. Recall (TRUE) is the "
                                "share of well-rated stories accepted as TRUE."))
            pm_path = RESULTS_DIR / "metrics" / "fakehealth_prompts" / "prompt_mcnemar.csv"  # compare_prompts.py
            if pm_path.exists():
                pm = pd.read_csv(pm_path)
                fmt_p = lambda p: "p < 0.001" if p < 0.001 else f"p = {p:.3f}"  # noqa: E731
                rows = []
                for c in COND_ORDER:
                    row = {"condition": c}
                    for ds in fh:
                        r = summaries[ds].set_index("condition").loc[c]
                        row[first(ds)] = Raw(f"{r.macro_f1:.3f} <span class='ci'>[{r.macro_f1_lo:.2f}, {r.macro_f1_hi:.2f}]</span>")
                    for a, b in zip(fh, fh[1:]):
                        x = pm[(pm.condition == c) & (pm.a == a) & (pm.b == b)]
                        if len(x):
                            x = x.iloc[0]
                            row[f"{first(b)} − {first(a)}"] = Raw(
                                f"{x.macro_f1_diff:+.3f} <span class='ci'>[{x.macro_f1_diff_lo:+.2f}, {x.macro_f1_diff_hi:+.2f}]"
                                f"</span> <span class='ci'>accuracy {fmt_p(x.p_value)}</span>")
                    rows.append(row)
                parts.append("<p class='sub'>Macro-F1 by prompt (95% bootstrap interval), and the change from one prompt to "
                             "the next on the same stories: macro-F1 difference with a paired bootstrap interval, and the "
                             "exact McNemar test on accuracy.</p>")
                parts.append(table(pd.DataFrame(rows), raw=tuple(k for k in rows[0] if k != "condition")))
            prow = [{"model": f"{m}, Singla et al. (HealthRelease)", **{f"prompt {i + 1}": v for i, v in enumerate(vals)}}
                    for m, vals in PAPER_MACRO_F1.items()]
            for c in ("off", "high"):
                prow.append({"model": f"Qwen3.6-27B, {c} (this run, HealthStory)",
                             **{first(ds): summaries[ds].set_index("condition").loc[c, "macro_f1"] for ds in fh}})
            parts.append("<p class='sub'>Macro-F1 next to the numbers Singla et al. (2025) report. Not like for like: they "
                         "used the 606 HealthRelease press releases with 3-star releases counted as true (224 of their 315 true "
                         "items), and in prompt 2 asked for a label per criterion. Their prompt-3 notes came from fake releases "
                         "of the same set, and the prompt-3 variant was chosen by iterative testing. Here: HealthStory news "
                         "stories, 3-star stories left out, one structured word per story, notes from stories that are not "
                         "evaluated.</p>")
            parts.append(table(pd.DataFrame(prow), {f"prompt {i}": "{:.2f}" for i in (1, 2, 3)}))
        parts.append(figure(both(fig_metrics, summaries), "precision, recall, F1 and accuracy by reasoning level",
                            "Dots: point estimate; whiskers: 95% bootstrap interval (2,000 resamples over items). "
                            "Precision, recall and F1 treat MISLEADING as the positive class."))
        for ds, s in summaries.items():
            rows = []
            for _, r in s.iterrows():
                no_label = int(r.get("n_synonym", 0) + r.get("n_fallback", 0))
                row = {
                    "condition": r.condition, "n": int(r.tp + r.fp + r.fn + r.tn),
                    "precision": ci(r, "precision"), "recall": ci(r, "recall"), "F1": ci(r, "f1"),
                    "accuracy": ci(r, "accuracy"), "macro-F1": f"{r.macro_f1:.3f}",
                    "flagged MISLEADING": f"{r.pred_misleading_rate:.0%}",
                    "thinking tokens (median)": f"{r.think_tokens_median:.0f}",
                    "hit budget": f"{r.budget_hit_rate:.0%}",
                }
                if not is_structured.get(ds):  # structured answers always carry a label
                    row["answer without TRUE/MISLEADING"] = f"{no_label} ({int(r.get('n_synonym', 0))} said FALSE)" if no_label else "0"
                rows.append(row)
            parts.append(f"<h3>{DS_LABEL.get(ds, ds)}</h3>")
            parts.append(table(pd.DataFrame(rows), raw=("precision", "recall", "F1", "accuracy")))
            mc = extras[ds]["mcnemar"].copy()
            mc["pair"] = mc.a + " vs " + mc.b
            mc = mc[["pair", "acc_a", "acc_b", "a_only_correct", "b_only_correct", "p_value"]]
            mc.columns = ["pair", "accuracy A", "accuracy B", "only A right", "only B right", "McNemar p"]
            parts.append(f"<p class='sub'>Paired comparison on the same {unit(ds)} (exact McNemar test):</p>")
            parts.append(table(mc, {"accuracy A": "{:.3f}", "accuracy B": "{:.3f}", "McNemar p": "{:.3g}"}))
            am = extras[ds].get("answer_modes")
            if am is not None or is_structured.get(ds):
                k_n = (am.set_index("condition").reindex(s.condition)[["main_structured", "n"]].itertuples(index=False, name=None)
                       if am is not None else [n_structured[ds].get(c, (0, 0)) for c in s.condition])
                sens = pd.DataFrame({
                    "condition": s.condition.values,
                    "structured answers": [f"{int(k)} of {int(n)}" for k, n in k_n],
                    "accuracy": s.accuracy.values,
                    "accuracy (more likely label)": s.accuracy_argmax.values,
                })
                note = ("<p class='sub'>Robustness: the more likely of the two label tokens instead of the sampled "
                        "answer.</p>")
                if am is not None:
                    am = am.set_index("condition").reindex(s.condition)
                if am is not None and "run1_accuracy" in am:
                    na = lambda x: pd.isna(x)  # noqa: E731  conditions run 1 ran with another budget
                    n_unlab = am.format_changed_synonym + am.format_changed_fallback + am.format_changed_none
                    sens["run 1"] = am.run1_accuracy.values
                    sens["run 1, free-form answers"] = am.free_accuracy.values
                    sens["answers that differ from run 1"] = ["–" if na(x) else str(int(x)) for x in am.rerun_changed]
                    sens["traces identical to run 1"] = ["–" if na(t) else ("no thinking" if c == "off" else f"{int(t)} of {int(n)}")
                                                         for c, t, n in zip(s.condition, am.rerun_same_trace, am.n)]
                    sens["run 1: answers changed by the format"] = ["–" if na(c) else f"{int(c)} ({int(u)} had no label)"
                                                                    for c, u in zip(am.format_changed, n_unlab)]
                    note = ("<p class='sub'>Robustness. The more likely of the two label tokens instead of the sampled "
                            "answer; and run 1, made with the same prompts and per-request seeds, whose free-form answers "
                            "were parsed (an answer without a label took the more likely label token) and later redone "
                            "with structured output on the same thinking. Run 1 used budgets of 256 and 512 thinking "
                            "tokens for low and medium, so only off and high are compared with it. The server's sampling "
                            "is not bitwise reproducible, so some traces of this run differ from run 1:</p>")
                parts.append(note)
                parts.append(table(sens, {c: "{:.3f}" for c in ("accuracy", "accuracy (more likely label)", "run 1",
                                                                "run 1, free-form answers")}))
            elif "accuracy_argmax" in s:
                sens = pd.DataFrame({
                    "condition": s.condition,
                    "accuracy (main)": s.accuracy, "accuracy (labelled answers only)": s.accuracy_parsed_only,
                    "accuracy (more likely label)": s.accuracy_argmax,
                    "precision (more likely label)": s.precision_argmax, "recall (more likely label)": s.recall_argmax,
                    "FP / FN (more likely label)": [f"{int(a)} / {int(b)}" for a, b in zip(s.fp_argmax, s.fn_argmax)],
                })
                parts.append("<p class='sub'>Robustness of the comparison: dropping answers that contained no label, or "
                             "replacing every sampled answer with the more likely of the two label tokens:</p>")
                parts.append(table(sens, {c: "{:.3f}" for c in sens.columns if c not in ("condition", "FP / FN (more likely label)")}))
            mdir = RESULTS_DIR / "metrics" / ds
            conds_ds = list(s.condition)

            def acc_flag(df, lead):
                out_ = df[lead].copy()
                for c in conds_ds:
                    if f"acc_{c}" in df:
                        out_[c] = [Raw(f"{a:.2f} <span class='ci'>({f:.0%} flagged)</span>") for a, f in zip(df[f"acc_{c}"], df[f"flag_{c}"])]
                return out_

            if (mdir / "by_thinking_length.csv").exists():
                bl = pd.read_csv(mdir / "by_thinking_length.csv")
                bl = acc_flag(bl, ["high_thinking_tokens", "claims"]).rename(columns={"high_thinking_tokens": "thinking tokens at high",
                                                                                     "claims": unit(ds)})
                parts.append(f"<p class='sub'>Where reasoning hurts: {unit(ds)} grouped by how long the model thinks when unconstrained "
                             "(high), a rough measure of difficulty. Accuracy in each condition, share flagged MISLEADING in brackets:</p>")
                parts.append(table(bl, raw=tuple(c for c in conds_ds if c in bl.columns)))
            if (mdir / "truncation.csv").exists() and len(pd.read_csv(mdir / "truncation.csv")):
                tr_ = pd.read_csv(mdir / "truncation.csv")
                tr_["group"] = tr_.condition + ": " + tr_.thinking
                tr_ = acc_flag(tr_, ["group", "claims"]).rename(columns={"claims": unit(ds)})
                parts.append(f"<p class='sub'>Cut-off or complete? {unit(ds).capitalize()} split by whether their trace at the "
                             "named budget ended on its own or was cut:</p>")
                parts.append(table(tr_, raw=tuple(c for c in conds_ds if c in tr_.columns)))

    # ---- Task 3
    if summaries:
        parts.append("<h2>3 · Where the errors are: false positives and false negatives</h2>")
        parts.append(figure(both(fig_fpfn, summaries), "false positive and false negative rates by reasoning level",
                            "FP rate = share of TRUE items labelled MISLEADING; FN rate = share of MISLEADING items labelled TRUE."))
        for ds, s in summaries.items():
            rows = []
            for _, r in s.iterrows():
                rows.append({"condition": r.condition, "FP": int(r.fp), "FN": int(r.fn), "FP rate": r.fpr, "FN rate": r.fnr,
                             "mean conf. FP": r.get("conf_fp", np.nan), "mean conf. FN": r.get("conf_fn", np.nan),
                             "errors with conf. ≥ 0.9": int(r.get("highconf_fp", 0) + r.get("highconf_fn", 0)),
                             "ECE": r.get("ece", np.nan), "Brier": r.get("brier", np.nan),
                             "AUC of p(MISLEADING)": r.get("auc_p_misleading", np.nan)})
            parts.append(f"<h3>{DS_LABEL.get(ds, ds)}</h3>")
            parts.append(table(pd.DataFrame(rows), {"FP rate": "{:.1%}", "FN rate": "{:.1%}", "mean conf. FP": "{:.2f}",
                                                    "mean conf. FN": "{:.2f}", "ECE": "{:.3f}", "Brier": "{:.3f}",
                                                    "AUC of p(MISLEADING)": "{:.3f}"}))
            pe = extras[ds]["persist"]
            parts.append(f"<p class='sub'>Across all four conditions: {pe['wrong_in_all']} of {pe['n_claims']} {unit(ds)} are wrong every time; "
                         f"{pe['wrong_in_none']} are never wrong; {pe['right_only_off']} are right only without thinking; "
                         f"{pe['wrong_only_off']} are wrong only without thinking.</p>")
            tr = extras[ds]["trans"]
            tr = tr[tr.status_from != tr.status_to]
            if len(tr):
                piv = tr.assign(step=tr["from"] + " → " + tr["to"], change=tr.status_from + " → " + tr.status_to)
                piv = piv.pivot_table(index="change", columns="step", values="n", aggfunc="sum", fill_value=0)
                order = sorted(piv.columns, key=lambda st: COND_ORDER.index(st.split(" → ")[0]))
                piv = piv[order]
                piv = piv[(piv > 0).any(axis=1)].reset_index()  # the gold label fixes which changes are possible
                parts.append(f"<p class='sub'>How individual {unit(ds)} change status from one level to the next "
                             "(TP/TN = right; FP/FN = wrong):</p>")
                parts.append(table(piv))
            parts.append(figure(both(fig_calibration, extras[ds]["calib"], ds), "reliability diagrams",
                                "Confidence = probability of the first answer token (TRUE vs M/MIS) from the top-20 logprobs."))
            ft = extras[ds]["feat"]
            ft = ft[ft.value.astype(str) == "True"].copy()
            if len(ft):
                ftp = ft.pivot_table(index="feature", columns="condition", values=["fp_rate", "fn_rate"])
                ftp.columns = [f"{a.replace('_rate','').upper()} {b}" for a, b in ftp.columns]
                cols = [f"{e} {c}" for e in ("FP", "FN") for c in COND_ORDER if f"{e} {c}" in ftp.columns]
                ftp = ftp[cols].reset_index()
                what = "stories whose headline has" if ds.startswith("fakehealth") else "claims with"
                parts.append(f"<p class='sub'>Error rates among {what} a given surface feature (FP rate among TRUE {unit(ds)}, "
                             f"FN rate among MISLEADING {unit(ds)}):</p>")
                parts.append(table(ftp, {c: "{:.0%}" for c in cols}))
            er = RESULTS_DIR / "metrics" / ds / "error_reasons_summary.csv"
            if er.exists():
                e2 = pd.read_csv(er)
                tags = [c for c in e2.columns if c not in ("condition", "status", "n")]
                e2 = e2[e2.condition == "high"].set_index("status").reindex(["FP", "TN", "FN", "TP"]).dropna(how="all").reset_index()
                if len(e2):
                    e2.insert(1, "traces", e2.pop("n").astype(int))
                    e2 = e2.drop(columns="condition")
                    parts.append("<p class='sub'>What the model argues in its thinking (high budget): share of traces containing "
                                 f"each kind of argument, from keyword tags, so approximate. Compare FP with TN (both TRUE {unit(ds)}) "
                                 f"and FN with TP (both MISLEADING {unit(ds)}).</p>")
                    parts.append(table(e2, {t: "{:.0%}" for t in tags}))

    # ---- Task 2
    jsets = {ds: e for ds, e in extras.items() if "prereason_auc" in e}
    if jsets:
        parts.append("<h2>2 · Is the verdict in J-space before the model reasons?</h2>")
        parts.append("<div class='read'><p>The Jacobian lens maps a residual-stream vector at any layer to the vocabulary "
                     "(<code>lm_head(norm(J<sub>ℓ</sub> h))</code>, with J<sub>ℓ</sub> the average Jacobian to the final layer; "
                     "pre-fitted lens for Qwen3.6-27B from Neuronpedia, 1,000 WikiText prompts). The verdict score "
                     "<b>V</b> is the mean lens logit of MISLEADING-type words (false, misleading, incorrect, inaccurate, wrong, "
                     "myth, untrue, 错误, 误导) minus the mean of TRUE-type words (true, correct, accurate, valid, supported, "
                     "正确, 真实), averaged over the paper's workspace band (layers 24–59 of 64). V was fixed before the 27B "
                     "readouts were inspected. AUC asks how well V separates items the model ends up calling MISLEADING "
                     "from those it calls TRUE (0.5 = no information; below 0.5 = the score points the other way).</p></div>")
        fj = [ds for ds in PROMPTS if ds in jsets]
        if len(fj) >= 2:
            from jspace_report import bands

            ws = bands(64)["workspace"]
            rows, text_auc = [], {}
            for ds in fj:
                e = jsets[ds]
                row = {"prompt": DS_LABEL.get(ds, ds).split(", ", 1)[-1]}
                pa = e.get("prereason_primary_auc")
                if pa is not None:
                    pa = pa[pa.lens == "jlens"]
                    v = pa[pa.target.str.startswith("verdict_")].auc
                    row["J-lens V → final answer (range over levels)"] = f"{v.min():.2f}–{v.max():.2f}"
                    row["J-lens V → ground truth"] = f"{pa[pa.target == 'gold'].auc.iloc[0]:.2f}"
                pb = e.get("probe_auc")
                if pb is not None:
                    p = pb[(pb.position == "think:last") & pb.layer.isin(ws)].groupby("target").auc.median()
                    row["probe → final answer, high"] = f"{p.get('verdict_high', np.nan):.2f}"
                    row["probe → ground truth"] = f"{p.get('gold', np.nan):.2f}"
                    for pos in ("claim_text_tfidf", "evidence_text_tfidf"):
                        x = pb[(pb.position == pos) & (pb.target == "gold")].auc
                        if len(x):
                            text_auc[pos] = float(x.iloc[0])
                row["model's p(MISLEADING) → ground truth"] = (
                    f"{summaries[ds].auc_p_misleading.min():.2f}–{summaries[ds].auc_p_misleading.max():.2f}" if ds in summaries else "–")
                do = e.get("discordant_origin")
                if do is not None:
                    fp = do[do.error_type == "FP"].pct_pre_committed
                    row["false positives already leaning MISLEADING"] = f"{fp.min():.0%}–{fp.max():.0%}"
                ta = e.get("trajectory_auc")
                if ta is not None and len(ta[ta.condition == "high"]):
                    t = ta[ta.condition == "high"].set_index("point").auc_verdict
                    row["V along high reasoning: before → peak → answer"] = (
                        f"{t['V_pre']:.2f} → {max(t[f'dec{k}'] for k in range(10)):.2f} → {t['V_answer']:.2f}")
                rows.append(row)
            parts.append("<h3>FakeHealth: the prompts compared</h3>")
            parts.append("<p class='sub read'>Before reasoning = last prompt token. J-lens V: the untrained verdict score, "
                         "averaged over the workspace band; under prompts 2 and 3 that average hides a split by depth (see "
                         "the AUC-by-layer figures below). Probe: logistic regression on the residual at the same position (median over "
                         "workspace layers, 5-fold CV). False positives already leaning MISLEADING: share of wrong MISLEADING "
                         "answers whose V was above the median before reasoning (range over levels). Peak: the highest AUC "
                         "over the ten tenths of the trace (transcripts: every wrong output, plus random right outputs with "
                         "the same ground truth, as many as there are wrong ones where available)."
                         + (f" The text alone, with the same classifier set-up: headline {text_auc['claim_text_tfidf']:.2f}"
                            + (f", headline + story {text_auc['evidence_text_tfidf']:.2f}" if "evidence_text_tfidf" in text_auc else "")
                            + " (TF-IDF n-grams, ground truth)." if "claim_text_tfidf" in text_auc else "") + "</p>")
            parts.append(table(pd.DataFrame(rows)))
        for ds, e in jsets.items():
            auc = e["prereason_auc"]
            parts.append(f"<h3>{DS_LABEL.get(ds, ds)}</h3>")
            parts.append(figure(both(fig_prereason_auc, auc, ds), "AUC by layer",
                                "Lines: AUC of V at each layer for the model's final verdict in each condition, and for ground truth."))
            if "prereason_primary_auc" in e:
                pa = e["prereason_primary_auc"].copy()
                pa["cell"] = [f"{a:.3f} <span class='ci'>[{lo:.2f}, {hi:.2f}]</span>" for a, lo, hi in zip(pa.auc, pa.lo, pa.hi)]
                pt = pa.pivot(index="lens", columns="target", values="cell")
                cols = [c for c in ("verdict_off", "verdict_low", "verdict_medium", "verdict_high", "gold") if c in pt.columns]
                pt = pt.reindex([l for l in ("jlens", "jpp", "logitlens") if l in pt.index])[cols].reset_index()
                pt["lens"] = pt.lens.map({"jlens": "J-lens", "jpp": "J++ lens", "logitlens": "logit lens"})
                pt.columns = ["lens"] + [c.replace("verdict_", "final answer: ") if c != "gold" else "ground truth" for c in cols]
                parts.append("<p class='sub'>Main readout: last prompt token, before any reasoning token, workspace band. "
                             "AUC with 95% bootstrap interval for predicting the model's final answer in each condition, "
                             "and the ground truth:</p>")
                parts.append(table(pt, raw=tuple(pt.columns[1:])))
            if "prereason_flips" in e and len(e["prereason_flips"]):
                fl = e["prereason_flips"].copy()
                fl.columns = ["condition", f"{unit(ds)} whose answer changes vs. no thinking", "changed to MISLEADING",
                              "changed to TRUE", "AUC of pre-reasoning V for the new answer"]
                parts.append(f"<p class='sub'>{unit(ds).capitalize()} whose answer changes when the model thinks: does the state "
                             "before reasoning already point to the new answer (AUC above 0.5) or to the direct answer (below 0.5)?</p>")
                parts.append(table(fl, {"AUC of pre-reasoning V for the new answer": "{:.3f}"}))
            w = auc[(auc.layer == "workspace")]
            claim = "headline" if ds.startswith("fakehealth") else "claim"
            names = {"think:think_open": "last prompt token, before reasoning", "think:claim_mean": f"{claim} tokens (mean)",
                     "think:claim_last": f"last {claim} token", "think:user_end": "end of user turn",
                     "nothink:answer_pos": "no-thinking answer position"}
            rows = []
            for lens in ("jlens", "jpp", "logitlens"):
                for pos, nm in names.items():
                    d = w[(w.lens == lens) & (w.position == pos)].set_index("target").auc
                    if d.empty:
                        continue
                    row = {"lens": {"jlens": "J-lens", "jpp": "J++ lens", "logitlens": "logit lens"}[lens], "position": nm}
                    for t in ["verdict_off", "verdict_low", "verdict_medium", "verdict_high", "gold"]:
                        if t in d:
                            row[t.replace("verdict_", "final: ")] = d[t]
                    rows.append(row)
            tb = pd.DataFrame(rows)
            parts.append("<p class='sub'>Workspace-band AUC (rows: lens × readout position; columns: what is predicted):</p>")
            parts.append(table(tb, {c: "{:.3f}" for c in tb.columns if c not in ("lens", "position")}))
            if "probe_auc" in e:
                parts.append(figure(both(fig_probe_vs_jspace, auc, e["probe_auc"], ds), "J-space readout versus linear probe",
                                    "Same position (last prompt token, before reasoning). Line: AUC of the untrained J-space score per layer. "
                                    "Dots: logistic-regression probe on the full residual vector (every 4th layer, out-of-fold predictions). "
                                    "A probe well above the J-space line means the information is present but not in verbalizable directions. "
                                    + ("Dashed lines: the same classifier set-up on the wording alone (TF-IDF n-grams), the headline "
                                       "(short dashes) and the headline with the story (long dashes): how much of the label a "
                                       "supervised classifier finds in the text itself, without the model."
                                       if ds.startswith("fakehealth") else
                                       "Dashed line: the same classifier set-up on the claim wording alone (TF-IDF n-grams), "
                                       "a check that the probe is not reading surface cues.")))
            if "discordant_origin" in e:
                o = e["discordant_origin"]
                o = o[o.error_type != "all"].copy()
                o["pre-committed"] = o.apply(lambda r: f"{int(r.pre_committed)} ({r.pct_pre_committed:.0%})", axis=1)
                o["reasoning-induced"] = o.apply(lambda r: f"{int(r.reasoning_induced)} ({1 - r.pct_pre_committed:.0%})", axis=1)
                o["direct answer (off) also wrong"] = o.off_also_wrong.apply(lambda v: "–" if pd.isna(v) else int(v))
                o["lean = verdict among correct outputs"] = o.concordant_lean_match_rate.apply(lambda v: f"{v:.0%}")
                parts.append("<p class='sub'>Origin of each wrong output: was the wrong verdict already the J-space lean at the "
                             "last prompt token (pre-committed), or did the lean point to the right answer and reasoning moved "
                             f"away from it (reasoning-induced)? Lean = V above or below the median of all {unit(ds)}.</p>")
                parts.append(table(o[["condition", "error_type", "n", "pre-committed", "reasoning-induced",
                                      "direct answer (off) also wrong", "lean = verdict among correct outputs"]]))
            if "prereason_status_pct" in e:
                sp = e["prereason_status_pct"].pivot(index="condition", columns="status", values="mean")
                sp = sp.reindex([c for c in COND_ORDER if c in sp.index])
                sp = (sp[[c for c in ("TN", "FP", "TP", "FN") if c in sp.columns]] * 100).reset_index()
                parts.append("<p class='sub'>The same question without a cut-off: mean percentile of the pre-reasoning score V "
                             f"among all {unit(ds)} (100 = most MISLEADING-leaning), by outcome. TN and FP are TRUE {unit(ds)}; "
                             f"TP and FN are MISLEADING {unit(ds)}.</p>")
                parts.append(table(sp, {c: "{:.0f}" for c in ("TN", "FP", "TP", "FN") if c in sp.columns}))
            if "trajectory_auc" in e and "commitment" in e:
                parts.append(figure(both(fig_trajectory, e["trajectory_auc"], e["commitment"], ds), "verdict score along the reasoning",
                                    "Left: AUC of V for the final verdict at the last prompt token, in each tenth of the thinking, "
                                    "and right before the answer. Right panels: mean V (±1 s.e.) for wrong vs right outputs."))
                cm = e["commitment"].dropna(subset=["jspace_commit_frac"])
                if len(cm):
                    g = cm.groupby(["condition", "group"]).agg(n=("uid", "size"),
                                                                jspace=("jspace_commit_frac", "median"),
                                                                verbal=("verbal_commit_frac", "median"),
                                                                verbal_found=("verbal_commit_frac", lambda x: x.notna().mean())).reset_index()
                    g["condition"] = pd.Categorical(g.condition, COND_ORDER, ordered=True)
                    g = g.sort_values(["condition", "group"])
                    g.loc[g.verbal_found < 0.1, "verbal"] = np.nan  # too few traces state a verdict for a median
                    g.columns = ["condition", "outputs", "n", "J-space commits at (median share of thinking)",
                                 "text first states the verdict at (median)", "explicit verdict found"]
                    parts.append("<p class='sub'>When does the verdict settle? J-space commitment = first point after which the "
                                 "smoothed V stays on the side of the final answer; text commitment = first explicit verdict "
                                 "statement in the thinking that matches the final answer (regex, approximate).</p>")
                    parts.append(table(g, {"J-space commits at (median share of thinking)": "{:.0%}",
                                           "text first states the verdict at (median)": "{:.0%}", "explicit verdict found": "{:.0%}"}))
            try:
                from transformers import AutoTokenizer

                from common import MODEL_DIR
                parts.append(make_examples(ds, AutoTokenizer.from_pretrained(MODEL_DIR)))
            except Exception as ex:  # examples are optional
                print(f"[warn] examples for {ds} failed: {ex!r}")
            if "discordant_index" in e:
                n_pages = len(e["discordant_index"])
                parts.append(f"<p class='sub'>One J-space page per discordant output ({n_pages} pages: verdict trajectory, "
                             f"layer × position grid of top J-lens tokens, top-10 tokens before reasoning, full thinking text) "
                             f"is in <code>results/jspace/{ds}/report/index.html</code> on the workstation.</p>")
    examples = TEXT_DIR / "examples.html"  # optional hand-picked examples
    if examples.exists():
        parts.append(examples.read_text())
    if next_steps.exists():
        parts.append(next_steps.read_text())

    doc = ("<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
           "<meta name='viewport' content='width=device-width, initial-scale=1'>"
           "<title>Qwen3.6 misleading-claims results</title>"
           "<link rel='preconnect' href='https://fonts.googleapis.com'><link rel='preconnect' href='https://fonts.gstatic.com' crossorigin>"
           "<link href='https://fonts.googleapis.com/css2?family=Source+Code+Pro:wght@400&family=Source+Sans+3:wght@400;600&family=Source+Serif+4:opsz,wght@8..60,600&display=swap' rel='stylesheet'>"
           f"<style>{CSS}</style></head><body><main>{''.join(parts)}</main></body></html>")
    out.write_text(doc, encoding="utf-8")
    print("wrote", out, f"{len(doc)/1e6:.1f} MB")


if __name__ == "__main__":
    main()
