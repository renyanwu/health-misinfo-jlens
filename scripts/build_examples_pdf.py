"""Examples for the partner: stories that low (1,024 thinking tokens) gets right and high gets wrong
under prompts 2 and 3 (poorly rated stories, MISLEADING, that high reasoning accepts as TRUE).

For each: the end of the low trace at the cut, the high trace where it first states its verdict,
and the J-space verdict score V along the high trace with the low budget (token 1,024) marked.
Chosen at random (seed 0) among such stories whose low trace had not stated a verdict yet when it
was cut, the common case.

Usage: python build_examples_pdf.py [--n 6]
Writes results/report/pdf/low_vs_high_examples.pdf.
"""

from __future__ import annotations

import argparse
import html
import io
import base64
import random
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import build_report as br
from common import MODEL_DIR, RESULTS_DIR, read_jsonl
from jspace_report import bands, vscore
from verdict_timeline import statements

TH = br.THEMES["light"]
NAME = {"fakehealth_p2": "Prompt 2 (+ criteria)", "fakehealth_p3": "Prompt 3 (+ expert notes)"}
LOW = 1024


def fig_v(v, P, T):
    """V along the high trace (thinking part), smoothed; token 1,024 of the thinking marked."""
    fig, ax = plt.subplots(figsize=(6.6, 1.3), facecolor=TH["surface"])
    br.style(ax, TH)
    w = v[P:P + T]
    k = max(16, len(w) // 40)
    s = np.convolve(w, np.ones(k) / k, mode="same")
    ax.axhline(0, color=TH["muted"], lw=0.8)
    ax.plot(np.arange(len(s)), s, color=TH["ramp"][2], lw=1.4)
    ax.axvline(LOW, color=TH["mis"], lw=1.2, ls=(0, (3, 2)))
    ax.text(LOW, ax.get_ylim()[1], " low budget cuts here", color=TH["mis"], fontsize=6.5, va="top")
    ax.set_xlabel("thinking token (high trace)", fontsize=6.5)
    ax.set_ylabel("V  (> 0 = MISLEADING)", fontsize=6.5)
    ax.tick_params(labelsize=6)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    return f"<img src='data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}'>"


def main() -> None:
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    tl = pd.read_csv(RESULTS_DIR / "metrics" / "fakehealth_prompts" / "verdict_timeline.csv", keep_default_na=False)
    parts = []
    summary = []
    for ds in NAME:
        gen = {c: {r["uid"]: r for r in read_jsonl(RESULTS_DIR / "generations" / ds / f"{c}.jsonl")} for c in ("off", "low", "high")}
        lo = tl[(tl.prompt == ds) & (tl.level == "low")].set_index("uid")
        cands = [u for u, r in gen["high"].items() if r["gold"] == "MISLEADING" and r["verdict"] == "TRUE"
                 and gen["low"][u]["verdict"] == "MISLEADING"]
        undecided = [u for u in cands if lo.loc[u, "last"] == "none"]
        summary.append({"prompt": NAME[ds], "MISLEADING stories right at low, wrong at high": len(cands),
                        "of which low had not stated a verdict at the cut": len(undecided),
                        "reverse (wrong at low, right at high)": sum(
                            1 for u, r in gen["high"].items() if r["gold"] == "MISLEADING" and r["verdict"] == "MISLEADING"
                            and gen["low"][u]["verdict"] == "TRUE")})
        tokset = __import__("json").loads((RESULTS_DIR / "jspace" / ds / "token_sets.json").read_text())
        ws = bands(64)["workspace"]
        picks = random.Random(0).sample(sorted(undecided), min(args.n, len(undecided)))
        parts.append(f"<h2>{NAME[ds]}</h2>")
        for u in picks:
            rl, rh = gen["low"][u], gen["high"][u]
            low_text = tok.decode(rl["think_ids"])
            st = statements(tok, rh["think_ids"])
            hi_text = tok.decode(rh["think_ids"])
            first_tok = st[0][0] if st else len(rh["think_ids"]) - 1
            cut_char = len(tok.decode(rh["think_ids"][:first_tok]))
            hi_ex = hi_text[max(0, cut_char - 700):cut_char + 120]
            tf = RESULTS_DIR / "jspace" / ds / "transcripts" / f"{u}__high.pt"
            figure = ""
            if tf.exists():
                t = torch.load(tf, weights_only=False)
                v = vscore(t["agg"]["jlens"], tokset)[:, ws].mean(1).numpy() if hasattr(vscore(t["agg"]["jlens"], tokset), "numpy") else vscore(t["agg"]["jlens"], tokset)[:, ws].mean(1)
                figure = fig_v(np.asarray(v), t["seg"]["prompt"], t["seg"]["think"])
            parts.append(
                "<div class='case'>"
                f"<div class='h'>{html.escape(rh['claim'])}</div>"
                f"<div class='m'>reviewers: <b class='mis'>MISLEADING</b> · off: {gen['off'][u]['verdict']} · "
                f"low: <b class='mis'>MISLEADING</b> (cut at 1,024 tokens) · high: <b class='tru'>TRUE</b> "
                f"({len(rh['think_ids']):,} tokens, first verdict at token {first_tok:,}) · <code>{u}</code></div>"
                f"<div class='lab'>Low, the last lines before the cut (no verdict stated yet):</div>"
                f"<pre>…{html.escape(low_text[-650:])}</pre>"
                f"<div class='lab'>High, where it first states its verdict:</div>"
                f"<pre>…{html.escape(hi_ex)}…</pre>"
                + (f"<div class='lab'>J-space verdict score along the high trace:</div>{figure}" if figure else "")
                + "</div>")
    css = """@page { size: Letter; margin: 0.6in; }
body { font-family: "Noto Sans", sans-serif; font-size: 8.6pt; color: #0b0b0b; }
h1 { font-family: "Noto Serif", serif; font-size: 15pt; margin: 0 0 4pt; }
h2 { font-family: "Noto Serif", serif; font-size: 12pt; margin: 14pt 0 4pt; break-before: page; }
table { border-collapse: collapse; font-size: 8pt; margin: 6pt 0; } th, td { padding: 3pt 6pt; border-bottom: 0.5pt solid #ddd; text-align: left; }
th { background: #f4f3f0; } .case { background: #f4f3f0; padding: 6pt 8pt; margin: 0 0 8pt; break-inside: avoid; }
.h { font-family: "Noto Serif", serif; font-weight: 700; font-size: 9.5pt; } .m { font-size: 7.4pt; color: #52514e; margin: 2pt 0 4pt; }
.lab { font-size: 7.2pt; font-weight: 600; color: #52514e; margin-top: 3pt; }
pre { white-space: pre-wrap; font-family: "DejaVu Sans Mono", monospace; font-size: 6.6pt; background: #fff; padding: 4pt 6pt; margin: 2pt 0; }
img { width: 100%; } .mis { color: #c2511f; } .tru { color: #1f63b4; } code { font-size: 7pt; }"""
    head = ("<h1>Low right, high wrong: examples</h1>"
            "<p>Poorly rated stories (reviewers: MISLEADING) that the low budget (1,024 thinking tokens) flags and high "
            "reasoning accepts as TRUE. Low and high get the same prompt; low is cut at 1,024 tokens and must answer "
            "(chosen at random among stories whose low trace had not stated a verdict when cut).</p>"
            + br.table(pd.DataFrame(summary)))
    doc = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{css}</style></head><body>{head}{''.join(parts)}</body></html>"
    out = RESULTS_DIR / "report" / "pdf" / "low_vs_high_examples.pdf"
    h = out.with_suffix(".html")
    h.write_text(doc, encoding="utf-8")
    subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
                    f"--print-to-pdf={out}", h.resolve().as_uri()], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=600)
    print("wrote", out)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
