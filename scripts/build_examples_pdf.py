"""Examples for the report: FakeHealth stories that the low budget (1,024 thinking tokens)
gets right and high reasoning gets wrong under prompts 2 and 3, i.e. poorly rated stories
that high reasoning accepts as TRUE.

For each story: the end of the low trace at the cut, the high trace where it first states
its verdict, and the J-space verdict score V along the high trace with the low budget
marked. The stories are a random sample (same seed every time) of those whose low trace
had not stated a verdict when it was cut, the common case.

Needs the results of verdict_timeline.py.
Usage: python build_examples_pdf.py [--n 6]
Writes results/report/pdf/low_vs_high_examples.pdf (and .html).
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

import build_report as br
from build_pdf_report import print_pdf
from common import CONDITIONS, MODEL_DIR, RESULTS_DIR, read_jsonl
from jspace_report import bands, vscore
from verdict_timeline import statements

TH = br.THEMES["light"]
NAME = {"fakehealth_p2": "Prompt 2 (+ criteria)", "fakehealth_p3": "Prompt 3 (+ expert notes)"}
LOW = CONDITIONS["low"]["budget"]

CSS = """@page { size: Letter; margin: 0.6in; }
body { font-family: "Noto Sans", sans-serif; font-size: 8.6pt; color: #0b0b0b; }
h1 { font-family: "Noto Serif", serif; font-size: 15pt; margin: 0 0 4pt; }
h2 { font-family: "Noto Serif", serif; font-size: 12pt; margin: 14pt 0 4pt; break-before: page; }
table { border-collapse: collapse; font-size: 8pt; margin: 6pt 0; }
th, td { padding: 3pt 6pt; border-bottom: 0.5pt solid #ddd; text-align: left; }
th { background: #f4f3f0; }
.case { background: #f4f3f0; padding: 6pt 8pt; margin: 0 0 8pt; break-inside: avoid; }
.h { font-family: "Noto Serif", serif; font-weight: 700; font-size: 9.5pt; }
.m { font-size: 7.4pt; color: #52514e; margin: 2pt 0 4pt; }
.lab { font-size: 7.2pt; font-weight: 600; color: #52514e; margin-top: 3pt; }
pre { white-space: pre-wrap; font-family: "DejaVu Sans Mono", monospace; font-size: 6.6pt; background: #fff; padding: 4pt 6pt; margin: 2pt 0; }
img { width: 100%; } .mis { color: #c2511f; } .tru { color: #1f63b4; } code { font-size: 7pt; }"""


def fig_v(v: np.ndarray) -> str:
    """V along the thinking of the high trace (smoothed), with the low budget marked."""
    fig, ax = plt.subplots(figsize=(6.6, 1.3), facecolor=TH["surface"])
    br.style(ax, TH)
    k = max(16, len(v) // 40)
    ax.axhline(0, color=TH["muted"], lw=0.8)
    ax.plot(np.convolve(v, np.ones(k) / k, mode="same"), color=TH["ramp"][2], lw=1.4)
    ax.axvline(LOW, color=TH["mis"], lw=1.2, ls=(0, (3, 2)))
    ax.text(LOW, ax.get_ylim()[1], " the low budget cuts here", color=TH["mis"], fontsize=6.5, va="top")
    ax.set_xlabel("thinking token (high trace)", fontsize=6.5)
    ax.set_ylabel("V  (> 0 = MISLEADING)", fontsize=6.5)
    ax.tick_params(labelsize=6)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    return f"<img alt='' src='data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}'>"


def case(tok, gen: dict, uid: str, ds: str, tokset: dict) -> str:
    low, high = gen["low"][uid], gen["high"][uid]
    stated = statements(tok, high["think_ids"])
    first = stated[0][0] if stated else len(high["think_ids"]) - 1
    before = len(tok.decode(high["think_ids"][:first]))
    high_text = tok.decode(high["think_ids"])
    figure = ""
    path = RESULTS_DIR / "jspace" / ds / "transcripts" / f"{uid}__high.pt"
    if path.exists():
        t = torch.load(path, weights_only=False)
        v = vscore(t["agg"]["jlens"], tokset)[:, bands(64)["workspace"]].mean(1)
        start = t["seg"]["prompt"]
        figure = ("<div class='lab'>J-space verdict score along the high trace:</div>"
                  + fig_v(v[start:start + t["seg"]["think"]]))
    return ("<div class='case'>"
            f"<div class='h'>{html.escape(high['claim'])}</div>"
            f"<div class='m'>reviewers: <b class='mis'>MISLEADING</b> · off: {gen['off'][uid]['verdict']} · "
            f"low: <b class='mis'>MISLEADING</b> (cut at {LOW:,} tokens) · high: <b class='tru'>TRUE</b> "
            f"({len(high['think_ids']):,} tokens, first verdict at token {first:,}) · <code>{uid}</code></div>"
            "<div class='lab'>Low, the last lines before the cut (no verdict stated yet):</div>"
            f"<pre>…{html.escape(tok.decode(low['think_ids'])[-650:])}</pre>"
            "<div class='lab'>High, where it first states its verdict:</div>"
            f"<pre>…{html.escape(high_text[max(0, before - 700):before + 120])}…</pre>"
            + figure + "</div>")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6, help="examples per prompt")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    timeline = pd.read_csv(RESULTS_DIR / "metrics" / "fakehealth_prompts" / "verdict_timeline.csv", keep_default_na=False)
    parts, summary = [], []
    for ds, name in NAME.items():
        gen = {}
        for c in ("off", "low", "high"):
            gen[c] = {}
            for r in read_jsonl(RESULTS_DIR / "generations" / ds / f"{c}.jsonl"):
                gen[c].setdefault(r["uid"], r)
        low_stance = timeline[(timeline.prompt == ds) & (timeline.level == "low")].set_index("uid")["last"]
        missed = [u for u, r in gen["high"].items() if r["gold"] == "MISLEADING" and r["verdict"] == "TRUE"]
        cands = [u for u in missed if gen["low"][u]["verdict"] == "MISLEADING"]
        undecided = sorted(u for u in cands if low_stance[u] == "none")
        reverse = sum(1 for u, r in gen["high"].items() if r["gold"] == "MISLEADING" and r["verdict"] == "MISLEADING"
                      and gen["low"][u]["verdict"] == "TRUE")
        summary.append({"prompt": name, "MISLEADING stories right at low, wrong at high": len(cands),
                        "of which low had not stated a verdict at the cut": len(undecided),
                        "reverse (wrong at low, right at high)": reverse})
        tokset = json.loads((RESULTS_DIR / "jspace" / ds / "token_sets.json").read_text())
        parts.append(f"<h2>{name}</h2>")
        parts += [case(tok, gen, u, ds, tokset) for u in random.Random(0).sample(undecided, min(args.n, len(undecided)))]
    head = ("<h1>Low right, high wrong: examples</h1>"
            "<p>Poorly rated stories (reviewers: MISLEADING) that the low budget flags and high reasoning accepts as TRUE. "
            f"Low and high get the same prompt; low is cut at {LOW:,} thinking tokens and must answer. The examples are a "
            "random sample of the stories whose low trace had not stated a verdict when it was cut.</p>"
            + br.table(pd.DataFrame(summary)))
    doc = f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><style>{CSS}</style></head><body>{head}{''.join(parts)}</body></html>"
    out = RESULTS_DIR / "report" / "pdf" / "low_vs_high_examples.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".html").write_text(doc, encoding="utf-8")
    print_pdf(out.with_suffix(".html"), out)
    print("wrote", out)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
