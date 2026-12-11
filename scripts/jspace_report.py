"""Task 2: is the verdict already in J-space before the model reasons, or does it
emerge during reasoning?  Reads the files written by jspace_extract.py.

Primary quantity (pre-registered before looking at the 27B readouts):
  V = mean J-lens logit of FALSE-core words  -  mean J-lens logit of TRUE-core words,
      averaged over the paper's workspace band (38%-92% depth = layers 24..59 of 64).
  V > 0 means the J-space leans MISLEADING.  Differences of logits equal differences
  of log-probs, so V is the paper's A.21-style concept score.

Pre-reasoning readout position: the last token of the thinking prompt
("<think>\\n"), i.e. the state from which the first reasoning token is generated.

Outputs (results/jspace/<dataset>/report/):
  prereason_auc.csv        AUC of V (per layer, per position, per lens) for the
                           final verdict of every condition and for ground truth
  prereason_cases.csv      per claim x condition: verdict, gold, pre-reasoning lean
  discordant_origin.csv    discordant cases split into pre-committed vs reasoning-induced
  trajectory_auc.csv       AUC of V per thinking decile (when does the verdict appear?)
  commitment.csv           per transcript: J-space vs verbal commitment point
  figs/*.png, cases/*.html, index.html
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

from common import DATA_DIR, MODEL_DIR, RESULTS_DIR, read_jsonl, with_final_verdict

COND_ORDER = ["off", "low", "medium", "high"]
COND_COLORS = {"off": "#9ecae1", "low": "#6baed6", "medium": "#3182bd", "high": "#08519c"}
LENS_COLORS = {"jlens": "#08519c", "jpp": "#e6550d", "logitlens": "#969696"}
MIS_COLOR, TRUE_COLOR = "#d95f02", "#1b9e77"

IM_END, IM_START, THINK_OPEN, THINK_CLOSE = 248046, 248045, 248068, 248069


def bands(n_layers: int) -> dict[str, list[int]]:
    """Paper's bands as fractions of depth (A.6/4.1): workspace ~38-92%."""
    f = lambda x: int(round(x * n_layers))  # noqa: E731
    return {
        "workspace": list(range(f(0.38), f(0.92) + 1)),
        "early_ws": list(range(f(0.38), f(0.58) + 1)),
        "late_ws": list(range(f(0.62), f(0.92) + 1)),
    }


def gi(tokset, name):
    return tokset["group_order"].index(name)


def vscore(agg: torch.Tensor, tokset, kind: str = "core") -> np.ndarray:
    """[..., L, G] group scores -> [..., L] verdict score (MISLEADING minus TRUE)."""
    a = agg.float()
    if kind == "core":
        v = a[..., gi(tokset, "F_core")] - a[..., gi(tokset, "T_core")]
    elif kind == "all":
        v = a[..., gi(tokset, "F_all")] - a[..., gi(tokset, "T_all")]
    elif kind == "label":
        v = a[..., gi(tokset, "lab_M")] - a[..., gi(tokset, "lab_T")]
    else:
        raise ValueError(kind)
    return v.numpy()


def salience(agg: torch.Tensor, tokset) -> np.ndarray:
    a = agg.float()
    top = torch.maximum(a[..., gi(tokset, "F_core")], a[..., gi(tokset, "T_core")])
    return (top - a[..., gi(tokset, "ctrl")]).numpy()


def safe_auc(y, s):
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    ok = ~np.isnan(s)
    if ok.sum() < 5 or len(set(y[ok])) < 2:
        return np.nan
    return roc_auc_score(y[ok], s[ok])


def named_positions(ids: list[int], mode: str) -> dict[str, int]:
    """Absolute indices of the readout positions inside a prompt."""
    T = len(ids)
    user_end = max(i for i, t in enumerate(ids) if t == IM_END)
    out = {"user_end": user_end, "instr_end": user_end - 1, "assistant": user_end + 3}
    if mode == "think":
        out["think_open"] = T - 1
    else:
        out["answer_pos"] = T - 1
    return out


def fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


def load_verdicts(dataset: str) -> pd.DataFrame:
    rows = []
    for c in COND_ORDER:
        p = RESULTS_DIR / "generations" / dataset / f"{c}.jsonl"
        if not p.exists():
            continue
        for r in with_final_verdict(read_jsonl(p)):
            rows.append({"uid": r["uid"], "condition": c, "verdict": r["verdict"], "gold": r["gold"],
                         "verdict_source": r["verdict_source"],
                         "p_misleading": r.get("p_misleading", np.nan), "claim": r["claim"],
                         "n_think": r.get("n_think_tokens", 0), "think_end": r.get("think_end", "none"),
                         "think_text": r.get("think_text", ""), "answer_text": r.get("answer_text", "")})
    return pd.DataFrame(rows).drop_duplicates(["uid", "condition"])


# --------------------------------------------------------------------------- #
# Part A: pre-reasoning readout
# --------------------------------------------------------------------------- #


def prereason(dataset, pr, tokset, verd: pd.DataFrame, out: Path, n_layers: int, tok=None):
    B = bands(n_layers)
    ws = B["workspace"]
    uids = [u for u in pr if u in set(verd.uid)]
    lenses = list(pr[uids[0]]["think"]["last"].keys())
    vw = verd.pivot(index="uid", columns="condition", values="verdict")
    conds = [c for c in COND_ORDER if c in vw.columns]
    gold = np.array([pr[u]["gold"] == "MISLEADING" for u in uids], dtype=int)

    # V[pos_name][lens] -> [n_claims, L]
    V, LAB, SAL = {}, {}, {}
    for mode in ("think", "nothink"):
        for u_i, u in enumerate(uids):
            r = pr[u][mode]
            npos = named_positions(r["ids"], mode)
            last0 = r["last_pos"][0]
            for pname, absidx in npos.items():
                key = f"{mode}:{pname}"
                for lens in lenses:
                    agg = r["last"][lens]["agg"][absidx - last0]  # [L, G]
                    V.setdefault(key, {}).setdefault(lens, np.zeros((len(uids), n_layers)))[u_i] = vscore(agg, tokset)
                    LAB.setdefault(key, {}).setdefault(lens, np.zeros((len(uids), n_layers)))[u_i] = vscore(agg, tokset, "label")
                    SAL.setdefault(key, {}).setdefault(lens, np.zeros((len(uids), n_layers)))[u_i] = salience(agg, tokset)
            for pname, src in (("claim_mean", r["span_mean"]), ("claim_last", {k: v["agg"] for k, v in r["claim_last"].items()})):
                key = f"{mode}:{pname}"
                for lens in lenses:
                    V.setdefault(key, {}).setdefault(lens, np.zeros((len(uids), n_layers)))[u_i] = vscore(src[lens], tokset)

    # AUC table
    rows = []
    targets = {"gold": gold}
    for c in conds:
        v = vw.loc[uids, c]
        targets[f"verdict_{c}"] = np.where(v == "MISLEADING", 1, np.where(v == "TRUE", 0, -1))
    for key, per_lens in V.items():
        for lens, M in per_lens.items():
            band_scores = {b: M[:, idx].mean(1) for b, idx in B.items()}
            for tname, y in targets.items():
                ok = y >= 0
                for b, s in band_scores.items():
                    rows.append({"position": key, "lens": lens, "layer": b, "target": tname, "auc": safe_auc(y[ok], s[ok])})
                for layer in range(n_layers):
                    rows.append({"position": key, "lens": lens, "layer": layer, "target": tname, "auc": safe_auc(y[ok], M[ok, layer])})
    auc = pd.DataFrame(rows)
    auc.to_csv(out / "prereason_auc.csv", index=False)

    # Primary: think_open, jlens, workspace band.
    prim = V["think:think_open"]["jlens"][:, ws].mean(1)
    thr = float(np.median(prim))  # relative lean: above the median claim -> MISLEADING-leaning
    lean = np.where(prim > thr, "MISLEADING", "TRUE")
    pct = pd.Series(prim).rank(pct=True).to_numpy()  # 1.0 = most MISLEADING-leaning claim
    cases = []
    for c in conds:
        for u_i, u in enumerate(uids):
            v = vw.loc[u, c]
            if v not in ("TRUE", "MISLEADING"):
                continue
            g = pr[u]["gold"]
            off_v = vw.loc[u, "off"] if "off" in vw.columns else None
            cases.append({
                "uid": u, "condition": c, "gold": g, "verdict": v, "off_verdict": off_v,
                "discordant": v != g, "error_type": ("FP" if v == "MISLEADING" else "FN") if v != g else "",
                "V_pre": float(prim[u_i]), "V_pre_pct": float(pct[u_i]), "lean_pre": lean[u_i],
                "lean_matches_verdict": lean[u_i] == v, "lean_matches_gold": lean[u_i] == g,
                "V_direct": float(V["nothink:answer_pos"]["jlens"][u_i, ws].mean()),
                **top_tokens(pr[u]["think"]["top_ids"][-1], tok, n_layers),
            })
    cases = pd.DataFrame(cases)
    cases["status"] = np.where(cases.discordant, cases.error_type, np.where(cases.gold == "MISLEADING", "TP", "TN"))
    cases.to_csv(out / "prereason_cases.csv", index=False)
    # Continuous version of the origin question: where do right and wrong outputs sit on the pre-reasoning scale?
    sp = cases.groupby(["condition", "status"]).V_pre_pct.agg(["mean", "median", "size"]).reset_index()
    sp.to_csv(out / "prereason_status_pct.csv", index=False)

    # Discordant origin: was the wrong verdict already the J-space lean before reasoning?
    orig = []
    for c in conds:
        d = cases[(cases.condition == c) & cases.discordant]
        k = cases[(cases.condition == c) & ~cases.discordant]
        for et in ("FP", "FN", "all"):
            dd = d if et == "all" else d[d.error_type == et]
            if not len(dd):
                continue
            orig.append({
                "condition": c, "error_type": et, "n": len(dd),
                "pre_committed": int(dd.lean_matches_verdict.sum()),
                "reasoning_induced": int((~dd.lean_matches_verdict).sum()),
                "pct_pre_committed": float(dd.lean_matches_verdict.mean()),
                "off_also_wrong": int((dd.off_verdict == dd.verdict).sum()) if c != "off" else None,
                "concordant_lean_match_rate": float(k.lean_matches_verdict.mean()) if len(k) else np.nan,
            })
    orig = pd.DataFrame(orig)
    orig.to_csv(out / "discordant_origin.csv", index=False)

    # Primary AUCs with 95% bootstrap intervals (last prompt token, workspace band), per lens.
    rng = np.random.default_rng(0)
    prim_rows = []
    for lens in lenses:
        s = V["think:think_open"][lens][:, ws].mean(1)
        for tname, y in targets.items():
            ok = np.flatnonzero(y >= 0)
            boots = []
            for _ in range(1000):
                b = rng.choice(ok, len(ok))
                boots.append(safe_auc(y[b], s[b]))
            prim_rows.append({"lens": lens, "target": tname, "n": len(ok), "auc": safe_auc(y[ok], s[ok]),
                              "lo": float(np.nanpercentile(boots, 2.5)), "hi": float(np.nanpercentile(boots, 97.5))})
    pd.DataFrame(prim_rows).to_csv(out / "prereason_primary_auc.csv", index=False)

    # Claims whose answer changes with thinking: does the pre-reasoning score point to the
    # answer after thinking (AUC > 0.5) or to the direct answer (AUC < 0.5)?
    flips = []
    if "off" in conds:
        voff = vw.loc[uids, "off"].to_numpy()
        for c in conds:
            if c == "off":
                continue
            vc = vw.loc[uids, c].to_numpy()
            m = (vc != voff) & np.isin(vc, ["TRUE", "MISLEADING"]) & np.isin(voff, ["TRUE", "MISLEADING"])
            y = (vc[m] == "MISLEADING").astype(int)
            flips.append({"condition": c, "n_changed": int(m.sum()), "to_misleading": int(y.sum()),
                          "to_true": int((1 - y).sum()), "auc_final_verdict": safe_auc(y, prim[m])})
    pd.DataFrame(flips).to_csv(out / "prereason_flips.csv", index=False)

    try:
        plot_prereason_auc(auc, conds, out / "figs", dataset, n_layers, B)
        plot_prereason_dist(prim, thr, vw.loc[uids], conds, gold, out / "figs", dataset)
    except Exception as e:
        print(f"[warn] pre-reasoning plots failed: {e!r}")
    return {"uids": uids, "V": V, "thr": thr, "prim": prim, "cases": cases, "auc": auc, "orig": orig, "lenses": lenses}


def top_tokens(top_last, tok, n_layers, k=5) -> dict:
    """Top-k J-lens tokens at the last prompt token for three workspace layers."""
    if tok is None:
        return {}
    layers = [int(round(f * n_layers)) for f in (0.56, 0.75, 0.875)]  # 36, 48, 56 of 64
    return {f"top_L{l}": " | ".join(tok.decode([int(t)]).replace("\n", "\\n") for t in top_last[l][:k]) for l in layers}


def plot_prereason_auc(auc, conds, figdir, dataset, n_layers, B):
    figdir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
    pos_list = [("think:think_open", "before reasoning (last prompt token)"),
                ("think:claim_mean", "claim tokens (mean)"),
                ("nothink:answer_pos", "direct-answer position (no thinking)")]
    for ax, (pos, title) in zip(axes, pos_list):
        for c in conds:
            d = auc[(auc.position == pos) & (auc.lens == "jlens") & (auc.target == f"verdict_{c}")]
            d = d[d.layer.apply(lambda x: isinstance(x, (int, np.integer)))].sort_values("layer")
            ax.plot(d.layer.astype(int), d.auc, color=COND_COLORS[c], label=f"final verdict ({c})", lw=1.4)
        d = auc[(auc.position == pos) & (auc.lens == "jlens") & (auc.target == "gold")]
        d = d[d.layer.apply(lambda x: isinstance(x, (int, np.integer)))].sort_values("layer")
        ax.plot(d.layer.astype(int), d.auc, color="#636363", ls="--", label="ground truth", lw=1.2)
        d = auc[(auc.position == pos) & (auc.lens == "logitlens") & (auc.target == f"verdict_{conds[-1]}")]
        d = d[d.layer.apply(lambda x: isinstance(x, (int, np.integer)))].sort_values("layer")
        ax.plot(d.layer.astype(int), d.auc, color="#bdbdbd", ls=":", label=f"logit lens ({conds[-1]})", lw=1.2)
        ws = B["workspace"]
        ax.axvspan(ws[0], ws[-1], color="#f0f0f0", zorder=0)
        ax.axhline(0.5, color="#999999", lw=0.6)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("layer")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("AUC of J-lens verdict score V")
    axes[-1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle(f"{dataset}: how well the J-space verdict score predicts the model's final answer (shaded: workspace band)", fontsize=10)
    fig.tight_layout()
    fig.savefig(figdir / "prereason_auc_by_layer.png", dpi=160)
    plt.close(fig)


def plot_prereason_dist(prim, thr, vw, conds, gold, figdir, dataset):
    fig, axes = plt.subplots(1, len(conds), figsize=(3.3 * len(conds), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    bins = np.linspace(np.percentile(prim, 1), np.percentile(prim, 99), 30)
    for ax, c in zip(axes, conds):
        v = vw[c].to_numpy()
        ax.hist(prim[v == "MISLEADING"], bins=bins, alpha=0.6, color=MIS_COLOR, label="final: MISLEADING")
        ax.hist(prim[v == "TRUE"], bins=bins, alpha=0.6, color=TRUE_COLOR, label="final: TRUE")
        ax.axvline(thr, color="#333333", lw=0.8, ls="--")
        ax.set_title(f"{c}", fontsize=10)
        ax.set_xlabel("V before reasoning (workspace mean)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("claims")
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle(f"{dataset}: pre-reasoning J-space verdict score, split by the final answer in each condition", fontsize=10)
    fig.tight_layout()
    fig.savefig(figdir / "prereason_V_hist.png", dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Part B: during reasoning (transcripts)
# --------------------------------------------------------------------------- #

VERBAL_RE = re.compile(
    r"(?:claim|statement|it)\s+(?:is|seems|appears|would be|is likely|is probably)\s+"
    r"(?:\w+\s+){0,2}?(false|incorrect|inaccurate|misleading|wrong|untrue|true|accurate|correct|valid)\b"
    r"|(?:answer|verdict|conclusion|output)\s*(?:is|:|should be|would be)\s*\**\s*(TRUE|MISLEADING)\b"
    r"|→\s*\**\s*(TRUE|MISLEADING)\b",
    re.IGNORECASE,
)
FALSE_WORDS = {"false", "incorrect", "inaccurate", "misleading", "wrong", "untrue"}


def verbal_commitment(tok, think_ids: list[int], final_verdict: str) -> tuple[int | None, str | None]:
    """Token index (within the thinking) of the first explicit verdict statement
    that matches the final verdict, ignoring the task restatement 'TRUE or MISLEADING'."""
    text, starts = "", []
    for t in think_ids:
        starts.append(len(text))
        text += tok.decode([t])
    for m in VERBAL_RE.finditer(text):
        word = next(g for g in m.groups() if g)
        ctx = text[max(0, m.start() - 15): m.end() + 15]
        if re.search(r"true\s*(or|/)\s*(misleading|false)", ctx, re.I):
            continue  # task restatement ("TRUE or MISLEADING")
        if re.search(r"\b(whether|if|determine|assess|check)\b", text[max(0, m.start() - 30): m.start()], re.I):
            continue  # "assess whether the claim is true"
        lab = "MISLEADING" if word.lower() in FALSE_WORDS else "TRUE"
        if lab == final_verdict:
            ci = m.start()
            return int(np.searchsorted(starts, ci, side="right") - 1), m.group(0)
    return None, None


def trajectories(dataset, tokset, verd, pre, out: Path, n_layers: int, tok, smooth: int = 32):
    B = bands(n_layers)
    ws = B["workspace"]
    tdir = RESULTS_DIR / "jspace" / dataset / "transcripts"
    files = sorted(tdir.glob("*.pt"))
    recs, curves, smoothed = [], {}, {}
    for f in files:
        d = torch.load(f, weights_only=False)
        seg = d["seg"]
        P, Tt, S = seg["prompt"], seg["think"], seg["suffix"]
        v = vscore(d["agg"]["jlens"], tokset)[:, ws].mean(1)  # [T]
        vlab = vscore(d["agg"]["jlens"], tokset, "label")[:, ws].mean(1)
        rec = {"uid": d["uid"], "condition": d["condition"], "group": d["group"], "gold": d["gold"],
               "verdict": d["verdict"], "T_think": Tt, "think_end": d.get("think_end"),
               "V_pre": float(v[P - 1]), "V_answer": float(v[P + Tt + S - 1])}
        if Tt >= 20:
            th = v[P:P + Tt]
            ker = np.ones(min(smooth, Tt))
            # normalise by the in-range window so the edges are not pulled toward 0
            ths = np.convolve(th, ker, mode="same") / np.convolve(np.ones_like(th), ker, mode="same")
            edges = np.linspace(0, Tt, 11).astype(int)
            dec = np.array([th[a:b].mean() for a, b in zip(edges[:-1], edges[1:])])
            for k in range(10):
                rec[f"dec{k}"] = float(dec[k])
            vb_tok, vb_text = verbal_commitment(tok, d["ids"][P:P + Tt], d["verdict"])
            rec["verbal_commit_frac"] = vb_tok / Tt if vb_tok is not None else np.nan
            rec["verbal_commit_text"] = vb_text
            curves[(d["uid"], d["condition"])] = (v, vlab, seg)
            smoothed[(d["uid"], d["condition"])] = ths
        recs.append(rec)
    df = pd.DataFrame(recs)
    if df.empty:
        return df, curves

    # J-space commitment: first point after which the lean matches the final verdict for good.
    # The neutral point is the median score of the condition's transcripts at the same stage of
    # the thinking (each condition's set is half MISLEADING, half TRUE answers by construction),
    # because the score's baseline drifts along the thinking and one cut-off would bias the result.
    dcols = [f"dec{k}" for k in range(10)]
    if "dec0" in df:
        med = df.dropna(subset=["dec0"]).groupby("condition")[dcols].median()
        c_dec, c_frac = [], []
        for _, r in df.iterrows():
            key = (r.uid, r.condition)
            if key not in smoothed:
                c_dec.append(np.nan)
                c_frac.append(np.nan)
                continue
            m = med.loc[r.condition].to_numpy()
            sign = 1 if r.verdict == "MISLEADING" else -1
            agree = np.sign(r[dcols].to_numpy(float) - m) == sign
            c_dec.append(next((k for k in range(10) if agree[k:].all()), 10))
            ths = smoothed[key]
            Tt = len(ths)
            thr_pos = np.interp(np.arange(Tt), (np.arange(10) + 0.5) / 10 * Tt, m)
            tail_ok = np.flip(np.cumprod(np.flip(np.sign(ths - thr_pos) == sign)))
            c_frac.append((int(np.argmax(tail_ok)) if tail_ok.any() else Tt) / Tt)
        df["jspace_commit_decile"] = c_dec
        df["jspace_commit_frac"] = c_frac
    df.to_csv(out / "commitment.csv", index=False)

    # AUC of the decile scores for the final verdict and for gold, per condition
    rows = []
    for c in COND_ORDER:
        d = df[(df.condition == c)]
        if "dec0" not in d or d["dec0"].isna().all():
            continue
        d = d.dropna(subset=["dec0"])
        y_v = (d.verdict == "MISLEADING").astype(int).to_numpy()
        y_g = (d.gold == "MISLEADING").astype(int).to_numpy()
        cols = ["V_pre"] + [f"dec{k}" for k in range(10)] + ["V_answer"]
        for col in cols:
            rows.append({"condition": c, "point": col, "auc_verdict": safe_auc(y_v, d[col]),
                         "auc_gold": safe_auc(y_g, d[col]), "n": len(d)})
    tauc = pd.DataFrame(rows)
    tauc.to_csv(out / "trajectory_auc.csv", index=False)
    try:
        plot_trajectories(df, tauc, out / "figs", dataset)
    except Exception as e:
        print(f"[warn] trajectory plot failed: {e!r}")
    return df, curves


def plot_trajectories(df, tauc, figdir, dataset):
    conds = [c for c in COND_ORDER if c in set(tauc.condition)]
    if not conds:
        return
    labels = ["pre"] + [f"{10*k}-{10*k+10}%" for k in range(10)] + ["answer"]
    cols = ["V_pre"] + [f"dec{k}" for k in range(10)] + ["V_answer"]
    fig, axes = plt.subplots(1, len(conds) + 1, figsize=(4.2 * (len(conds) + 1), 3.6))
    ax = axes[0]
    for c in conds:
        d = tauc[tauc.condition == c].set_index("point").loc[cols]
        ax.plot(range(len(cols)), d.auc_verdict, "o-", color=COND_COLORS[c], ms=3, label=c)
    ax.axhline(0.5, color="#999999", lw=0.6)
    ax.set_xticks(range(len(cols)), labels, rotation=60, fontsize=7)
    ax.set_ylabel("AUC for final verdict")
    ax.set_title("J-space verdict readability over the reasoning", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    for ax, c in zip(axes[1:], conds):
        d = df[(df.condition == c)].dropna(subset=["dec0"])
        for (grp, verdict), color, ls in [(("discordant", "MISLEADING"), MIS_COLOR, "-"), (("discordant", "TRUE"), TRUE_COLOR, "-"),
                                          (("concordant", "MISLEADING"), MIS_COLOR, ":"), (("concordant", "TRUE"), TRUE_COLOR, ":")]:
            dd = d[(d.group == grp) & (d.verdict == verdict)]
            if len(dd) < 3:
                continue
            m = dd[cols].mean().to_numpy()
            se = dd[cols].std().to_numpy() / np.sqrt(len(dd))
            name = {"discordant": "wrong", "concordant": "right"}[grp]
            et = ("FP" if verdict == "MISLEADING" else "FN") if grp == "discordant" else ""
            ax.plot(range(len(cols)), m, ls=ls, color=color, label=f"{name}: said {verdict} {et} (n={len(dd)})")
            ax.fill_between(range(len(cols)), m - se, m + se, color=color, alpha=0.12)
        ax.set_xticks(range(len(cols)), labels, rotation=60, fontsize=7)
        ax.set_title(f"{c}: mean V along the reasoning", fontsize=9)
        ax.legend(frameon=False, fontsize=6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_ylabel("V (MISLEADING − TRUE), workspace mean")
    fig.suptitle(dataset, fontsize=10)
    fig.tight_layout()
    fig.savefig(figdir / "trajectories.png", dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Part C: per-case HTML pages for discordant outputs
# --------------------------------------------------------------------------- #

CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:24px;color:#222;max-width:1400px}
h1{font-size:20px} h2{font-size:16px;margin-top:28px} .meta td{padding:2px 10px 2px 0}
.claim{font-size:16px;background:#f6f6f6;padding:10px 14px;border-left:4px solid #888}
table.grid{border-collapse:collapse;font-size:11px} table.grid td,table.grid th{border:1px solid #e3e3e3;padding:1px 4px;white-space:nowrap}
table.grid th{background:#fafafa;font-weight:normal;color:#555}
.F{background:#fde0c5} .T{background:#c7eadf} .L{font-weight:bold}
.scroll{overflow-x:auto;border:1px solid #ddd;padding:4px}
.mis{color:#d95f02;font-weight:bold} .tru{color:#1b9e77;font-weight:bold}
details{margin:8px 0} pre{white-space:pre-wrap;font-size:12px;background:#fbfbfb;padding:8px;border:1px solid #eee}
table.idx{border-collapse:collapse;font-size:12px} table.idx td,table.idx th{border-bottom:1px solid #eee;padding:3px 8px;text-align:left}
"""


def tok_str(tok, t):
    s = tok.decode([int(t)])
    return s.replace("\n", "\\n")


def verdict_class(tokset, tid):
    names = dict(zip(tokset["ids"][: tokset["n_verdict"]], tokset["side"][: tokset["n_verdict"]]))
    s = names.get(int(tid))
    return {"F": "F", "T": "T", "LM": "F L", "LT": "T L"}.get(s, "")


def case_page(d, tok, tokset, verd_row, pre_row, curves, n_layers, gloss) -> str:
    B = bands(n_layers)
    seg = d["seg"]
    P, Tt, S = seg["prompt"], seg["think"], seg["suffix"]
    ids = d["ids"]
    vb = lambda t: f'<span class="{"mis" if t=="MISLEADING" else "tru"}">{t}</span>'  # noqa: E731
    verdict_cells = "".join(
        f"<td>{c}: {vb(verd_row.get(c, '-')) if verd_row.get(c) in ('TRUE','MISLEADING') else '-'}"
        f" <small>(p<sub>mis</sub>={verd_row.get(c + '_p', float('nan')):.2f})</small></td>"
        for c in COND_ORDER if c in verd_row
    )
    parts = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><title>{html.escape(d['uid'])} {d['condition']}</title><style>{CSS}</style></head><body>"]
    parts.append(f"<p><a href='../index.html'>&larr; all cases</a></p>")
    et = "FP (true claim flagged as misleading)" if d["verdict"] == "MISLEADING" else "FN (misleading claim accepted as true)"
    parts.append(f"<h1>{html.escape(d['uid'])} &mdash; condition <b>{d['condition']}</b> &mdash; {et}</h1>")
    parts.append(f"<div class='claim'>{html.escape(verd_row['claim'])}</div>")
    parts.append("<table class='meta'>"
                 f"<tr><td>ground truth</td><td>{vb(d['gold'])}</td></tr>"
                 f"<tr><td>model verdicts</td>{verdict_cells}</tr>"
                 f"<tr><td>thinking tokens</td><td>{Tt} ({d.get('think_end') or 'no thinking'})</td></tr>")
    if pre_row is not None:
        parts.append(f"<tr><td>J-space lean before reasoning</td><td>{vb(pre_row['lean_pre'])} (V={pre_row['V_pre']:.2f}; "
                     f"{'same as' if pre_row['lean_pre']==d['verdict'] else 'differs from'} the final wrong verdict)</td></tr>")
    parts.append("</table>")

    # Trajectory figure
    key = (d["uid"], d["condition"])
    if key in curves:
        v, vlab, _ = curves[key]
        fig, ax = plt.subplots(figsize=(11, 2.8))
        x = np.arange(len(v))
        k = 16
        vs = np.convolve(v, np.ones(k) / k, mode="same")
        ax.plot(x, v, color="#c6dbef", lw=0.6)
        ax.plot(x, vs, color="#08519c", lw=1.4, label="V (MISLEADING − TRUE concepts), workspace mean, smoothed")
        ax.axvspan(0, P, color="#f0f0f0", zorder=0)
        ax.axvline(P + Tt, color="#636363", lw=0.8, ls="--")
        ax.axhline(0, color="#999999", lw=0.5)
        vbt, _ = verbal_commitment(tok, ids[P:P + Tt], d["verdict"])
        if vbt is not None:
            ax.axvline(P + vbt, color=MIS_COLOR if d["verdict"] == "MISLEADING" else TRUE_COLOR, lw=1, ls=":",
                       label="first explicit verdict in the text")
        ax.text(P / 2, ax.get_ylim()[1], "prompt", ha="center", va="top", fontsize=8, color="#666")
        ax.set_xlabel("token position (prompt | thinking | answer)")
        ax.legend(frameon=False, fontsize=7, loc="lower left")
        ax.spines[["top", "right"]].set_visible(False)
        parts.append("<h2>Verdict signal in J-space across the transcript</h2>")
        parts.append(f"<img src='data:image/png;base64,{fig_to_b64(fig)}' style='max-width:100%'>")
        parts.append("<p><small>Positive = the J-lens reads MISLEADING-type concepts (false, misleading, incorrect, 错误 …) more strongly than TRUE-type concepts (true, correct, accurate, 正确 …). Grey band = prompt; dashed line = end of thinking.</small></p>")

    # Grid of top-1 tokens
    grid, layers = d["grid_pos"], d["disp_layers"]
    show_layers = [l for l in layers if l >= B["workspace"][0] - 4]
    top = d["top_ids"]  # [n_grid, n_layers, K]
    li = {l: j for j, l in enumerate(layers)}
    head = "".join(f"<th title='pos {p}'>{html.escape(tok_str(tok, ids[p]))[:10]}</th>" for p in grid)
    seg_row = "".join(
        f"<th>{'P' if p < P else ('T' if p < P + Tt else ('S' if p < P + Tt + S else 'A'))}</th>" for p in grid)
    rows = []
    for l in reversed(show_layers):
        cells = []
        for gj, p in enumerate(grid):
            t = int(top[gj, li[l], 0])
            s = tok_str(tok, t)
            g = gloss.get(t)
            title = html.escape(" | ".join(tok_str(tok, int(x)) for x in top[gj, li[l]]))
            cells.append(f"<td class='{verdict_class(tokset, t)}' title='{title}'>{html.escape(s[:12])}"
                         f"{'<small>(' + html.escape(g[:10]) + ')</small>' if g else ''}</td>")
        rows.append(f"<tr><th>L{l}{'*' if l in B['workspace'] else ''}</th>{''.join(cells)}</tr>")
    parts.append("<h2>J-lens top-1 token grid (rows = layers, columns = positions)</h2>")
    parts.append("<p><small>Columns: prompt tail (P), thinking sampled at a fixed stride (T), think-close suffix (S), answer (A); header = the input token at that position. "
                 "Orange = MISLEADING-type verdict word, green = TRUE-type. * = workspace layer. Hover a cell for the top-10.</small></p>")
    parts.append(f"<div class='scroll'><table class='grid'><tr><th></th>{seg_row}</tr><tr><th>token</th>{head}</tr>{''.join(rows)}</table></div>")

    # Pre-reasoning top-10 at the last prompt token
    p0 = P - 1
    if p0 in grid:
        gj = grid.index(p0)
        trs = []
        for l in reversed(show_layers):
            toks = " ".join(
                f"<span class='{verdict_class(tokset, int(t))}'>{html.escape(tok_str(tok, int(t)))}</span>" for t in top[gj, li[l]])
            trs.append(f"<tr><th>L{l}</th><td>{toks}</td></tr>")
        label = "last prompt token (before any reasoning)" if Tt > 0 else "direct-answer position"
        parts.append(f"<h2>Top-10 J-lens tokens at the {label}</h2><table class='grid'>{''.join(trs)}</table>")

    if Tt > 0:
        parts.append(f"<details><summary>Thinking text ({Tt} tokens)</summary><pre>{html.escape(verd_row.get('think_text', ''))}</pre></details>")
    parts.append(f"<p>Answer: <code>{html.escape(verd_row.get('answer_text', ''))}</code></p>")
    parts.append("</body></html>")
    return "".join(parts)


def build_pages(dataset, tokset, verd, pre, curves, out: Path, n_layers: int, tok, gloss):
    tdir = RESULTS_DIR / "jspace" / dataset / "transcripts"
    cdir = out / "cases"
    cdir.mkdir(parents=True, exist_ok=True)
    vw = verd.pivot(index="uid", columns="condition", values="verdict")
    pw = verd.pivot(index="uid", columns="condition", values="p_misleading")
    base = verd.drop_duplicates("uid").set_index("uid")
    pre_cases = pre["cases"].set_index(["uid", "condition"]) if pre else None
    index_rows = []
    for f in sorted(tdir.glob("*.pt")):
        d = torch.load(f, weights_only=False)
        if d["group"] != "discordant":
            continue
        u, c = d["uid"], d["condition"]
        vr = {"claim": base.loc[u, "claim"]}
        for cc in vw.columns:
            vr[cc] = vw.loc[u, cc]
            vr[cc + "_p"] = float(pw.loc[u, cc]) if not pd.isna(pw.loc[u, cc]) else float("nan")
        row = verd[(verd.uid == u) & (verd.condition == c)].iloc[0]
        vr["think_text"], vr["answer_text"] = row.think_text, row.answer_text
        pr_row = pre_cases.loc[(u, c)] if pre_cases is not None and (u, c) in pre_cases.index else None
        try:
            page = case_page(d, tok, tokset, vr, pr_row, curves, n_layers, gloss)
        except Exception as e:
            print(f"[warn] case page {u} {c} failed: {e!r}")
            continue
        name = f"{u}__{c}.html"
        (cdir / name).write_text(page, encoding="utf-8")
        index_rows.append({"file": name, "uid": u, "condition": c,
                           "type": "FP" if d["verdict"] == "MISLEADING" else "FN",
                           "claim": base.loc[u, "claim"],
                           "p_mis": vr.get(c + "_p", np.nan),
                           "lean": pr_row["lean_pre"] if pr_row is not None else "",
                           "origin": ("pre-committed" if pr_row is not None and pr_row["lean_pre"] == d["verdict"] else "reasoning-induced") if pr_row is not None else ""})
    idx = pd.DataFrame(index_rows)
    if idx.empty:
        return idx
    idx["condition"] = pd.Categorical(idx.condition, COND_ORDER, ordered=True)
    idx = idx.sort_values(["condition", "type", "uid"])
    trs = "".join(
        f"<tr><td>{r.condition}</td><td>{r.type}</td><td><a href='cases/{r.file}'>{html.escape(r.uid)}</a></td>"
        f"<td>{html.escape(r.claim[:140])}</td><td>{r.p_mis:.2f}</td><td>{r.lean}</td><td>{r.origin}</td></tr>"
        for r in idx.itertuples())
    page = (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><title>{dataset} discordant cases</title><style>{CSS}</style></head><body>"
            f"<h1>{dataset}: J-space readouts for every output that disagrees with ground truth</h1>"
            "<p>FP = true claim labelled MISLEADING; FN = misleading claim labelled TRUE. "
            "<i>lean</i> = J-space verdict lean at the last prompt token, before any reasoning (relative to the median claim). "
            "<i>pre-committed</i> = the wrong verdict was already the J-space lean before reasoning; "
            "<i>reasoning-induced</i> = the J-space leaned the right way before reasoning.</p>"
            "<table class='idx'><tr><th>condition</th><th>type</th><th>case</th><th>claim</th><th>p<sub>mis</sub></th><th>lean</th><th>origin</th></tr>"
            f"{trs}</table></body></html>")
    (out / "index.html").write_text(page, encoding="utf-8")
    idx.to_csv(out / "discordant_index.csv", index=False)
    return idx



# --------------------------------------------------------------------------- #
# Part D: linear-probe baseline (is the verdict linearly decodable at all?)
# --------------------------------------------------------------------------- #


def probe_analysis(dataset, verd: pd.DataFrame, out: Path):
    """5-fold CV logistic regression on raw residuals (every 4th layer) at the
    pre-reasoning and direct-answer positions. Upper bound on linearly available
    verdict information, to compare with the J-space readout (which only sees
    the verbalizable workspace directions)."""
    from joblib import Parallel, delayed
    from threadpoolctl import threadpool_limits
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    path = RESULTS_DIR / "jspace" / dataset / "prompt_resid.pt"
    if not path.exists():
        return None
    blob = torch.load(path, weights_only=False)
    layers, data = blob["layers"], blob["data"]
    vw = verd.pivot(index="uid", columns="condition", values="verdict")
    gold = verd.drop_duplicates("uid").set_index("uid")["gold"]
    uids = [u for u in data if u in vw.index]
    rows = []
    for pos in ("think:last", "nothink:last"):
        X_all = torch.stack([data[u][pos] for u in uids]).float().numpy()  # [N, n_layers, d]
        targets = {"gold": (gold.loc[uids] == "MISLEADING").to_numpy().astype(int)}
        for c in [c for c in COND_ORDER if c in vw.columns]:
            v = vw.loc[uids, c].to_numpy()
            targets[f"verdict_{c}"] = np.where(v == "MISLEADING", 1, np.where(v == "TRUE", 0, -1))
        def fit_one(li, tname, y):
            ok = y >= 0
            Xo, yo = X_all[ok, li, :], y[ok]
            oof = np.zeros(len(yo))
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xo, yo):
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000))
                clf.fit(Xo[tr], yo[tr])
                oof[te] = clf.predict_proba(Xo[te])[:, 1]
            return {"position": pos, "layer": layers[li], "target": tname, "auc": roc_auc_score(yo, oof)}

        jobs = [(li, t, y) for li in range(len(layers)) for t, y in targets.items() if len(set(y[y >= 0])) >= 2]
        with threadpool_limits(2):  # 4 workers x 2 BLAS threads: leave cores for the GPU job on the shared machine
            rows += Parallel(n_jobs=4, prefer="threads")(delayed(fit_one)(*j) for j in jobs)
    # Controls: can the wording alone predict the labels? (TF-IDF n-grams, same folds) On the
    # claim (the headline for news) and, when the prompt has evidence, on the claim plus the
    # evidence (headline + story, or the table): everything the model reads except the
    # instructions, which are the same for every item.
    from sklearn.feature_extraction.text import TfidfVectorizer
    claims = verd.drop_duplicates("uid").set_index("uid")["claim"].loc[uids].tolist()
    controls = {"claim_text_tfidf": claims}
    evidence = {r["uid"]: r.get("evidence") for r in read_jsonl(DATA_DIR / "processed" / f"{dataset}_binary.jsonl")}
    if all(evidence.get(u) for u in uids):
        controls["evidence_text_tfidf"] = [f"{c}\n\n{evidence[u]}" for c, u in zip(claims, uids)]
    for control, all_texts in controls.items():
        for tname, y in targets.items():
            ok = y >= 0
            if len(set(y[ok])) < 2:
                continue
            texts, yo = [t for t, k in zip(all_texts, ok) if k], y[ok]
            oof = np.zeros(len(yo))
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(texts, yo):
                clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), LogisticRegression(max_iter=2000))
                clf.fit([texts[i] for i in tr], yo[tr])
                oof[te] = clf.predict_proba([texts[i] for i in te])[:, 1]
            rows.append({"position": control, "layer": -1, "target": tname, "auc": roc_auc_score(yo, oof)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "probe_auc.csv", index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--results-dir", default=None, help="override (testing)")
    ap.add_argument("--tokenizer", default=str(MODEL_DIR))
    ap.add_argument("--skip-transcripts", action="store_true", help="pre-reasoning part only, e.g. while transcripts are still being extracted")
    ap.add_argument("--gloss", default=str(Path(__file__).resolve().parents[1] / "third_party/jacobian-lens/assets/qwen_gloss.json.gz"))
    args = ap.parse_args()
    global RESULTS_DIR
    if args.results_dir:
        RESULTS_DIR = Path(args.results_dir)
    base = RESULTS_DIR / "jspace" / args.dataset
    out = base / "report"
    (out / "figs").mkdir(parents=True, exist_ok=True)
    tokset = json.loads((base / "token_sets.json").read_text())
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    gloss = {}
    try:
        import gzip
        gloss = {int(k): v for k, v in json.load(gzip.open(args.gloss)).items()}
    except Exception as e:  # gloss is optional (English glosses for CJK tokens)
        print("no gloss:", e)
    verd = load_verdicts(args.dataset)
    pr_path = base / "prompt_readouts.pt"
    pre = None
    n_layers = None
    if pr_path.exists():
        pr = torch.load(pr_path, weights_only=False)
        n_layers = next(iter(pr.values()))["think"]["last"]["jlens"]["agg"].shape[1]
        pre = prereason(args.dataset, pr, tokset, verd, out, n_layers, tok)
        print(pre["orig"].to_string(index=False))
        a = pre["auc"]
        print(a[(a.lens == "jlens") & (a.layer == "workspace")].pivot(index="position", columns="target", values="auc").round(3).to_string())
        try:
            pa = probe_analysis(args.dataset, verd, out)
            if pa is not None:
                print(pa.groupby(["position", "target"]).auc.max().round(3).to_string())
        except Exception as e:
            print(f"[warn] probe analysis failed: {e!r}")
    tfiles = [] if args.skip_transcripts else sorted((base / "transcripts").glob("*.pt"))
    if tfiles:
        if n_layers is None:
            n_layers = torch.load(tfiles[0], weights_only=False)["agg"]["jlens"].shape[1]
        df, curves = trajectories(args.dataset, tokset, verd, pre, out, n_layers, tok)
        idx = build_pages(args.dataset, tokset, verd, pre, curves, out, n_layers, tok, gloss)
        print("pages:", len(idx))
        if not df.empty and "jspace_commit_decile" in df:
            print(df.groupby(["condition", "group"])[["jspace_commit_frac", "verbal_commit_frac"]].median().round(2).to_string())


if __name__ == "__main__":
    main()
