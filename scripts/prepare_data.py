"""Build the binary claim sets (TRUE vs MISLEADING) for each dataset.

Ground truth mapping:
  SciFact      SUPPORT  -> TRUE, CONTRADICT -> MISLEADING, NOINFO -> NEI
  Check-COVID  SUPPORT  -> TRUE, REFUTE     -> MISLEADING, NOTENOUGHINFO -> NEI
  PubHealthTab SUPPORTS -> TRUE, REFUTES    -> MISLEADING, NOT ENOUGH INFO -> NEI
  PubMedQA-L   yes      -> TRUE, no         -> MISLEADING, maybe -> NEI
  FakeHealth   HealthStory stars 0-2 -> MISLEADING, 4-5 -> TRUE, 3 -> NEI (see fakehealth_rows);
               fakehealth_p2 / fakehealth_p3: the same stories with prompts 2 and 3
               fakehealth_g2 / fakehealth_g3: the same stories, rated per criterion
               fakehealth_demo: 20 of the stories, for a quick end-to-end check

PubMedQA-L is questions; convert_questions.py first rewrites each question as the
claim that states the "yes" answer (data/interim/pubmedqa_claims.jsonl).

Only the labelled splits are used (SciFact train+dev; SciFact test labels are
not public). Items without a TRUE / MISLEADING label (NEI) are left out.

Usage:
  python prepare_data.py [--datasets fakehealth,fakehealth_p2,...]   (default: every dataset whose
                                                                      raw files are present)
Writes data/processed/<dataset>_binary.jsonl.
"""

from __future__ import annotations

import argparse
import collections
import html
import json
import random
import re

from common import DATA_DIR, read_jsonl, write_jsonl

RAW = DATA_DIR / "raw"
INTERIM = DATA_DIR / "interim"


def scifact_rows() -> list[dict]:
    rows = []
    for split in ("train", "dev"):
        for r in read_jsonl(RAW / "scifact" / "data" / f"claims_{split}.jsonl"):
            labels = {s["label"] for sets in r["evidence"].values() for s in sets}
            if not labels:
                gold, orig = "NEI", "NOINFO"
            elif labels == {"SUPPORT"}:
                gold, orig = "TRUE", "SUPPORT"
            elif labels == {"CONTRADICT"}:
                gold, orig = "MISLEADING", "CONTRADICT"
            else:  # does not occur in train/dev, kept for safety
                gold, orig = "MIXED", "/".join(sorted(labels))
            rows.append(
                {
                    "uid": f"scifact-{split}-{r['id']}",
                    "dataset": "scifact",
                    "split": split,
                    "orig_id": r["id"],
                    "claim": r["claim"].strip(),
                    "label_orig": orig,
                    "gold": gold,
                    "cited_doc_ids": r.get("cited_doc_ids", []),
                }
            )
    return rows


def checkcovid_rows() -> list[dict]:
    mapping = {"SUPPORT": "TRUE", "REFUTE": "MISLEADING", "NOTENOUGHINFO": "NEI"}
    rows = []
    for r in read_jsonl(RAW / "checkcovid" / "Check-COVID_all.json"):
        rows.append(
            {
                "uid": f"checkcovid-{r['id']}",
                "dataset": "checkcovid",
                "split": "all",
                "orig_id": r["id"],
                "claim": r["claim"].strip(),
                "label_orig": r["label"],
                "gold": mapping[r["label"]],
                # extracted = journalist-written; composed = annotator-written
                "claim_source": "extracted" if r["is_auth"] else "composed",
                "cord_id": r["cord_id"],
            }
        )
    return rows


_TABLE_TAGS = {"table", "thead", "tbody", "tfoot", "tr", "th", "td", "caption"}


def clean_table_html(h: str) -> str:
    """The scraped table HTML with only its structure kept: table/row/cell tags
    (plus colspan/rowspan), no styling or inline markup. This keeps header rows
    where the page had them; the scraper's separate header fields are noisy (a
    "Total" row can sit in header_vertical, a table title in header_horizontal)."""

    def tag(m):
        close, name, attrs = m.group(1), m.group(2).lower(), m.group(3) or ""
        if name not in _TABLE_TAGS:
            return " "
        if close:
            return f"</{name}>"
        spans = "".join(
            f' {a.lower()}="{v}"' for a, v in re.findall(r"\b(colspan|rowspan)\s*=\s*[\"']?(\d+)", attrs, re.I) if v != "1"
        )
        return f"<{name}{spans}>"

    h = re.sub(r"<!--.*?-->", " ", h, flags=re.S)
    h = re.sub(r"<(/?)([a-zA-Z][a-zA-Z0-9]*)\b([^>]*)>", tag, h)
    h = html.unescape(h)
    h = re.sub(r"\s+", " ", h)
    h = re.sub(r"\s*(<[^>]+>)\s*", r"\1", h)
    return h.strip()


def table_evidence(t: dict) -> str:
    """PubHealthTab evidence as shown in the prompt: page title, caption, table."""
    lines = [f"Source: {t.get('website_title') or t.get('website')}"]
    caption = t.get("caption")
    if caption and caption != "None":
        lines.append(f"Caption: {' '.join(str(caption).split())}")
    lines.append(clean_table_html(t["html_code"]))
    return "\n".join(lines)


def pubhealthtab_rows() -> list[dict]:
    mapping = {"SUPPORTS": "TRUE", "REFUTES": "MISLEADING", "NOT ENOUGH INFO": "NEI"}
    rows = []
    for r in read_jsonl(RAW / "pubhealthtab" / "pubhealthtab.jsonl"):
        rows.append(
            {
                "uid": f"pubhealthtab-{r['_id']}",
                "dataset": "pubhealthtab",
                "split": "all",
                "orig_id": r["_id"],
                "claim": " ".join(r["claim"].split()),
                "label_orig": r["label"],
                "gold": mapping[r["label"]],
                # rows with an "evidence" field are run evidence-conditioned
                # (common.EVIDENCE_PROMPT_TEMPLATE); PubHealthTab labels are relative to it
                "evidence": table_evidence(r["table"]),
            }
        )
    return rows


_SCRAPER_LINE = re.compile(r"(advertisement( continue reading the main story)?|ad|photo|en español|newsletter sign up\b.*)", re.I)


def clean_story(text: str) -> str:
    """Scraped story text without the scraper's leftovers (advertisement, photo and
    newsletter lines); the article itself is not edited."""
    lines = [" ".join(line.split()) for line in text.splitlines()]
    text = "\n".join(line for line in lines if not _SCRAPER_LINE.fullmatch(line))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def fakehealth_rows() -> list[dict]:
    """FakeHealth HealthStory (github.com/EnyanDai/FakeHealth, May 2020): news stories
    that HealthNewsReview.org rated 0-5 stars on ten reporting criteria (costs,
    benefits, harms, quality of evidence, ...); the stars track the share of criteria
    met. FakeHealth counts < 3 stars as fake. Here 0-2 -> MISLEADING, 4-5 -> TRUE,
    and 3 stars (about half the criteria met, the boundary) -> NEI. The headline takes
    the place of the claim and the story is the evidence (common.NEWS_PROMPT_TEMPLATE);
    stories whose text was not saved are left out."""
    root = RAW / "fakehealth" / "repo" / "dataset"
    rows = []
    for r in json.loads((root / "reviews" / "HealthStory.json").read_text(encoding="utf-8")):
        path = root / "content" / "HealthStory" / f"{r['news_id']}.json"
        text = clean_story(json.loads(path.read_text(encoding="utf-8")).get("text") or "") if path.exists() else ""
        if not text:
            continue
        stars = r["rating"]
        rows.append(
            {
                "uid": f"fakehealth-{r['news_id']}",
                "dataset": "fakehealth",
                "split": "HealthStory",
                "orig_id": r["news_id"],
                "claim": " ".join(r["original_title"].split()),
                "label_orig": stars,
                "gold": "MISLEADING" if stars <= 2 else ("TRUE" if stars >= 4 else "NEI"),
                "evidence": text,
                "evidence_kind": "news",
                "news_source": r.get("news_source"),
                "review_link": r.get("link"),
            }
        )
    return rows


def fakehealth_demo_rows(n_per_label: int = 10) -> list[dict]:
    """A small random sample of the evaluated FakeHealth stories (same seed every time),
    to run the whole pipeline in under an hour."""
    rows = sorted(fakehealth_rows(), key=lambda r: r["uid"])
    rng = random.Random(0)
    picked = []
    for label in ("TRUE", "MISLEADING"):
        picked += rng.sample([r for r in rows if r["gold"] == label], n_per_label)
    return [{**r, "dataset": "fakehealth_demo"} for r in picked]


def pubmedqa_rows() -> list[dict]:
    """PubMedQA-L: claims from convert_questions.py, plus the manual fixes
    (pubmedqa_claim_fixes.json: uid -> {claim, reason})."""
    mapping = {"yes": "TRUE", "no": "MISLEADING", "maybe": "NEI"}
    fixes_path = INTERIM / "pubmedqa_claim_fixes.json"
    fixes = json.loads(fixes_path.read_text()) if fixes_path.exists() else {}
    rows = []
    for r in read_jsonl(INTERIM / "pubmedqa_claims.jsonl"):
        rows.append(
            {
                "uid": r["uid"],
                "dataset": "pubmedqa",
                "split": "all",
                "orig_id": r["orig_id"],
                "claim": fixes[r["uid"]]["claim"] if r["uid"] in fixes else r["claim"],
                "question": r["question"],
                "claim_auto": r["claim"],
                "label_orig": r["answer"],
                "gold": mapping[r["answer"]],
                "claim_fixed_by_hand": r["uid"] in fixes,
            }
        )
    return rows


def aggregate_by_text(rows: list[dict]) -> list[dict]:
    """One row per unique claim text. Labels are aggregated across rows: a claim
    that is TRUE (or MISLEADING) against one evidence item and NEI against another
    is TRUE (or MISLEADING); both TRUE and MISLEADING -> CONFLICT (excluded).
    Check-COVID needs this: its NEI rows reuse the claim with a non-evidence
    sentence from the same article."""
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["claim"].lower(), []).append(r)
    out = []
    for members in groups.values():
        golds = {m["gold"] for m in members}
        decisive = golds & {"TRUE", "MISLEADING"}
        if len(decisive) == 2:
            gold = "CONFLICT"
        elif decisive:
            gold = decisive.pop()
        else:
            gold = "NEI"
        # Keep the first row with the decisive label as the representative.
        rep = next((m for m in members if m["gold"] == gold), members[0])
        out.append({**rep, "gold": gold, "n_source_rows": len(members)})
    return out


LOADERS = {
    "scifact": scifact_rows,
    "checkcovid": checkcovid_rows,
    "pubhealthtab": pubhealthtab_rows,
    "pubmedqa": pubmedqa_rows,
    "fakehealth": fakehealth_rows,
    # the same stories and uids with prompts 2 and 3 (common.NEWS_GUIDED_TEMPLATE)
    "fakehealth_p2": lambda: [{**r, "dataset": "fakehealth_p2", "evidence_kind": "news_criteria"} for r in fakehealth_rows()],
    "fakehealth_p3": lambda: [{**r, "dataset": "fakehealth_p3", "evidence_kind": "news_feedback"} for r in fakehealth_rows()],
    # prompts 2 and 3 with a rating per criterion instead of one word (common.NEWS_GRADED_TEMPLATE)
    "fakehealth_g2": lambda: [{**r, "dataset": "fakehealth_g2", "evidence_kind": "news_graded"} for r in fakehealth_rows()],
    "fakehealth_g3": lambda: [{**r, "dataset": "fakehealth_g3", "evidence_kind": "news_graded_feedback"} for r in fakehealth_rows()],
    "fakehealth_demo": fakehealth_demo_rows,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=None, help="comma-separated; default: every dataset whose raw files are present")
    args = ap.parse_args()
    out = DATA_DIR / "processed"
    for name in (args.datasets.split(",") if args.datasets else LOADERS):
        try:
            rows = LOADERS[name]()
        except FileNotFoundError as e:
            if args.datasets:
                raise
            print(f"{name}: skipped, {e.filename} not found")
            continue
        dedup = aggregate_by_text(rows)
        binary = [r for r in dedup if r["gold"] in ("TRUE", "MISLEADING")]
        write_jsonl(out / f"{name}_binary.jsonl", binary)
        print(name, "rows:", len(rows), "unique:", len(dedup), "labelled:", len(binary),
              dict(collections.Counter(r["gold"] for r in dedup)))


if __name__ == "__main__":
    main()
