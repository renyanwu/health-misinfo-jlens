# Design decisions

The choices behind the experiments and the reason for each.

## Data

| Item | Choice | Why |
|---|---|---|
| Main dataset | **FakeHealth HealthStory**: news stories reviewed by HealthNewsReview.org (github.com/EnyanDai/FakeHealth; content and reviews only). 0-2 stars = MISLEADING (457), 4-5 stars = TRUE (651), 3-star stories left out, stories without saved text left out: 1,108 stories | The stars follow the share of ten reporting criteria met, and FakeHealth itself counts fewer than 3 stars as fake. Three stars is the boundary, so those stories are dropped. The labels rate the reporting, not the truth of one claim |
| What the model sees | The headline and the story. Outlet names are not shown; advertisement, photo and newsletter lines left by the scraper are removed | The outlet would be a shortcut to the label |
| Other datasets the code supports | SciFact (SUPPORT = TRUE, CONTRADICT = MISLEADING; closed-book: the claim only), Check-COVID (same), PubMedQA-L (yes = TRUE, no = MISLEADING), PubHealthTab (SUPPORTS / REFUTES; the claim is shown with its table). Items without a verdict are left out | They are the other datasets on the team's list. PubHealthTab claims were rewritten by crowd workers to fit one table and cannot be judged without it |
| PubMedQA-L claims | Each yes/no question is rewritten by Qwen3.6-27B (thinking off, greedy, a fixed instruction and 12 examples written for the script) as the claim that states the "yes" answer. Automatic checks and a same-model judgement flag doubtful rewrites; 22 were corrected by hand (`data/interim/pubmedqa_claim_fixes.json`, with reasons) | The prompt asks about a claim, not a question. One rewrite carries a typo ("endosscopy", `pubmedqa-10922093`) that was found after the run and left as run; a check for it was added afterwards |

## Prompts

| Item | Choice | Why |
|---|---|---|
| Prompt 1 (zero-shot) | One user turn, no system prompt. MISLEADING is defined as "false, inaccurate, exaggerated, or missing information a reader needs to judge the claims" (`common.NEWS_PROMPT_TEMPLATE`) | The definition matches how the labels were made |
| Prompts 2 and 3 | From Singla et al. (2025): prompt 2 adds the reviewers' ten criteria after the story, prompt 3 also adds eight bullet points under criteria 2, 4, 5 and 9 that summarize reviewer notes (`common.NEWS_GUIDED_TEMPLATE`). Same stories, seeds and sampling as prompt 1 | To see whether the paper's prompt effect holds for this model |
| Prompt 3's notes | Written by Qwen3.6 (thinking off, greedy, structured JSON) from the reviewer notes on 50 random 3-star stories that failed each criterion (`fakehealth_feedback.py`) | Three-star stories are not evaluated, so no evaluated story's review reaches the prompt. The paper took its notes from fake items of its evaluated set. Its fifth summarized criterion (sensational language) exists only for press releases |
| Graded prompts | Prompts 2 and 3 with the same criteria block, but the model rates each criterion (Satisfactory / Not Satisfactory / Not Applicable, as the reviewers did) and then gives its overall verdict, in one JSON object (`common.NEWS_GRADED_TEMPLATE`, `GRADE_SCHEMA`) | Under prompts 2 and 3 the model lists the criteria a story fails and then often accepts the story in its closing judgement. Counting its ratings removes that judgement |
| Counting the ratings | Stars = share of applicable criteria rated Satisfactory, in fifths, rounded up (this rule reproduces 98.8% of the reviewers' own stars); fewer than 3 stars = MISLEADING (`common.grades_verdict`). Fixed before any model output was seen. `followup_report.py` also reports the pass mark chosen by 5-fold cross-validation | The model rates more leniently than the reviewers, so the reviewers' pass mark flags too few stories |

## Reasoning levels and answers

| Item | Choice | Why |
|---|---|---|
| Reasoning levels | Thinking budgets: off = thinking disabled; low = 1,024, medium = 4,096, high = 16,384 thinking tokens. When a budget runs out, Qwen's documented early-stop text closes the thinking and the model answers | Qwen3.6 only switches thinking on or off (no effort setting). The budgets were set by the team |
| Answer | Always a structured output (vLLM structured outputs): one of TRUE / MISLEADING, or the JSON object of the graded prompts. With the qwen3 reasoning parser the constraint starts after `</think>` | An earlier run with free-text answers sometimes got no label at all when a budget cut the thinking short |
| Sampling | The model card's defaults: thinking T = 1.0, top-p 0.95, top-k 20; no thinking T = 0.7, top-p 0.8, top-k 20, presence penalty 1.5. Fixed seed per request, one sample per item and level. JSON answers are sampled without the presence penalty | A presence penalty would penalize giving the same rating twice |
| Confidence | Probability of the first answer token (TRUE-like vs MISLEADING-like) from the top-20 logprobs (`p_misleading`) | Used for calibration and ranking. With structured output the logprobs come after the constraint, which leaves the ratio of the two labels unchanged |
| Cut sweep | Each stored high trace is stopped after 0%, 10%, ..., 90% of its thinking and at token 1,024, then answered exactly as after a budget cut (`cut_sweep.py`) | Tests on the same traces whether the low level is simply interrupted reasoning |
| Serving | vLLM (NGC image `nvcr.io/nvidia/vllm:26.05.post1-py3`), BF16 weights, prefix caching, 32 parallel requests | The machine is shared; the results do not depend on the load |

## J-space

| Item | Choice | Why |
|---|---|---|
| Readout | `lens_l(h) = lm_head(final_norm(J_l @ h))` on the decoder-block outputs, with the pre-fitted J-lens for Qwen3.6-27B (`jlens_core.py`). The J++ lens and the logit lens are read as well | Re-implements the readout of the reference library from its file format. Checked on Qwen3.5-0.8B: the final-layer readout reproduces the model's logits exactly |
| Verdict score V | Mean lens logit of MISLEADING-type words (false, misleading, incorrect, inaccurate, wrong, myth, untrue, 错误, 误导) minus that of TRUE-type words (true, correct, accurate, valid, supported, 正确, 真实), averaged over the workspace band (38-92% of depth = layers 24-59 of 64). Fixed before the readouts were inspected | Follows the paper's concept-score recipe; a difference of logits equals a difference of log-probabilities |
| Position before reasoning | The last token of the thinking prompt (`<think>\n`), the state that produces the first reasoning token | Also read: the headline tokens, the end of the user turn, and the position before a no-thinking answer |
| Transcripts | Every wrong output of every level, plus random right outputs with the same ground truth, as many as there are wrong ones where available | Each level's set is then about half MISLEADING and half TRUE answers, so its median score is a neutral point for deciding when the lean settles |
| Linear probe and text controls | Logistic regression on the residual at the position before reasoning (5-fold cross-validation), and TF-IDF classifiers on the headline and on headline + story with the same folds (`jspace_report.probe_analysis`) | The probe shows what is linearly decodable; the text classifiers show how much of that is already in the wording |
