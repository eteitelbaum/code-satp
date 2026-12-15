# Splitting SATP reports into incidents (#4)

Coders coded 397 SATP reports as more than one incident (808 rows; `data/satp_duplicates.csv`). These reports are excluded from the classification and count models, but new SATP entries will keep bundling incidents. `split_test.py` asks an LLM to return the list of incidents in a report, each with the exact text that reports it, its perpetrator, actions and district, and scores the result against the coders' rows.

## Samples

Each run codes 797 reports, shuffled together so the model cannot tell the two kinds apart:

| Sample | Multi-incident reports | Single-incident reports | Flag |
|---|---|---|---|
| Original | all 397 (`data/satp_duplicates.csv`) | 400 random (`data/satp_clean.csv`, seed 42) | `--singles original` (default) |
| Fresh | the same 397 | 400 others, none in the original 400 (seed 43) | `--singles fresh` |

The multi-incident reports are the same in both. Only the single-incident reports change, so the fresh sample checks whether prompts v2–v4, written after reading misses in the original sample, still leave unseen single reports whole.

## Preliminary test, December 13, 2026 (GPT-4o-mini, temperature 0)

Reports: the 397 multi-incident reports and 400 random single-incident reports (`data/satp_clean.csv`, seed 42), shuffled together. Expected count for a multi-incident report = its distinct coded rows (389 have 2 or more; 8 have identical rows and count as one).

Prompts:
- **v1:** the coding manual's rule ("News Reports with Multiple Events"): attacks in different districts are separate incidents; a Maoist attack and a separate security operation are separate incidents; several actions in one attack are one incident.
- **v2:** v1 plus the coders' practice described in #4: each incident has one perpetrator, so actions by different sides are separate incidents even within one encounter (Maoists plant a landmine and police recover detonators; an exchange of fire followed by arrests). This rule was added after looking at four v1 misses, so v2's scores are somewhat optimistic.

| | v1 | v2 |
|---|---|---|
| Multi-incident reports with the right number of incidents | 33% | 55% |
| … split too little | 228 | 135 |
| … split too much | 38 | 43 |
| Single-incident reports left whole | 90% | 84% |
| Coder rows matched on perpetrator, first action and district (multi reports with the right count) | 68% | 65% |
| Quotes found word for word in the report | 98% | 97% |
| Cost (797 reports) | about $0.10 | about $0.11 |

**Conclusion: not good enough to deploy.**
- About 4% of coded SATP reports are multi-incident (397 of about 10,300).
- At that rate, leaving every report whole gets the number of incidents right for about 96% of reports.
- v1 gets about 88% right (0.96 × 0.90 + 0.04 × 0.33), and v2 about 83%. Both are worse than not splitting at all.
- A splitter has to keep false splits of single-incident reports close to zero before its gains on the 4% count.

**Next, if we continue:**
- Few-shot examples from the training side (multi-incident reports not used for scoring).
- A larger model (GPT-4o, Llama-3.1-70B).
- Two stages: first decide whether a report has more than one incident, tuned for precision; then split only those.
- Look at the 61 single-incident reports v2 split. Some may be coder under-splits rather than model errors (#29).
- **Actor-first prompt, after Halterman et al.'s question-answering step (the "bag of tricks" paper in `literature/`).** The coders' split rule is mostly about who acted: about 290 of the 397 reports are two sides of one encounter. So instead of asking for a list of incidents at once, ask in steps:
  1. Who carried out an action in this report? List each acting side (Maoists, Security Forces, unclear exchange of fire, another armed group), each with the words that show it.
  2. What did each side do, and where?
  3. Split only when there is more than one acting side, or the same side acted in different districts; otherwise keep one incident.
  - Halterman asks questions for each event type ("Who held the demonstration?"). Asking for each acting side matches SATP's rule of one perpetrator per row.
  - **The risk is over-splitting.** Most single-incident reports also name two sides, as actor and target ("SFs killed two Maoists"). Step 1 has to separate the side that acted from the side acted upon. Score it first on the single-incident reports.
  - Our perpetrator classifier could help as a check: a report whose perpetrator probabilities are split between Maoist and Security may be a two-sided report.

## Second test, December 14, 2026: actor-first prompt and larger models

- **v3, actor first** (after Halterman et al.): the model first lists each side that *carried out* an action, in the coders' sense (surrendering cadres are the Maoist side; arrests and seizures are Security; an exchange of fire with no stated initiator is Unknown), with the words that show it and the districts; then one incident per acting side, district and event. A 40-report pilot showed an attack followed by a gun battle split into the attacker plus Unknown, and "SFs recovered planted IEDs" split (coded as one Maoist bombing; v2's own example said to split it).
- **v4:** v3 plus: an exchange of fire is one action by one side; no planted-bomb example; split only when clearly separate, and one incident when in doubt.
- **Fresh single-incident reports:** v2–v4 were written after reading misses in the first sample, so v4 was also scored on 400 single-incident reports never looked at (`--singles fresh`, seed 43).

| v4, full sample | GPT-4.1 | GPT-5.4-mini (reasoning low) | Qwen3.8-27B (reasoning) | Llama-3.3-70B-Instruct |
|---|---|---|---|---|
| Multi-incident reports with the right count | 56% | 51% | 57% | 64% |
| Single-incident reports left whole, original 400 | 92% | 92% | not run | 80% |
| Single-incident reports left whole, fresh 400 | 90% | 92% | 92% | 74% |
| Right at a 4% multi-incident rate (fresh) | 88% | 90% | 90% | 74% |
| Coder rows matched (perpetrator, action, district) | 84% | 84% | 84% | 81% |

**Open-weight models** (Hugging Face Inference Providers, `--provider`). Qwen3.8-27B ran on near-ai with its reasoning on; it ties GPT-5.4-mini, at about $3 for the fresh sample, nearly all of it hidden reasoning tokens (~2,800 per report). Llama-3.3-70B-Instruct (the model the app uses for high death counts) finds the most multi-incident reports but splits a quarter of the unseen single ones, so it scores lowest. With the schema enforced by the provider, Llama loops on blank lines until the token cap in 9% (DeepInfra) to 75% (CoreWeave) of replies, so it ran on CoreWeave with `--schema-in-prompt --max-tokens 1000`: the schema is in the instructions and the script checks each reply. 20 of 1,594 replies (1.3%) failed the check, mostly with actions outside the codebook ("Investigation", "Patrol", "Raid"); they count as wrong. Cost: about $1.40 for both samples.

GPT-5.5 and GPT-4.1 looked better on the 40-report pilot (91% left whole) than on the full samples, so the pilot was too small to judge. GPT-5.5 was not run in full (about $16 at $5/$30 per million tokens, for no gain in the pilot).

**Keeping only clear-cut splits** (from the saved answers, no new calls): accepting a split only when the pieces are in different districts leaves 98–99% of single-incident reports whole but gets only 14–17% of multi-incident reports right (95% overall); only when the report's wording signals it ("separate", "in another incident", ...) leaves 99–100% whole and gets 9% (96%, a tie with not splitting).

**Conclusion, December 14: still not worth it; code each SATP entry whole.** Every variant and model is at or below the 96% from leaving reports whole. Some "over-splits" are probably coder under-splits (one report says "in two separate incidents" but was coded as one; #29), which a review of the single-incident splits could settle. Reports that come back with no incident (a truncated summary) should be kept whole. Cost of this round: about $9, plus about $5 for the open-weight models (including the looping DeepInfra replies).

Responses and per-report counts are kept outside the repository (`~/Documents/satp-event-splitting/`), since they hold SATP text.
