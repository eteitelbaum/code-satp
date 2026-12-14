# Splitting SATP reports into incidents (#4)

Coders coded 397 SATP reports as more than one incident (808 rows; `data/satp_duplicates.csv`). These reports are excluded from the classification and count models, but new SATP entries will keep bundling incidents. `split_test.py` asks an LLM to return the list of incidents in a report, each with the exact text that reports it, its perpetrator, actions and district, and scores the result against the coders' rows.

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

Responses and per-report counts are kept outside the repository (`~/Documents/satp-event-splitting/`), since they hold SATP text.
