"""Preliminary test: can an LLM split an SATP report into the incidents the coders coded? (#4)

Reports: the 397 that coders coded as more than one incident (data/satp_duplicates.csv,
808 rows) plus 400 single-incident reports (data/satp_clean.csv), shuffled together so the
model cannot tell them apart. Two samples, differing only in the single-incident reports:
--singles original (default) draws them with seed 42; --singles fresh draws 400 others
(seed 43), never read while writing the prompts. Expected count for a multi-incident
report = its distinct coded rows (rows identical on every coded field count once).

The prompt states the coding manual's rule (documentation/Coding Manual_SATP Feb 2018.docx,
"News Reports with Multiple Events"). The model returns a list of incidents, each with
the exact text that reports it, perpetrator, actions and district.

Scores: number of incidents right (multi and single); for multi-incident reports with the
right count, how many coder rows have a matching incident (same perpetrator, coder's
first action among the model's actions, same district); quotes found in the report.

Usage (from the repository root; OPENAI_API_KEY in the environment or ~/.Renviron):
    python models/event-splitting/split_test.py              # all 797 reports
    python models/event-splitting/split_test.py --limit 20   # quick look
    python models/event-splitting/split_test.py --model meta-llama/Llama-3.3-70B-Instruct --provider coreweave \
        --schema-in-prompt --max-tokens 1000
        # open models through the Hugging Face router (HF_TOKEN in the environment or the cached login);
        # Llama loops on blank lines when the provider enforces the schema, hence --schema-in-prompt
Responses are cached in --out (default ~/Documents/satp-event-splitting, outside the
repository: it holds SATP text), so reruns only call the API for missing reports.
"""

import argparse
import itertools
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from openai import APIConnectionError, InternalServerError, OpenAI, RateLimitError

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="gpt-4o-mini")
ap.add_argument("--prompt", choices=["v1", "v2", "v3", "v4"], default="v4",
                help="v1: the manual's rule; v2: plus one perpetrator per incident (the coders' practice, #4); "
                     "v3: actor first: list the acting sides, then one incident per side, district and event; "
                     "v4: v3 with an exchange of fire as one incident, no planted-bomb example, one when in doubt")
ap.add_argument("--n-single", type=int, default=400)
ap.add_argument("--singles", choices=["original", "fresh"], default="original",
                help="original: the 400 single-incident reports of the first test; fresh: 400 others, "
                     "never looked at while writing prompts")
ap.add_argument("--reasoning", default="low", help="reasoning effort for reasoning models (gpt-5.x, o-series)")
ap.add_argument("--provider", help="Hugging Face Inference Provider (e.g. deepinfra); omit for OpenAI")
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--max-tokens", type=int, help="cap on reply tokens, so a model that loops stops (e.g. 1000)")
ap.add_argument("--schema-in-prompt", action="store_true",
                help="give the JSON schema in the prompt and check replies here, instead of having the provider "
                     "enforce it: enforced schemas let Llama-3.3 loop on blank lines (9-75%% of replies, by provider)")
ap.add_argument("--limit", type=int, help="only the first N reports of the shuffled sample")
ap.add_argument("--out", type=Path, default=Path("~/Documents/satp-event-splitting"))
args = ap.parse_args()
OUT = args.out.expanduser() / (f"{args.model.split('/')[-1]}-{args.prompt}" + ("-fresh" if args.singles == "fresh" else ""))
REASONING = args.model.startswith(("gpt-5", "o1", "o3", "o4"))
(OUT / "responses").mkdir(parents=True, exist_ok=True)

if "OPENAI_API_KEY" not in os.environ:
    renv = Path("~/.Renviron").expanduser()
    for line in renv.read_text().splitlines() if renv.exists() else []:
        if line.startswith("OPENAI_API_KEY="):
            os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip().strip("\"'")

ACTIONS = {"Armed Assault": "Armed Assault", "Hijacking/Kidnapping": "Hijacking/Kidnapping",
           "Bombing": "Bombing", "Facility/Infrastructure Attack": "Facility/Infrastructure Attack",
           "Surrender": "Surrender", "Arrest": "Arrest",
           "Seizure of Money, Weapons, Property etc": "Seizure"}
PERPETRATORS = ["Maoist", "Security", "Unknown", "Non-Maoist Armed Group"]

# --- sample ---
multi = pd.read_csv("data/satp_duplicates.csv")
coded = [c for c in multi.columns if c not in ("incident_number", "dupe_count", "longitude", "latitude")]
distinct = multi.drop_duplicates(coded)
expected = distinct.groupby("incident_summary").size()
single = pd.read_csv("data/satp_clean.csv", usecols=["incident_summary"])
single = single[~single.incident_summary.isin(multi.incident_summary)].drop_duplicates()
first = single.sample(args.n_single, random_state=42)
single = first if args.singles == "original" else \
    single.drop(first.index).sample(args.n_single, random_state=43)
sample = pd.concat([
    pd.DataFrame({"text": expected.index, "group": "multi", "expected": expected.values}),
    pd.DataFrame({"text": single.incident_summary.values, "group": "single", "expected": 1}),
]).sample(frac=1, random_state=42).reset_index(drop=True)
sample["report_id"] = [f"r{i:03d}" for i in range(len(sample))]
if args.limit:
    sample = sample.head(args.limit)

# --- prompt ---
SYSTEM = """You code reports from the South Asia Terrorism Portal (SATP) on India's Maoist insurgency into incidents, following the project's coding manual.

A report can describe one incident or several. The manual's rule:
- Attacks by Maoists in two different districts on the same day are separate incidents.
- An attack by Maoists and a separate security operation that led to arrests, on the same day and in the same district, are separate incidents.
- An attack that included several actions (for example an assault on a police station and burning police vehicles) is ONE incident with several actions, because the actions were carried out during the same attack.
Think carefully about whether the report describes separate events or several actions within the same event. Most reports describe one incident.
{extra}
For each incident give:
- text: the exact words of the report that describe it, copied verbatim (one passage; it may be a whole sentence or several)
- perpetrator: Maoist, Security, Unknown (the report does not make clear who initiated the violence, e.g. an exchange of fire), or Non-Maoist Armed Group
- actions: one or more of Armed Assault, Hijacking/Kidnapping, Bombing, Facility/Infrastructure Attack, Surrender, Arrest, Seizure (a security operation that seized weapons, cash or other goods), in the order reported
- district: the district where it happened, as written in the report, or null if not stated

Background statements (announcements, policies, earlier events mentioned only as context) are not incidents."""
EXTRA = {
    "v1": "",
    "v2": ("- Each incident has exactly one perpetrator. When the report describes actions by different sides, "
           "code each side's actions as a separate incident, even within one encounter: for example, Maoists "
           "plant a landmine and Security Forces later recover detonators (two incidents: Maoist bombing; Security "
           "seizure), or an exchange of fire followed by arrests (two incidents: Unknown armed assault; Security "
           "arrest).\n"),
}
SYSTEM = SYSTEM.replace("{extra}", EXTRA.get(args.prompt, ""))

# v3: actor first (after Halterman et al.'s question-answering step). The model first lists who
# carried out an action, in the coders' sense, then groups the actions into incidents.
SYSTEM_V3 = """You code reports from the South Asia Terrorism Portal (SATP) on India's Maoist insurgency into incidents, following the project's coding manual. Most reports describe exactly one incident. Work in two steps.

STEP 1. Acting sides. List each side that CARRIED OUT an action in the report, with the words that show it and the district(s) where it acted. Sides, as the coders use them:
- Maoist: Maoist cadres attacked, killed, bombed, kidnapped or damaged property; ALSO Maoist cadres who surrendered (a surrender is an action by the cadres who surrender).
- Security: police or security forces arrested someone, seized or recovered weapons, explosives, cash or goods, or attacked first in an operation the report attributes to them (e.g., "SFs killed two Maoists").
- Unknown: an exchange of fire or "encounter" where the report does not make clear who started it.
- Non-Maoist Armed Group: another armed group acted.
A side that was only acted upon is NOT an acting side: in "SFs killed two Maoists" only Security acted; in "Maoists killed a villager" only Maoist acted; in "police arrested a cadre" only Security acted. Background statements (announcements, policies, earlier events mentioned only as context) are not actions.

STEP 2. Incidents. One incident = one acting side's actions in one district during one event:
- A side's several actions during the same event and district are ONE incident (e.g., Maoists attacked a police station and burned vehicles; SFs arrested a cadre and recovered his pistol).
- Different acting sides are separate incidents, even within one encounter (e.g., an exchange of fire, then SFs recovered weapons at the site: one Unknown armed assault and one Security seizure; Maoists planted a landmine that SFs later found and defused: one Maoist bombing and one Security seizure).
- The same side acting in different districts, or in clearly separate events (different places or times reported as separate happenings), are separate incidents.
- If only one side acted, in one district, in one event, return ONE incident.

For each incident give:
- text: the exact words of the report that describe it, copied verbatim (one passage; it may be a whole sentence or several)
- perpetrator: the acting side
- actions: one or more of Armed Assault, Hijacking/Kidnapping, Bombing, Facility/Infrastructure Attack, Surrender, Arrest, Seizure, in the order reported
- district: the district where it happened, as written in the report, or null if not stated"""
# v4: from the 40-report pilot of v3 (December 14): an attack followed by a gun battle was split into
# the attacker's incident plus an Unknown one, and "SFs recovered planted IEDs" was split, which the
# coders coded as one Maoist bombing; so one exchange of fire is one incident, the planted-bomb example
# goes, and the default is one incident when in doubt
SYSTEM_V4 = SYSTEM_V3.replace(
    "- Unknown: an exchange of fire or \"encounter\" where the report does not make clear who started it.",
    "- Unknown: an exchange of fire or \"encounter\" where the report does not make clear who started it.\n"
    "An exchange of fire is ONE action by ONE side: the side the report says attacked or opened fire first, "
    "or Unknown if it does not say. Never list both a side and Unknown for the same exchange of fire; a gun "
    "battle that follows one side's attack is part of that attack.").replace(
    "; Maoists planted a landmine that SFs later found and defused: one Maoist bombing and one Security seizure)",
    ")").replace(
    "- If only one side acted, in one district, in one event, return ONE incident.",
    "- If only one side acted, in one district, in one event, return ONE incident.\n"
    "- Split only when the report clearly describes separate actions by different sides, or separate events. "
    "When in doubt, return ONE incident: most reports describe exactly one.")
assert SYSTEM_V4.count("Never list both") == 1 and "landmine" not in SYSTEM_V4 and "When in doubt" in SYSTEM_V4
if args.prompt in ("v3", "v4"):
    SYSTEM = SYSTEM_V3 if args.prompt == "v3" else SYSTEM_V4

SCHEMA = {
    "name": "incidents",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["incidents"],
        "properties": {"incidents": {"type": "array", "items": {
            "type": "object",
            "additionalProperties": False,
            "required": ["text", "perpetrator", "actions", "district"],
            "properties": {
                "text": {"type": "string"},
                "perpetrator": {"type": "string", "enum": PERPETRATORS},
                "actions": {"type": "array", "items": {"type": "string", "enum": sorted(set(ACTIONS.values()))}},
                "district": {"type": ["string", "null"]},
            },
        }}},
    },
}

if args.prompt in ("v3", "v4"):  # acting sides first, so the model reasons before it splits
    SCHEMA["schema"]["required"] = ["acting_sides", "incidents"]
    SCHEMA["schema"]["properties"] = {
        "acting_sides": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["side", "evidence", "districts"],
            "properties": {"side": {"type": "string", "enum": PERPETRATORS},
                           "evidence": {"type": "string"},
                           "districts": {"type": "array", "items": {"type": "string"}}}}},
        "incidents": SCHEMA["schema"]["properties"]["incidents"],
    }

if args.provider:  # the HF router speaks the OpenAI chat API
    token = os.environ.get("HF_TOKEN") or (Path.home() / ".cache/huggingface/token").read_text().strip()
    client = OpenAI(base_url="https://router.huggingface.co/v1", api_key=token)
    MODEL = f"{args.model}:{args.provider}"
else:
    client = OpenAI()
    MODEL = args.model


def extract_json(text):
    """The JSON object in a reply, without code fences or text around it."""
    return text[text.index("{"):text.rindex("}") + 1] if text and "{" in text else (text or "")


def follows_schema(c):
    """Check a free-written reply against SCHEMA: the labels must come from the codebook lists."""
    actions = set(ACTIONS.values())
    return isinstance(c, dict) and isinstance(c.get("incidents"), list) and all(
        isinstance(i, dict) and isinstance(i.get("text"), str) and i.get("perpetrator") in PERPETRATORS
        and isinstance(i.get("actions"), list) and set(i["actions"]) <= actions
        and (i.get("district") is None or isinstance(i["district"], str))
        for i in c["incidents"])


def call(row):
    path = OUT / "responses" / f"{row.report_id}.json"
    if path.exists():
        return json.loads(path.read_text())
    settings = {"reasoning_effort": args.reasoning} if REASONING else {"temperature": 0}
    if args.max_tokens:
        settings["max_tokens"] = args.max_tokens
    if args.schema_in_prompt:
        system = SYSTEM + ("\n\nReply with one JSON object and no other text. It must follow this JSON schema:\n"
                           + json.dumps(SCHEMA["schema"]))
    else:
        settings["response_format"] = {"type": "json_schema", "json_schema": SCHEMA}
        system = SYSTEM
    for attempt in range(8):  # shared provider pools get overloaded (429): wait and try again
        try:
            r = client.chat.completions.create(
                model=MODEL, **settings,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": f"Report:\n{row.text}"}],
            )
            break
        except (RateLimitError, InternalServerError, APIConnectionError):
            if attempt == 7:
                raise
            time.sleep(15 * (attempt + 1))
    usage = {"input": r.usage.prompt_tokens, "output": r.usage.completion_tokens}
    try:  # a reply that loops until the token cap, or is otherwise not valid JSON, is a failure:
        content = json.loads(extract_json(r.choices[0].message.content))  # zero incidents, wrong on every count
        if not follows_schema(content):
            raise TypeError("reply does not follow the schema")
        out = {"incidents": content["incidents"], "acting_sides": content.get("acting_sides"), "usage": usage}
    except (json.JSONDecodeError, KeyError, TypeError):
        tail = (r.choices[0].message.content or "")[-300:]  # how the reply ended, to see where it looped
        out = {"incidents": [], "acting_sides": None, "usage": usage, "failed": "length" if r.choices[0].finish_reason == "length" else "invalid",
               "tail": tail}
    path.write_text(json.dumps(out, indent=1))
    return out


with ThreadPoolExecutor(args.threads) as pool:
    responses = list(pool.map(call, sample.itertuples()))
sample["predicted"] = [len(r["incidents"]) for r in responses]


# --- scoring ---
def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def match_rows(rows, incidents):
    """Best one-to-one pairing of coder rows with model incidents; counts of matches."""
    best = (0, 0, 0, 0)
    for perm in itertools.permutations(range(len(incidents)), len(rows)):
        p = a = dist = allthree = 0
        for (_, row), j in zip(rows.iterrows(), perm):
            inc = incidents[j]
            ok_p = inc["perpetrator"] == row.perpetrator
            ok_a = ACTIONS.get(row.first_action) in inc["actions"]
            ok_d = bool(inc["district"]) and norm(row.district) in norm(inc["district"])
            p, a, dist, allthree = p + ok_p, a + ok_a, dist + ok_d, allthree + (ok_p and ok_a and ok_d)
        best = max(best, (allthree, p, a, dist))
    return best


quotes = [norm(inc["text"]) in norm(text) for text, r in zip(sample.text, responses) for inc in r["incidents"]]
result = {"model": args.model, "provider": args.provider or "openai", "prompt": args.prompt, "singles": args.singles, "reports": len(sample)}
for group in ("multi", "single"):
    g = sample[sample.group == group]
    result[group] = {
        "reports": len(g),
        "count_right": round(float((g.predicted == g.expected).mean()), 3),
        "too_few": int((g.predicted < g.expected).sum()),
        "too_many": int((g.predicted > g.expected).sum()),
        "none": int((g.predicted == 0).sum()),
        "crosstab_expected_by_predicted": {f"{e}": {f"{p}": int(n) for p, n in s.items()}
                                           for e, s in g.groupby("expected").predicted.value_counts().unstack(fill_value=0).iterrows()},
    }

# multi-incident reports with the right count: do the incidents match the coders' rows?
tot = [0, 0, 0, 0]
n_rows = 0
for row, r in zip(sample.itertuples(), responses):
    if row.group != "multi" or row.predicted != row.expected:
        continue
    rows = distinct[distinct.incident_summary == row.text]
    tot = [t + m for t, m in zip(tot, match_rows(rows, r["incidents"]))]
    n_rows += len(rows)
result["multi_right_count_rows"] = {
    "coder_rows": n_rows,
    "matched_perpetrator_action_district": round(tot[0] / max(n_rows, 1), 3),
    "matched_perpetrator": round(tot[1] / max(n_rows, 1), 3),
    "matched_first_action": round(tot[2] / max(n_rows, 1), 3),
    "matched_district": round(tot[3] / max(n_rows, 1), 3),
}
# what counts in practice: about 4% of SATP reports are multi-incident (397 of ~10,300),
# so leaving every report whole is right for about 96%
result["right_at_4pct_multi"] = round(0.96 * result["single"]["count_right"] + 0.04 * result["multi"]["count_right"], 3)
result["failed_replies"] = sum(1 for r in responses if r.get("failed"))
result["quotes_verbatim"] = round(sum(quotes) / max(len(quotes), 1), 3)
tokens = [sum(r.get("usage", {}).get(k, 0) for r in responses) for k in ("input", "output")]
result["tokens"] = {"input": tokens[0], "output": tokens[1]}

(OUT / "scores.json").write_text(json.dumps(result, indent=2))
sample.drop(columns="text").to_csv(OUT / "counts.csv", index=False)
print(json.dumps(result, indent=2))
