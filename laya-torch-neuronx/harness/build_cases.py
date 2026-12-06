"""Build the fixed Laya validation set. Writes harness/data/cases.json.

Each case: {"id", "set", "state", "questions": {qid: question}, "label": {qid: expected} or None}.
Seed 1234; rows are sampled once and frozen in the JSON (later runs never re-sample).
"""
import json
import os
import random
import re

from datasets import load_dataset

SEED = 1234
OUT = os.path.join(os.path.dirname(__file__), "data", "cases.json")
OUT_ML = os.path.join(os.path.dirname(__file__), "data", "cases_multilingual.json")

AG = ["World", "Sports", "Business", "Sci/Tech"]
AG_Q = {"topic": {"type": "choice", "instructions": "What is the topic of this news article?",
                  "criteria": {"World": "world news, politics, international affairs",
                               "Sports": "sports, games, athletes",
                               "Business": "business, economy, companies, markets",
                               "Sci/Tech": "science and technology"}}}
EMO = ["sadness", "joy", "love", "anger", "fear", "surprise"]
EMO_Q = {"emotion": {"type": "choice", "instructions": "Which emotion does the writer express?",
                     "criteria": {e: e for e in EMO}}}
SST_Q = {"sentiment": {"type": "score", "instructions": "How positive is this movie review?",
                       "criteria": ["very negative", "negative", "neutral", "positive", "very positive"]}}

EMAIL = {"from": "user@acme.com", "subject": "Duplicate charge on invoice #4411",
         "body": "Hi, we were billed twice for March. Please refund the duplicate today or we will cancel our plan."}
EMAIL_Q = {
    "department": {"type": "choice", "instructions": "Which department should handle this request?",
                   "criteria": {"billing": "invoices, payments, refunds", "technical": "bugs, outages, system errors",
                                "sales": "pricing, new contracts", "other": "everything else"}},
    "urgency": {"type": "score", "instructions": "How urgent is this request?",
                "criteria": ["not urgent", "soon", "critical deadline or blocking issue"]},
    "churn_risk": {"type": "noul", "instructions": "Does the user threaten to cancel or leave?"},
    "refund_requested": {"type": "noul", "instructions": "Does the user explicitly request a refund?"},
}


# Optional row filter: LAYA_EXCLUDE_REGEX (or a file named by LAYA_EXCLUDE_FILE, one regex per line) drops dataset
# rows whose text matches. The patterns are supplied at run time and are never stored in this repo.
def _exclude_pattern():
    pats = []
    if os.environ.get("LAYA_EXCLUDE_REGEX"):
        pats.append(os.environ["LAYA_EXCLUDE_REGEX"])
    if os.environ.get("LAYA_EXCLUDE_FILE"):
        pats += [l.strip() for l in open(os.environ["LAYA_EXCLUDE_FILE"]) if l.strip() and not l.startswith("#")]
    return re.compile("|".join(pats), re.I) if pats else None


_EXCLUDE = _exclude_pattern()


def _clean(ds):
    """Indices of rows whose text does not match the run-time exclude pattern."""
    if _EXCLUDE is None:
        return list(range(len(ds)))
    return [i for i in range(len(ds)) if not _EXCLUDE.search(ds[i]["text"])]


def main():
    rng = random.Random(SEED)
    cases = [{"id": "email-0", "set": "card", "state": EMAIL, "questions": EMAIL_Q,
              "label": {"department": "billing", "churn_risk": True, "refund_requested": True}}]
    ag = load_dataset("fancyzhx/ag_news", split="test")
    ag_ok = _clean(ag)
    for i in rng.sample(ag_ok, 200):
        cases.append({"id": "ag-%d" % i, "set": "ag_news", "state": ag[i]["text"], "questions": AG_Q,
                      "label": {"topic": AG[ag[i]["label"]]}})
    emo = load_dataset("dair-ai/emotion", "split", split="test")
    for i in rng.sample(_clean(emo), 200):
        cases.append({"id": "emo-%d" % i, "set": "emotion", "state": emo[i]["text"], "questions": EMO_Q,
                      "label": {"emotion": EMO[emo[i]["label"]]}})
    sst = load_dataset("SetFit/sst5", split="test")
    for i in rng.sample(_clean(sst), 100):
        cases.append({"id": "sst-%d" % i, "set": "sst5", "state": sst[i]["text"], "questions": SST_Q,
                      "label": {"sentiment": int(sst[i]["label"])}})
    # long states (hit max_len 512) with all three question types + a 20-option choice: multi-question calls
    long_ids = rng.sample(ag_ok, 20)
    many = {"intent": {"type": "choice", "instructions": "Which section of the newspaper is this from?",
                       "criteria": {f"section_{j}": f"newspaper section number {j}" for j in range(20)}}}
    for j, i in enumerate(long_ids):
        text = " ".join(ag[ag_ok[(ag_ok.index(i) + t) % len(ag_ok)]]["text"] for t in range(6))
        qs = dict(AG_Q)
        qs.update(EMAIL_Q)
        if j % 2 == 0:
            qs.update(many)
        cases.append({"id": "long-%d" % i, "set": "long_multi", "state": text, "questions": qs, "label": None})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump({"seed": SEED, "cases": cases}, f, indent=1)
    print("wrote", OUT, len(cases))


def main_multilingual():
    """Multilingual set: XNLI (5 langs x 40, 3-way choice) + the card email in Hindi/Spanish + long docs to 1024 tokens."""
    rng = random.Random(SEED)
    cases = []
    xq = {"relation": {"type": "choice", "instructions": "Does the premise entail the hypothesis?",
                       "criteria": {"entailment": "the hypothesis follows from the premise",
                                    "neutral": "the hypothesis may or may not be true",
                                    "contradiction": "the hypothesis contradicts the premise"}}}
    labels = ["entailment", "neutral", "contradiction"]
    for lang in ("en", "hi", "es", "zh", "ar"):
        x = load_dataset("facebook/xnli", lang, split="test")
        x_ok = [i for i in range(len(x)) if _EXCLUDE is None or not _EXCLUDE.search(x[i]["premise"] + " " + x[i]["hypothesis"])]
        for i in rng.sample(x_ok, 40):
            st = {"premise": x[i]["premise"], "hypothesis": x[i]["hypothesis"]}
            cases.append({"id": "xnli-%s-%d" % (lang, i), "set": "xnli_" + lang, "state": st, "questions": xq,
                          "label": {"relation": labels[x[i]["label"]]}})
    for j, body in enumerate(["मुझसे मार्च में दो बार शुल्क लिया गया, कृपया डुप्लिकेट राशि वापस करें।",
                              "La aplicación se cierra cada vez que abro la configuración."]):
        cases.append({"id": "card-ml-%d" % j, "set": "card_ml", "state": {"body": body}, "questions": EMAIL_Q,
                      "label": {"department": ["billing", "technical"][j]}})
    ag = load_dataset("fancyzhx/ag_news", split="test")
    ag_ok = _clean(ag)
    for i in rng.sample(ag_ok, 10):
        text = " ".join(ag[ag_ok[(ag_ok.index(i) + t) % len(ag_ok)]]["text"] for t in range(14))
        qs = dict(AG_Q)
        qs.update(EMAIL_Q)
        cases.append({"id": "long-ml-%d" % i, "set": "long_ml", "state": text, "questions": qs, "label": None})
    with open(OUT_ML, "w") as f:
        json.dump({"seed": SEED, "cases": cases}, f, indent=1)
    print("wrote", OUT_ML, len(cases))


def main_long_sweep():
    """Root-checkpoint long-context set: 1 doc per length band so every bucket 1k/2k/4k/8k gets coverage."""
    rng = random.Random(SEED + 2)
    ag = load_dataset("fancyzhx/ag_news", split="test")
    ag_ok = _clean(ag)
    cases = []
    for k in (20, 22, 24, 26, 40, 45, 50, 55, 80, 90, 100, 110, 170, 200, 250, 300):
        i = rng.choice(ag_ok)
        text = " ".join(ag[ag_ok[(ag_ok.index(i) + t) % len(ag_ok)]]["text"] for t in range(k))
        qs = dict(AG_Q)
        qs.update(EMAIL_Q)
        cases.append({"id": "lsw-%d-%d" % (k, i), "set": "long_sweep", "state": text, "questions": qs, "label": None})
    out = os.path.join(os.path.dirname(__file__), "data", "cases_long_sweep.json")
    with open(out, "w") as f:
        json.dump({"seed": SEED + 2, "cases": cases}, f, indent=1)
    print("wrote", out, len(cases))


def main_long():
    """Long-document set for the multilingual checkpoint at max_len 8192: 6 docs of ~1.5k-8k tokens."""
    rng = random.Random(SEED + 1)
    ag = load_dataset("fancyzhx/ag_news", split="test")
    ag_ok = _clean(ag)
    cases = []
    for j, (i, k) in enumerate(zip(rng.sample(ag_ok, 6), (30, 60, 120, 180, 240, 300))):
        text = " ".join(ag[ag_ok[(ag_ok.index(i) + t) % len(ag_ok)]]["text"] for t in range(k))
        qs = dict(AG_Q)
        qs.update(EMAIL_Q)
        cases.append({"id": "long8k-%d" % j, "set": "long8k", "state": text, "questions": qs, "label": None})
    out = os.path.join(os.path.dirname(__file__), "data", "cases_long8k.json")
    with open(out, "w") as f:
        json.dump({"seed": SEED + 1, "cases": cases}, f, indent=1)
    print("wrote", out, len(cases))


if __name__ == "__main__":
    import sys
    if "--multilingual" in sys.argv:
        main_multilingual()
    elif "--long8k" in sys.argv:
        main_long()
    elif "--long-sweep" in sys.argv:
        main_long_sweep()
    else:
        main()
