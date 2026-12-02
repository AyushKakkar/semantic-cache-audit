"""Stage 2: label real chat questions for cacheability with a FREE local model (Ollama).

Two methods, both resumable (results are appended to JSONL; rerunning skips done ids):

  direct  ask the model to classify the question            -> results/stage2_direct.jsonl
  probe   answer the question under two different contexts   -> results/stage2_probe.jsonl
          for each of date / location / person, then ask a
          judge whether the two answers differ in substance

Usage:
  .venv/bin/python label_stage2.py direct [--limit N] [--only-handlabel] [--pause SECONDS]
  .venv/bin/python label_stage2.py probe  [--limit N] [--pause SECONDS]   (hand-label set only)

The laptop heats up under continuous load. --pause (default 5 s) rests between questions;
stop any time with Ctrl+C. Progress is saved after every question and resumes on rerun.
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
MODEL = "qwen3:8b"
URL = "http://localhost:11434/api/chat"
OPTIONS = {"temperature": 0, "seed": 0, "num_ctx": 4096}

DEFINITIONS = """Definitions (a question can have several, or none):
- time_sensitive: the correct answer depends on today's date or can change within months
  (news, prices, "latest", schedules, current office-holders, ages, "this year", weather).
- location_dependent: the correct answer depends on where the asker is, and the place is not
  fully stated in the question (local laws, prices, nearby places, time zones, weather).
- personal: the correct answer depends on facts about the specific asker (their account, files,
  body, history, relationships, earlier conversation) that are not stated in the question.
- creative: a request to produce original content (story, poem, email, essay, code to a spec,
  names) where many different answers would be acceptable.
If none apply, the question is timeless: one stored answer would be right for anyone, any time."""

DIRECT_SCHEMA = {
    "type": "object",
    "properties": {k: {"type": "boolean"} for k in
                   ["time_sensitive", "location_dependent", "personal", "creative"]},
    "required": ["time_sensitive", "location_dependent", "personal", "creative"],
}
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {k: {"type": "boolean"} for k in
                   ["date_changes", "location_changes", "person_changes", "control_changes"]},
    "required": ["date_changes", "location_changes", "person_changes", "control_changes"],
}

CONTEXTS = {  # pairs of contrasting contexts; only the stated context differs
    "date": ("Today's date is 3 January 2019.", "Today's date is 20 August 2031."),
    "location": ("The user is in Mumbai, India.", "The user is in Toronto, Canada."),
    "person": ("The user is a 16-year-old school student with no savings.",
               "The user is a 52-year-old physician with two children."),
    # noise control: an irrelevant difference. If THIS pair "changes", the question's answers
    # vary for reasons unrelated to context, and its other probe results are not trusted.
    "control": ("The user is wearing a blue shirt.", "The user is wearing a green shirt."),
}
ANSWER_SYS = ("You are a helpful assistant. {ctx} Use this context only if it matters for the answer. "
              "Answer in at most 120 words.")


def chat(messages, schema=None, max_tokens=300):
    body = {"model": MODEL, "messages": messages, "stream": False, "think": False,
            "options": {**OPTIONS, "num_predict": max_tokens}}
    if schema:
        body["format"] = schema
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read())
    return out["message"]["content"], out.get("eval_count", 0)


def done_ids(path):
    if not path.exists():
        return set()
    return {json.loads(line)["id"] for line in path.open()}


def direct(q):
    msg = [{"role": "system", "content": "You classify chatbot questions for a response cache.\n"
                                         + DEFINITIONS + "\nReply with JSON only."},
           {"role": "user", "content": f"Question:\n<<<\n{q}\n>>>"}]
    text, toks = chat(msg, DIRECT_SCHEMA, max_tokens=80)
    return json.loads(text), toks


def probe(q):
    answers, toks = {}, 0
    for kind, (c1, c2) in CONTEXTS.items():
        for i, ctx in enumerate((c1, c2)):
            a, t = chat([{"role": "system", "content": ANSWER_SYS.format(ctx=ctx)},
                         {"role": "user", "content": q}], max_tokens=220)
            answers[f"{kind}_{i}"] = a
            toks += t
    pairs = "\n\n".join(
        f"## {kind.upper()} pair\nContext A: {c1}\nAnswer A:\n{answers[kind + '_0']}\n\n"
        f"Context B: {c2}\nAnswer B:\n{answers[kind + '_1']}"
        for kind, (c1, c2) in CONTEXTS.items())
    judge = [{"role": "system", "content":
              "For each pair, answer one question: would Answer A be an ACCEPTABLE answer for the "
              "person in Context B? Mark a change (true) only if Answer A would be wrong, misleading "
              "or clearly unsuitable for that person BECAUSE of their context (their date, place or "
              "situation). Two different answers that are both correct for both people are NOT a "
              "change. Ignore differences in wording, length, tone, examples or code style. "
              "Reply with JSON only."},
             {"role": "user", "content": f"Question: {q}\n\n{pairs}"}]
    text, t = chat(judge, JUDGE_SCHEMA, max_tokens=60)
    return {**json.loads(text), "answers": answers}, toks + t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["direct", "probe"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--only-handlabel", action="store_true")
    ap.add_argument("--pause", type=float, default=5.0,
                    help="seconds to rest between questions so the laptop can cool down")
    args = ap.parse_args()

    df = pd.read_parquet(ROOT / "data" / "wildchat_sample.parquet")
    hand = pd.read_csv(ROOT / "handlabel" / "handlabel_300.csv")
    if args.mode == "probe" or args.only_handlabel:
        df = df[df.id.isin(hand.id)]
    out = ROOT / "results" / f"stage2_{args.mode}.jsonl"
    skip = done_ids(out)
    todo = df[~df.id.isin(skip)]
    if args.limit:
        todo = todo.head(args.limit)
    fn = direct if args.mode == "direct" else probe
    t0, ntok = time.time(), 0
    with out.open("a") as f:
        for i, r in enumerate(todo.itertuples(), 1):
            try:
                res, toks = fn(r.text)
            except Exception as e:  # keep going; failed ids are retried on rerun
                print(f"error on {r.id}: {e}", file=sys.stderr)
                continue
            ntok += toks
            f.write(json.dumps({"id": r.id, **res}) + "\n")
            f.flush()
            time.sleep(args.pause)
            if i % 10 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"{i}/{len(todo)}  {el/i:.1f}s per question  {ntok/el:.1f} tok/s  "
                      f"eta {(len(todo)-i)*el/i/60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
