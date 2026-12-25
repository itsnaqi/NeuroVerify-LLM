"""Recheck the original 50 rows and replay fixed outputs without calling Llama."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

import neuroverify as nv
import pipeline_v2 as v2

ORIGINAL = Path("results/validation-50-42")


def category(prediction, diagnostic, raw):
    """Assign one primary outcome. Only the first solver diagnostic is counted."""
    if prediction != "Failure":
        return "answered"
    if "token repeat limit reached" in raw:
        return "generation_aborted"
    if "premises contradict" in diagnostic:
        return "inconsistent"
    if not diagnostic.startswith("Translation error:"):
        return "unresolved"
    try:
        nv.decode(raw)
    except ValueError:
        return "invalid_json"
    if "Expected exactly" in diagnostic:
        return "premise_count"
    if "balanced expression" in diagnostic:
        return "parentheses"
    if "Invalid SMT expression" in diagnostic:
        return "invalid_characters"
    first = diagnostic.split("\\n")[0]
    if re.search(r"unknown constant [xyz]\b", first):
        return "unbound_variable"
    if "unknown constant E" in first or "reserve E" in first:
        return "entity_sort"
    if "arguments missing" in first:
        return "missing_arguments"
    if "Sorts " in first or "sort mismatch" in first:
        return "sort_mismatch"
    return "other_translation"


def replay(raw, count, expected):
    observed, _ = nv.verify(raw, count)
    if observed != expected:
        raise ValueError(f"Original solver result changed: {observed} vs {expected}")
    if observed != "Failure":
        return observed, False
    try:
        obj = nv.decode(raw)
    except ValueError:
        return observed, False
    pred, _, repair = v2.check(obj, count)
    return pred, repair is not None


def audit(cache, dest):
    config = json.loads((ORIGINAL / "config.json").read_text())
    rows, digest = nv.dataset("validation", cache)
    if digest != config["data_sha256"] or hashlib.sha256(Path(nv.__file__).read_bytes()).hexdigest() != config["source_sha256"]:
        raise ValueError("Data or original source differs from the archived run.")
    random.Random(config["seed"]).shuffle(rows)
    if [key for key, _, _ in rows[:50]] != config["examples"]:
        raise ValueError("Unexpected sample")
    details = []
    for key, problem, gold in rows[:50]:
        row = json.loads((ORIGINAL / (key + ".json")).read_text())
        retry = row["retry_raw"] is not None
        if (key, gold, retry, retry) != (row["id"], row["gold"], row["retried"], bool(row["diagnostic"])):
            raise ValueError("Trace mismatch for " + key)
        n = len(problem["premises"])
        first, final = row["z3"], row["feedback"]
        a, b = row["translation_raw"], row["retry_raw"]
        initial = category(first, row["diagnostic"], a)
        last = category(final, row["remaining"] if retry else row["diagnostic"], b if retry else a)
        x, fixed_x = replay(a, n, first)
        if retry:
            y, fixed_y = replay(b, n, final)
        else:
            if first != final:
                raise ValueError("Missing retry for " + key)
            y, fixed_y = None, False
        details.append(dict(id=key, gold=gold, cot=row["cot"], z3=first, feedback=final,
                            initial=initial, last=last, retried=retry,
                            fallback_only=v2.choose(first, final if retry else None),
                            normalized_first=fixed_x, normalized_retry=fixed_y,
                            replay=v2.choose(x, y)))
    methods = ("cot", "z3", "feedback", "fallback_only", "replay")
    metrics = []
    for method in methods:
        counts = Counter(r[method] for r in details)
        right = sum(r[method] == r["gold"] for r in details)
        metrics.append(dict(method=method, n=len(details), correct=right,
                            wrong=len(details)-right-counts["Failure"], failed=counts["Failure"],
                            accuracy=right/len(details)))
    first, last = (Counter(r[k] for r in details) for k in ("initial", "last"))
    outcomes = [dict(category=k, first=first[k], final=last[k]) for k in sorted(first | last)]
    dest.mkdir(exist_ok=True, parents=True)
    for name, data in [("cases",details), ("outcomes",outcomes), ("comparison",metrics)]:
        nv.save_csv(dest / (name + ".csv"), data)
    print("Replayed", len(details)+sum(r["retried"] for r in details), "saved translations.")
    for row in metrics:
        print(row)
    return details


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data"))
    parser.add_argument("--dest", type=Path, default=Path("analysis"))
    audit(**vars(parser.parse_args()))
