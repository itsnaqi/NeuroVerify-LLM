"""Development pipeline. Leave the original benchmark and its prompts intact."""
import argparse
import hashlib
import json
import random
import re
import time
import urllib.error
from pathlib import Path

import neuroverify as nv

PROMPT = nv.RULES + """
Write first-order SMT-LIB expressions, one per numbered input field.
Return a JSON object with the same keys and one extra label (True, False, Unknown).
Use only letters, digits and underscores in names, beginning with a letter.
Use bare names for individuals and keep the same predicate names and arities.
Only variables inside their own forall or exists may use x, y, z.
Use E only in a binder. Do not invent extra facts or reverse an implication.
Allowed operators: forall exists => and or not xor = distinct.
Use xor for an exclusive choice. Use and to combine facts in one field.
Examples of translations:
All bakers sing. (forall ((x E)) (=> (Baker x) (Sings x)))
Some bakers do not sing. (exists ((x E)) (and (Baker x) (not (Sings x))))
Everyone admires Mae. (forall ((x E)) (Admires x mae))
Input: {"p1":"Each pilot reads.","p2":"Jo is a pilot.","claim":"Jo reads."}
Output: {"p1":"(forall ((x E)) (=> (Pilot x) (Reads x)))","p2":"(Pilot jo)","claim":"(Reads jo)","label":"True"}
Translate only the following input. Keep each premise in its own field.
"""


def schema(count):
    props = {f"p{i+1}": {"type": "string"} for i in range(count)}
    props["claim"] = {"type": "string"}
    props["label"] = {"type": "string", "enum": list(nv.LABELS)}
    return {"type": "object", "properties": props, "required": list(props),
            "additionalProperties": False}


def request(prompt, output_format):
    try:
        response = nv.ollama("/api/chat", {
            "model": nv.MODEL, "format": output_format, "stream": False,
            "options": nv.OPTIONS, "messages": [{"role": "user", "content": prompt}]
        })
    except urllib.error.HTTPError as err:
        if err.code == 500 and b"token repeat limit reached" in err.read():
            return "Ollama generation failed: token repeat limit reached"
        raise
    return response["message"]["content"]


def unpack(raw, count):
    obj = nv.decode(raw)
    if set(obj) != set(schema(count)["required"]) or obj["label"] not in nv.LABELS:
        raise ValueError("Use one field per numbered premise, claim and label.")
    return dict(premises=[obj[f"p{i+1}"] for i in range(count)],
                claim=obj["claim"], label=obj["label"])


# A failed relational argument such as (Reads (jo E)) may be an individual
# written with a redundant sort. Do not rewrite binders or add quantifiers.
OPERATORS = {"forall", "exists", "and", "or", "xor", "not", "=>", "=", "distinct",
             "true", "false", "E", "x", "y", "z"}


def normalize(term):
    tokens = re.findall(r"\(|\)|[^\s()]+", nv.expression(term))
    stack = [[]]
    for token in tokens:
        if token == "(":
            stack.append([])
        elif token == ")":
            part = stack.pop()
            stack[-1].append(part)
        else:
            stack[-1].append(token)

    def render(node):
        if isinstance(node, str):
            return node
        if node and isinstance(node[0], str) and node[0] not in OPERATORS:
            for i, arg in enumerate(node[1:], 1):
                if not isinstance(arg, list) or not all(isinstance(x, str) for x in arg):
                    continue
                if len(arg) == 1 or (len(arg) == 2 and arg.count("E") == 1):
                    name = next((x for x in arg if x != "E"), "")
                    if name not in OPERATORS and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
                        node[i] = name
        return "(" + " ".join(map(render, node)) + ")"

    return render(stack[0][0])


def check(obj, count):
    raw = json.dumps(obj)
    answer, trace = nv.verify(raw, count)
    if not trace.startswith("Translation error:"):
        return answer, trace, None
    try:
        if not isinstance(obj.get("premises"), list) or len(obj["premises"]) != count:
            return answer, trace, None
        terms = obj["premises"] + [obj["claim"]]
        new = [normalize(t) for t in terms]
    except (KeyError, ValueError, TypeError):
        return answer, trace, None
    if all(re.sub(r"\s+", "", a) == re.sub(r"\s+", "", b) for a,b in zip(terms, new)):
        return answer, trace, None
    candidate = dict(obj, premises=new[:-1], claim=new[-1])
    pred, diagnostic = nv.verify(json.dumps(candidate), count)
    if pred == "Failure":
        return answer, trace, None
    return pred, diagnostic, candidate


def verify_numbered(raw, count):
    try:
        return check(unpack(raw, count), count)
    except (ValueError, KeyError, TypeError) as error:
        return "Failure", "Translation error: " + str(error)[:300], None


def hint(trace):
    match = re.search(r"unknown constant ([xyz])\b", trace)
    if match:
        var = match.group(1)
        return (f"Variable {var} is outside its binder. Each field has its own scope. "
                "Use forall for general rules, exists for some, or the named individual.")
    if "unknown constant E" in trace or "reserve E" in trace or "arguments missing" in trace:
        return "Use (Reads jo), never (Reads (jo E)), (Reads (E jo)) or (Reads (jo))."
    if "contradict" in trace:
        return "Check negation and quantifiers. All A are B uses => while Some A are B uses and."
    if "Translation error" in trace:
        return "Return all fields. Each formula must be one balanced prefix expression."
    return ("The proposed label may be wrong even if the translation is faithful. "
            "Check the English, including the claim. Preserve faithful formulas.")


def choose(first, retry):
    """Use the retry unless it failed or was never requested. No gold label."""
    return first if retry in (None, "Failure") else retry


def evaluate(problem, ask=request):
    visible = {"premises": problem["premises"], "conclusion": problem["conclusion"]}
    count = len(visible["premises"])
    inputs = {f"p{i+1}": text for i, text in enumerate(visible["premises"])}
    inputs["claim"] = visible["conclusion"]
    prompt = PROMPT + json.dumps(inputs, ensure_ascii=False)
    fmt = schema(count)
    start = time.perf_counter()
    baseline = ask(nv.BASELINE + "\nInput:\n" + json.dumps(visible, ensure_ascii=False), "json")
    try:
        cot = nv.label(nv.decode(baseline)["label"])
    except (ValueError, KeyError):
        cot = "Failure"
    baseline_time = time.perf_counter() - start
    start = time.perf_counter()
    raw = ask(prompt, fmt)
    first, trace, normalized = verify_numbered(raw, count)
    first_time = time.perf_counter() - start
    retry = retry_raw = retry_normalized = None
    remaining = ""
    if trace:
        prior = json.dumps(normalized) if normalized else raw
        prompt += ("\nPrevious translation:\n" + prior[:2400] + "\nSolver feedback:\n" +
                   trace + "\n" + hint(trace) + "\nReturn the full numbered JSON.")
        retry_raw = ask(prompt, fmt)
        retry, remaining, retry_normalized = verify_numbered(retry_raw, count)
    return dict(cot=cot, z3=first, feedback=choose(first, retry),
                cot_seconds=baseline_time, z3_seconds=first_time,
                feedback_seconds=time.perf_counter()-start if trace else first_time,
                retried=bool(trace), diagnostic=trace, remaining=remaining,
                retry_prediction=retry, fallback=(retry == "Failure" and first != "Failure"),
                baseline_raw=baseline, translation_raw=raw, retry_raw=retry_raw,
                normalized=normalized, retry_normalized=retry_normalized)


def run(limit=3, seed=42, directory="new-results", cache="data"):
    """Training split only. Development must not consume fresh validation items."""
    import z3
    rows, digest = nv.dataset("train", Path(cache))
    if not 1 <= limit <= len(rows):
        raise ValueError("Invalid pilot size")
    random.Random(seed).shuffle(rows)
    sample = rows[:limit]
    models = {m["name"]: m["digest"] for m in nv.ollama("/api/tags")["models"]}
    if nv.MODEL not in models:
        raise RuntimeError("Run ollama pull " + nv.MODEL)
    config = dict(split="train", seed=seed, examples=[s[0] for s in sample],
                  model=nv.MODEL, model_digest=models[nv.MODEL], options=nv.OPTIONS,
                  ollama=nv.ollama("/api/version")["version"], z3=z3.get_version_string(),
                  data_sha256=digest, sources={Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest()
                                              for f in (nv.__file__, __file__)})
    folder = Path(directory) / f"v2-train-{limit}-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Configuration changed. Choose a new results directory.")
    manifest.write_text(json.dumps(config, indent=2))
    records = []
    for i, (key, problem, gold) in enumerate(sample, 1):
        path = folder / (key + ".json")
        if path.exists():
            row = json.loads(path.read_text())
            if row["id"] != key or row["gold"] != gold:
                raise ValueError("Mismatched checkpoint")
        else:
            row = dict(id=key, gold=gold, **evaluate(problem))
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, indent=2))
            tmp.replace(path)
        records.append(row)
        print(i, key, *(row[m] for m in nv.METHODS), flush=True)
    nv.save_csv(folder / "metrics.csv", nv.summary(records))
    nv.save_csv(folder / "predictions.csv",
                [{k:v for k,v in row.items() if not k.endswith(("_raw","normalized"))}
                 for row in records])
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--directory", default="new-results")
    parser.add_argument("--cache", default="data")
    print(run(**vars(parser.parse_args())))
