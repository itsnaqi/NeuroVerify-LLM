"""Compare Llama 3 reasoning with one-pass and feedback-assisted Z3 on FOLIO."""
import argparse
import base64
import csv
import hashlib
import json
import random
import re
import statistics
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

MODEL = "llama3:8b"
HOST = "http://127.0.0.1:11434"
SOURCE = "https://raw.githubusercontent.com/Yale-LILY/FOLIO/main/data/v0.0/"
LABELS = ("True", "False", "Unknown")
METHODS = ("cot", "z3", "feedback")
OPTIONS = {"temperature": 0, "seed": 42, "num_predict": 768, "num_ctx": 4096}
RULES = """Use only the stated premises. True means entailed, False means
contradicted, Unknown means either is possible. Do not assume the converse,
the existence of members of a class, or facts from the real world."""
BASELINE = RULES + """
Reason step by step in at most 60 words. Return a JSON object with a short explanation in
"reasoning" and your final answer in "label" (True, False or Unknown as a string)."""
TRANSLATE = RULES + """
Translate the English into first-order SMT-LIB. Return only a JSON object.
Use one domain E for entities. Python will declare symbols for you. Keep the same
symbols throughout. Output one Boolean expression per premise, in order,
and a separate claim. No assert, declarations or commands. Allowed operators
are forall, exists, =>, and, or, not, xor, = and distinct. Use xor for
exclusive disjunction. Bind each quantified variable with sort E. Use
alphanumeric identifiers beginning with a letter. Include your own label.
Example: Every swimmer trains. Lee swims. Claim: Lee trains.
{"premises":["(forall ((x E)) (=> (Swims x) (Trains x)))","(Swims lee)"],
"claim":"(Trains lee)","label":"True"}
Example: Some birds swim. No swimmers are dry. Claim: Every bird is dry.
{"premises":["(exists ((x E)) (and (Bird x) (Swims x)))",
"(forall ((x E)) (=> (Swims x) (not (Dry x))))"],
"claim":"(forall ((x E)) (=> (Bird x) (Dry x)))","label":"False"}
Return only premises, claim and label. Use short names. An individual is
a bare name such as lee. Bind x, y and z wherever used."""


def label(value):
    name = str(value).strip().capitalize()
    if name == "Uncertain":
        return "Unknown"
    if name not in LABELS:
        raise ValueError("Expected True, False or Unknown")
    return name


def dataset(split, cache):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / ("folio-" + split + ".jsonl")
    if not path.exists():
        try:
            with urllib.request.urlopen(SOURCE + path.name, timeout=60) as response:
                content = response.read()
        except urllib.error.URLError:
            api = "https://api.github.com/repos/Yale-LILY/FOLIO/contents/data/v0.0/"
            with urllib.request.urlopen(api + path.name, timeout=60) as response:
                content = base64.b64decode(json.load(response)["content"])
    else:
        content = path.read_bytes()
    rows = []
    for number, line in enumerate(content.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        premises = item["premises"]
        if isinstance(premises, str):
            premises = premises.splitlines()
        premises = [p for p in premises if not isinstance(p, str) or p.strip()]
        if not premises or not all(isinstance(p, str) and p.strip() for p in premises):
            raise ValueError(f"Invalid premises on line {number}")
        # Some versions have no example_id. Line IDs are tied to the file hash.
        problem = {"premises": premises, "conclusion": item["conclusion"]}
        rows.append((f"{split}-{number}", problem, label(item["label"])))
    if not rows:
        raise ValueError("Empty dataset")
    if not path.exists():
        path.write_bytes(content)
    return rows, hashlib.sha256(content).hexdigest()


def ollama(endpoint, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(HOST + endpoint, data=body,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def generate(prompt):
    response = ollama("/api/chat", {
        "model": MODEL, "format": "json", "stream": False, "options": OPTIONS,
        "messages": [{"role": "user", "content": prompt}]
    })
    return response["message"]["content"]


def decode(raw):
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    return obj


def expression(value):
    # Only a single expression can enter the SMT parser. No commands or comments.
    if not isinstance(value, str) or not re.fullmatch(r"[\sA-Za-z0-9_()=>]+", value):
        raise ValueError(f"Invalid SMT expression: {str(value)[:120]}")
    value = value.strip()
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", value):
        return value
    depth = 0
    for i, char in enumerate(value):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        if depth > 64 or depth < 0 or (depth == 0 and i < len(value) - 1):
            raise ValueError(f"Expected one balanced expression: {value[:120]}")
    if depth or not value.startswith("("):
        raise ValueError(f"Unbalanced expression: {value[:120]}")
    return value


def infer_symbols(terms):
    """Collect simple relational signatures. Z3 checks well-formedness and sorts."""
    predicates = {}
    constants = set()
    variables = set()
    operators = {"and", "or", "xor", "not", "=>", "=", "distinct", "forall", "exists"}
    for term in terms:
        variables.update(re.findall(r"\(\s*(\w+)\s+E\s*\)", term))
        for head, args in re.findall(r"\(\s*([A-Za-z]\w*)\s+([^()]*)\)", term):
            if head in operators or args.strip() == "E":
                continue
            arity = len(args.split())
            if predicates.setdefault(head, arity) != arity:
                raise ValueError(f"Inconsistent arity for {head}")
        constants.update(re.findall(r"\b[A-Za-z]\w*\b", term))
    constants.difference_update(operators | variables | set(predicates) |
                                {"true", "false", "E", "x", "y", "z"})
    return sorted(constants), predicates


def formulas(obj, count):
    if not isinstance(obj["premises"], list) or len(obj["premises"]) != count:
        raise ValueError(f"Expected exactly {count} premise expressions")
    terms = [expression(term) for term in obj["premises"] + [obj["claim"]]]
    constants, predicates = infer_symbols(terms)
    if not isinstance(constants, list) or not isinstance(predicates, dict):
        raise ValueError("Supply constants as a list and predicates as an object")
    names = constants + list(predicates)
    if any(not isinstance(n, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", n)
           for n in names):
        raise ValueError("Invalid symbol name")
    if len(names) != len(set(names)) or "E" in names:
        raise ValueError("Use distinct symbols and reserve E for the entity sort")
    lines = ["(declare-sort E 0)"]
    lines.extend(f"(declare-const {name} E)" for name in constants)
    for name, arity in predicates.items():
        if type(arity) is not int or not 0 <= arity <= 10:
            raise ValueError(f"Invalid arity for {name}")
        sorts = " ".join(["E"] * arity)
        lines.append(f"(declare-fun {name} ({sorts}) Bool)")
    for term in terms:
        lines.append(f"(assert {term})")
    return "\n".join(lines)


def verify(raw, count):
    import z3
    try:
        obj = decode(raw)
        context = z3.Context()
        assertions = list(z3.parse_smt2_string(formulas(obj, count), ctx=context))
        if len(assertions) != count + 1:
            raise ValueError("Unexpected number of assertions")
    except (ValueError, TypeError, KeyError, z3.Z3Exception) as error:
        return "Failure", f"Translation error: {str(error)[:500]}"
    premises, claim = assertions[:-1], assertions[-1]

    def check(*extra):
        solver = z3.Solver(ctx=context)
        solver.set(timeout=4000, random_seed=42)
        solver.add(*premises, *extra)
        status = solver.check()
        if status == z3.sat:
            return status, str(solver.model())[:600]
        return status, solver.reason_unknown() if status == z3.unknown else ""

    base, reason = check()
    if base == z3.unsat:
        return "Failure", "The translated premises contradict each other."
    if base == z3.unknown:
        return "Failure", "Premise check unresolved: " + reason
    positive, yes = check(claim)
    negative, no = check(z3.Not(claim))
    if negative == z3.unsat:
        prediction = "True"
    elif positive == z3.unsat:
        prediction = "False"
    elif positive == negative == z3.sat:
        prediction = "Unknown"
    else:
        return "Failure", f"Unresolved checks: claim {positive}, negation {negative}"
    try:
        proposed = label(obj.get("label"))
    except ValueError:
        proposed = None
    if proposed == "True" and negative == z3.sat:
        return prediction, "Counterexample with claim false: " + no
    if proposed == "False" and positive == z3.sat:
        return prediction, "Counterexample with claim true: " + yes
    if proposed == "Unknown" and prediction != "Unknown":
        return prediction, f"Claim {positive}, negation {negative}. Check the translation."
    return prediction, ""


def evaluate(problem, ask=generate, solve=verify):
    text = "\nInput:\n" + json.dumps(problem, ensure_ascii=False)
    count = len(problem["premises"])
    start = time.perf_counter()
    baseline = ask(BASELINE + text)
    try:
        cot = label(decode(baseline)["label"])
    except (ValueError, KeyError):
        cot = "Failure"
    baseline_time = time.perf_counter() - start
    start = time.perf_counter()
    original = ask(TRANSLATE + text)
    first, diagnostic = solve(original, count)
    first_time = time.perf_counter() - start
    final, retry, remaining = first, None, ""
    if diagnostic:
        prompt = (TRANSLATE + text + "\nPrevious response:\n" + original +
                  "\nSolver feedback:\n" + diagnostic +
                  "\nCheck each formula against the original English. Preserve faithful "
                  "translations even when your label was wrong. Return the full JSON.")
        retry = ask(prompt)
        final, remaining = solve(retry, count)
    return {"cot": cot, "z3": first, "feedback": final,
            "cot_seconds": baseline_time, "z3_seconds": first_time,
            "feedback_seconds": time.perf_counter() - start if retry else first_time,
            "retried": retry is not None, "diagnostic": diagnostic,
            "remaining": remaining, "baseline_raw": baseline,
            "translation_raw": original, "retry_raw": retry}


def summary(records):
    metrics = []
    for method in METHODS:
        correct = sum(row[method] == row["gold"] for row in records)
        failures = sum(row[method] == "Failure" for row in records)
        f1 = []
        for target in LABELS:
            tp = sum(row[method] == row["gold"] == target for row in records)
            denominator = sum((row[method] == target) + (row["gold"] == target)
                              for row in records)
            f1.append(2 * tp / denominator if denominator else 0.0)
        metrics.append({"method": method, "n": len(records), "correct": correct,
                        "accuracy": correct / len(records), "failures": failures,
                        "macro_f1": statistics.mean(f1),
                        "mean_seconds": statistics.mean(r[method + "_seconds"] for r in records)})
    return metrics


def save_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def run(split="train", limit=3, seed=42, directory="results"):
    import z3
    rows, digest = dataset(split, Path("data"))
    if not 1 <= limit <= len(rows):
        raise ValueError(f"Choose between 1 and {len(rows)} examples")
    random.Random(seed).shuffle(rows)
    sample = rows[:limit]
    print("Sample labels:", dict(Counter(row[2] for row in sample)))
    installed = {m["name"]: m["digest"] for m in ollama("/api/tags")["models"]}
    if MODEL not in installed:
        raise RuntimeError("First run ollama pull " + MODEL)
    config = {"model": MODEL, "model_digest": installed[MODEL], "options": OPTIONS,
              "seed": seed, "split": split, "data_sha256": digest,
              "examples": [r[0] for r in sample], "z3": z3.get_version_string(),
              "ollama": ollama("/api/version")["version"],
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    folder = Path(directory) / f"{split}-{limit}-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Configuration changed. Choose a new results directory.")
    manifest.write_text(json.dumps(config, indent=2))
    records = []
    for index, (key, problem, gold) in enumerate(sample, 1):
        checkpoint = folder / (key + ".json")
        if checkpoint.exists():
            record = json.loads(checkpoint.read_text())
        else:
            record = {"id": key, "gold": gold, **evaluate(problem)}
            temp = checkpoint.with_suffix(".tmp")
            temp.write_text(json.dumps(record, indent=2))
            temp.replace(checkpoint)
        records.append(record)
        print(f"{index}/{limit}", key, *(record[m] for m in METHODS), flush=True)
    save_csv(folder / "predictions.csv",
             [{k: v for k, v in r.items() if not k.endswith("_raw")} for r in records])
    metrics = summary(records)
    save_csv(folder / "metrics.csv", metrics)
    for metric in metrics:
        print("{method}: {correct}/{n} ({accuracy:.1%}), failures {failures}, "
              "mean {mean_seconds:.2f}s".format(**metric))
    fixed = sum(r["z3"] != r["gold"] == r["feedback"] for r in records)
    broken = sum(r["z3"] == r["gold"] != r["feedback"] for r in records)
    print("Retries:", sum(r["retried"] for r in records), "Fixed:", fixed, "Regressions:", broken)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "validation"], default="train")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--directory", default="results")
    run(**vars(parser.parse_args()))
