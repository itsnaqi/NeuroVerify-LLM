"""Hand translations for a solver-only check outside the seed-42 validation sample."""
import json
from pathlib import Path

from neuroverify import dataset, verify, save_csv

CASES = {
    "validation-133": (
        ["Mammal", "Teeth", "Platypus", "Human"],
        ["(exists ((x E)) (and (Mammal x) (Teeth x)))",
         "(forall ((x E)) (=> (Platypus x) (not (Teeth x))))",
         "(forall ((x E)) (=> (Platypus x) (Mammal x)))",
         "(forall ((x E)) (=> (Human x) (Teeth x)))"],
        "(forall ((x E)) (=> (Platypus x) (and (Mammal x) (not (Teeth x)))))",
        "Platypus are mammals with no teeth."),
    "validation-122": (
        ["Affection", "Love", "Positive"],
        ["(exists ((x E)) (and (Affection x) (Love x)))",
         "(exists ((x E)) (and (Love x) (Positive x)))"],
        "(exists ((x E)) (and (Affection x) (Positive x)))",
        "Some affection is positive."),
    "validation-180": (
        ["Horse", "Hooves", "Human"],
        ["(forall ((x E)) (=> (Horse x) (Hooves x)))",
         "(forall ((x E)) (=> (Human x) (not (Hooves x))))"],
        "(exists ((x E)) (and (Human x) (Horse x)))",
        "Some humans are horses.")
}


def check(cache=Path("data")):
    rows, digest = dataset("validation", cache)
    lookup = {key: (problem, gold) for key, problem, gold in rows}
    results = []
    for key, (names, premises, claim, expected_text) in CASES.items():
        problem, gold = lookup[key]
        if problem["conclusion"].strip() != expected_text:
            raise ValueError("FOLIO rows have changed. Recheck the example IDs.")
        translation = dict(constants=[], predicates={n: 1 for n in names},
                           premises=premises, claim=claim)
        prediction, error = verify(json.dumps(translation), len(problem["premises"]))
        print(key, expected_text, prediction, error)
        results.append(dict(id=key, translation="manual", gold=gold, z3=prediction,
                            matched=prediction == gold, data_sha256=digest))
    return results


if __name__ == "__main__":
    results = check()
    save_csv(Path("solver_checks.csv"), results)
    if not all(row["matched"] for row in results):
        raise SystemExit("A solver check failed.")
