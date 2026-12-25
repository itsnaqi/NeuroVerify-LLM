# Where the verifier lost answers

**Research question** — Can a solver check improve the answers of the same language model on FOLIO? The first experiment shows that translation is a major bottleneck. After feedback, the solver returned a label on just 18 of 50 examples. Nine of these labels matched FOLIO.

## Reproducing the analysis

From the repository root, install `requirements.txt` and run `python audit.py`. The script checks the original code and dataset hashes, sample order and labels, then runs Z3 on the 50 saved first translations and all 46 retries. It requires no new model calls. The first run needs network access to cache the FOLIO validation file. Use `--cache PATH` to point to a directory containing `folio-validation.jsonl` and `--dest PATH` for a different output folder.

- [Original run](../results/validation-50-42/metrics.csv) and [configuration](../results/validation-50-42/config.json)
- [All 50 cases](cases.csv), [outcome counts](outcomes.csv) and [method comparison](comparison.csv)

## Original experiment

| Method | Correct | Wrong label | No label | Accuracy |
|---|---:|---:|---:|---:|
| Chain-of-thought | 26 | 24 | 0 | 52% |
| Z3 first attempt | 6 | 9 | 35 | 12% |
| Z3 after feedback | 9 | 9 | 32 | 18% |

All denominators include failures. **Unknown** is a legitimate answer when both the claim and its negation are compatible with the premises. **Failure** means the verifier could not return a label.

Of the 35 initial failures, 4 became correct and 31 remained failures. Of the 15 initially usable answers, 14 kept the same label and 1 correct answer became a failure. The two methods sometimes succeeded on different items. Chain-of-thought alone was correct on 23, feedback alone on 6, both on 3 and neither on 18. The experiment provides no rule for knowing in advance which one to trust.

### Primary cause of the 32 final failures

| First diagnostic category | Cases | What happened |
|---|---:|---|
| Unbound variable | 8 | A variable was used outside its quantifier. |
| Premise count | 6 | The number of formulas differed from the input. |
| Inconsistent premises | 4 | No world satisfied all translated premises. |
| Entity sort | 4 | The model used the sort E as a value or a relation. |
| Invalid characters | 3 | The expression contained unsupported notation. |
| Missing arguments | 2 | A symbol was applied with no argument. |
| Parentheses | 2 | The parser could not isolate one balanced expression. |
| Generation aborted | 2 | Ollama hit the repetition limit. |
| Sort mismatch | 1 | The formula compared incompatible types. |

Each case gets one category from the first reported error. A formula may have further errors. The two generation aborts were originally grouped with translation errors. These counts cannot detect every mistranslation that compiled.

## Reading a trace

In [case 46](../results/validation-50-42/validation-46.json), the model translated “All cats are mammals” as

```lisp
(forall ((x E)) (and (Cat x) (Mammal x)))
```

This makes every entity a cat and a mammal. It clashes with the existence of a pet that is not a mammal. The intended conditional is

```lisp
(forall ((x E)) (=> (Cat x) (Mammal x)))
```

A non-mammal pet rules out that particular pet being a cat. It tells us nothing about another pet. The claim that no pets are cats is therefore **Unknown**. A useful check is to construct two worlds. One contains only a non-mammal pet. The other contains that pet and a pet cat. Both satisfy the English premises, but the claim changes truth value.

In [case 194](../results/validation-50-42/validation-194.json), the translation allowed an event to be both happy and sad. The FOLIO annotation uses exclusive disjunction. Both solver checks ran, yet the resulting label was wrong. A successful parse does not establish fidelity to the text.

## Exploratory replay on the same saved outputs

| Rule applied after generation | Correct | Wrong label | No label | Accuracy |
|---|---:|---:|---:|---:|
| Original last attempt | 9 | 9 | 32 | 18% |
| Keep the first label if the retry fails | 10 | 9 | 31 | 20% |
| Also normalize malformed individual names | 12 | 10 | 28 | 24% |

The fallback recovered [case 14](../results/validation-50-42/validation-14.json). Its first label happened to be right even though the formula lost the identity of the game in the question. After a translation error, the second rule tries removing wrappers like `(jo)`, `(jo E)` and `(E jo)` in relation arguments. It accepts the change only when a full recheck returns a label. It never invents a quantifier. This heuristic recovered [65](../results/validation-50-42/validation-65.json) and [166](../results/validation-50-42/validation-166.json), and produced an incorrect label for [85](../results/validation-50-42/validation-85.json). It can misinterpret intended functions.

**Interpretation** — This is a retrospective analysis. The rules were developed after reviewing the same sample. All original retries are reused even when a live system would ask a different follow-up. The 24% figure measures those fixed outputs only. Treat these 50 examples as development data for future changes.

## Revised translation experiment

[The v2 runner](../pipeline_v2.py) requests a separate required JSON field for each premise, a claim and a proposed label using [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs). It supplies targeted hints for errors, keeps the one-retry limit and logs the raw generations, normalized candidates and fallback decisions. Only the English inputs are supplied as problem data. Chain-of-thought retains its original prompt and model settings.

Use `python pipeline_v2.py --limit 3` with Ollama running and `llama3:8b` downloaded, or open the [training notebook](https://colab.research.google.com/github/itsnaqi/NeuroVerify-LLM/blob/main/NeuroVerify-v2-Pilot.ipynb). The original validation notebook is unchanged.

For a fresh comparison, freeze the prompts and rules first. Exclude reviewed examples and any rows sharing their premises, including the three solver checks. Evaluate both versions and chain-of-thought on the same remaining examples. Report coverage and accuracy together, count failed attempts as incorrect, and manually inspect successful translations.

### Fresh Colab pilot on the training split

The v2 notebook ran on a Colab T4 using the same three training IDs, model digest, FOLIO hash, generation settings and solver version as the original pilot. The [configuration](../results/v2-train-3-42/config.json) identifies the exact source files. The comparison below uses the [original training run](../results/train-3-42/metrics.csv) and the [new training run](../results/v2-train-3-42/metrics.csv).

| Method | Original correct | Revised correct | Revised failures |
|---|---:|---:|---:|
| Chain-of-thought | 0/3 | 0/3 | 0 |
| First Z3 pass | 2/3 | 1/3 | 1 |
| Z3 with feedback | 2/3 | 1/3 | 1 |

All five new symbolic responses supplied the requested fields. The number of final failures stayed at one, while the number of correct answers fell by one. Three questions are enough to exercise the code but too few to estimate an accuracy change reliably.

- [train-583](../results/v2-train-3-42/train-583.json) moved from failure to an incorrect Unknown. The formulas treat being produced before 2020 and after 2020 as independent predicates, with no relation between them.
- [train-794](../results/v2-train-3-42/train-794.json) stayed correct. Feedback changed the model's proposed label to Unknown while the solver's label remained Unknown.
- [train-445](../results/v2-train-3-42/train-445.json) moved from correct to failure. The retry fixed capitalization of a logical operator but still used the type name E as an individual in the third premise.

The next change to test is a formula format where Python supplies the type and checks variable scope for each premise. Measure the effect on development examples before any further validation. The first baseline request took 42.91 seconds, so the pilot timing should not be used for a speed comparison.

The six pilot files were recovered from the notebook's printed results after the browser download failed. Each file's SHA-256 digest matched the one computed inside Colab.
