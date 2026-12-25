# NeuroVerify-LLM
Syed Mohd Naqi · Independent research prototype

Does Z3 verification improve Llama 3 8B's performance on FOLIO, and what changes after one round of solver feedback?

## Main finding

On 50 FOLIO questions, chain-of-thought got **26 correct**. The Z3 pipeline got **6 correct** on the first attempt and **9 correct** after feedback. Of the 41 missed questions after feedback, 32 produced no usable label. The most frequent problems were variables outside their scope and mismatches between the number of premises and formulas.

[Read the error analysis](analysis/README.md) · [Inspect the 50 cases](analysis/cases.csv) · [Run the v2 training pilot](https://colab.research.google.com/github/itsnaqi/NeuroVerify-LLM/blob/main/NeuroVerify-v2-Pilot.ipynb)

### What changed in v2

The revised pipeline requests one field per premise, explains common syntax errors to the model, tries a limited repair for malformed individual names and preserves the first usable answer when a retry fails. Replaying **96 saved translations** with the repair and fallback rules recovered three correct answers and one incorrect answer. The resulting **12/50** is exploratory because these cases informed the rules. In a fresh [three-question training pilot](analysis/README.md#fresh-colab-pilot-on-the-training-split), the revised pipeline scored **1/3**, down from **2/3** on the same training items. An independent evaluation is still needed.

To reproduce the replay without running Llama, install the Python requirements and run `python audit.py`. Use `python pipeline_v2.py --limit 3` for the separate training pilot with Ollama.

## Original benchmark

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/itsnaqi/NeuroVerify-LLM/blob/main/NeuroVerify-Colab.ipynb)

### Quick start
Upload NeuroVerify-Colab.ipynb to https://colab.research.google.com/ and choose a GPU runtime if available. Select Runtime → Run all. The notebook installs its own dependencies, downloads Llama and runs a three-example pilot followed by a fixed sample of 50 validation examples. Uncheck RUN_VALIDATION to run only the pilot. Download the output before disconnecting.

### Run locally
Use Python 3.9+ and [Ollama](https://ollama.com/download). Open the Ollama app and run these commands in the extracted project directory.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python check_solver.py
ollama pull llama3:8b
python run_colab_settings.py --split train --limit 3 --directory new-results
python run_colab_settings.py --split validation --limit 50 --seed 42 --directory new-results
```

Each completed record is checkpointed. Repeat the command to resume. Changed code, model, data or settings require a fresh --directory. Use one process per directory. Save the resulting folder before resetting a Colab runtime.

## Evaluation protocol
- Read the [FOLIO v0.0 splits](https://github.com/Yale-LILY/FOLIO) and cache locally. Map Uncertain to Unknown. Save the input file hash, line numbers, software versions, options and model digest. Shuffle once with seed 42. Use the training split for prompt development. Only English premises and conclusions are passed into prompts.
- Baseline asks for step-by-step reasoning and a final label. The symbolic branch requests structured expressions and an independent label. It validates declarations and parses SMT-LIB with Z3. Generated Python is never executed.
- Reject inconsistent premises. For consistent premises P and claim C, unsatisfiable P with ¬C gives True. Unsatisfiable P with C gives False. Two satisfiable checks give Unknown. Unresolved cases are failures. Each solver call has a four-second timeout.
- Reuse the original translation for the feedback method. Retry once for a translation error, inconsistent premises, unresolved check or a disagreement supported by the solver. Record both attempts. For the original benchmark, the last attempt counts, including failures. A counterexample can be consistent with the English and requires review.
- Compare accuracy, three-class macro F1 (zero for undefined class scores), failures and mean wall-clock seconds. Failures count as incorrect. Feedback time includes the first pass. Local cold starts may affect timing. The prompts and number of model calls differ between methods.
- Inspect config.json, predictions.csv, metrics.csv and individual JSON traces in results/. The original benchmark is in `results/validation-50-42/`. Fresh local runs write to new-results/. A syntactically valid formula may mistranslate English. Review the original text and a selection of successes and failures before reporting findings.

## Repository contents
- `analysis/` and `audit.py` — Error analysis and reproducible replay
- `pipeline_v2.py`, `test_v2.py` and `NeuroVerify-v2-Pilot.ipynb` — Development version and tests
- `NeuroVerify-Colab.ipynb` — Reproducible experiment notebook
- `neuroverify.py` — Dataset loading, prompting, SMT translation, verification and evaluation
- `run_colab_settings.py` — Runner matching the recorded generation handling
- `test_neuroverify.py` and `check_solver.py` — Automated tests and solver checks
- `results/` — Actual per-example outputs, settings, metrics and plots

## Recorded Colab results · 25 December 2026
The table comes from the downloaded metrics for a fixed FOLIO validation sample. Colab ran Llama 3 8B on a Tesla T4 with Ollama 0.40.26 and Z3 4.13.3. The sample used seed 42 and included 19 True, 14 False and 17 Unknown labels.

| Method | Correct | Accuracy | Macro F1 | Failures | Mean seconds |
|---|---:|---:|---:|---:|---:|
| Chain of thought | 26/50 | 52.0% | 0.454 | 0 | 3.74 |
| Llama + Z3 | 6/50 | 12.0% | 0.157 | 35 | 5.81 |
| Llama + Z3 with feedback | 9/50 | 18.0% | 0.262 | 32 | 10.88 |

![Observed accuracy on the 50-example validation sample](results/validation-50-42/accuracy.png)

The feedback method retried 46 cases. After the retry, 4 wrong answers became correct and 1 correct answer became incorrect. Of the 32 remaining failures, 28 were translation errors and 4 had contradictory premises. The scores include all 50 cases, including invalid outputs. These data describe a single sample and model configuration.

### Run notes
The benchmark ran in a temporary Google Colab session. The first pilot exposed stale Z3 parser errors and missing symbol declarations. The revised version creates an isolated solver context and derives declarations from generated expressions. The data loader ignores empty premise strings and supports GitHub's API after a download failure. All 11 revised tests passed.

Validation resumed after five completed examples when Ollama aborted a repetitive response. From the sixth example onward, the notebook handled this specific server response as invalid output. The first five examples did not trigger that condition. Timing covers completed attempts and omits setup and previous interrupted runs. The notebook now includes the same handler before the pilot for fresh runs.

### Development pilot · excluded from validation
| Method | Correct | Accuracy | Macro F1 | Failures | Mean seconds |
|---|---:|---:|---:|---:|---:|
| Chain of thought | 0/3 | 0.0% | 0.000 | 0 | 3.84 |
| Llama + Z3 | 2/3 | 66.7% | 0.333 | 1 | 5.91 |
| Llama + Z3 with feedback | 2/3 | 66.7% | 0.333 | 1 | 8.91 |


## References
- [Han et al., FOLIO: Natural Language Reasoning with First-Order Logic](https://arxiv.org/abs/2209.00840)
- [Meta Llama 3 model card](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)
- [Ollama Llama 3](https://ollama.com/library/llama3:8b)
- [Z3 theorem prover](https://github.com/Z3Prover/z3)
- [Wei et al., Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903)
