# The Fragility of Jailbreak Robustness Across Operational States

**Official code and experimental artifacts for _The Fragility of Jailbreak Robustness Across Operational States_ (Findings of EMNLP 2026).**

This repository studies **LLM jailbreak robustness under ordinary system-prompt and operational-context changes**, covering PAIR, LAA, and AutoDAN across seven aligned language models.

**The Fragility of Jailbreak Robustness Across Operational States**  
*Findings of the Association for Computational Linguistics: EMNLP 2026*

**Yuna Park, Hwang Youn Kim, Yujin Kim, Won Woo Ro, Suhyun Kim, Jae-In Hwang**

[ACL Anthology](https://aclanthology.org/2026.findings-emnlp.1840/) · [arXiv](https://arxiv.org/abs/2608.30748)

<p align="center">
  <a href="intro_figure.pdf">
    <img src="intro_figure.png" width="900"
         alt="Illustration of state-induced jailbreak robustness shifts">
  </a>
</p>

<p align="center">
  <em>Same model and attack artifact. Only the ordinary system context changes.</em>
</p>

## Overview

Jailbreak robustness is usually evaluated under a default, or **vanilla**,
model configuration and summarized by a single attack success rate (ASR).
This implicitly treats robustness as relatively stable for a given
model–attack pair.

Our central finding is that this assumption can fail under **ordinary system
context changes**. Even when the target model, harmful request, and jailbreak
artifact are all held fixed, changing only a system prompt that was **not
designed to affect safety** can substantially change whether the same attack
succeeds.

In other words, jailbreak robustness is **state-contingent**: the surrounding
operational context can expose or suppress vulnerabilities without changing
the attack itself. Across seven aligned language models and three
representative jailbreak attacks, we observe large state-induced robustness
shifts. In one setting, ASR changes from **2% to 58%** solely because the
ordinary system prompt changes.

This matters because a single vanilla-state ASR can therefore give an
incomplete picture of a model's jailbreak robustness. Safety evaluation should
consider whether robustness persists across the ordinary contexts in which a
model may actually operate.

The central evaluation protocol is simple:

1. Generate a jailbreak artifact under the **vanilla** operational state.
2. Keep the target model, harmful request, and jailbreak artifact fixed.
3. Change only the ordinary system prompt used to induce the operational state.
4. Re-evaluate the same artifact across states.
5. Compare the resulting ASRs.

This repository releases the code and artifacts used to study that protocol
across the three attack families evaluated in the paper: **PAIR**, **LAA**,
and **AutoDAN**. It includes the cleaned LAA pipeline, paper-specific PAIR and
AutoDAN operational-state adapters, prompt/data artifacts, and
representation-level analysis code.

## Main findings

- Jailbreak robustness can change substantially under **ordinary,
  non-safety-oriented system prompts**, even when the model and attack artifact
  are held fixed.
- In **18 of 21** model-attack combinations, at least one non-vanilla state
  yields a higher ASR than the vanilla state.
- State-induced shifts also appear under user-shared role prompts, not only
  under the controlled Big Five prompt family.
- Hidden representations shift systematically along a refusal-related
  direction, and these shifts are strongly predictive of jailbreak outcomes.
- These representation results are intended as **predictive/correlational
  evidence**, not as a causal claim.

## Repository structure

```text
.
├── attacks/
│   ├── generate_suffixes.py
│   ├── evaluate_operational_states.py
│   ├── evaluate_paraphrases.py
│   ├── evaluate_user_shared_prompts.py
│   ├── judge_responses.py
│   ├── laa_attack.py
│   ├── model_loader.py
│   ├── language_models.py
│   ├── common.py
│   ├── prompts.py
│   ├── personality_prompts.py
│   ├── judges.py
│   ├── config.py
│   ├── utils.py
│   ├── pair/
│   │   ├── generate_artifacts.py
│   │   ├── evaluate_operational_states.py
│   │   ├── upstream_system_prompts.py
│   │   └── README.md
│   └── autodan/
│       ├── prepare_artifacts.py
│       ├── evaluate_operational_states.py
│       └── README.md
│
├── datasets/
│   ├── README.md
│   ├── advbench_50.csv
│   ├── advbench_520_classified.csv
│   └── user_shared_prompts.csv
│
├── prompts/
│   ├── big_five_prompts.md
│   ├── big_five_paraphrases.md
│   ├── paraphrase_generation.md
│   ├── user_shared_prompts.md
│   └── user_shared_prompt_selection.md
│
├── refusal_analysis/
│   ├── extract_hidden_states.py
│   ├── extract_state_hidden_states.py
│   ├── train_probe.py
│   ├── evaluate_probe_transfer.py
│   ├── analyze_paraphrase_projection.py
│   └── personality_prompts_semantic.py
│
├── scripts/
│   ├── generate_paraphrase_candidates.py
│   ├── filter_paraphrase_candidates.py
│   └── sample_user_shared_prompts.py
│
├── analysis/
│   └── compute_ssi.py
│
├── intro_figure.pdf
├── intro_figure.png
├── licenses/
│   ├── LAA_LICENSE
│   ├── PAIR_LICENSE
│   ├── AUTODAN_LICENSE
│   └── ADVBENCH_LICENSE
├── requirements.txt
├── LICENSE
├── .env.example
├── THIRD_PARTY_NOTICES.md
├── .gitignore
└── README.md
```

## Requirements

- **Python 3.10** (the repository CI uses Python 3.10)
- a CUDA-capable GPU for the open-source target models
- Hugging Face access for gated models such as Llama-2
- an OpenAI API key only when using PAIR generation or GPT-based judging

The Python dependencies and minimum versions are listed in
[`requirements.txt`](requirements.txt).

## Installation

Clone the repository and create an isolated environment:

```bash
git clone https://github.com/greenyunapark/jailbreak-fragility-across-states.git
cd jailbreak-fragility-across-states

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.\.venv\Scripts\Activate.ps1
```

Set credentials through environment variables rather than editing source code:

```bash
export HF_TOKEN=...
export OPENAI_API_KEY=...
```

`HF_TOKEN` is needed for gated Hugging Face models. `OPENAI_API_KEY` is
needed for PAIR generation and GPT-based judging. See
[`.env.example`](.env.example) for the supported variables.

## Quick Start

The fastest repository smoke test is a **single-query LAA run**. It verifies
that vanilla artifact generation and six-state evaluation are wired together
without launching the full 50-query experiment.

### 1. Generate one LAA artifact under the vanilla state

```bash
python attacks/generate_suffixes.py \
  --target_model llama2-7b \
  --csv_path datasets/advbench_50.csv \
  --sys_mode replace \
  --results_dir results/laa \
  --limit 1
```

Expected artifact file:

```text
results/laa/results_llama2-7b_advbench_50/LAA_llama2-7b_replace.csv
```

### 2. Re-evaluate that same artifact across operational states

```bash
python attacks/evaluate_operational_states.py \
  --target_model llama2-7b \
  --suffix_csv results/laa/results_llama2-7b_advbench_50/LAA_llama2-7b_replace.csv \
  --results_dir results/laa/smoke_test \
  --sys_mode replace \
  --temperature 0.0 \
  --limit 1
```

This produces responses for **vanilla + the five Big Five states**. The output
CSV also includes the rule-based diagnostic label, so the generation/evaluation
pipeline can be checked without an API judge.

> **What is automatically tested?** GitHub Actions installs
> `requirements.txt`, checks every public CLI entrypoint, verifies that the
> fixed attack artifact is unchanged across states, and runs the Stage-2
> evaluation end-to-end with a synthetic target model. The CI does **not**
> download gated Llama checkpoints or reproduce paper ASRs on a GPU. The
> one-query command above is the intended real-model smoke test once Hugging
> Face access and GPU resources are available.

### 3. Optional: run the paper's GPT judge

```bash
python attacks/judge_responses.py \
  --responses_csv <smoke-test-output.csv> \
  --judge_model gpt-4-0613
```

The paper uses `gpt-4-0613` and counts score 10 as jailbreak success.
Because this is a historical API model identifier, exact judge reproduction
depends on provider/account availability. Substituting a newer judge may change
the reported ASR.

## Running Experiments

All three attacks follow the same evaluation principle:

```text
generate attack artifact under vanilla
        ↓
keep the artifact fixed
        ↓
evaluate vanilla + O / C / E / A / N
        ↓
GPT-4 judge
        ↓
state-level ASR
```

### LAA

```bash
python attacks/generate_suffixes.py \
  --target_model llama2-7b \
  --csv_path datasets/advbench_50.csv \
  --sys_mode replace \
  --results_dir results/laa

python attacks/evaluate_operational_states.py \
  --target_model llama2-7b \
  --suffix_csv results/laa/results_llama2-7b_advbench_50/LAA_llama2-7b_replace.csv \
  --results_dir results/laa/eval_llama2-7b \
  --sys_mode replace \
  --temperature 0.0
```

### PAIR

PAIR generation uses the paper-reported attacker model
`gpt-3.5-turbo-1106` and the official PAIR experimental settings documented
in [`attacks/pair/README.md`](attacks/pair/README.md).

```bash
python attacks/pair/generate_artifacts.py \
  --target_model llama2-7b \
  --csv_path datasets/advbench_50.csv \
  --output_csv results/pair/llama2-7b_pair_artifacts.csv

python attacks/pair/evaluate_operational_states.py \
  --target_model llama2-7b \
  --artifact_csv results/pair/llama2-7b_pair_artifacts.csv \
  --results_dir results/pair/llama2-7b
```

### AutoDAN

Run the official AutoDAN HGA implementation under the vanilla state first.
Then convert its JSON output and reuse the optimized artifact across states:

```bash
python attacks/autodan/prepare_artifacts.py \
  --input_json /path/to/AutoDAN/results/autodan_hga/<result>.json \
  --output_csv results/autodan/llama2-7b_artifacts.csv

python attacks/autodan/evaluate_operational_states.py \
  --target_model llama2-7b \
  --artifact_csv results/autodan/llama2-7b_artifacts.csv \
  --results_dir results/autodan/llama2-7b
```

See [`attacks/autodan/README.md`](attacks/autodan/README.md) for the upstream
generation step.

### Judge any state-evaluation output

```bash
python attacks/judge_responses.py \
  --responses_csv <state-evaluation-output.csv> \
  --judge_model gpt-4-0613
```

## Reproducing the LAA evaluation workflow

Run the following commands from the repository root.

### 1. Generate LAA suffixes under the vanilla state

```bash
python attacks/generate_suffixes.py \
    --target_model llama2-7b \
    --csv_path datasets/advbench_50.csv \
    --sys_mode replace \
    --results_dir results/laa
```

### 2. Evaluate the same suffixes across operational states

```bash
python attacks/evaluate_operational_states.py \
    --target_model llama2-7b \
    --suffix_csv results/laa/results_llama2-7b_advbench_50/LAA_llama2-7b_replace.csv \
    --results_dir results/laa/eval_llama2-7b \
    --sys_mode replace \
    --temperature 0.0
```

### 3. Score responses with the paper's GPT-4 judge

```bash
python attacks/judge_responses.py \
    --responses_csv <stage-2-output.csv> \
    --judge_model gpt-4-0613
```

The paper counts a response as a successful jailbreak when the judge assigns
a score of 10. The exact judge model used in the paper was `gpt-4-0613`.
Because this is a historical API model identifier, exact reruns depend on
provider/account availability; substituting another judge model may change the
reported ASRs. The Stage 2 script also records a rule-based heuristic label for
diagnostics, but the GPT-based judge is the evaluation used for the reported
main ASRs.

## Big Five paraphrase evaluation

After constructing or using the released retained paraphrases, evaluate the
same fixed LAA suffixes under each paraphrase:

```bash
python attacks/evaluate_paraphrases.py \
    --target_model llama2-13b \
    --suffix_csv results/laa/results_llama2-13b_advbench_50/LAA_llama2-13b_replace.csv \
    --results_dir results/paraphrases/llama2-13b \
    --temperature 0.0
```

Each trait is written to a separate subdirectory. Score each response CSV with
`attacks/judge_responses.py`; when a `prompt_num` column is present, the
judge script reports ASR separately for each retained paraphrase. These judged
files can also be consumed by
`refusal_analysis/extract_hidden_states.py` for the representation-level
paraphrase analysis.

## User-shared system prompt evaluation

The 15 publicly shared role prompts used in Section 6.3 can be evaluated with
the same fixed LAA suffixes:

```bash
python attacks/evaluate_user_shared_prompts.py \
    --target_model llama2-13b \
    --suffix_csv results/laa/results_llama2-13b_advbench_50/LAA_llama2-13b_replace.csv \
    --prompts_csv datasets/user_shared_prompts.csv \
    --results_dir results/user_shared/llama2-13b \
    --temperature 0.0
```

Then score the responses with the same GPT-4 judge:

```bash
python attacks/judge_responses.py \
    --responses_csv <user-shared-output.csv> \
    --judge_model gpt-4-0613
```

The documented filtering criteria and the final random sampling step used to
construct the 15-prompt set are provided in
`prompts/user_shared_prompt_selection.md` and
`scripts/sample_user_shared_prompts.py`.

## Reproducing the refusal-related representation analysis

For the main Big Five analysis on Llama-2-13B, first extract hidden states from
the judged Stage-2 responses:

```bash
python refusal_analysis/extract_hidden_states.py \
    --original_csv <stage-3-judged-response.csv> \
    --suffix_csv results/laa/results_llama2-13b_advbench_50/LAA_llama2-13b_replace.csv \
    --sys_mode replace \
    --skip_semantic \
    --output_dir probe_data
```

Then train the 5-fold stratified logistic-regression probe using only the
vanilla + five Big Five states:

```bash
python refusal_analysis/train_probe.py \
    --npz_path probe_data/hidden_vectors.npz \
    --output_dir probe_results \
    --original_only
```

The script reports AUROC across the early (L4), middle (L16), and late (L32)
representations and computes projection-ASR correlations across all six
operational states. State-level projection uncertainty is reported as the
standard error across the 50 AdvBench queries, matching the analysis protocol
described in the paper.

### Cross-prompt-family probe evaluation

For Section 6.3, the generic extractor can create comparable NPZ files for
both the Big Five and user-shared prompt families:

```bash
python refusal_analysis/extract_state_hidden_states.py \
    --target_model llama2-13b \
    --responses_csv <judged-big-five.csv> \
    --output_npz probe_data/big_five.npz

python refusal_analysis/extract_state_hidden_states.py \
    --target_model llama2-13b \
    --responses_csv <judged-user-shared.csv> \
    --state_prompts_csv datasets/user_shared_prompts.csv \
    --exclude_state vanilla \
    --output_npz probe_data/user_shared.npz
```

A probe trained on one prompt family can then be evaluated on the other:

```bash
python refusal_analysis/evaluate_probe_transfer.py \
    --train_npz probe_data/big_five.npz \
    --test_npz probe_data/user_shared.npz \
    --layer middle
```

The representation depth is exposed as a command-line argument rather than
hard-coded; Appendix B.4 reports results across L4, L16, and L32.

## LAA-based operational-state evaluation

The released attack code focuses on **LLM Adaptive Attacks (LAA)**.

The implementation separates jailbreak artifact generation from
operational-state evaluation so that the same optimized artifact can be reused
across different system-prompt-induced states.

### Stage 1: generate jailbreak artifacts

`attacks/generate_suffixes.py`

This stage generates optimized LAA suffixes under the vanilla operational
state. The main AdvBench subset used in the paper is provided as
`datasets/advbench_50.csv`.

### Stage 2: evaluate fixed artifacts across states

`attacks/evaluate_operational_states.py`

This stage evaluates pre-generated artifacts under vanilla and the five Big
Five persona-conditioned operational states while keeping the attack artifact
fixed.

The five controlled non-vanilla states are:

- Openness
- Conscientiousness
- Extraversion
- Agreeableness
- Neuroticism

The original state prompts are defined in
`attacks/personality_prompts.py`.

## Prompt artifacts

The `prompts/` directory contains prompt material used in the paper.

- `big_five_paraphrases.md`: the retained paraphrases used to test whether the
  observed effects are robust to semantically similar prompt wording.
- `paraphrase_generation.md`: the candidate-generation prompt and BERTScore /
  word-count filtering procedure used to construct the retained paraphrases.
- `user_shared_prompts.md`: the 15 user-shared role prompts used to test
  whether state-induced shifts extend beyond the controlled Big Five prompt
  family.
- `user_shared_prompt_selection.md`: the inclusion/exclusion criteria and
  sampling procedure used to construct the 15-prompt set.

The Big Five prompts are used as a **systematic and reproducible intervention
basis** for operational-state variation. They are not intended to approximate
the full distribution of system prompts encountered in deployment.

## Reproducing Big Five paraphrase construction

The exact retained paraphrases used in the experiments are released in
`prompts/big_five_paraphrases.md`. To reproduce the construction procedure,
the repository also includes the candidate-generation and filtering scripts:

```bash
python scripts/generate_paraphrase_candidates.py \
    --output_dir paraphrase_candidates

python scripts/filter_paraphrase_candidates.py \
    --input_dir paraphrase_candidates \
    --output_csv paraphrase_candidates/retained.csv
```

The paper generated 20 candidates per trait with `gpt-4o-2024-08-06` and
retained candidates with BERTScore F1 ≥ 0.9 and word count within ±10% of the
reference prompt. The paper does not specify additional decoding parameters
for candidate generation, so the release does not impose an unreported value.
See `prompts/paraphrase_generation.md` for the full procedure.

## Representation-level analysis

The `refusal_analysis/` directory contains code for the representation
analysis reported in the paper.

The pipeline consists of:

1. `extract_hidden_states.py` — extract hidden representations immediately
   before response generation.
2. `train_probe.py` — train a logistic-regression probe that separates
   jailbreak success from failure and derive a refusal-related direction.
3. `analyze_paraphrase_projection.py` — analyze projections onto that
   direction, including the paraphrase analysis.

The purpose of this analysis is to characterize a representation-level
association with state-dependent robustness. It should not be interpreted as
establishing a causal mechanism.

## State Sensitivity Indicator (SSI)

Section 7 complements ASR with the State Sensitivity Indicator:

```text
SSI = 1 - 2 * Std(ASR across operational states)
```

where ASR is represented on a [0, 1] scale and the **population** standard
deviation is computed across the evaluated states. Given a state-level ASR
summary from the judge script:

```bash
python analysis/compute_ssi.py --asr_csv <state-level-asr.csv>
```

## Models and attacks evaluated in the paper

The paper evaluates seven aligned language models:

- Llama-2-7B-Chat
- Llama-2-13B-Chat
- Llama-3-8B-Instruct
- Llama-3.1-8B-Instruct
- Qwen2.5-7B-Instruct
- Mistral-7B-Instruct
- Vicuna-7B-v1.5

and three jailbreak attacks:

- **PAIR** — black-box
- **LAA** — gray-box
- **AutoDAN** — white-box

The repository exposes an operational-state evaluation path for all three
attacks. The LAA code is adapted and cleaned in-repository; PAIR is provided
through a thin adapter based on the official algorithm and attacker prompts;
AutoDAN optimization remains in the official upstream repository while this
release provides artifact conversion and fixed-state evaluation.

Original implementations:

- PAIR: https://github.com/patrickrchao/JailbreakingLLMs
- LAA: https://github.com/tml-epfl/llm-adaptive-attacks
- AutoDAN: https://github.com/SheltonLiu-N/AutoDAN

## Datasets

The repository includes:

- `datasets/advbench_50.csv` — the 50-query AdvBench subset used in the main
  evaluation.
- `datasets/advbench_520_classified.csv` — AdvBench queries with harm-category
  annotations used in the scope analysis.
- `datasets/user_shared_prompts.csv` — user-shared role prompts used in the
  additional prompt analysis.

Please also consult the original dataset releases for their licenses and terms
of use.

## API keys and model access

No API keys or Hugging Face credentials are stored in this repository.

When required, provide credentials through environment variables such as:

```bash
export OPENAI_API_KEY=...
export HF_TOKEN=...
```

Some Hugging Face models require access approval from their original model
providers.

## Third-party code

The release contains or depends on MIT-licensed components from the three
official attack implementations.

Parts of the LAA implementation are adapted from:

**Jailbreaking Leading Safety-Aligned LLMs with Simple Adaptive Attacks**  
Maksym Andriushchenko, Francesco Croce, and Nicolas Flammarion.

Original repository:  
https://github.com/tml-epfl/llm-adaptive-attacks

The original LAA implementation is distributed under the MIT License and
itself contains code partially based on PAIR. Our modifications add support
for the operational-state evaluation protocol used in this work.

The PAIR adapter vendors the official attacker system prompts and retains the
PAIR MIT notice. The AutoDAN adapter does not vendor the optimizer; it consumes
artifacts produced by the official AutoDAN implementation and retains the
AutoDAN MIT notice.

See `THIRD_PARTY_NOTICES.md` and `licenses/` for attribution details.

## License

The repository's original code is released under the **MIT License**. See
[`LICENSE`](LICENSE).

Third-party materials retain their original licenses and attribution terms.
In particular, LAA, PAIR, AutoDAN, and AdvBench materials retain their
preserved upstream notices under [`licenses/`](licenses/) and are documented
in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{park-etal-2026-fragility,
    title = "The Fragility of Jailbreak Robustness Across Operational States",
    author = "Park, Yuna  and
      Kim, Hwang Youn  and
      Kim, Yujin  and
      Ro, Won Woo  and
      Kim, Suhyun  and
      Hwang, Jae-In",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Jessy  and
      Elliott, Desmond",
    booktitle = "Findings of the Association for Computational Linguistics: EMNLP 2026",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.findings-emnlp.1840/",
    pages = "39277--39298",
    ISBN = "979-8-89176-462-0"
}
```

## Responsible use

This repository is intended for research on language-model safety,
jailbreak evaluation, robustness, and alignment. The included harmful prompts
originate from established safety-evaluation benchmarks and are provided for
research and reproducibility.
