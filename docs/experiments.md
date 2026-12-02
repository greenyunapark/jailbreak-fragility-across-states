# Experiment Guide

Run commands from the repository root. See the [main README](../README.md) for installation and a minimal smoke test. Historical API identifiers may no longer be available; exact numerical reproduction has not been verified.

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
python attacks/laa/generate_suffixes.py \
  --target_model llama2-7b \
  --csv_path datasets/advbench_50.csv \
  --sys_mode replace \
  --results_dir results/laa

python attacks/laa/evaluate_operational_states.py \
  --target_model llama2-7b \
  --suffix_csv results/laa/results_llama2-7b_advbench_50/LAA_llama2-7b_replace.csv \
  --results_dir results/laa/eval_llama2-7b \
  --sys_mode replace \
  --temperature 0.0
```

### PAIR

PAIR generation uses the paper-reported attacker model
`gpt-3.5-turbo-1106` and the official PAIR experimental settings documented
in [`attacks/pair/README.md`](../attacks/pair/README.md).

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

See [`attacks/autodan/README.md`](../attacks/autodan/README.md) for the upstream
generation step.

### Judge any state-evaluation output

```bash
python attacks/judge_responses.py \
  --responses_csv <state-evaluation-output.csv> \
  --judge_model gpt-4-0613
```

## Big Five paraphrase evaluation

After constructing or using the released retained paraphrases, evaluate the
same fixed LAA suffixes under each paraphrase:

```bash
python attacks/laa/evaluate_paraphrases.py \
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
python attacks/laa/evaluate_user_shared_prompts.py \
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
