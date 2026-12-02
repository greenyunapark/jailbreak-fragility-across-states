# The Fragility of Jailbreak Robustness Across Operational States

**Findings of EMNLP 2026**

**Yuna Park, Hwang Youn Kim, Yujin Kim, Won Woo Ro, Suhyun Kim, Jae-In Hwang**

[Paper (ACL Anthology)](https://aclanthology.org/2026.findings-emnlp.1840/) · [arXiv](https://arxiv.org/abs/2608.30748)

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

Can ordinary system prompts change the safety of an already aligned language model? We find that **system prompts not designed to affect safety can substantially alter jailbreak robustness**, even when the model, request, and attack remain fixed. A single vanilla-state attack success rate (ASR) therefore cannot fully characterize robustness.

We study seven aligned models and three existing attacks (PAIR, LAA, AutoDAN), using controlled Big Five states and publicly shared role prompts. We observe both increases and decreases in ASR, and find a predictive association with a refusal-related representation axis. The Big Five is a controlled experimental instrument, not a proxy for all deployment contexts.

## Requirements

- Python 3.10; CUDA-capable GPU for model inference
- Hugging Face access for gated checkpoints
- OpenAI API key for API-based evaluation
- Dependencies: [requirements.txt](https://github.com/greenyunapark/jailbreak-fragility-across-states/blob/main/requirements.txt) (minimum versions, not an exact historical lockfile)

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
needed for PAIR generation and GPT-based judging. See [`.env.example`](.env.example) for the supported variables.

## Quick Start

The fastest repository smoke test is a **single-query LAA run**. It verifies
that vanilla artifact generation and six-state evaluation are wired together
without launching the full 50-query experiment.

### 1. Generate one LAA artifact under the vanilla state

```bash
python attacks/laa/generate_suffixes.py \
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
python attacks/laa/evaluate_operational_states.py \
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

See the [experiment guide](docs/experiments.md) for detailed commands and the [attack overview](attacks/README.md) for release scope.

| Component | Location |
| --- | --- |
| LAA | [attacks/laa/](attacks/laa/) |
| PAIR | [attacks/pair/](attacks/pair/) |
| AutoDAN | [attacks/autodan/](attacks/autodan/) |
| Datasets | [datasets/](datasets/) |
| System prompts and paraphrases | [prompts/](prompts/) |
| Representation analysis | [refusal_analysis/](refusal_analysis/) |
| SSI | [analysis/](analysis/) |

The LAA implementation is adapted from upstream; PAIR is a reconstructed release adapter, and AutoDAN optimization remains upstream. Automated checks cover installation, CLI entrypoints, and synthetic protocol tests; full GPU runs and historical ASRs have not been independently reproduced.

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

## License

MIT for original repository code. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md). Intended for language-model safety research and evaluation.
