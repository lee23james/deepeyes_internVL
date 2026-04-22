# Repository Guidelines

## Project Structure & Module Organization
`verl/` is the main Python package for trainers, workers, model integrations, and shared utilities. `tests/` mirrors runtime areas with focused suites such as `sanity/`, `utility/`, `model/`, `ray/`, `rollout/`, `distributed/`, and `e2e/`. Use `examples/` for runnable training and data-prep entrypoints, `scripts/` for helper utilities, `recipe/` for algorithm-specific setups, `eval/` for evaluation code, and `docs/` for Sphinx content and figures.

## Environment Setup
Prefer a dedicated `conda` environment. This repository already documents `conda create -n verl python==3.10`, and that should be the default contributor setup. Treat [`requirements.txt`](/hy-tmp/deepeyes_internVL/requirements.txt) as a reference list, not a reproducible lockfile: it includes GPU packages such as `flash-attn` and `liger-kernel`, but does not pin `torch`.

Recommended baseline:

```bash
conda create -n verl python=3.10
conda activate verl
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
pip install flash-attn --no-build-isolation
pip install -e .[test]
bash scripts/install_deepeyes.sh
```

Install optional backends only when needed, for example `pip install -e .[vllm]` or `pip install -e .[sglang]`. Current docs also pin `vllm==0.8.3` for the vLLM 0.8 path.

## Build, Test, and Development Commands
Use editable installs from the repo root. Common commands are:

```bash
pre-commit run
pytest -s -x tests/sanity
pytest -s -x tests/utility
bash tests/distributed/run_all.sh
make -C docs html
python examples/data_preprocess/gsm8k.py
```

Run the smallest relevant suite first, then escalate to GPU, distributed, or E2E tests only for touched code paths.

## Coding Style & Naming Conventions
Use 4-space indentation and keep Python lines within Ruff’s 120-character limit. Formatting and import ordering are enforced through `ruff` and `ruff-format` in `.pre-commit-config.yaml`. Follow existing naming: `snake_case` for modules/functions, `PascalCase` for classes, and descriptive shell script names such as `run_prime.sh`.

## Testing Guidelines
Write pytest files as `test_*.py` and place them in the closest matching directory under `tests/`. If you change rollout, Ray, or model-parallel code, record the exact command used, for example `torchrun --nproc_per_node=8 -m pytest tests/model/test_transformers_ulysses.py`.

## Commit & Pull Request Guidelines
Recent history uses short imperative messages and occasional scoped subjects such as `docs: add experiment goals and plan`. Keep commits concise and imperative. PRs should summarize the behavior change, list commands actually run, note hardware or backend assumptions, and link the relevant issue, recipe, or dataset path when applicable.

## Experiment Records
Record experiment planning and experiment progress separately.

Use `/hy-tmp/deepeyes_internVL/实验目标和计划/` for active goals and execution plans. Keep a stable entry file such as `实验目标和计划.md`, and add a year-scoped snapshot such as `实验目标和计划_2026.md` when the direction materially changes. Goal documents must state:
- the current stage objective
- what is already proven vs. what is not yet proven
- explicit deadlines using absolute dates like `2026-05-01`
- concrete deliverables and success criteria
- what is out of scope for the current phase

Use `/hy-tmp/deepeyes_internVL/实验进度/` for factual progress logs. Name files `实验进度_YYYYMMDD_HHMMSS.md`. Progress records must only contain verified facts from completed work, including:
- environment and hardware used
- model, dataset, and key config path
- commands or scripts actually run
- log path and key metrics
- current blocker, boundary, and next action

Do not mix plans into progress, and do not write unverified expectations as completed results. Update the goal documents when task direction, deadline, or success criteria changes; add a new progress note after each meaningful run, milestone, or failure analysis.
