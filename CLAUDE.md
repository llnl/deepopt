# CLAUDE.md — DeepOpt repo onboarding

This file captures repo-specific context so future Claude Code sessions can work here without redoing broad exploration.

## Project summary

DeepOpt is a scientific Python package for Bayesian optimization, with user-facing API and CLI workflows for:

- training surrogate models with `deepopt learn`
- proposing candidates with `deepopt optimize`
- GP, delUQ, and nnEnsemble model types
- single- and multi-fidelity optimization
- optional risk-aware candidate generation

Primary public compatibility surfaces are the CLI contracts, config/default behavior, model initialization/data handling, checkpoint formats, and docs examples.

## Repo layout

- `deepopt/`
  - `__init__.py` — package version only (`__version__`).
  - `deepopt_cli.py` — Click CLI entrypoint and command option contracts.
  - `configuration.py` — `ConfigSettings`; loads defaults and optional YAML/JSON config files.
  - `defaults.py` — public default values (`Defaults`, `DELUQ_CONFIG`, `NNENSEMBLE_CONFIG`, `GP_CONFIG`).
  - `models.py` — high-level model wrappers: `DeepoptBaseModel`, `GPModel`, `DelUQModel`, `NNEnsembleModel`, candidate generation, optimize/save behavior.
  - `deltaenc.py` — delUQ BoTorch-compatible NN model wrapper.
  - `nn_ensemble.py` — NN ensemble BoTorch-compatible model wrapper.
  - `surrogate_utils.py` — MLP layers, Fourier features, optimizer creation.
  - `acquisition.py` — local MES/GIBBON acquisition implementations adapted from BoTorch.
- `docs/` — MkDocs documentation and user examples.
- `requirements/requirements.txt` — runtime deps.
- `requirements/dev.txt` — dev deps; currently includes `pytest`.
- `tests/` — pytest regression suite added for common functionality and compatibility.
- `setup.py` — package metadata and console script (`deepopt = deepopt.deepopt_cli:main`).

## Environment/dependency notes

Runtime requirements include heavy scientific/BO dependencies:

- `torch`
- `gpytorch==1.8.1`
- `botorch==0.6.6`
- `ray[tune]`
- `scikit-learn`, `scipy`, `numpy`, `click`, `pyyaml`, `psutil`, etc.

Environment notes (LC Python 3.9 env, checked 2026-12-11):

- `python3 -m pytest` works; `pytest` is not on `PATH` as a standalone executable.
- `botorch`, `gpytorch`, `ray`, and torch 1.13.1 are installed, so BO-dependent tests run. In environments without them, those tests skip.

Do not install missing dependencies unless the user explicitly approves. Follow the global HPC safety rules: no heavy fitting, Ray tuning, multiprocessing, large benchmarks, or BO sweeps on login nodes.

## Test suite

Default command:

```bash
python3 -m pytest -q
```

Run it on a compute node (e.g. `srun -p pdebug -A wbronze -N1 -n1 -t 15 python3 -m pytest -q`). On the LC Python 3.9 environment (torch 1.13, click 8.0.4) as of 2026-12-11: 170 passed, 24 failed. All 24 failures are CLI tests that hit `AttributeError: 'Context' object has no attribute '_opt_prefixes'`, because the environment's Click 8.0.4 is older than the required `click>=8.1.0`.

Pytest markers are defined in `pytest.ini`:

- `requires_botorch` — requires BoTorch/GPyTorch and sometimes Ray.
- `slow` — slower integration tests not intended for the default fast suite.

Important test files:

- `tests/test_configuration.py`
  - Config/default behavior.
  - Explicit full-dict regressions for `NNENSEMBLE_CONFIG` and `DELUQ_CONFIG`, plus legacy `droupout_prob` user-config aliasing.
  - JSON config overrides load successfully (`test_config_settings_loads_json_overrides`).
- `tests/test_cli.py`
  - CLI help, `get_deepopt_model`, conditional options, JSON CLI argument parsing.
  - Uses monkeypatching to avoid real training/optimization.
  - Skips if `botorch`, `gpytorch`, or `ray` are unavailable because importing `deepopt.models` needs them.
- `tests/test_models_data_handling.py`
  - Base model normalization, y reshaping, multi-fidelity fidelity rounding, `FidelityCostModel`, risk objective lookup.
  - Skips if BO/Ray deps unavailable.
- `tests/test_surrogate_utils.py`
  - Lightweight tests that run without BoTorch/Ray.
  - MLP shapes, Fourier features, activations, optimizer creation.
- `tests/test_nn_models.py`
  - NN wrapper initialization and checkpoint format.
  - Skips if BO deps unavailable.
- `tests/test_acquisition.py`
  - Acquisition API import/signature compatibility.
  - Skips if BO deps unavailable.
- `tests/test_thompson_sampling.py`
  - Batch TS selection/seeding/pool behavior (GP), NN surrogate TS (nnEnsemble/delUQ built without Ray),
    multi-fidelity and unsupported-model rejection (API and CLI), CLI/Python consistency.

When adding features, prefer adding/adjusting focused tests in these files rather than starting with broad repo exploration.

## Current compatibility gotchas

Preserve these unless intentionally breaking compatibility:

- Model type strings are exact and user-facing: `"GP"`, `"delUQ"`, `"nnEnsemble"`.
- CLI command names: `learn`, `optimize`.
- `TS` (batch Thompson sampling) is allowed only for `TS_SUPPORTED_MODEL_TYPES` (`GP`, `delUQ`, `nnEnsemble`, in `defaults.py`) and only single-fidelity; `optimize` (API) rejects other combinations before `load_model`; the CLI rejects them with `click.UsageError` after reading checkpoint metadata/building the wrapper but before `load_model`. TS returns `None` for `acq_value`.
- The per-call `random_seed` argument of `optimize`/`get_candidates` is TS-only (other methods raise); the CLI forwards `--random-seed` only for TS. `optimization.ts_unique`/`ts_candidate_pool_size` are profile keys, so old configs without them still resolve.
- CLI bounds and list-like numeric inputs are JSON strings parsed with `json.loads`, e.g. `"[[0, 1], [0, 1]]"` and `"[1, 10]"`.
- `.npz` training files are expected to contain keys `X` and `y`.
- `DeepoptBaseModel.__post_init__` reshapes 1-D `y` to `N x 1`.
- Single-fidelity data are normalized using provided `bounds`.
- Multi-fidelity mode treats the last input column as fidelity, rounds it after normalization, and sets `target_fidelities` to the highest fidelity index.
- `Defaults` values are part of the public behavior and covered by tests.
- Since v1.3.0, `NNENSEMBLE_CONFIG` uses `dropout_prob` (no longer the historical misspelled `droupout_prob`). `ConfigSettings` still maps a user-supplied `droupout_prob` to `dropout_prob` before filling defaults; an explicit `dropout_prob` wins. `extrapolation_a1/a2`, `cutmix`, `se`, `positive_output` are carried in the nnEnsemble defaults but not read by code.
- `NNEnsemble.load_ckpt` raises `ValueError` if the checkpoint's network count differs from `n_estimators` (or `state_dict`/`B` lengths differ).
- `get_checkpoint_metadata` falls back to a full (non-`weights_only`) load only on PyTorch < 2.0, where the restricted loader rejects Python floats in metadata.
- NN checkpoint dictionaries contain keys like `epoch`, `state_dict`, `B`, and `opt_state_dict`, plus scaler state and optional `deepopt_checkpoint` metadata in modern checkpoints.
- Multi-fidelity candidate saving with `integer_fidelities=True` currently produces an object dtype array by concatenating float columns with an integer fidelity column.

## Development workflow guidance

- Keep `CHANGELOG.md` up to date: add an entry under the current unreleased version for every user-visible change (defaults, CLI, config, checkpoint format, fixes).
- Keep changes small and scientific-code-oriented; avoid broad product-style refactors unless asked.
- For behavior changes, first identify which public surface is affected: CLI, config, defaults, model init/data handling, acquisition behavior, checkpoint format, docs examples.
- Add regression tests for public behavior before or with fixes.
- For tests, use tiny deterministic arrays and CPU only.
- Avoid invoking `DelUQModel.train` in normal tests: it starts Ray tuning and can be expensive.
- Avoid real candidate optimization in default tests; monkeypatch `optimize_acqf`/model methods or add skipped/slow integration tests.
- Do not rely on GPU availability in tests.
- Prefer `tmp_path` for test artifacts. The global temp-file rule still applies outside pytest-managed temp dirs: use `/tmp/kur1`, never bare `/tmp`.
- Use `python3 -m pytest -q` for default validation.

## Common focused entry points

Use these starting points instead of broad scanning:

- CLI option behavior: `deepopt/deepopt_cli.py`
- Config/default behavior: `deepopt/configuration.py`, `deepopt/defaults.py`, `tests/test_configuration.py`
- Data normalization and fidelity handling: `deepopt/models.py`, `tests/test_models_data_handling.py`
- GP train/load: `GPModel` in `deepopt/models.py`
- delUQ train/load: `DelUQModel` in `deepopt/models.py`, `deepopt/deltaenc.py`
- NN ensemble train/load: `NNEnsembleModel` in `deepopt/models.py`, `deepopt/nn_ensemble.py`
- MLP architecture/optimizers: `deepopt/surrogate_utils.py`, `tests/test_surrogate_utils.py`
- Acquisition functions: `deepopt/acquisition.py`, `tests/test_acquisition.py`
- User-facing docs examples: `docs/index.md`, `docs/user_guide/tutorial.md`, `docs/user_guide/configuration.md`, `docs/user_guide/acquisition_functions.md`
