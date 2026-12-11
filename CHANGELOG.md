# Changelog

All notable changes to DeepOpt are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses [Semantic Versioning](https://semver.org/).

## [1.3.0] - Unreleased

### Changed
- **New `nnEnsemble` default configuration.** Defaults are now `n_estimators: 10`, `ff: false`, `dropout: false`, `dropout_prob: 0.5`, and `variance: 0.0015625`. All other values are unchanged. Defaults also gain the reserved keys `extrapolation_a1` (`0.05`), `extrapolation_a2` (`0.95`), `cutmix`, `se`, and `positive_output` (all `false`), which training does not use yet. `delUQ` defaults are unchanged.
- `NNENSEMBLE_CONFIG` now uses `dropout_prob` instead of the historical misspelled `droupout_prob` key.

### Added
- Batch Thompson sampling (`TS`) for GP, `delUQ`, and `nnEnsemble` surrogates in single-fidelity mode.
- Loading an `nnEnsemble` checkpoint raises `ValueError` when the number of saved networks does not match `n_estimators`. Before, the mismatch went unreported: with too few configured networks, only the first `n_estimators` were loaded; with too many, the extras stayed randomly initialized.

### Fixed
- A user config that sets the legacy `droupout_prob` key now takes effect for `delUQ`, where it used to be ignored because `DELUQ_CONFIG` already defined `dropout_prob`. It also keeps working for `nnEnsemble` under the new defaults. An explicit `dropout_prob` still takes precedence.
- Self-describing checkpoints are recognized on PyTorch < 2.0 (e.g. 1.13), whose restricted `weights_only` loader rejects the Python floats in checkpoint metadata, such as `config_settings` values. Before, such checkpoints were reported as legacy and `deepopt optimize` failed with "Checkpoint does not contain DeepOpt self-describing metadata". On these PyTorch versions, `get_checkpoint_metadata` now does a full unpickle, so use it only on trusted files.
- The CLI handles Click >= 8.3's `UNSET` sentinel for unprovided options.

### Upgrade notes
- Legacy `nnEnsemble` checkpoints (without `deepopt_checkpoint` metadata) trained with the pre-1.3.0 defaults must be loaded with a config that restores the old architecture: `n_estimators: 100`, `ff: true`, `dropout: true`, `dropout_prob: 0.2`, `variance: 0.001`. Self-describing checkpoints store their configuration and are unaffected. See `docs/user_guide/checkpoints.md`.

## [1.2.0] - 2026-08-19

### Added
- Optional TabPFN surrogate support (`TabPFN` model type).

### Changed
- Ray is now an optional dependency.

## [1.1.0] - 2026-08-03

### Added
- Linear and nonlinear constrained acquisition optimization, with retries for nonlinear-feasible starting points.

## [1.0.0] - 2026-07-17

### Added
- Self-describing checkpoints that embed training data, bounds, and configuration.
- Configurable acquisition optimization profiles (`balanced`, `cpu_large`, `fast`), with `cpu_large` as the default.
- Shared input and output scaling for model wrappers, and risk-measure accessors.

### Fixed
- Loading JSON config files (previously raised `TypeError`).
