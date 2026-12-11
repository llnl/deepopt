# Candidate generation

`deepopt optimize` loads a trained surrogate and proposes new simulation inputs. DeepOpt optimizes acquisition functions in the scaled coordinates used by the model, then saves candidates in the original input units expected by your simulation.

Bounds, linear constraints, nonlinear constraints, and input-uncertainty standard deviations are all authored in original input units. Multi-fidelity runs use the last input column as an integer fidelity index.

## Acquisition methods

Single-fidelity optimization supports:

- `EI` — Expected Improvement
- `NEI` — Noisy Expected Improvement
- `KG` — Knowledge Gradient
- `MaxValEntropy` — Max-value entropy search
- `TS` — Batch Thompson sampling (single-objective GP, delUQ, or nnEnsemble; box bounds only)

Multi-fidelity optimization supports:

- `KG`
- `MaxValEntropy`

`TS` is not available for multi-fidelity models; requesting it raises an error
before the checkpoint is loaded.

`KG` and entropy-style acquisition functions are more expensive, so DeepOpt uses the lower-budget settings from the resolved optimization profile for those paths. See [Configuration Settings](configuration.md#optimization-settings) for profile and budget settings.

## Batch Thompson sampling

TS generates a scrambled Sobol pool in model input coordinates and samples joint
functions from the surrogate posterior with `observation_noise=False`, bypassing
gradient acquisition optimization. For `GP` these are latent GP functions. For
`nnEnsemble` and `delUQ`, DeepOpt samples the same joint Gaussian posterior used
by EI/KG: its mean and covariance over the pool come from the ensemble members
(`nnEnsemble`) or from randomly sampled training anchors (`delUQ`). That
covariance has rank at most `n_estimators - 1` (`nnEnsemble`) or 99 (`delUQ`,
which uses 100 anchors per query) plus a small diagonal jitter (`1e-6`, raised
up to `1e-3` if the Cholesky factorization fails), so draws vary mostly along the directions the
ensemble disagrees on. DeepOpt retains its maximization convention, checkpoint loading,
scaling, device handling, and original-unit NumPy candidate saving.

`optimization.ts_unique` defaults to `true`: DeepOpt builds one posterior over
the full pool, draws one function per candidate, and masks previously selected
points before each argmax. With `false`, DeepOpt calls BoTorch's
`MaxPosteriorSampling(model, replacement=True)` directly. This mode **can return
duplicate candidates** and draws the remaining batch together rather than
streaming one draw at a time. Neither mode uses BoTorch's without-replacement
selection.

```python
from deepopt.models import load_deepopt_wrapper

wrapper = load_deepopt_wrapper("learner_GP.ckpt", device="cpu")
wrapper.config_settings.set_setting("optimization", {"ts_candidate_pool_size": 2048})
wrapper.optimize(
    outfile="suggested_inputs.npy", learner_file="learner_GP.ckpt",
    acq_method="TS", num_candidates=16, random_seed=123, propose_best=True,
)
```

```bash
deepopt optimize -l learner_GP.ckpt -o suggested_inputs.npy -a TS -q 16 \
  --ts-candidate-pool-size 2048 --random-seed 123 --propose-best --device cpu
```

Both settings are available through the existing optimization config, including
CLI `--config-file ts.yaml`. For example, to allow duplicates:

```yaml
optimization:
  ts_unique: false
  ts_candidate_pool_size: 2048
```

`-q` is the requested batch size. A null or omitted pool size resolves to
`max(1024, 4*q)`: this is a **DeepOpt heuristic**, not a BoTorch default or a
guarantee of adequate search-space coverage. It can be too small, especially in
higher dimensions. Override it with `optimization.ts_candidate_pool_size` in
YAML/JSON or `--ts-candidate-pool-size` (the CLI option takes precedence).
An explicit size must be a positive integer at least `q`; insufficient distinct
pool points cause an error. Increasing the pool improves available selection
coverage but dense covariance memory grows quadratically and factorization work
cubically, in addition to function-sample storage. Independently sampling chunks
would lose joint GP dependence and is not used.

The seed controls Sobol scrambling and posterior draws. Python defaults to the
wrapper seed; CLI `--random-seed` defaults to `4321` and is forwarded for both
legacy and self-describing checkpoints. Use `random_seed=base_seed + iteration`
for successive iterations. Sampling preserves the caller's CPU and relevant
CUDA RNG states; reproducibility assumes the same model and numerical environment.

`propose_best=True` prepends the pool's posterior-mean maximizer, removes it from
the remaining pool, and requests `q-1` stochastic selections. With `q=1`, it
returns **only the pool's posterior-mean maximizer**, without a function draw.
The reserved mean maximizer is excluded from subsequent selections in both
modes. All batch points are distinct only with `ts_unique: true`; previous
training observations are not explicitly excluded. `get_candidates` returns model
coordinates and `None` for the acquisition value; `optimize` saves `(q, input_dim)` in original units.

This path supports single-objective, single-fidelity, unbatched `GP`, `delUQ`,
and `nnEnsemble` models with finite box bounds of positive width. `TabPFN`,
multi-fidelity models, risk measures, constraints, and subspace optimization are
unsupported. Unsupported surrogate types and multi-fidelity checkpoints are
rejected before the model is loaded. The CLI retains its existing
conditional-option and single-fidelity fidelity-option behavior: irrelevant
options may be ignored before model validation. Local optimizer restart, raw
sample, and fantasy budgets apply to other acquisition methods; TS uses pool and
thread settings. Numerical factorization can require jitter even though no
observation noise is added to samples.

## Linear constraints

Linear constraints are supplied as JSON lists of `[indices, coefficients, rhs]` entries:

```bash
deepopt optimize \
  -l learner_GP.ckpt \
  -o suggested_inputs.npy \
  -a EI \
  --inequality-constraints '[[[0, 1], [1.0, -1.0], 0.0]]'
```

Inequality constraints use

```text
sum(coefficients[i] * x[indices[i]]) >= rhs
```

Equality constraints use the same left-hand side with `==`:

```bash
deepopt optimize \
  -l learner_GP.ckpt \
  -o suggested_inputs.npy \
  -a EI \
  --equality-constraints '[[[2], [1.0], 0.5]]'
```

Constraint indices must be integers. DeepOpt converts original-unit linear constraints to the scaled coordinates used by BoTorch internally. In multi-fidelity runs, the fidelity column is kept as an unscaled fidelity index during this conversion.

Equality constraints are not supported for entropy acquisition candidate sets.

## Nonlinear constraints

Nonlinear inequality constraints are loaded from trusted local Python code:

```python title="constraints.py"
def make_constraints():
    def inside_circle(X):
        return 0.25 - ((X[..., 0] - 0.5) ** 2 + (X[..., 1] - 0.5) ** 2)

    def above_floor(X):
        return X[..., 2] - 0.1

    return [inside_circle, above_floor]
```

```bash
deepopt optimize \
  -l learner_GP.ckpt \
  -o suggested_inputs.npy \
  -a EI \
  --nonlinear-inequality-constraints constraints.py:make_constraints \
  --nonlinear-mode enforce
```

The loader format is `path/to/file.py:function_name`. The named object may be a constraint callable itself or a zero-argument factory returning a callable or list of callables. Constraint callables receive candidate tensors in original input units. A point is feasible when every callable returns values `>= 0`.

### Nonlinear modes

`--nonlinear-mode enforce` passes nonlinear constraints to BoTorch. With the pinned BoTorch optimizer this requires `batch_limit=1`; for multiple candidates, DeepOpt uses sequential `q=1` optimizer calls where supported.

`--nonlinear-mode initialization-only` uses nonlinear constraints only to choose feasible initial conditions. This preserves larger batch limits but does not guarantee final candidate feasibility.

### Nonlinear optimization controls

The same nonlinear controls are available as CLI flags or under the top-level `optimization:` config section:

| CLI flag | YAML key | Meaning | Default |
| -------- | -------- | ------- | ------- |
| `--nonlinear-mode` | `nonlinear_mode` | `enforce` or `initialization_only`; YAML also accepts `initialization-only`. | `enforce` |
| `--nonlinear-initial-raw-samples` | `nonlinear_initial_raw_samples` | Raw samples per attempt when searching for nonlinear-feasible starts. | `null` |
| `--nonlinear-initial-max-tries` | `nonlinear_initial_max_tries` | Maximum attempts to find nonlinear-feasible starts. | `5` |
| `--nonlinear-optimization-retries` | `nonlinear_optimization_retries` | Additional retries after nonlinear constrained optimizer failure warnings. | `1` |

Example optimize-time config:

```yaml title="optimize.yaml"
optimization:
  profile: fast
  nonlinear_mode: initialization-only
  nonlinear_initial_raw_samples: 2048
  nonlinear_initial_max_tries: 10
  nonlinear_optimization_retries: 2
```

```bash
deepopt optimize \
  -l learner_GP.ckpt \
  -o suggested_inputs.npy \
  -a EI \
  -c optimize.yaml \
  --nonlinear-inequality-constraints constraints.py:make_constraints
```

Explicit CLI flags override config values. If a flag is omitted, DeepOpt uses the value from `optimization:` and then falls back to the default.

### Limitations

Nonlinear constraints are currently limited to single-fidelity optimization. They are not supported for multi-fidelity mixed optimization, fixed-feature subproblems, or `KG`. If DeepOpt cannot find feasible starts, increase `nonlinear_initial_raw_samples` or `nonlinear_initial_max_tries`, or relax the constraints.

## Risk-aware candidate generation

VaR and CVaR risk measures are supported with `EI`, `NEI`, and `KG`. `MaxValEntropy` and `TS` do not support risk measures.

```bash
deepopt optimize \
  -l learner_GP.ckpt \
  -o suggested_inputs.npy \
  -a EI \
  --risk-measure CVaR \
  --risk-level 0.8 \
  --risk-n-deltas 128 \
  --X-stddev '[0.02, 0.02, 0.02]'
```

`--X-stddev` in the CLI and `x_stddev` in the Python API are specified in original input units with one value per input dimension. DeepOpt scales these values internally. For multi-fidelity optimization, the fidelity-column perturbation is forced to zero so the risk transform does not change fidelity.

## `propose_best`

`propose_best` reserves the first returned candidate for the current posterior maximizer. DeepOpt then uses the selected acquisition function for the remaining `num_candidates - 1` points.

```bash
deepopt optimize \
  -l learner_GP.ckpt \
  -o suggested_inputs.npy \
  -a EI \
  --num-candidates 4 \
  --propose-best
```

In multi-fidelity optimization, the posterior maximizer is found at the target/highest fidelity and the fidelity column is appended before candidates are saved in original input units.
