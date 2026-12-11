# Acquisition functions
Single-fidelity optimization supports Expected Improvement (EI), Noisy Expected Improvement (NEI), Knowledge Gradient (KG), Max Value Entropy (MaxValEntropy), and batch Thompson sampling (TS; GP, delUQ, and nnEnsemble surrogates). KG and Max Value Entropy are also available for multi-fidelity optimization; TS is single-fidelity only and is rejected for multi-fidelity models. Risk measures, including Value-at-Risk (VaR) and Conditional Value-at-Risk (CVaR), are supported with EI, NEI, and KG; MaxValEntropy and TS do not support risk measures. These acquisition functions are built around the associated [BoTorch acquisition functions](https://botorch.org/api/acquisition.html#acquisitionfunction): qExpectedImprovement, qNoisyExpectedImprovement, qKnowledgeGradient, and qMaxValueEntropy. We briefly describe the strengths and weaknesses of each acquisition.

## EI
This is one of the simplest acquisition functions for Bayesian optimization. It selects points that optimize improvement over the best function value found thus far (weighted by the probability of achieving such improvement). The interpretation is straightforward, but EI tends to favor exploitation over exploration and can get stuck near local optima.

## NEI
This adapts EI to problems that are noisy (strong fluctuations in the objective function). The major change from EI is that NEI measures improvement over the best surrogate value (rather than objective function value) among points selected thus far. This allows NEI to avoid getting thrown off by noise, since the surrogate will generally be much smoother than the objective function.

## KG
Knowledge gradient attempts to reduce EI's heavy exploitation by selecting a point such that a subsequent selection would yield the best expected improvement. Effectively it's a one-step look-ahead acquisition function. Specifically, a potential selection is evaluated by "fantasizing" at the location (drawing outputs from the probability distribution at the location and fitting a separate model to each) then, for each fantasy model, identifying how much improvement is obtained when using EI as a subsequent acquisition. Improvements are averaged over the fantasy models to assign a value to each potential selection and a final selection is made based on the best value. The need to fantasize at each potential location makes KG a fairly expensive acquisition function and it can be slow to use, but in addition to getting stuck less than EI, KG can be used for multi-fidelity optimization problems.

## MaxValEntropy
Max Value Entropy selects points to minimize its uncertainty about the optimal value. This indirect approach allows it to heavily favor exploration before zooming in on promising spots in the input space. Its information-theoretic foundation also easily extends to the multi-fidelity setting (a low-fidelity candidate is selected if it helps minimize uncertainty about the high-fidelity optimum).

## TS

TS uses a Sobol candidate pool and joint draws from the surrogate posterior
(latent GP functions for `GP`; the joint Gaussian posterior built from ensemble
members or delta-UQ anchors for `nnEnsemble`/`delUQ`), without observation
noise or gradient acquisition optimization. TS is single-fidelity only. By default, `optimization.ts_unique`
is `true`: each draw selects its maximum excluding earlier choices. Setting it
to `false` calls BoTorch's `MaxPosteriorSampling(model, replacement=True)` directly
and can return duplicates. See [batch TS](candidate_generation.md#batch-thompson-sampling)
for the pool heuristic, config options, seeding, and limitations.

## Supported combinations

| Feature | EI | NEI | KG | MaxValEntropy | TS |
| ------- | -- | --- | -- | ------------- | -- |
| Single-fidelity optimization | Yes | Yes | Yes | Yes | Yes |
| Multi-fidelity optimization | No | No | Yes | Yes | No |
| Surrogates | All | All | All except TabPFN | All (TabPFN: `q=1`) | GP, delUQ, nnEnsemble |
| VaR/CVaR risk measures | Yes | Yes | Yes | No | No |
| Linear constraints | Yes | Yes | Yes | Yes, with candidate-set filtering | No |
| Nonlinear constraints | Yes | Yes | No | Single-fidelity only | No |

`KG` and entropy-style acquisition functions use the lower-budget optimization profile settings because they are more expensive. Entropy acquisitions use a sampled candidate set before continuous optimization. Equality constraints are not supported for these candidate sets; use inequality or nonlinear constraints instead. Nonlinear constraints are not currently supported with KG. For nonlinear constraints, `initialization_only` mode filters optimizer starts but does not guarantee final feasibility. See [Candidate Generation](candidate_generation.md) for constraint syntax, risk options, and `propose_best` behavior.

## Risk measures and input perturbations

VaR and CVaR wrap the acquisition objective with input perturbations. The perturbation standard deviations are specified in original input units through `x_stddev` in the Python API or `--X-stddev` in the CLI. DeepOpt scales these values internally before calling BoTorch. For multi-fidelity runs, the fidelity-column standard deviation is set to zero so the risk transform does not change fidelity.

```python
model.optimize(
    outfile="suggested_inputs.npy",
    learner_file="learner_GP.ckpt",
    acq_method="EI",
    risk_measure="CVaR",
    risk_level=0.8,
    risk_n_deltas=128,
    x_stddev=[0.02, 0.02, 0.02],
)
```

You can also evaluate risk values at existing points from a self-describing checkpoint:

```python
from deepopt.models import load_deepopt_wrapper

model = load_deepopt_wrapper("learner_GP.ckpt")
values = model.get_cvar(
    risk_level=0.8,
    x_stddev=[0.02, 0.02, 0.02],
    risk_n_deltas=128,
)
```

## `propose_best`

`propose_best=True` reserves the first returned candidate for the current posterior maximizer. DeepOpt then uses the selected acquisition function for the remaining `num_candidates - 1` points. In multi-fidelity optimization, this posterior maximizer is found at the target fidelity and the fidelity column is appended before saving candidates in original input units. See [Candidate Generation](candidate_generation.md#propose_best) for CLI usage.

For TS, `propose_best` selects the posterior-mean maximum on the same Sobol pool, removes that point, and samples the remaining batch according to `optimization.ts_unique`. With `q=1`, it returns only the pool's posterior-mean maximizer. It never invokes a continuous optimizer.
