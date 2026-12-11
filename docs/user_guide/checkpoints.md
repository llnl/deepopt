# Checkpoints and loading

DeepOpt checkpoints are written with `torch.save`. Only load checkpoints from trusted sources, because PyTorch checkpoint loading can execute Python pickle payloads in older or unrestricted loading modes.

## Modern self-describing checkpoints

Current DeepOpt wrappers save a `deepopt_checkpoint` metadata entry alongside the model state. This metadata lets DeepOpt reload a wrapper for optimization without restating the original data file, bounds, model type, or configuration.

The metadata schema includes:

| Field | Meaning |
| ----- | ------- |
| `schema_version` | DeepOpt checkpoint metadata schema version. |
| `model_type` | One of `GP`, `delUQ`, `nnEnsemble`, or `TabPFN`. |
| `training_data` | Dictionary containing `X` and `y` tensors. |
| `bounds` | Bounds tensor with shape `2 x input_dim`, in original input units. |
| `config_settings` | Saved DeepOpt configuration settings. |
| `random_seed` | Seed used by the wrapper. |
| `k_folds` | Fold count used by delUQ training. |
| `multi_fidelity` | Whether the last input column is a fidelity index. |
| `num_fidelities` | Number of fidelity levels. |
| `target` | Neural surrogate target mode, such as `dy`. |
| `data_file` | Original training data path when one was provided. |

Example inspection:

```python
from deepopt.models import get_checkpoint_metadata, is_self_describing_checkpoint

learner_file = "learner_GP.ckpt"
print(is_self_describing_checkpoint(learner_file))
metadata = get_checkpoint_metadata(learner_file)
print(metadata["model_type"])
print(metadata["training_data"].keys())
```

`get_checkpoint_metadata` returns `None` for legacy checkpoints that do not contain DeepOpt metadata. If a checkpoint contains a malformed `deepopt_checkpoint` entry, it raises `ValueError` so broken modern files are not silently treated as old checkpoints. On PyTorch < 2.0, its restricted `weights_only` loader cannot read the floats stored in DeepOpt metadata, so `get_checkpoint_metadata` falls back to a full unpickle; only inspect trusted files there.

## Loading wrappers and models

Use `load_deepopt_wrapper` when you want the high-level DeepOpt object with `optimize`, `get_var`, `get_cvar`, and scaling utilities:

```python
from deepopt.models import load_deepopt_wrapper

model = load_deepopt_wrapper("learner_GP.ckpt")
model.optimize(
    outfile="suggested_inputs.npy",
    learner_file="learner_GP.ckpt",
    acq_method="EI",
)
```

Use `load_deepopt_model` when you only need the underlying BoTorch-compatible model:

```python
from deepopt.models import load_deepopt_model

botorch_model = load_deepopt_model("learner_GP.ckpt")
botorch_model.eval()
```

## Legacy checkpoints

Legacy checkpoints do not contain `deepopt_checkpoint` metadata. They can still be loaded by constructing the appropriate wrapper with the original training data, bounds, configuration, and multi-fidelity setting, then calling `load_model`:

```python
import torch
from deepopt.configuration import ConfigSettings
from deepopt.models import GPModel

bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
model = GPModel(
    data_file="sims.npz",
    bounds=bounds,
    config_settings=ConfigSettings("GP"),
)
botorch_model = model.load_model("legacy_learner.ckpt")
```

The CLI follows the same rule: legacy checkpoints require `--infile`, `--bounds`, and `--model-type` during `deepopt optimize`.

!!! warning "Legacy `nnEnsemble` checkpoints and the 1.3.0 defaults"

    Legacy checkpoints do not record their training configuration, so the architecture is rebuilt from the configuration you pass in. DeepOpt 1.3.0 changed the `nnEnsemble` defaults, so a legacy `nnEnsemble` checkpoint trained with the pre-1.3.0 defaults must be loaded with a config file that restores them:

    ```yaml title="legacy_nnensemble.yaml"
    n_estimators: 100
    ff: true
    dropout: true
    dropout_prob: 0.2
    variance: 0.001
    ```

    Pass it as `ConfigSettings("nnEnsemble", config_file="legacy_nnensemble.yaml")`, or with `--config-file` on the CLI. If the number of saved networks does not match `n_estimators`, loading raises `ValueError`. Self-describing checkpoints (DeepOpt 1.0.0 and later) store their configuration and need no extra config.

## Neural surrogate checkpoint contents

`delUQ` and `nnEnsemble` checkpoints include neural-model state in addition to the DeepOpt metadata. Common keys include:

- `epoch`
- `state_dict`
- `B` for Fourier feature matrices
- `opt_state_dict`
- `output_scaler`
- optional `input_scaler`
- optional `deepopt_checkpoint`

The output scaler is used to restore predictions to original output units. Current checkpoints store DeepOpt's `OutputScaler` state. Older checkpoints may contain BoTorch `Standardize` statistics; DeepOpt reconstructs a compatibility scaler when those fields are present.

## Scaling state

Input bounds and scaler state are part of the public checkpoint contract:

- Single-fidelity inputs are min/max scaled from the provided bounds.
- Multi-fidelity inputs leave the final fidelity column as a rounded integer index.
- Neural surrogate outputs are scaled during training and inverse-transformed for original-scale predictions.
- Per-fidelity output scaling is used when `multi_fidelity=True`.

Prediction helpers such as `get_prediction_with_uncertainty` use `original_scale_x=True` and `original_scale_y=True` by default where supported, so query inputs are interpreted in original input units and returned means/variances are in original output units.
