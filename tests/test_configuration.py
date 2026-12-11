import json

import pytest

from deepopt.configuration import ConfigSettings
from deepopt.defaults import DELUQ_CONFIG, GP_CONFIG, NNENSEMBLE_CONFIG, OPTIMIZATION_PROFILES, TABPFN_CONFIG, Defaults


def test_config_settings_load_defaults_for_supported_models():
    cases = {
        "GP": GP_CONFIG,
        "delUQ": DELUQ_CONFIG,
        "nnEnsemble": NNENSEMBLE_CONFIG,
        "TabPFN": TABPFN_CONFIG,
    }

    for model_type, defaults in cases.items():
        settings = ConfigSettings(model_type)
        assert settings.get_setting("model_type") == model_type
        for key, value in defaults.items():
            assert key in settings
            assert settings.get_setting(key) == value


def test_config_settings_loads_json_overrides(tmp_path):
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps({"n_epochs": 7, "dropout": False}))

    settings = ConfigSettings("delUQ", config_file=str(config_file))

    assert settings.get_setting("n_epochs") == 7
    assert settings.get_setting("dropout") is False


def test_config_settings_yaml_overrides_defaults(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("n_estimators: 3\nactivation: tanh\n")

    settings = ConfigSettings("nnEnsemble", config_file=str(config_file))

    assert settings.get_setting("n_estimators") == 3
    assert settings.get_setting("activation") == "tanh"
    assert settings.get_setting("hidden_dim") == NNENSEMBLE_CONFIG["hidden_dim"]


def test_config_settings_rejects_invalid_model_type():
    with pytest.raises(ValueError, match="not yet been implemented"):
        ConfigSettings("invalid")


def test_config_settings_rejects_unsupported_file_extension(tmp_path):
    config_file = tmp_path / "config.toml"
    config_file.write_text("n_epochs = 1\n")

    with pytest.raises(ValueError, match="must be either a yaml file or a json file"):
        ConfigSettings("GP", config_file=str(config_file))


def test_get_and_set_setting_and_contains():
    settings = ConfigSettings("GP")

    assert "new_key" not in settings
    settings.set_setting("new_key", 123)

    assert "new_key" in settings
    assert settings.get_setting("new_key") == 123


def test_get_setting_rejects_unknown_key():
    settings = ConfigSettings("GP")

    with pytest.raises(KeyError, match="not a valid setting"):
        settings.get_setting("missing")


def test_defaults_public_values_regression():
    assert Defaults.random_seed == 4321
    assert Defaults.k_folds == 5
    assert Defaults.model_type == "GP"
    assert Defaults.multi_fidelity is False
    assert Defaults.num_candidates == 2
    assert Defaults.fidelity_cost == "[1,10]"
    assert Defaults.optimization_profile == "cpu_large"
    assert Defaults.num_restarts_low == 8
    assert Defaults.num_restarts_high == 32
    assert Defaults.raw_samples_low == 1024
    assert Defaults.raw_samples_high == 8192
    assert Defaults.batch_limit_low == 8
    assert Defaults.batch_limit_high == 32
    assert Defaults.maxiter == 200
    assert Defaults.n_fantasies == 64
    assert Defaults.torch_num_threads == "auto"
    assert Defaults.torch_num_threads_fraction == 0.8
    assert Defaults.torch_num_interop_threads == 1
    assert Defaults.nonlinear_mode == "enforce"
    assert Defaults.nonlinear_initial_raw_samples is None
    assert Defaults.nonlinear_initial_max_tries == 5
    assert Defaults.nonlinear_optimization_retries == 1


def test_optimization_profiles_include_legacy_and_large_cpu_defaults():
    assert set(OPTIMIZATION_PROFILES) == {"balanced", "cpu_large", "fast"}
    assert OPTIMIZATION_PROFILES["balanced"]["num_restarts_high"] == 15
    assert OPTIMIZATION_PROFILES["balanced"]["raw_samples_high"] == 5000
    assert OPTIMIZATION_PROFILES["balanced"]["batch_limit_high"] == OPTIMIZATION_PROFILES["balanced"]["num_restarts_high"]
    assert OPTIMIZATION_PROFILES["balanced"]["n_fantasies"] == 128
    assert OPTIMIZATION_PROFILES["cpu_large"]["num_restarts_high"] == Defaults.num_restarts_high
    assert OPTIMIZATION_PROFILES["cpu_large"]["batch_limit_high"] == Defaults.batch_limit_high
    assert OPTIMIZATION_PROFILES["fast"]["maxiter"] == 100


def test_config_settings_loads_nested_optimization_section(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "optimization:\n"
        "  profile: fast\n"
        "  batch_limit_high: 6\n"
        "  nonlinear_mode: initialization-only\n"
        "  nonlinear_initial_raw_samples: 64\n"
        "  nonlinear_initial_max_tries: 2\n"
        "  nonlinear_optimization_retries: 0\n"
    )

    settings = ConfigSettings("GP", config_file=str(config_file))

    assert settings.get_setting("optimization") == {
        "profile": "fast",
        "batch_limit_high": 6,
        "nonlinear_mode": "initialization-only",
        "nonlinear_initial_raw_samples": 64,
        "nonlinear_initial_max_tries": 2,
        "nonlinear_optimization_retries": 0,
    }


def test_tabpfn_default_keys_regression():
    assert TABPFN_CONFIG["max_weight"] == 1
    assert TABPFN_CONFIG["tabpfn_api"] == "auto"
    assert TABPFN_CONFIG["tabpfn_version"] == "v2"
    assert TABPFN_CONFIG["max_tokens_per_forward"] == 3000


def test_nnensemble_default_keys_regression():
    # Preserve the current public nnEnsemble configuration contract.
    assert NNENSEMBLE_CONFIG == {
        "n_estimators": 10,
        "ff": False,
        "activation": "relu",
        "w0": 30,
        "n_layers": 4,
        "hidden_dim": 128,
        "mapping_size": 128,
        "dropout": False,
        "dropout_prob": 0.5,
        "activation_first": True,
        "learning_rate": 0.001,
        "n_epochs": 300,
        "batch_size": 128,
        "dist": "uniform",
        "opt_type": "Adam",
        "variance": 0.0015625,
        "extrapolation_a1": 0.05,
        "extrapolation_a2": 0.95,
        "batchnorm": False,
        "weight_decay": 0,
        "cutmix": False,
        "se": False,
        "positive_output": False,
    }
    assert "droupout_prob" not in NNENSEMBLE_CONFIG


def test_deluq_default_keys_regression():
    assert DELUQ_CONFIG == {
        "ff": True,
        "dist": "uniform",
        "mapping_size": 128,
        "n_layers": 4,
        "hidden_dim": 128,
        "activation": "relu",
        "dropout": True,
        "dropout_prob": 0.2,
        "batchnorm": False,
        "w0": 30,
        "activation_first": True,
        "opt_type": "Adam",
        "learning_rate": 0.001,
        "weight_decay": 0,
        "n_epochs": 1000,
        "batch_size": 1000,
        "variance": 0.001,
    }


def test_nnensemble_config_default_dropout_prob():
    settings = ConfigSettings("nnEnsemble")

    assert settings.get_setting("dropout_prob") == 0.5
    assert "droupout_prob" not in settings


def test_nnensemble_config_accepts_legacy_droupout_prob_key(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("droupout_prob: 0.1\n")

    settings = ConfigSettings("nnEnsemble", config_file=str(config_file))

    assert settings.get_setting("dropout_prob") == 0.1


def test_nnensemble_config_dropout_prob_wins_over_legacy_key(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("droupout_prob: 0.1\ndropout_prob: 0.3\n")

    settings = ConfigSettings("nnEnsemble", config_file=str(config_file))

    assert settings.get_setting("dropout_prob") == 0.3
