"""TS selection, joint posterior sampling, and integration contracts."""
import warnings
import weakref
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from click.testing import CliRunner

pytest.importorskip("botorch")
pytest.importorskip("gpytorch")

pytestmark = [
    pytest.mark.requires_botorch,
    pytest.mark.filterwarnings(
        r"ignore:^Input data is not standardized\.:"
        "botorch.exceptions.warnings.InputDataWarning"
    ),
]

@pytest.fixture
def ts_wrapper(single_fidelity_data_file):
    from deepopt.configuration import ConfigSettings
    from deepopt.models import GPModel

    config = ConfigSettings("GP")
    config.set_setting("optimization", {"ts_candidate_pool_size": 16})
    return GPModel(data_file=str(single_fidelity_data_file), bounds=[[0., 0.], [2., 4.]],
                   config_settings=config, device="cpu", random_seed=17)


@pytest.fixture
def ts_model(ts_wrapper):
    from deepopt.models import DeepOptSingleTaskGP

    model = DeepOptSingleTaskGP(ts_wrapper.full_train_X, ts_wrapper.full_train_Y_scaled)
    model.eval()
    return model


@pytest.mark.parametrize("draws,expected", [
    ([[100., 0., 1.], [0., 10., 9.]], [0, 1]),
    ([[100., 0., 1.], [100., 9., 10.]], [0, 2]),
    ([[0., 10., 9.]], [1]),
])
def test_ts_selects_one_distinct_candidate_per_draw(ts_wrapper, ts_model, monkeypatch, draws, expected):
    import deepopt.models as models

    pool = torch.tensor([[0., 0.], [.5, .5], [1., 1.]])
    monkeypatch.setattr(models, "draw_sobol_samples", lambda **kwargs: pool.unsqueeze(1))
    calls = []
    previous_draw = None
    draw_index = 0

    def posterior(X, observation_noise=False, posterior_transform=None):
        torch.testing.assert_close(X, pool)
        assert observation_noise is False and posterior_transform is None
        calls.append("posterior")

        def rsample(sample_shape):
            nonlocal previous_draw, draw_index
            assert sample_shape == torch.Size([1])
            assert previous_draw is None or previous_draw() is None
            draw = X.new_tensor(draws[draw_index]).reshape(1, len(pool), 1).clone()
            previous_draw = weakref.ref(draw)
            draw_index += 1
            calls.append("single draw")
            return draw

        return SimpleNamespace(rsample=rsample)

    monkeypatch.setattr(ts_model, "posterior", posterior)
    selected, value = ts_wrapper.get_candidates(ts_model, "TS", len(draws))
    torch.testing.assert_close(selected, pool[expected])
    assert calls == ["posterior"] + ["single draw"] * len(draws)
    assert draw_index == len(draws) and value is None


@pytest.mark.parametrize("draws,expected", [
    ([[10., 0.], [5., -float("inf")]], [0, 1]),
    ([[float("nan"), 10.], [5., float("inf")]], [1, 0]),
])
def test_ts_nonfinite_scores_warn_once(ts_wrapper, ts_model, monkeypatch, draws, expected):
    import deepopt.models as models

    pool = torch.tensor([[0., 0.], [1., 1.]])
    monkeypatch.setattr(models, "draw_sobol_samples", lambda **kwargs: pool.unsqueeze(1))
    monkeypatch.setattr(models, "_TS_NONFINITE_WARNING_EMITTED", False)

    def posterior(X, observation_noise=False):
        assert observation_noise is False
        remaining = iter(draws)

        def rsample(sample_shape):
            assert sample_shape == torch.Size([1])
            return X.new_tensor(next(remaining)).reshape(1, len(pool), 1)

        return SimpleNamespace(rsample=rsample)

    monkeypatch.setattr(ts_model, "posterior", posterior)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(2):
            selected, _ = ts_wrapper.get_candidates(ts_model, "TS", 2)
            torch.testing.assert_close(selected, pool[expected])
            assert len(selected.unique(dim=0)) == 2
    assert len(caught) == 1
    assert caught[0].category is RuntimeWarning
    assert "nonfinite posterior scores" in str(caught[0].message)


def test_ts_nonfinite_fallback_uses_seeded_rng(ts_wrapper, ts_model, monkeypatch):
    import deepopt.models as models

    pool = torch.tensor([[0., 0.], [.5, .5], [1., 1.]])
    monkeypatch.setattr(models, "draw_sobol_samples", lambda **kwargs: pool.unsqueeze(1))
    monkeypatch.setattr(models, "_TS_NONFINITE_WARNING_EMITTED", False)

    def posterior(X, observation_noise=False):
        return SimpleNamespace(rsample=lambda sample_shape: X.new_full((1, len(pool), 1), float("nan")))

    monkeypatch.setattr(ts_model, "posterior", posterior)
    generator = torch.Generator().manual_seed(91)
    unused = [0, 1, 2]
    expected = [unused.pop(torch.randint(len(unused), (), generator=generator).item()) for _ in range(3)]
    state = torch.random.get_rng_state().clone()
    with pytest.warns(RuntimeWarning, match="nonfinite posterior scores"):
        first, _ = ts_wrapper.get_candidates(ts_model, "TS", 3, random_seed=91)
    assert torch.equal(state, torch.random.get_rng_state())
    second, _ = ts_wrapper.get_candidates(ts_model, "TS", 3, random_seed=91)
    torch.testing.assert_close(first, pool[expected])
    torch.testing.assert_close(second, first)


@pytest.mark.parametrize("unique,expected", [(True, [0, 2]), (False, [0, 0])])
def test_ts_repeated_maximizers(ts_wrapper, ts_model, monkeypatch, unique, expected):
    import deepopt.models as models

    pool = torch.tensor([[0., 0.], [.5, .5], [1., 1.]])
    draws = pool.new_tensor([[100., 0., 1.], [100., 9., 10.]])
    monkeypatch.setattr(models, "draw_sobol_samples", lambda **kwargs: pool.unsqueeze(1))
    calls = []
    offset = 0

    def posterior(X, observation_noise=False, posterior_transform=None):
        torch.testing.assert_close(X, pool)
        assert observation_noise is False and posterior_transform is None
        calls.append("posterior")

        def rsample(sample_shape):
            nonlocal offset
            calls.append(sample_shape)
            count = sample_shape[0]
            result = draws[offset:offset + count].unsqueeze(-1).clone()
            offset += count
            return result

        return SimpleNamespace(rsample=rsample)

    monkeypatch.setattr(ts_model, "posterior", posterior)
    settings = replace(ts_wrapper._resolve_optimization_settings(), ts_unique=unique)
    selected, _ = ts_wrapper.get_candidates(ts_model, "TS", 2, optimization_settings=settings)
    torch.testing.assert_close(selected, pool[expected])
    assert calls == ["posterior"] + ([torch.Size([1])] * 2 if unique else [torch.Size([2])])
    assert offset == 2


@pytest.mark.parametrize("unique", [None, 0, "false"])
def test_ts_invalid_unique(ts_wrapper, ts_model, unique):
    settings = replace(ts_wrapper._resolve_optimization_settings(), ts_unique=unique)
    with pytest.raises(ValueError, match="ts_unique must be a boolean"):
        ts_wrapper.get_candidates(ts_model, "TS", 2, optimization_settings=settings)


@pytest.mark.parametrize("q", [1, 4, 16])
def test_ts_shape_bounds_uniqueness_and_optimizer_bypass(ts_wrapper, ts_model, monkeypatch, q):
    def forbidden(**kwargs):
        pytest.fail("TS invoked a gradient acquisition optimizer")

    monkeypatch.setattr(ts_wrapper, "_optimize_acqf_constrained", forbidden)
    candidates, _ = ts_wrapper.get_candidates(ts_model, "TS", q)
    original = ts_wrapper.input_scaler.inverse_transform(candidates)
    assert original.shape == (q, 2)
    assert len(original.unique(dim=0)) == q
    assert ((original >= ts_wrapper.bounds[0]) & (original <= ts_wrapper.bounds[1])).all()


@pytest.mark.parametrize("unique", [True, False])
def test_ts_seed_and_rng_preservation(ts_wrapper, ts_model, unique):
    ts_wrapper.config_settings.set_setting("optimization", {"ts_candidate_pool_size": 16, "ts_unique": unique})
    state = torch.random.get_rng_state().clone()
    a, _ = ts_wrapper.get_candidates(ts_model, "TS", 4, random_seed=91)
    assert torch.equal(state, torch.random.get_rng_state())
    torch.rand(20)
    b, _ = ts_wrapper.get_candidates(ts_model, "TS", 4, random_seed=91)
    c, _ = ts_wrapper.get_candidates(ts_model, "TS", 4, random_seed=92)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert not torch.equal(a, c)
    default, _ = ts_wrapper.get_candidates(ts_model, "TS", 4)
    explicit, _ = ts_wrapper.get_candidates(ts_model, "TS", 4, random_seed=17)
    torch.testing.assert_close(default, explicit, rtol=0, atol=0)


@pytest.mark.parametrize("q", [1, 4])
@pytest.mark.parametrize("unique", [True, False])
def test_ts_propose_best(ts_wrapper, ts_model, monkeypatch, q, unique):
    import deepopt.models as models

    pool = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    monkeypatch.setattr(models, "draw_sobol_samples", lambda **kwargs: pool.unsqueeze(1))
    posterior = ts_model.posterior
    with torch.no_grad():
        best = pool[posterior(pool).mean.squeeze(-1).argmax()]
    queries = []
    sample_shapes = []

    def query(X, **kwargs):
        queries.append(X.clone())
        result = posterior(X, **kwargs)

        def rsample(sample_shape):
            sample_shapes.append(sample_shape)
            return result.rsample(sample_shape=sample_shape)

        return SimpleNamespace(mean=result.mean, rsample=rsample)

    monkeypatch.setattr(ts_model, "posterior", query)
    settings = replace(ts_wrapper._resolve_optimization_settings(), ts_unique=unique)
    selected, _ = ts_wrapper.get_candidates(ts_model, "TS", q, propose_best=True, optimization_settings=settings)
    torch.testing.assert_close(selected[0], best)
    if unique:
        assert len(selected.unique(dim=0)) == q
    assert len(queries) == (2 if not unique and q > 1 else 1)
    torch.testing.assert_close(queries[0], pool)
    assert sample_shapes == ([torch.Size([1])] * (q - 1) if unique else ([torch.Size([q - 1])] if q > 1 else []))
    if not unique and q > 1:
        assert len(queries[1]) == len(pool) - 1
        assert not (queries[1] == best).all(-1).any()
    if q > 1:
        assert not (selected[1:] == best).all(-1).any()


@pytest.mark.parametrize("q,size", [(2, 1024), (300, 1200)])
def test_ts_default_pool_heuristic(ts_wrapper, ts_model, monkeypatch, q, size):
    calls = []

    def posterior(X, observation_noise=False):
        assert len(X) == size and observation_noise is False
        calls.append("posterior")

        def rsample(sample_shape):
            assert sample_shape == torch.Size([1])
            calls.append("single draw")
            return X.new_zeros(1, len(X), 1)

        return SimpleNamespace(rsample=rsample)

    monkeypatch.setattr(ts_model, "posterior", posterior)
    settings = replace(ts_wrapper._resolve_optimization_settings(), ts_candidate_pool_size=None)
    ts_wrapper.get_candidates(ts_model, "TS", q, optimization_settings=settings)
    assert calls == ["posterior"] + ["single draw"] * q


@pytest.mark.parametrize("options,match", [
    ({"q": 0}, "batch size"), ({"q": True}, "batch size"),
    ({"random_seed": -1}, "random_seed"), ({"random_seed": 2**32}, "random_seed"),
    ({"risk_objective": object()}, "does not support"),
    ({"fidelity_cost": [1, 10]}, "does not support"),
])
def test_ts_invalid_arguments(ts_wrapper, ts_model, options, match):
    kwargs = {"q": 2}
    kwargs.update(options)
    with pytest.raises(ValueError, match=match):
        ts_wrapper.get_candidates(ts_model, "TS", **kwargs)


@pytest.mark.parametrize("size", [0, 1.5, True, 1])
def test_ts_invalid_pool(ts_wrapper, ts_model, size):
    settings = replace(ts_wrapper._resolve_optimization_settings(), ts_candidate_pool_size=size)
    with pytest.raises(ValueError, match="pool"):
        ts_wrapper.get_candidates(ts_model, "TS", 2, optimization_settings=settings)


def test_ts_rejects_duplicate_pool_and_unsupported_configurations(ts_wrapper, ts_model, monkeypatch):
    import deepopt.models as models
    from deepopt.models import AcquisitionOptimizationConstraints

    with pytest.raises(ValueError, match="does not support"):
        ts_wrapper.get_candidates(ts_model, "TS", 2, optimization_constraints=AcquisitionOptimizationConstraints())
    for field, value, message in [("multi_fidelity", True, "single-fidelity"),
                                  ("output_dim", 2, "single objective"),
                                  ("bounds", torch.tensor([[0., 0.], [0., 1.]]), "box bounds")]:
        with monkeypatch.context() as patch:
            patch.setattr(ts_wrapper, field, value)
            with pytest.raises(ValueError, match=message):
                ts_wrapper.get_candidates(ts_model, "TS", 2)
    with monkeypatch.context() as patch:
        patch.setitem(ts_wrapper.config_settings.config_settings, "model_type", "TabPFN")
        with pytest.raises(ValueError, match="GP, delUQ, and nnEnsemble"):
            ts_wrapper.get_candidates(ts_model, "TS", 2)
    monkeypatch.setattr(models, "draw_sobol_samples", lambda **kwargs: torch.zeros(16, 1, 2))
    with pytest.raises(ValueError, match="distinct"):
        ts_wrapper.get_candidates(ts_model, "TS", 2)


@pytest.mark.parametrize("method,supplied,expected", [
    ("TS", {}, None), ("EI", {}, [1., 10.]),
    ("EI", {"fidelity_cost": None}, None), ("KG", {"fidelity_cost": [3., 8.]}, [3., 8.]),
])
def test_ts_fidelity_cost_default_does_not_change_other_methods(ts_wrapper, ts_model, tmp_path, monkeypatch,
                                                               method, supplied, expected):
    captured = {}
    monkeypatch.setattr(ts_wrapper, "load_model", lambda **kwargs: ts_model)

    def candidates(**kwargs):
        captured.update(kwargs)
        return torch.zeros(2, 2), None

    monkeypatch.setattr(ts_wrapper, "get_candidates", candidates)
    ts_wrapper.optimize(str(tmp_path / "out.npy"), "unused.pt", method, **supplied)
    if expected is None:
        assert captured["fidelity_cost"] is None
    else:
        np.testing.assert_array_equal(captured["fidelity_cost"], expected)


@pytest.mark.parametrize("unique", [True, False])
def test_ts_checkpoint_and_cli_consistency(ts_wrapper, tmp_path, unique):
    from deepopt.deepopt_cli import deepopt_cli
    from deepopt.models import load_deepopt_wrapper

    checkpoint = tmp_path / "gp.pt"
    ts_wrapper.train(str(checkpoint))
    loaded = load_deepopt_wrapper(str(checkpoint), device="cpu")
    loaded.config_settings.set_setting("optimization", {"ts_candidate_pool_size": 32, "ts_unique": unique})
    config = tmp_path / "ts.yaml"
    config.write_text(f"optimization:\n  ts_unique: {str(unique).lower()}\n  ts_candidate_pool_size: 32\n")
    python_output = tmp_path / "python.npy"
    loaded.optimize(str(python_output), str(checkpoint), "TS", num_candidates=4, random_seed=37)
    result = CliRunner().invoke(deepopt_cli, [
        "optimize", "-l", str(checkpoint), "-o", str(tmp_path / "cli.npy"), "-a", "TS", "-q", "4",
        "--config-file", str(config), "--random-seed", "37", "--device", "cpu",
        "--integer-fidelities", "--fidelity-cost", "[1,10]",  # existing SF CLI ignores these
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    np.testing.assert_array_equal(np.load(python_output), np.load(tmp_path / "cli.npy"))


def test_checkpoint_ts_pool_setting_allows_ts_and_ei(ts_wrapper, tmp_path):
    from deepopt.deepopt_cli import deepopt_cli
    from deepopt.models import load_deepopt_wrapper

    optimization = ts_wrapper.config_settings.get_setting("optimization").copy()
    optimization.update(num_restarts_high=1, raw_samples_high=16, batch_limit_high=1,
                        maxiter=20, torch_num_threads=2)
    ts_wrapper.config_settings.set_setting("optimization", optimization)
    checkpoint = tmp_path / "gp.pt"
    ts_wrapper.train(str(checkpoint))
    loaded = load_deepopt_wrapper(str(checkpoint), device="cpu")
    assert loaded.config_settings.get_setting("optimization")["ts_candidate_pool_size"] == 16

    runner = CliRunner()
    for method in ("TS", "EI"):
        python_output = tmp_path / f"python-{method}.npy"
        loaded.optimize(str(python_output), str(checkpoint), method, num_candidates=1)
        cli_output = tmp_path / f"cli-{method}.npy"
        result = runner.invoke(deepopt_cli, [
            "optimize", "-l", str(checkpoint), "-o", str(cli_output),
            "-a", method, "-q", "1", "--device", "cpu",  # no TS-specific flags
        ])
        assert result.exit_code == 0, (result.output, result.exception)
        for output in (python_output, cli_output):
            candidates = np.load(output)
            assert candidates.shape == (1, 2) and np.isfinite(candidates).all()
            assert (candidates >= [0., 0.]).all() and (candidates <= [2., 4.]).all()

    rejected_output = tmp_path / "rejected.npy"
    result = runner.invoke(deepopt_cli, [
        "optimize", "-l", str(checkpoint), "-o", str(rejected_output), "-a", "EI",
        "--ts-candidate-pool-size", "16",
    ])
    assert result.exit_code == 2
    assert "--ts-candidate-pool-size requires --acq-method TS" in result.output
    assert not rejected_output.exists()


@pytest.mark.parametrize("risk_args,expected", [([], None), (["--risk-measure", "VaR"], "VaR"),
                                                  (["--risk-level", ".9"], None)])
def test_ts_cli_preprocessing(monkeypatch, tmp_path, risk_args, expected):
    import sys
    from deepopt.configuration import ConfigSettings
    from deepopt.deepopt_cli import deepopt_cli

    captured = {}
    model = SimpleNamespace(multi_fidelity=False, config_settings=ConfigSettings("GP"),
                            optimize=lambda **kwargs: captured.update(kwargs))
    monkeypatch.setitem(sys.modules, "deepopt.models", SimpleNamespace(
        AcquisitionOptimizationConstraints=SimpleNamespace,
        get_checkpoint_metadata=lambda path: {"model_type": "GP"},
        load_deepopt_wrapper=lambda *args, **kwargs: model,
    ))
    checkpoint = tmp_path / "gp.pt"
    checkpoint.touch()
    result = CliRunner().invoke(deepopt_cli, [
        "optimize", "-l", str(checkpoint), "-o", str(tmp_path / "out.npy"), "-a", "TS",
        "--ts-candidate-pool-size", "32", "--random-seed", "37",
        "--integer-fidelities", "--fidelity-cost", "[1,10]", *risk_args,
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    assert captured["risk_measure"] == expected and captured["x_stddev"] is None
    assert captured["fidelity_cost"] is None and captured["integer_fidelities"] is False
    assert captured["random_seed"] == 37
    assert model.config_settings.get_setting("optimization")["ts_candidate_pool_size"] == 32


def _nn_ts_wrapper(model_type, data_file, tmp_path, nn_config):
    """Build a tiny NN wrapper plus a self-describing checkpoint without Ray or real training."""
    from deepopt.configuration import ConfigSettings
    from deepopt.deltaenc import DeltaEnc
    from deepopt.models import DelUQModel, NNEnsembleModel
    from deepopt.surrogate_utils import MLP, create_optimizer

    config = ConfigSettings(model_type)
    config.config_settings.update(nn_config)
    config.set_setting("optimization", {"ts_candidate_pool_size": 16})
    wrapper_cls = NNEnsembleModel if model_type == "nnEnsemble" else DelUQModel
    wrapper = wrapper_cls(data_file=str(data_file), bounds=[[0., 0.], [2., 4.]],
                          config_settings=config, device="cpu", random_seed=17)
    checkpoint = tmp_path / f"{model_type}.ckpt"
    torch.manual_seed(0)
    if model_type == "nnEnsemble":
        wrapper.train(str(checkpoint))  # n_epochs=0: no fitting
    else:
        network = MLP(config=config, unc_type="deltaenc", input_dim=2, output_dim=1, device="cpu")
        DeltaEnc(network=network, config=config, optimizer=create_optimizer(network, config),
                 X_train=wrapper.full_train_X, y_train=wrapper.full_train_Y, target=wrapper.target,
                 output_scaler=wrapper.output_scaler, input_scaler=wrapper.input_scaler,
                 ).save_ckpt(str(tmp_path), model_type, checkpoint_metadata=wrapper._checkpoint_metadata())
    return wrapper, checkpoint


@pytest.mark.parametrize("model_type", ["nnEnsemble", "delUQ"])
@pytest.mark.parametrize("unique", [True, False])
@pytest.mark.parametrize("q,propose_best", [(1, False), (3, False), (3, True)])
def test_ts_nn_surrogates(model_type, unique, q, propose_best, single_fidelity_data_file, tmp_path,
                          minimal_nn_config, monkeypatch):
    import deepopt.models as models
    from deepopt.models import load_deepopt_wrapper

    nn_config = dict(minimal_nn_config, n_estimators=4)
    _, checkpoint = _nn_ts_wrapper(model_type, single_fidelity_data_file, tmp_path, nn_config)
    loaded = load_deepopt_wrapper(str(checkpoint), device="cpu")
    loaded.config_settings.set_setting("optimization", {"ts_candidate_pool_size": 16, "ts_unique": unique})

    def forbidden(*args, **kwargs):
        raise AssertionError("TS must not call a continuous acquisition optimizer.")

    monkeypatch.setattr(models, "optimize_acqf", forbidden)
    monkeypatch.setattr(models, "optimize_acqf_mixed", forbidden)
    model = loaded.load_model(str(checkpoint))
    candidates, acq_value = loaded.get_candidates(model, "TS", q, propose_best=propose_best, random_seed=5)
    assert acq_value is None and candidates.shape == (q, 2)
    pool = models.draw_sobol_samples(bounds=torch.tensor([[0., 0.], [1., 1.]]), n=16, q=1, seed=5).squeeze(-2)
    assert all((pool == candidate).all(-1).any() for candidate in candidates)
    if unique:
        assert len(torch.unique(candidates, dim=0)) == q
    repeat, _ = loaded.get_candidates(loaded.load_model(str(checkpoint)), "TS", q,
                                      propose_best=propose_best, random_seed=5)
    torch.testing.assert_close(candidates, repeat)

    outputs = {}
    for name in ("first", "second"):
        outputs[name] = tmp_path / f"{name}.npy"
        loaded.optimize(str(outputs[name]), str(checkpoint), "TS", num_candidates=q,
                        propose_best=propose_best, random_seed=11)
    saved = np.load(outputs["first"])
    assert saved.shape == (q, 2) and np.isfinite(saved).all()
    assert (saved >= [0., 0.]).all() and (saved <= [2., 4.]).all()
    np.testing.assert_array_equal(saved, np.load(outputs["second"]))


@pytest.mark.parametrize("model_type", ["nnEnsemble", "delUQ"])
def test_ts_nn_cli_matches_python(model_type, single_fidelity_data_file, tmp_path, minimal_nn_config):
    from deepopt.deepopt_cli import deepopt_cli
    from deepopt.models import load_deepopt_wrapper

    _, checkpoint = _nn_ts_wrapper(model_type, single_fidelity_data_file, tmp_path,
                                   dict(minimal_nn_config, n_estimators=4))
    python_output = tmp_path / "python.npy"
    load_deepopt_wrapper(str(checkpoint), device="cpu").optimize(
        str(python_output), str(checkpoint), "TS", num_candidates=2, random_seed=37)
    result = CliRunner().invoke(deepopt_cli, [
        "optimize", "-l", str(checkpoint), "-o", str(tmp_path / "cli.npy"), "-a", "TS", "-q", "2",
        "--random-seed", "37", "--device", "cpu",
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    np.testing.assert_array_equal(np.load(python_output), np.load(tmp_path / "cli.npy"))


@pytest.mark.parametrize("model_type,multi_fidelity,match", [
    ("GP", True, "single-fidelity"), ("nnEnsemble", True, "single-fidelity"),
    ("delUQ", True, "single-fidelity"), ("TabPFN", False, "GP, delUQ, and nnEnsemble"),
])
def test_ts_optimize_rejects_before_loading_checkpoint(ts_wrapper, tmp_path, monkeypatch,
                                                       model_type, multi_fidelity, match):
    def forbidden(**kwargs):
        raise AssertionError("Unsupported TS requests must fail before loading the checkpoint.")

    monkeypatch.setattr(ts_wrapper, "load_model", forbidden)
    monkeypatch.setattr(ts_wrapper, "multi_fidelity", multi_fidelity)
    monkeypatch.setitem(ts_wrapper.config_settings.config_settings, "model_type", model_type)
    with pytest.raises(ValueError, match=match):
        ts_wrapper.optimize(str(tmp_path / "out.npy"), "unused.pt", "TS")
    assert not (tmp_path / "out.npy").exists()


def test_ts_rejects_real_multi_fidelity_gp(multi_fidelity_data_file, tmp_path):
    from deepopt.configuration import ConfigSettings
    from deepopt.deepopt_cli import deepopt_cli
    from deepopt.models import GPModel

    wrapper = GPModel(data_file=str(multi_fidelity_data_file), bounds=[[0., 0., 0.], [1., 1., 1.]],
                      config_settings=ConfigSettings("GP"), device="cpu", multi_fidelity=True)
    with pytest.raises(ValueError, match="single-fidelity"):
        wrapper.get_candidates(None, "TS", 2)
    checkpoint = tmp_path / "mf_gp.pt"
    wrapper.train(str(checkpoint))
    result = CliRunner().invoke(deepopt_cli, [
        "optimize", "-l", str(checkpoint), "-o", str(tmp_path / "out.npy"), "-a", "TS", "--device", "cpu",
    ])
    assert result.exit_code == 2
    assert "TS supports only single-fidelity optimization" in result.output
    assert not (tmp_path / "out.npy").exists()


@pytest.mark.parametrize("model_type,multi_fidelity,message", [
    ("GP", True, "TS supports only single-fidelity optimization"),
    ("nnEnsemble", True, "TS supports only single-fidelity optimization"),
    ("TabPFN", False, "TS supports only GP, delUQ, and nnEnsemble models (got TabPFN)"),
])
def test_ts_cli_rejects_unsupported_before_optimize(monkeypatch, tmp_path, model_type, multi_fidelity, message):
    import sys
    from deepopt.configuration import ConfigSettings
    from deepopt.deepopt_cli import deepopt_cli

    model = SimpleNamespace(multi_fidelity=multi_fidelity, config_settings=ConfigSettings(model_type),
                            optimize=lambda **kwargs: pytest.fail("optimize must not run"))
    monkeypatch.setitem(sys.modules, "deepopt.models", SimpleNamespace(
        AcquisitionOptimizationConstraints=SimpleNamespace,
        get_checkpoint_metadata=lambda path: {"model_type": model_type},
        load_deepopt_wrapper=lambda *args, **kwargs: model,
    ))
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    result = CliRunner().invoke(deepopt_cli, [
        "optimize", "-l", str(checkpoint), "-o", str(tmp_path / "out.npy"), "-a", "TS",
    ])
    assert result.exit_code == 2
    assert message in result.output
