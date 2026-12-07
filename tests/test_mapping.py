"""Tests for eyetrack.mapping (pure numpy gaze->screen mapping models)."""

import copy
import json

import numpy as np
import pytest

from eyetrack.mapping import (
    MODEL_KEYS,
    RIDGE_CANDIDATES,
    fit_model,
    predict,
    select_model,
)


def _jittered_grid_9(seed=0, pixel_scale=250.0, offset=(320.0, 240.0)):
    """3x3 grid of pupil-pixel-like inputs (9 targets, caller's N=9 layout)."""
    rng = np.random.default_rng(seed)
    grid = np.array([[i, j] for i in (-1.0, 0.0, 1.0) for j in (-1.0, 0.0, 1.0)])
    x = grid * pixel_scale + np.asarray(offset)
    return x, rng


# ---------------------------------------------------------------------------
# fit_model / predict
# ---------------------------------------------------------------------------


def test_affine_recovery_exact():
    rng = np.random.default_rng(42)
    x = rng.uniform(-400.0, 400.0, size=(25, 2))
    u, v = (x[:, 0] - 320.0) / 250.0, (x[:, 1] - 240.0) / 250.0
    y = np.column_stack([0.5 + 0.9 * u - 0.1 * v, 0.45 - 0.05 * u + 0.8 * v])

    model = fit_model(x, y, kind="affine", ridge=0.0)
    assert model["kind"] == "affine"
    assert model["rank"] == 3
    assert np.asarray(model["coefficients"]).shape == (3, 2)
    np.testing.assert_allclose(predict(model, x), y, atol=1e-10)
    assert np.isfinite(model["condition"]) and model["condition"] > 0


def test_affine_recovery_with_default_ridge():
    rng = np.random.default_rng(1)
    x = rng.uniform(0.0, 640.0, size=(30, 2))
    u = (x[:, 0] - x[:, 0].mean()) / x[:, 0].std()
    v = (x[:, 1] - x[:, 1].mean()) / x[:, 1].std()
    y = np.column_stack([0.3 + 0.7 * u + 0.2 * v, 0.6 - 0.1 * u + 0.9 * v])
    model = fit_model(x, y, kind="affine")  # default ridge=1e-3
    # ridge=1e-3 shrinks slopes by ~ridge/trace(AT A): small but non-zero bias.
    np.testing.assert_allclose(predict(model, x), y, atol=1e-4)


def test_quadratic_recovery_with_adequate_points():
    rng = np.random.default_rng(2)
    x = rng.uniform(-1.0, 1.0, size=(30, 2))
    u, v = x[:, 0], x[:, 1]
    y = np.column_stack(
        [0.5 + 0.9 * u - 0.2 * v + 0.3 * u**2 - 0.1 * u * v + 0.05 * v**2,
         0.4 - 0.3 * u + 0.8 * v + 0.02 * u**2 + 0.15 * u * v - 0.25 * v**2]
    )
    model = fit_model(x, y, kind="quadratic", ridge=1e-6)
    assert model["kind"] == "quadratic"
    assert model["rank"] == 6
    assert np.asarray(model["coefficients"]).shape == (6, 2)
    np.testing.assert_allclose(predict(model, x), y, atol=1e-6)


def test_quadratic_recovery_from_pixel_scale_inputs():
    x, rng = _jittered_grid_9(seed=3)
    x = x + rng.normal(0.0, 3.0, size=x.shape)  # not exactly a grid
    u = (x[:, 0] - x[:, 0].mean()) / x[:, 0].std()
    v = (x[:, 1] - x[:, 1].mean()) / x[:, 1].std()
    y = np.column_stack([0.5 + 0.4 * u + 0.25 * u**2, 0.5 - 0.35 * v + 0.2 * v**2])
    model = fit_model(x, y, kind="quadratic", ridge=1e-8)
    np.testing.assert_allclose(predict(model, x), y, atol=1e-6)


def test_ridge_penalty_excludes_intercept():
    rng = np.random.default_rng(4)
    x = rng.uniform(-1.0, 1.0, size=(20, 2))
    y = np.full((20, 2), 0.5)
    model = fit_model(x, y, kind="quadratic", ridge=1e6)
    coefficients = np.asarray(model["coefficients"])
    # Intercept is unpenalized, so it must land exactly on the constant target.
    np.testing.assert_allclose(coefficients[0], [0.5, 0.5], atol=1e-12)
    # All non-intercept terms are shrunk towards zero.
    np.testing.assert_allclose(coefficients[1:], 0.0, atol=1e-9)
    np.testing.assert_allclose(predict(model, x), y, atol=1e-9)


def test_rank_degenerate_inputs_raise():
    # Affine: collinear points -> rank 2 < 3.
    t = np.linspace(-1.0, 1.0, 8)
    line_x = np.column_stack([t, 2.0 * t + 1.0]) * 100.0
    line_y = np.column_stack([t, t]) * 0.5
    with pytest.raises(ValueError, match="rank"):
        fit_model(line_x, line_y, kind="affine")

    # Quadratic: 6 collinear points -> rank < 6.
    with pytest.raises(ValueError, match="rank"):
        fit_model(line_x[:6], line_y[:6], kind="quadratic")

    # Quadratic with only 5 points -> not enough samples.
    with pytest.raises(ValueError, match="at least 6"):
        fit_model(line_x[:5], line_y[:5], kind="quadratic")

    # Too few distinct input points (duplicates do not count).
    dup_x = np.vstack([line_x[:1]] * 3 + [line_x[1]])
    with pytest.raises(ValueError, match="distinct"):
        fit_model(dup_x, line_y[:4], kind="affine")

    # Zero scale: one coordinate constant across all samples.
    const_x = np.column_stack([np.zeros(5), np.linspace(-2.0, 2.0, 5)])
    with pytest.raises(ValueError, match="zero scale"):
        fit_model(const_x, line_y[:5], kind="affine")


def test_shape_and_value_validation():
    rng = np.random.default_rng(5)
    x_ok = rng.uniform(-1.0, 1.0, size=(10, 2))
    y_ok = rng.uniform(0.0, 1.0, size=(10, 2))

    with pytest.raises(ValueError, match="Nx2"):
        fit_model(x_ok[:, 0], y_ok, kind="affine")
    with pytest.raises(ValueError, match="Nx2"):
        fit_model(x_ok, y_ok[:, :1], kind="affine")
    with pytest.raises(ValueError, match="Nx2"):
        fit_model(x_ok.reshape(5, 4), y_ok, kind="affine")
    with pytest.raises(ValueError, match="same number of rows"):
        fit_model(x_ok[:7], y_ok, kind="affine")
    with pytest.raises(ValueError, match="non-finite"):
        bad = x_ok.copy()
        bad[0, 0] = np.nan
        fit_model(bad, y_ok, kind="affine")
    with pytest.raises(ValueError, match="non-finite"):
        bad_y = y_ok.copy()
        bad_y[3, 1] = np.inf
        fit_model(x_ok, bad_y, kind="affine")
    with pytest.raises(ValueError, match="unknown kind"):
        fit_model(x_ok, y_ok, kind="cubic")
    with pytest.raises(ValueError, match="ridge"):
        fit_model(x_ok, y_ok, kind="affine", ridge=-1.0)
    with pytest.raises(ValueError, match="at least 3"):
        fit_model(x_ok[:2], y_ok[:2], kind="affine")

    with pytest.raises(ValueError, match="Nx2"):
        predict(fit_model(x_ok, y_ok), x_ok[:, 0])
    with pytest.raises(ValueError, match="non-finite"):
        predict(fit_model(x_ok, y_ok), np.full((3, 2), np.nan))


def test_model_serialization_round_trip():
    rng = np.random.default_rng(6)
    x = rng.uniform(-300.0, 300.0, size=(15, 2))
    u, v = x[:, 0] / 300.0, x[:, 1] / 300.0
    y = np.column_stack([0.5 + 0.4 * u + 0.1 * u * v, 0.5 + 0.3 * v - 0.2 * u * v])
    model = fit_model(x, y, kind="quadratic", ridge=0.01)

    assert set(model.keys()) == set(MODEL_KEYS)
    payload = json.dumps(model)  # JSON-safe: no numpy scalars / inf / nan
    loaded = json.loads(payload)
    assert loaded == model
    assert loaded["kind"] == "quadratic"
    assert isinstance(loaded["rank"], int)
    np.testing.assert_allclose(
        predict(loaded, [[10.0, -20.0]]), predict(model, [[10.0, -20.0]])
    )


# ---------------------------------------------------------------------------
# select_model
# ---------------------------------------------------------------------------


def _targets_affine(x, noise_rng=None, noise=0.0):
    u = (x[:, 0] - x[:, 0].mean()) / x[:, 0].std()
    v = (x[:, 1] - x[:, 1].mean()) / x[:, 1].std()
    y = np.column_stack([0.5 + 0.8 * u + 0.1 * v, 0.5 - 0.1 * u + 0.85 * v])
    if noise_rng is not None and noise > 0.0:
        y = y + noise_rng.normal(0.0, noise, size=y.shape)
    return y


def _targets_quadratic(x):
    u = (x[:, 0] - x[:, 0].mean()) / x[:, 0].std()
    v = (x[:, 1] - x[:, 1].mean()) / x[:, 1].std()
    return np.column_stack(
        [0.5 + 0.6 * u + 0.4 * u**2 - 0.15 * v**2, 0.5 + 0.6 * v + 0.35 * v**2]
    )


def test_select_quadratic_when_clearly_better():
    x, rng = _jittered_grid_9(seed=11)
    x = x + rng.normal(0.0, 4.0, size=x.shape)
    y = _targets_quadratic(x)
    x_before = x.copy()

    model, report = select_model(x, y)

    assert model["kind"] == "quadratic"
    assert model["ridge"] in RIDGE_CANDIDATES
    assert report["chosen"] == {"kind": model["kind"], "ridge": model["ridge"]}
    # Model is a refit on the full training set only.
    assert model == fit_model(x, y, kind=model["kind"], ridge=model["ridge"])
    # 5 candidates: affine OLS + 4 quadratic ridge values, each with N=9 errors.
    assert len(report["candidates"]) == 1 + len(RIDGE_CANDIDATES)
    for candidate in report["candidates"]:
        assert [p["index"] for p in candidate["cv_errors"]] == list(range(9))
        assert candidate["ok"]
        assert candidate["cv_median_error"] is not None
        assert np.isfinite(candidate["cv_median_error"])
    quad = [c for c in report["candidates"] if c["kind"] == "quadratic"]
    affine = report["candidates"][0]
    assert quad and quad[0]["cv_median_error"] <= 0.8 * affine["cv_median_error"]
    assert "rationale" in report and "quadratic" in report["rationale"]
    np.testing.assert_array_equal(x, x_before)  # inputs never mutated
    json.dumps(report)  # report is JSON-safe


def test_select_affine_when_quadratic_not_20pct_better():
    x, rng = _jittered_grid_9(seed=12)
    x = x + rng.normal(0.0, 4.0, size=x.shape)
    y = _targets_affine(x, noise_rng=rng, noise=0.01)

    model, report = select_model(x, y)

    assert model["kind"] == "affine"
    assert report["chosen"] == {"kind": "affine", "ridge": 0.0}
    assert model == fit_model(x, y, kind="affine", ridge=0.0)
    affine = report["candidates"][0]
    best_quad = min(
        (c for c in report["candidates"][1:] if c["ok"]),
        key=lambda c: c["cv_median_error"],
    )
    assert best_quad["cv_median_error"] > 0.8 * affine["cv_median_error"]
    assert "affine" in report["rationale"]
    json.dumps(report)


def test_select_rejects_quadratic_with_too_few_unique_coords():
    # 9 samples but only 5 distinct input points: the quadratic kind is gated
    # (needs >= 6 unique coordinates), so affine must win.
    corners = np.array(
        [[0.0, 0.0], [100.0, 0.0], [0.0, 100.0], [100.0, 100.0]], dtype=float
    )
    x = np.vstack([corners, [[50.0, 50.0]], corners])  # 9 rows, 5 unique
    u = (x[:, 0] - x[:, 0].mean()) / x[:, 0].std()
    v = (x[:, 1] - x[:, 1].mean()) / x[:, 1].std()
    y = np.column_stack([0.5 + 0.7 * u, 0.5 + 0.7 * v])

    model, report = select_model(x, y)

    assert model["kind"] == "affine"
    assert report["n_points"] == 9
    assert report["n_unique_inputs"] == 5
    json.dumps(report)


def test_selection_uses_training_data_only():
    """No validation set is consulted: signature is (x, y) and the chosen
    model must be exactly the full-training refit of the winning candidate."""
    x, rng = _jittered_grid_9(seed=13)
    x = x + rng.normal(0.0, 4.0, size=x.shape)
    y = _targets_quadratic(x)
    x_copy, y_copy = copy.deepcopy(x), copy.deepcopy(y)

    model, report = select_model(x, y)

    np.testing.assert_array_equal(x, x_copy)
    np.testing.assert_array_equal(y, y_copy)
    assert model == fit_model(x, y, kind=report["chosen"]["kind"],
                              ridge=report["chosen"]["ridge"])
    # Every CV error in the report is computed at one of the 9 training points.
    for candidate in report["candidates"]:
        assert sorted(p["index"] for p in candidate["cv_errors"]) == list(range(9))
        for point in candidate["cv_errors"]:
            if point["error"] is not None:
                assert 0.0 <= point["error"]
    # The winning candidate's CV median must reproduce from the reported
    # per-point errors (report is self-contained, no hidden validation data).
    winner = next(
        c for c in report["candidates"]
        if c["kind"] == report["chosen"]["kind"]
        and c["ridge"] == report["chosen"]["ridge"]
    )
    errors = [p["error"] for p in winner["cv_errors"]]
    assert winner["cv_median_error"] == pytest.approx(float(np.median(errors)))


def test_select_model_rejects_bad_input():
    x, _ = _jittered_grid_9(seed=14)
    y = _targets_affine(x)
    with pytest.raises(ValueError):
        select_model(x[:2], y[:2])
    with pytest.raises(ValueError):
        select_model(np.full((9, 2), 5.0), y)  # zero scale inputs
