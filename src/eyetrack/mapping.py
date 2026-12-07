"""Gaze-to-screen mapping models (pure numpy).

Calibration maps normalized eye-pupil pixel coordinates (Nx2 inputs) to
normalized screen target coordinates (Nx2 targets). Two model kinds are
supported:

- ``affine``:   target = a0 + a1*u + a2*v          (3 basis terms)
- ``quadratic``: target = b0 + b1*u + b2*v + b3*u^2 + b4*u*v + b5*v^2 (6 terms)

Inputs are standardized internally (per-axis mean center, per-axis std scale)
before the basis is evaluated, so raw pixel-scale inputs are safe. Fitting is
ridge-regularized least squares where the penalty never applies to the
intercept term. The fitted model is a JSON-safe plain dict.

``select_model`` compares candidates by leave-one-target-out cross-validation
computed solely on the provided training data (no separate validation set):
the quadratic kind is only chosen when its CV median error is at least 20%
better than affine OLS AND there are at least 6 unique input coordinates;
otherwise the affine model is selected.

Scoring is Euclidean distance on the normalized target plane (both axes
normalized, so the score lives in normalized units; aspect-ratio handling is
the caller's responsibility).
"""

from __future__ import annotations

import numpy as np

__all__ = ["fit_model", "predict", "select_model", "leave_one_out", "KINDS", "RIDGE_CANDIDATES"]

KINDS = ("affine", "quadratic")

#: Minimum number of samples (and distinct input points) required per kind.
MIN_POINTS = {"affine": 3, "quadratic": 6}

#: Ridge values explored by :func:`select_model` for the quadratic kind.
RIDGE_CANDIDATES = (0.001, 0.01, 0.1, 1.0)

#: Quadratic must beat affine OLS by at least this fraction of CV median error.
QUADRATIC_MIN_IMPROVEMENT = 0.20

#: Minimum unique input coordinates required to consider the quadratic kind.
MIN_UNIQUE_FOR_QUADRATIC = 6

MODEL_KEYS = (
    "input_center",
    "input_scale",
    "coefficients",
    "kind",
    "ridge",
    "rank",
    "condition",
)


def _basis(u: np.ndarray, kind: str) -> np.ndarray:
    """Design matrix (n x k) from standardized coordinates ``u`` (n x 2)."""
    if kind == "affine":
        return np.column_stack([np.ones(u.shape[0]), u])
    if kind == "quadratic":
        uu, vv = u[:, 0], u[:, 1]
        return np.column_stack(
            [np.ones(u.shape[0]), uu, vv, uu * uu, uu * vv, vv * vv]
        )
    raise ValueError(f"unknown kind {kind!r}; expected one of {KINDS}")


def _as_xy(x, y) -> tuple[np.ndarray, np.ndarray]:
    """Validate shared shape/finiteness contract for (x, y) sample arrays."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError(f"x must be Nx2, got shape {x.shape}")
    if y.ndim != 2 or y.shape[1] != 2:
        raise ValueError(f"y must be Nx2, got shape {y.shape}")
    if x.shape[0] != y.shape[0]:
        raise ValueError(
            f"x and y must have the same number of rows, got {x.shape[0]} and {y.shape[0]}"
        )
    if x.shape[0] == 0:
        raise ValueError("x and y must contain at least one sample")
    if not np.isfinite(x).all():
        raise ValueError("x contains non-finite values")
    if not np.isfinite(y).all():
        raise ValueError("y contains non-finite values")
    return x, y


def fit_model(x, y, kind: str = "affine", ridge: float = 1e-3) -> dict:
    """Fit a gaze->target mapping and return a JSON-safe model dict.

    Parameters
    ----------
    x:
        Nx2 input eye-pupil pixel coordinates.
    y:
        Nx2 normalized screen target coordinates.
    kind:
        ``"affine"`` or ``"quadratic"``.
    ridge:
        Non-negative ridge penalty applied to all coefficients except the
        intercept (``ridge=0`` gives plain least squares).

    Returns
    -------
    dict with keys ``input_center``, ``input_scale``, ``coefficients``
    (k x 2, rows follow the basis order, columns are the two target axes),
    ``kind``, ``ridge``, ``rank``, ``condition``.

    Raises
    ------
    ValueError
        On bad kind/ridge, non-finite values, wrong shapes, too few or
        non-distinct samples, zero input scale, or a rank-deficient design.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; expected one of {KINDS}")
    ridge = float(ridge)
    if not np.isfinite(ridge) or ridge < 0.0:
        raise ValueError(f"ridge must be a finite non-negative number, got {ridge!r}")

    x, y = _as_xy(x, y)
    n = x.shape[0]
    min_points = MIN_POINTS[kind]
    if n < min_points:
        raise ValueError(
            f"{kind} model needs at least {min_points} samples, got {n}"
        )
    n_unique = int(np.unique(x, axis=0).shape[0])
    if n_unique < min_points:
        raise ValueError(
            f"{kind} model needs at least {min_points} distinct input points, "
            f"got {n_unique}"
        )

    center = x.mean(axis=0)
    scale = x.std(axis=0)
    if not np.isfinite(scale).all() or np.any(scale <= 0.0):
        raise ValueError(
            "degenerate input: zero scale (a coordinate is constant across samples)"
        )
    u = (x - center) / scale

    design = _basis(u, kind)
    n_terms = design.shape[1]
    rank = int(np.linalg.matrix_rank(design))
    if rank < n_terms:
        raise ValueError(
            f"rank-deficient design for {kind} model: rank {rank} < {n_terms} "
            f"required columns (input configuration is degenerate)"
        )

    penalty = np.eye(n_terms) * ridge
    penalty[0, 0] = 0.0  # never penalize the intercept
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    condition = float(np.linalg.cond(design))

    return {
        "input_center": [float(v) for v in center],
        "input_scale": [float(v) for v in scale],
        "coefficients": [[float(v) for v in row] for row in coefficients],
        "kind": kind,
        "ridge": ridge,
        "rank": rank,
        "condition": condition,
    }


def predict(model, x) -> np.ndarray:
    """Map Nx2 inputs through a fitted model, returning Nx2 targets."""
    if not isinstance(model, dict):
        raise ValueError("model must be the dict returned by fit_model")
    kind = model.get("kind")
    if kind not in KINDS:
        raise ValueError(f"unknown model kind {kind!r}; expected one of {KINDS}")

    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError(f"x must be Nx2, got shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("x contains non-finite values")
    if x.shape[0] == 0:
        return np.zeros((0, 2), dtype=float)

    center = np.asarray(model["input_center"], dtype=float)
    scale = np.asarray(model["input_scale"], dtype=float)
    if center.shape != (2,) or scale.shape != (2,):
        raise ValueError("model input_center/input_scale must each hold 2 values")
    if not np.isfinite(scale).all() or np.any(scale == 0.0):
        raise ValueError("model input_scale contains zero or non-finite values")

    u = (x - center) / scale
    coefficients = np.asarray(model["coefficients"], dtype=float)
    design = _basis(u, kind)
    if design.shape[1] != coefficients.shape[0]:
        raise ValueError(
            f"model coefficients have {coefficients.shape[0]} terms but the "
            f"{kind} basis needs {design.shape[1]}"
        )
    if coefficients.shape[1:] != (2,):
        raise ValueError("model coefficients must be k x 2")
    return design @ coefficients


def _cv_candidate(x: np.ndarray, y: np.ndarray, kind: str, ridge: float) -> dict:
    """Leave-one-target-out CV errors for one candidate, training data only."""
    n = x.shape[0]
    per_point = []
    failures = []
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        try:
            fold_model = fit_model(x[mask], y[mask], kind=kind, ridge=ridge)
            pred = predict(fold_model, x[i : i + 1])[0]
            error = float(np.linalg.norm(pred - y[i]))
        except ValueError as exc:
            failures.append({"index": int(i), "reason": str(exc)})
            error = None
        per_point.append({"index": int(i), "error": error})

    usable = [p["error"] for p in per_point if p["error"] is not None]
    ok = not failures and len(usable) == n
    entry = {
        "kind": kind,
        "ridge": float(ridge),
        "ok": bool(ok),
        "cv_errors": per_point,
        "cv_median_error": float(np.median(usable)) if usable else None,
        "cv_mean_error": float(np.mean(usable)) if usable else None,
        "n_failed_folds": len(failures),
        "failure": failures[0]["reason"] if failures else None,
    }
    return entry


def _rationale(
    affine: dict, best_quadratic: dict | None, n_unique: int, chosen_kind: str
) -> str:
    affine_median = affine["cv_median_error"]
    if chosen_kind == "quadratic":
        assert best_quadratic is not None and affine_median is not None
        gain = 1.0 - best_quadratic["cv_median_error"] / affine_median
        return (
            f"selected quadratic (ridge={best_quadratic['ridge']:g}): CV median "
            f"error {best_quadratic['cv_median_error']:.6g} is {gain * 100:.1f}% "
            f"better than affine OLS {affine_median:.6g} (>= 20% threshold) and "
            f"{n_unique} unique input coordinates >= "
            f"{MIN_UNIQUE_FOR_QUADRATIC}"
        )
    if best_quadratic is None:
        return (
            "selected affine OLS: every quadratic candidate failed rank checks "
            "during leave-one-target-out CV"
        )
    quad_median = best_quadratic["cv_median_error"]
    if quad_median is None:
        return "selected affine OLS: quadratic candidates produced no usable CV errors"
    if n_unique < MIN_UNIQUE_FOR_QUADRATIC:
        return (
            f"selected affine OLS: only {n_unique} unique input coordinates "
            f"(< {MIN_UNIQUE_FOR_QUADRATIC}), insufficient for a quadratic model"
        )
    gain = 1.0 - quad_median / affine_median
    return (
        f"selected affine OLS: best quadratic CV median error {quad_median:.6g} "
        f"improved over affine {affine_median:.6g} by only {gain * 100:.1f}% "
        f"(< 20% threshold)"
    )


def leave_one_out(model: dict, x, y) -> list[dict]:
    """Refit ``model``'s kind of mapping on all points but one and predict the one left out.

    Parameters
    ----------
    model:
        The fitted model; only its ``kind`` and ``ridge`` are used.
    x:
        Nx2 input points the model was fitted on.
    y:
        Nx2 targets in the model's output units, the same order as ``x``.

    Returns
    -------
    One entry per point, in order: ``{"model": refitted model}``, or ``{"error": reason}``
    when the refit is not possible (too few points, degenerate design). Calling
    :func:`predict` with the returned model on the left-out point gives the cross-validated
    estimate. This cross-validates the fitted points only; the kind of the model itself was
    chosen with all of them.
    """
    x, y = _as_xy(x, y)
    out: list[dict] = []
    for i in range(x.shape[0]):
        keep = np.ones(x.shape[0], dtype=bool)
        keep[i] = False
        try:
            out.append({"model": fit_model(x[keep], y[keep], kind=model["kind"], ridge=model["ridge"])})
        except (ValueError, KeyError) as exc:
            out.append({"error": str(exc)})
    return out


def select_model(x, y) -> tuple[dict, dict]:
    """Pick affine OLS vs quadratic ridge models using training data only.

    Candidates are compared by leave-one-target-out cross-validation on the
    given samples; each fold is rank-checked. The quadratic kind wins only if
    its CV median error is at least 20% better than affine OLS and there are
    at least 6 unique input coordinates. The returned model is refit on the
    full training set.

    Returns
    -------
    (model, report)
        ``model`` is a :func:`fit_model` dict; ``report`` is a JSON-safe dict
        with per-point CV errors for every candidate and the selection
        rationale. No separate validation data is used anywhere.
    """
    x, y = _as_xy(x, y)
    n = x.shape[0]
    if n < MIN_POINTS["affine"]:
        raise ValueError(
            f"select_model needs at least {MIN_POINTS['affine']} samples, got {n}"
        )
    n_unique = int(np.unique(x, axis=0).shape[0])

    candidates = [_cv_candidate(x, y, "affine", 0.0)]
    for ridge_value in RIDGE_CANDIDATES:
        candidates.append(_cv_candidate(x, y, "quadratic", float(ridge_value)))

    affine = candidates[0]
    if not affine["ok"] or affine["cv_median_error"] is None:
        raise ValueError(
            "affine OLS cross-validation failed: "
            + str(affine["failure"] or "no usable CV errors")
        )

    quadratic_candidates = [c for c in candidates[1:] if c["ok"]]
    best_quadratic = None
    if quadratic_candidates:
        best_quadratic = min(
            quadratic_candidates, key=lambda c: c["cv_median_error"]
        )

    chosen = affine
    chosen_kind = "affine"
    if best_quadratic is not None:
        quad_median = best_quadratic["cv_median_error"]
        enough_unique = n_unique >= MIN_UNIQUE_FOR_QUADRATIC
        big_gain = (
            quad_median is not None
            and quad_median
            <= (1.0 - QUADRATIC_MIN_IMPROVEMENT) * affine["cv_median_error"]
        )
        if enough_unique and big_gain:
            chosen = best_quadratic
            chosen_kind = "quadratic"

    model = fit_model(x, y, kind=chosen["kind"], ridge=chosen["ridge"])
    report = {
        "n_points": int(n),
        "n_unique_inputs": int(n_unique),
        "candidates": candidates,
        "chosen": {"kind": chosen["kind"], "ridge": float(chosen["ridge"])},
        "rationale": _rationale(affine, best_quadratic, n_unique, chosen_kind),
    }
    return model, report
