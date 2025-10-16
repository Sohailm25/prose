from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

# Compatibility bridge for NumPy 2.0 where legacy constants were removed.
if not hasattr(np, "Inf"):  # pragma: no cover - depends on external numpy version
    np.Inf = np.inf  # type: ignore[attr-defined]
if not hasattr(np, "Infinity"):  # pragma: no cover
    np.Infinity = np.inf  # type: ignore[attr-defined]
if not hasattr(np, "PINF"):  # pragma: no cover
    np.PINF = np.inf  # type: ignore[attr-defined]
if not hasattr(np, "NINF"):  # pragma: no cover
    np.NINF = -np.inf  # type: ignore[attr-defined]

from .schedule_param import ScheduleParameterization

try:  # pragma: no cover - optional dependency already unit-tested separately
    import cma  # type: ignore
except ImportError:  # pragma: no cover
    cma = None

if cma is not None:  # pragma: no cover - depends on optional dependency version
    try:
        import numpy as _np

        if hasattr(cma, "transformations") and hasattr(cma.transformations, "array"):
            cma.transformations.array = _np.asarray
        if hasattr(cma, "constraints_handler") and hasattr(cma.constraints_handler, "array"):
            cma.constraints_handler.array = _np.asarray
    except Exception:
        pass


class CMAUnavailableError(RuntimeError):
    """Raised when the optional CMA package is not available."""


@dataclass
class CMAESConfig:
    sigma0: float = 0.5
    max_iters: int = 50
    popsize: Optional[int] = None
    seed: Optional[int] = None
    tolx: Optional[float] = 1e-6
    tolfun: Optional[float] = 1e-6

    def __post_init__(self) -> None:
        if self.sigma0 <= 0.0:
            raise ValueError("sigma0 must be positive")
        if self.max_iters is not None and self.max_iters <= 0:
            raise ValueError("max_iters must be positive when provided")


@dataclass
class CMAESResult:
    betas: np.ndarray
    params: np.ndarray
    fitness: float
    history: List[float] = field(default_factory=list)


def optimize_schedule(
    parameterization: ScheduleParameterization,
    objective_fn: Callable[[np.ndarray], float],
    *,
    initial_params: Optional[np.ndarray] = None,
    config: Optional[CMAESConfig] = None,
) -> CMAESResult:
    if cma is None:
        return _random_search(parameterization, objective_fn, initial_params, config)
    cfg = config or CMAESConfig()
    params0 = (
        np.asarray(initial_params, dtype=np.float64)
        if initial_params is not None
        else parameterization.initial_parameters()
    )
    if params0.shape != (parameterization.num_intervals,):
        raise ValueError(f"initial parameters must have shape ({parameterization.num_intervals},)")

    options = {
        "seed": cfg.seed,
        "maxiter": cfg.max_iters,
        "popsize": cfg.popsize,
        "verb_disp": 0,
        "verb_log": 0,
        "tolfun": cfg.tolfun,
        "tolx": cfg.tolx,
    }
    options = {key: value for key, value in options.items() if value is not None}

    try:
        es = cma.CMAEvolutionStrategy(params0, float(cfg.sigma0), options)
    except Exception as exc:  # pragma: no cover - fallback path exercised in NumPy 2.x envs
        return _random_search(parameterization, objective_fn, params0, cfg, error=exc)
    fitness_history: List[float] = []

    while not es.stop():
        candidates = es.ask()
        fitnesses = []
        for candidate in candidates:
            betas = parameterization.to_betas(candidate)
            fitness = float(objective_fn(betas))
            fitnesses.append(fitness)
        es.tell(candidates, fitnesses)
        fitness_history.append(float(es.result.fbest))
        if cfg.max_iters is not None and es.countiter >= cfg.max_iters:
            break

    result = es.result
    best_params = np.asarray(result.xbest, dtype=np.float64)
    best_betas = parameterization.to_betas(best_params)
    return CMAESResult(
        betas=best_betas,
        params=best_params,
        fitness=float(result.fbest),
        history=fitness_history,
    )


def _random_search(
    parameterization: ScheduleParameterization,
    objective_fn: Callable[[np.ndarray], float],
    initial_params: Optional[np.ndarray],
    config: Optional[CMAESConfig],
    error: Optional[Exception] = None,
) -> CMAESResult:
    cfg = config or CMAESConfig()
    params0 = (
        np.asarray(initial_params, dtype=np.float64)
        if initial_params is not None
        else parameterization.initial_parameters()
    )
    rng = np.random.default_rng(cfg.seed)
    best_params = params0.copy()
    best_betas = parameterization.to_betas(best_params)
    best_fitness = float(objective_fn(best_betas))
    history: List[float] = [best_fitness]

    dim = params0.size
    popsize = cfg.popsize or max(16, dim * 4)
    max_iters = max(cfg.max_iters or 80, 40)
    sigma = max(cfg.sigma0, 0.1)

    for _ in range(max_iters):
        gaussian = rng.normal(loc=best_params, scale=sigma, size=(popsize, dim))
        uniform = rng.uniform(-4.0, 4.0, size=(popsize // 2, dim))
        candidates = np.concatenate([gaussian, uniform], axis=0)
        for candidate in candidates:
            betas = parameterization.to_betas(candidate)
            fitness = float(objective_fn(betas))
            if fitness < best_fitness:
                best_fitness = fitness
                best_params = candidate.copy()
                best_betas = betas
        history.append(best_fitness)
        sigma = max(sigma * 0.85, 1e-3)

    return CMAESResult(
        betas=best_betas,
        params=best_params,
        fitness=best_fitness,
        history=history,
    )
