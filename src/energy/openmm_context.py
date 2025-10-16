from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Optional


def ensure_openmm_available() -> ModuleType:
    spec = importlib.util.find_spec("openmm")
    if spec is None:
        raise ModuleNotFoundError("OpenMM (openmm) is required but not installed.")
    module = importlib.import_module("openmm")
    try:
        importlib.import_module("openmm.app")
        importlib.import_module("openmm.unit")
    except ImportError as exc:
        raise ModuleNotFoundError("OpenMM app/unit submodules are required") from exc
    return module


@dataclass(frozen=True)
class OpenMMConfig:
    forcefield_files: tuple[str, ...] = ("amber14-all.xml", "implicit/obc1.xml")
    temperature_kelvin: float = 310.0
    friction_per_ps: float = 0.3
    timestep_fs: float = 1.0
    nonbonded_method: str = "CutoffNonPeriodic"
    nonbonded_cutoff_nm: float = 2.0


class OpenMMEnergyContext:
    def __init__(self, config: Optional[OpenMMConfig] = None, module: Any = None) -> None:
        self.config = config or OpenMMConfig()
        if module is None:
            self._openmm = ensure_openmm_available()
            self._app = importlib.import_module("openmm.app")
            self._unit = importlib.import_module("openmm.unit")
        else:
            self._openmm = module
            self._app = module.app
            self._unit = module.unit

    def create_integrator(self) -> Any:
        cfg = self.config
        return self._openmm.LangevinMiddleIntegrator(
            cfg.temperature_kelvin * self._unit.kelvin,
            cfg.friction_per_ps / self._unit.picosecond,
            cfg.timestep_fs * self._unit.femtosecond,
        )

    def create_forcefield(self) -> Any:
        return self._app.ForceField(*self.config.forcefield_files)

    def create_system(self, topology: Any) -> Any:
        forcefield = self.create_forcefield()
        method = getattr(self._app, self.config.nonbonded_method)
        cutoff = self.config.nonbonded_cutoff_nm * self._unit.nanometer
        return forcefield.createSystem(
            topology,
            nonbondedMethod=method,
            nonbondedCutoff=cutoff,
            constraints=None,
        )

    def create_simulation(self, topology: Any) -> Any:
        system = self.create_system(topology)
        integrator = self.create_integrator()
        return self._app.Simulation(topology, system, integrator)

    def compute_potential_energy(self, simulation: Any, positions: Any) -> Any:
        simulation.context.setPositions(positions)
        state = simulation.context.getState(getEnergy=True)
        return state.getPotentialEnergy()
