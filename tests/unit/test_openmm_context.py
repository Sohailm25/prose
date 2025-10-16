from __future__ import annotations

import importlib
import types

import pytest

from src.energy.openmm_context import OpenMMConfig, OpenMMEnergyContext, ensure_openmm_available


class DummyUnit:
    def __init__(self, name: str) -> None:
        self.name = name

    def __rmul__(self, other):
        return (other, self.name)

    def __rtruediv__(self, other):
        return (other, self.name)


class DummyState:
    def getPotentialEnergy(self):
        return 42.0


class DummyContext:
    def __init__(self) -> None:
        self.positions = None

    def setPositions(self, positions):
        self.positions = positions

    def getState(self, getEnergy: bool):
        assert getEnergy is True
        return DummyState()


class DummySimulation:
    def __init__(self, topology, system, integrator) -> None:
        self.topology = topology
        self.system = system
        self.integrator = integrator
        self.context = DummyContext()


class DummyForceField:
    def __init__(self, *files) -> None:
        self.files = files

    def createSystem(self, topology, **kwargs):
        self.created_with = (topology, kwargs)
        return {"topology": topology, "kwargs": kwargs}


class DummyOpenMMModule(types.SimpleNamespace):
    def __init__(self):
        unit = types.SimpleNamespace(
            kelvin=DummyUnit("kelvin"),
            picosecond=DummyUnit("picosecond"),
            femtosecond=DummyUnit("femtosecond"),
            nanometer=DummyUnit("nanometer"),
        )

        forcefield_ref = {}

        def forcefield_factory(*files):
            ff = DummyForceField(*files)
            forcefield_ref["latest"] = ff
            return ff

        app = types.SimpleNamespace(
            ForceField=forcefield_factory,
            Simulation=lambda topology, system, integrator: DummySimulation(topology, system, integrator),
            CutoffNonPeriodic="CutoffNonPeriodic",
        )

        super().__init__(
            unit=unit,
            app=app,
            LangevinMiddleIntegrator=lambda *args: ("integrator", args),
        )
        self._forcefield_ref = forcefield_ref


@pytest.fixture()
def dummy_openmm() -> DummyOpenMMModule:
    return DummyOpenMMModule()


def test_ensure_openmm_available_imports_module(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy_module = types.ModuleType("openmm")

    def fake_find_spec(name: str):
        if name == "openmm":
            return object()
        return None

    dummy_app = types.SimpleNamespace()
    dummy_unit = types.SimpleNamespace()

    def fake_import_module(name: str):
        if name == "openmm":
            return dummy_module
        if name == "openmm.app":
            return dummy_app
        if name == "openmm.unit":
            return dummy_unit
        raise ImportError(name)

    monkeypatch.setattr(importlib, "import_module", fake_import_module)
    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)

    module = ensure_openmm_available()
    assert module is dummy_module


def test_ensure_openmm_available_raises_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)

    with pytest.raises(ModuleNotFoundError):
        ensure_openmm_available()


def test_openmm_energy_context_workflow(dummy_openmm: DummyOpenMMModule) -> None:
    context = OpenMMEnergyContext(OpenMMConfig(), module=dummy_openmm)
    topology = object()
    simulation = context.create_simulation(topology)
    assert isinstance(simulation, DummySimulation)

    energy = context.compute_potential_energy(simulation, positions=[[0.0]])
    assert simulation.context.positions == [[0.0]]
    assert energy == 42.0

    ff = dummy_openmm._forcefield_ref["latest"]
    assert ff.files == ("amber14-all.xml", "implicit/obc1.xml")
    _, kwargs = ff.created_with
    assert kwargs["nonbondedMethod"] == "CutoffNonPeriodic"
    assert kwargs["constraints"] is None
