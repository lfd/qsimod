"""Wrapper functions for the Julia TimeEvoTN submodule.

The TimeEvoTN submodule provides a Julia ITensors/ITensorMPS implementation of several
time evolution algorithms.
"""

from collections.abc import Mapping

from juliacall import Main as Jl

from qsimod.artifact import HamiltonianModel
from qsimod.pauli import PauliSum
from qsimod.realise.hilbert import HilbertSpace
from qsimod.scalar import NumericValue
from qsimod.structure import Algebra
from qsimod.symbolic import OperatorSum, OpSymbol
from qsimod.trotter.schedule import ProductFormulaModel

__all__ = ["run_tdvp", "run_tebd"]

Jl.seval("using TimeEvoTN")

ALGEBRA_SITETYPE_MAPPING = {
    Algebra.SPIN_HALF: "S=1/2",
}

# Fermion site type ("Fermion")
FERMION_OPS: dict[OpSymbol, str] = {
    OpSymbol.CREATE: "Cdag",
    OpSymbol.ANNIHILATE: "C",
    OpSymbol.NUMBER: "N",
    OpSymbol.PARITY: "F",
}

# Boson / qudit site type ("Boson" or "Qudit")
BOSON_OPS: dict[OpSymbol, str] = {
    OpSymbol.CREATE: "Adag",
    OpSymbol.ANNIHILATE: "A",
    OpSymbol.NUMBER: "N",
}

# Spin-1/2 / qubit site types ("S=1/2" or "Qubit")
SPIN_HALF_OPS: dict[OpSymbol, str] = {
    OpSymbol.SPIN_Z: "Sz",
    OpSymbol.SPIN_PLUS: "S+",
    OpSymbol.SPIN_MINUS: "S-",
    OpSymbol.PAULI_X: "X",
    OpSymbol.PAULI_Y: "Y",
    OpSymbol.PAULI_Z: "Z",
    OpSymbol.SIGMA_PLUS: "S+",
    OpSymbol.SIGMA_MINUS: "S-",
}

# No built-in ITensors operator, but currently not used in any hardware models
CUSTOM_OPS = {OpSymbol.LINK_U, OpSymbol.LINK_U_DAGGER, OpSymbol.ELECTRIC_FIELD}

OPS_BY_SITETYPE: dict[str, dict[OpSymbol, str]] = {
    "Fermion": FERMION_OPS,
    "Boson": BOSON_OPS,
    "Qudit": BOSON_OPS,
    "S=1/2": SPIN_HALF_OPS,
    "Qubit": SPIN_HALF_OPS,
}

SITETYPES_WITH_DIMENSION = ["Boson", "Qudit"]


def get_sitetypes(space: HilbertSpace) -> dict[str, int | str | None]:
    algebra = space.spaces[0].algebra
    sitetype = ALGEBRA_SITETYPE_MAPPING.get(algebra, algebra.value)
    sitetype = sitetype[0].upper() + sitetype[1:]

    boson_dim = space.request.boson_cutoff + 1 if algebra in SITETYPES_WITH_DIMENSION else None

    return {"sitetype": sitetype, "dim": boson_dim}


def get_siteindex(index: int) -> int:
    return index + 1


def get_opsum_from_pauliterm(operator: PauliSum) -> list[list[str | complex] | list[str | int]]:
    opsum = []
    for string, coefficient in operator.terms.items():
        term = [coefficient]
        for axe in string.axes:
            term.append(axe[1].value)
            term.append(get_siteindex(axe[0]))
        opsum.append(term)
    return opsum


def get_realised_opsum_trotter(
    hamiltonian_trotterised: ProductFormulaModel,
) -> list[list[list[str | complex] | list[str | int]]]:
    opsums = []

    for layer in hamiltonian_trotterised.layers.layers:
        layer_op = get_opsum_from_pauliterm(layer.operator)
        opsums.append(layer_op)

    return opsums


def get_realised_opsum(
    operator_sum: OperatorSum,
    parameters: Mapping[str, NumericValue],
    sites: dict[str, int | str | None],
) -> list[list[str | complex] | list[str | int]]:
    sitetype = sites["sitetype"]
    opsum = []
    if isinstance(sitetype, str):
        for term in operator_sum.terms:
            coefficient = term.coefficient.evaluate(parameters)
            new_term = [coefficient]
            for op in term.operators:
                new_term.append(OPS_BY_SITETYPE[sitetype][op.symbol])
                new_term.append(get_siteindex(op.site))
            opsum.append(new_term)

    return opsum


def run_tdvp(
    hamiltonian: HamiltonianModel,
    space: HilbertSpace,
    parameters: dict[str, float],
    initial_state_config: tuple[int, ...],
    times: tuple[float, float],
    observable: OperatorSum,
    truncation_limit: float = 1e-10,
) -> list[list[float]]:
    """Compute the time evolution of a Hamiltonian with the TDVP algorithm.

    Args:
        hamiltonian: Hamiltonian model to evolve.
        space: Hilbert space describing the system.
        parameters: Parameter values used to evaluate the Hamiltonian.
        initial_state_config: Local basis-state configuration of the initial state.
        times: Time step and number of steps, respectively.
        observable: Operator measued during the time evolution.
        truncation_limit: Tensor truncation cutoff passed to the TDVP solver.

    Returns:
        Nested lists of measured values at each site for each time step.

    """
    sites = get_sitetypes(space)
    system_args = {
        "sitetypes": sites,
        "N": len(space.sites),
        "hamiltonian": get_realised_opsum(hamiltonian.hamiltonian, parameters, sites),
        "initial_state": initial_state_config,
    }
    simulation_args = {
        "observable": get_realised_opsum(observable, parameters, sites),
        "locality": 2,
        "time_step": times[0],
        "ttotal": times[0] * times[1],
        "cutoff": truncation_limit,
    }
    return Jl.run_TDVP(system_args, simulation_args)


def run_tebd(
    hamiltonian_trotterised: ProductFormulaModel,
    space: HilbertSpace,
    initial_state_config: tuple[int, ...],
    times: tuple[float, float],
    observable: OperatorSum,
    truncation_limit: float = 1e-12,
) -> list[list[float]]:
    """Compute the time evolution of a trotterised hamiltonian using the TEBD algorithm.

    The description of the arguments and return value is the same as for
    [`run_TDVP`][qsimod.realise.tensor_networks.run_tdvp].
    In this case is the `hamiltonian` argument in `system_args` a list of lists of operator sums,
    which are applied in a trotteriesed way sequentially in TEBD.
    """
    sites = get_sitetypes(space)
    system_args = {
        "sitetypes": sites,
        "N": len(space.sites),
        "hamiltonian": get_realised_opsum_trotter(hamiltonian_trotterised),
        "initial_state": initial_state_config,
    }
    simulation_args = {
        "observable": get_realised_opsum(observable, hamiltonian_trotterised.environment(), sites),
        "time_step": times[0],
        "ttotal": times[0] * times[1],
        "cutoff": truncation_limit,
    }
    return Jl.run_TEBD(system_args, simulation_args)
