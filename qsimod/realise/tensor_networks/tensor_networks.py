from juliacall import Main as jl
from pathlib import Path

import juliapkg

from qsimod.parameters import ParameterSet
from qsimod.pauli import PauliSum
from qsimod.structure import Algebra
from qsimod.trotter.schedule import ProductFormulaModel

from qsimod.realise.hilbert import HilbertSpace
from qsimod.artifact import HamiltonianModel
from qsimod.symbolic import OpSymbol, OperatorSum

__all__ = [
    "run_TDVP",
    "run_TEBD"
]

jl.include(str(Path(__file__).parent/"time_evolution.jl"))

ALGEBRA_SITETYPE_MAPPING = {
    Algebra.SPIN_HALF: "S=1/2",
}

# Fermion site type ("Fermion")
FERMION_OPS: dict[OpSymbol, str] = {
    OpSymbol.CREATE: "Cdag",       # "cdag" / "Cdag" / "c†" are all accepted
    OpSymbol.ANNIHILATE: "C",      # "c" / "C"
    OpSymbol.NUMBER: "N",          # "n" / "N"
    OpSymbol.PARITY: "F",          # diag(1, -1) = 1 - 2n, the Jordan-Wigner factor
}

# Boson / qudit site type ("Boson" or "Qudit")
BOSON_OPS: dict[OpSymbol, str] = {
    OpSymbol.CREATE: "Adag",       # "adag" / "a†" also work
    OpSymbol.ANNIHILATE: "A",      # "a"
    OpSymbol.NUMBER: "N",          # "n"
}

# Spin-1/2 / qubit site types ("S=1/2" or "Qubit")
SPIN_HALF_OPS: dict[OpSymbol, str] = {
    OpSymbol.SPIN_Z: "Sz",
    OpSymbol.SPIN_PLUS: "S+",      # "Sp"
    OpSymbol.SPIN_MINUS: "S-",     # "Sm"
    OpSymbol.PAULI_X: "X",
    OpSymbol.PAULI_Y: "Y",
    OpSymbol.PAULI_Z: "Z",
    OpSymbol.SIGMA_PLUS: "S+",
    OpSymbol.SIGMA_MINUS: "S-",
}

# No built-in ITensors operator
CUSTOM_OPS = {OpSymbol.LINK_U, OpSymbol.LINK_U_DAGGER, OpSymbol.ELECTRIC_FIELD}

OPS_BY_SITETYPE: dict[str, dict[OpSymbol, str]] = {
    "Fermion": FERMION_OPS,
    "Boson": BOSON_OPS,
    "Qudit": BOSON_OPS,
    "S=1/2": SPIN_HALF_OPS,
    "Qubit": SPIN_HALF_OPS,
}

SITETYPES_WITH_DIMENSION = ["Boson", "Qudit"]

def get_sitetypes(space: HilbertSpace):
    algebra = space.spaces[0].algebra
    sitetype = ALGEBRA_SITETYPE_MAPPING.get(algebra, algebra.value)
    sitetype = sitetype[0].upper() + sitetype[1:]

    boson_dim = space.request.boson_cutoff + 1 if algebra in SITETYPES_WITH_DIMENSION else None
    
    return {
        "sitetype" : sitetype,
        "dim" : boson_dim
    }

def get_siteindex(index: int) -> int:
    return index+1

def get_opsum_from_pauliterm(operator: PauliSum):
    opsum = []
    for string, coefficient in operator.terms.items():
        term = [coefficient]
        for axe in string.axes:
            term.append(axe[1].value)
            term.append(get_siteindex(axe[0]))
        opsum.append(term)
    return opsum
    
def get_realised_opsum_trotter(hamiltonian_trotterised: ProductFormulaModel, parameters: ParameterSet, sites: dict):
    opsums = []

    for layer in hamiltonian_trotterised.layers.layers:
        layer_op = get_opsum_from_pauliterm(layer.operator)
        opsums.append(layer_op)

    return opsums

def get_realised_opsum(operator_sum: OperatorSum, parameters: ParameterSet, sites: dict):
    sitetype = sites["sitetype"]
    opsum = []
    for term in operator_sum.terms:
        coefficient = term.coefficient.evaluate(parameters)
        new_term = [coefficient]
        for op in term.operators:
            new_term.append(OPS_BY_SITETYPE[sitetype][op.symbol])
            new_term.append(get_siteindex(op.site))
        opsum.append(new_term)

    return opsum

def run_TDVP(
    hamiltonian: HamiltonianModel, 
    space: HilbertSpace,
    parameters:  dict[str, float],
    initial_state_config: tuple[int, ...],
    times: tuple[float, float], 
    observable: OperatorSum,
    truncation_limit: float = 1e-10) -> list[list[float]]:
    
    sites = get_sitetypes(space)
    system_args = {
        "sitetypes" : sites,
        "N" : len(space.sites),
        "hamiltonian" : get_realised_opsum(hamiltonian.hamiltonian, parameters, sites),
        "initial_state" : initial_state_config
    }
    simulation_args = {
        "observable" : get_realised_opsum(observable, hamiltonian.parameters, sites),
        "locality" : 2,
        "time_step" : times[0],
        "ttotal" : times[0]*times[1],
        "cutoff" : truncation_limit
    }
    return jl.run_TDVP(system_args, simulation_args)

def run_TEBD(
    hamiltonian_trotterised: ProductFormulaModel,
    space: HilbertSpace,
    initial_state_config: tuple[int, ...],
    times: tuple[float, float], 
    observable: OperatorSum,
    truncation_limit: float = 1e-12
) -> list[list[float]]:
    sites = get_sitetypes(space)
    system_args = {
        "sitetypes" : sites,
        "N" : len(space.sites),
        "hamiltonian" : get_realised_opsum_trotter(hamiltonian_trotterised, hamiltonian_trotterised.environment, sites),
        "initial_state" : initial_state_config
    }
    simulation_args = {
        "observable" : get_realised_opsum(observable, hamiltonian_trotterised.environment, sites),
        "time_step" : times[0],
        "ttotal" : times[0]*times[1],
        "cutoff" : truncation_limit
    }
    return jl.run_TEBD(system_args, simulation_args)