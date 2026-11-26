from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.transformers import ActiveSpaceTransformer
from qiskit_nature.second_q.circuit.library import HartreeFock, UCCSD
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit_nature.units import DistanceUnit
from .molecule import Molecule


# Reduces the problem to an active space if specified
def reduce_active_space(problem, num_electrons, num_spatial_orbitals):
    transformer = ActiveSpaceTransformer(num_electrons=num_electrons, num_spatial_orbitals=num_spatial_orbitals)
    return transformer.transform(problem)

# Prepares the electronic structure problem, qubit Hamiltonian, and ansatz for a given molecule
def build_electronic_problem(molecule: Molecule):
    driver = PySCFDriver(
        atom=molecule.to_pyscf_string(),
        basis=molecule.basis,
        charge=molecule.charge,
        spin=molecule.spin,
        unit=DistanceUnit.ANGSTROM
    )

    return driver.run()

# Builds the Hartree-Fock state for a given problem and mapper
def build_hartree_fock_state(problem, mapper):
    return HartreeFock(
        num_spatial_orbitals=problem.num_spatial_orbitals,
        num_particles=problem.num_particles,
        qubit_mapper=mapper,
    )

# Builds the UCCSD ansatz for a given problem and mapper
def build_uccsd_ansatz(problem, mapper):
    hf_state = build_hartree_fock_state(problem, mapper)

    return UCCSD(
        num_spatial_orbitals=problem.num_spatial_orbitals,
        num_particles=problem.num_particles,
        qubit_mapper=mapper,
        initial_state=hf_state,
    )

# Prepares the problem, mapper, qubit Hamiltonian, and ansatz for a given molecule and active space configuration
def prepare_problem(molecule, active_electrons=None, active_orbitals=None):
    mapper = JordanWignerMapper()
    problem = build_electronic_problem(molecule)

    if active_electrons is not None and active_orbitals is not None:
        problem = reduce_active_space(problem, num_electrons=active_electrons, num_spatial_orbitals=active_orbitals)

    fermionic_hamiltonian = problem.hamiltonian.second_q_op()
    qubit_hamiltonian = mapper.map(fermionic_hamiltonian)
    ansatz = build_uccsd_ansatz(problem, mapper)

    return problem, mapper, qubit_hamiltonian, ansatz