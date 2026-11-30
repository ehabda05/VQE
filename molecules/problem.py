from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.transformers import ActiveSpaceTransformer
from qiskit_nature.second_q.circuit.library import HartreeFock, UCCSD
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit_nature.units import DistanceUnit
from algorithms.shot_model import ShotModel
from algorithms.excitation_pool import build_sector_basis, build_sector_hamiltonian, build_hartree_fock_vector, build_gsd_pool, solve_exact_in_sector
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


# Prepares everything lazy ADAPT-VQE needs at one geometry: the sector Hamiltonian, Hartree-Fock vector,
# excitation pool, shot model and exact ground energy
def prepare_lazy_adapt_problem(molecule, active_electrons=None, active_orbitals=None, readout_error=0.0):
    problem, mapper, q_hamiltonian, _ = prepare_problem(
        molecule=molecule,
        active_electrons=active_electrons,
        active_orbitals=active_orbitals
    )
    sector = build_sector_basis(problem)
    hamiltonian = build_sector_hamiltonian(q_hamiltonian, sector)
    hf_vector = build_hartree_fock_vector(problem, sector)
    pool = build_gsd_pool(problem, mapper, sector)
    shot_model = ShotModel(q_hamiltonian, pool, readout_error=readout_error)
    exact_ground_energy = solve_exact_in_sector(hamiltonian)

    return problem, q_hamiltonian, hamiltonian, hf_vector, pool, shot_model, exact_ground_energy