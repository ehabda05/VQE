from dataclasses import dataclass
from itertools import combinations
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from qiskit_nature.second_q.operators import FermionicOp


# Excitation operator stored as a matrix on the molecule's particle-number sector
@dataclass
class Excitation:
    label: str
    generator: sp.csr_matrix          # anti-Hermitian A = T - T^dagger, with A^3 = -A
    generator_squared: sp.csr_matrix  # A @ A, so exp(theta A) = I + sin(theta) A + (1 - cos(theta)) A^2
    pauli_op: object                  # Hermitian qubit operator iA (used for measurement costs)
    num_cnots: int                    # CNOTs of its Pauli-gadget circuit, 2(w - 1) per Pauli string

# Lists the computational basis states with the molecule's number of alpha and beta electrons
# Qubits 0..n-1 are alpha spin orbitals and n..2n-1 are beta (Qiskit Nature Jordan-Wigner order)
def build_sector_basis(problem):
    num_orbitals = problem.num_spatial_orbitals
    num_alpha, num_beta = problem.num_particles
    states = []

    for alpha in combinations(range(num_orbitals), num_alpha):
        alpha_bits = sum(1 << i for i in alpha)
        for beta in combinations(range(num_orbitals), num_beta):
            beta_bits = sum(1 << (num_orbitals + i) for i in beta)
            states.append(alpha_bits | beta_bits)

    return np.array(sorted(states))

# Restricts a sparse qubit matrix to the particle-number sector, keeping it real when possible
def restrict_to_sector(matrix, sector):
    matrix = matrix[sector][:, sector].tocsr()

    if matrix.nnz == 0 or np.allclose(matrix.imag.data, 0):
        matrix = matrix.real.tocsr()

    return matrix

# Builds the Hamiltonian matrix on the particle-number sector
def build_sector_hamiltonian(qubit_hamiltonian, sector):
    return restrict_to_sector(qubit_hamiltonian.to_matrix(sparse=True), sector)

# Builds the Hartree-Fock state as a vector in the sector basis
def build_hartree_fock_vector(problem, sector):
    num_orbitals = problem.num_spatial_orbitals
    num_alpha, num_beta = problem.num_particles
    hf_bits = sum(1 << i for i in range(num_alpha)) | sum(1 << (num_orbitals + i) for i in range(num_beta))

    hf_vector = np.zeros(len(sector))
    hf_vector[np.searchsorted(sector, hf_bits)] = 1.0

    return hf_vector

# Finds the exact ground-state energy inside the sector (FCI in the active space)
def solve_exact_in_sector(sector_hamiltonian):
    if sector_hamiltonian.shape[0] > 2:
        return float(eigsh(sector_hamiltonian, k=1, which="SA")[0][0])

    return float(np.linalg.eigvalsh(sector_hamiltonian.toarray())[0])

# Lists all spin-preserving generalized single and double excitations
def generalized_excitations(num_spatial_orbitals):
    num_spin_orbitals = 2 * num_spatial_orbitals

    def spin(p):
        return 0 if p < num_spatial_orbitals else 1

    excitations = []

    for p, q in combinations(range(num_spin_orbitals), 2):
        if spin(p) == spin(q):
            excitations.append(((p,), (q,)))

    pairs = list(combinations(range(num_spin_orbitals), 2))
    for i, (p, q) in enumerate(pairs):
        for r, s in pairs[i + 1:]:
            if {p, q} & {r, s}:
                continue
            if sorted([spin(p), spin(q)]) != sorted([spin(r), spin(s)]):
                continue
            excitations.append(((p, q), (r, s)))

    return excitations

# Builds one excitation operator A = T - T^dagger, with T moving electrons from occupied to virtual spin orbitals
def build_excitation(occupied, virtual, num_spin_orbitals, sector, mapper):
    label = " ".join([f"+_{v}" for v in virtual] + [f"-_{o}" for o in occupied])
    excitation = FermionicOp({label: 1.0}, num_spin_orbitals=num_spin_orbitals)
    generator = excitation - excitation.adjoint()

    pauli_op = mapper.map(1j * generator).simplify()
    weights = (pauli_op.paulis.x | pauli_op.paulis.z).sum(axis=1)
    num_cnots = int(np.sum(2 * np.maximum(weights - 1, 0)))

    matrix = restrict_to_sector(mapper.map(generator).to_matrix(sparse=True), sector)
    matrix.eliminate_zeros()

    return Excitation(
        label=f"{occupied}->{virtual}",
        generator=matrix,
        generator_squared=(matrix @ matrix).tocsr(),
        pauli_op=pauli_op,
        num_cnots=num_cnots,
    )

# Builds the generalized singles and doubles (GSD) pool, dropping operators that do nothing in the sector
def build_gsd_pool(problem, mapper, sector):
    num_spin_orbitals = 2 * problem.num_spatial_orbitals
    pool = []

    for occupied, virtual in generalized_excitations(problem.num_spatial_orbitals):
        excitation = build_excitation(occupied, virtual, num_spin_orbitals, sector, mapper)
        if excitation.generator.nnz:
            pool.append(excitation)

    return pool
