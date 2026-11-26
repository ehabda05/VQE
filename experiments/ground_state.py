import argparse
from qiskit_algorithms.optimizers import SLSQP
from algorithms.exact_solver import solve_exact
from algorithms.vqe import run_vqe
from molecules.problem import prepare_problem
from molecules import MOLECULES


# Read the molecule name from command line arguments
parser = argparse.ArgumentParser()
parser.add_argument("molecule", choices=MOLECULES.keys())
args = parser.parse_args()

config = MOLECULES[args.molecule]
molecule = config["molecule"]

# Prepare the problem, mapper, qubit Hamiltonian, and ansatz for the specified molecule and active space configuration
problem, mapper, q_hamiltonian, ansatz = prepare_problem(
    molecule=molecule, 
    active_electrons=config["active_electrons"], 
    active_orbitals=config["active_orbitals"]
)

# Solve the problem exactly using the exact solver
exact_result = solve_exact(problem, mapper)
exact_energy = exact_result.electronic_energies[0].real

# Use SLSQP optimizer for VQE with a maximum of 200 iterations
optimizer = SLSQP(maxiter=200)

# Run VQE to find the ground state energy of the qubit Hamiltonian using the specified ansatz and optimizer
vqe_result, energies = run_vqe(
    q_hamiltonian,
    ansatz,
    optimizer=optimizer,
    initial_point=[0.0] * ansatz.num_parameters
)

interpreted_vqe = problem.interpret(vqe_result)
vqe_energy = interpreted_vqe.electronic_energies[0].real

# Print the results
print(f"\n========== {molecule.name} ==========")
print(f"Spatial Orbitals: {problem.num_spatial_orbitals}")
print(f"Spin Orbitals: {2 * problem.num_spatial_orbitals}")
print(f"Particles: {problem.num_particles}")
print(f"Qubits: {q_hamiltonian.num_qubits}")
print(f"Ansatz Parameters: {ansatz.num_parameters}")

print(f"Raw VQE Eigenvalue:      {vqe_result.eigenvalue.real}")
print(f"VQE Electronic Energy:   {vqe_energy}")
print(f"Exact Electronic Energy: {exact_energy}")
print(f"Error: {abs(vqe_energy - exact_energy):.3e} Ha")
print(f"Evaluations: {len(energies)}")
print("========================================")