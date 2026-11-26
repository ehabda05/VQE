from qiskit_algorithms import VQE
from qiskit.primitives import StatevectorEstimator


# Runs the VQE algorithm to find the ground state energy of a given qubit Hamiltonian using a specified ansatz and optimizer
def run_vqe(qubit_hamiltonian, ansatz, optimizer, initial_point=None, estimator=None, transpiler=None):
    energies = []

    def callback(eval_count, parameters, mean, metadata,):
        energies.append(mean)

    if estimator is None:
        estimator = StatevectorEstimator()
    
    vqe = VQE(
        estimator=estimator,
        ansatz=ansatz,
        optimizer=optimizer,
        initial_point=initial_point,
        callback=callback,
        transpiler=transpiler
    )

    result = vqe.compute_minimum_eigenvalue(qubit_hamiltonian)

    return result, energies