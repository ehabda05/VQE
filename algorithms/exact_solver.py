from qiskit_algorithms import NumPyMinimumEigensolver
from qiskit_nature.second_q.algorithms import GroundStateEigensolver


# Solves the electronic structure problem exactly using a classical eigensolver
def solve_exact(problem, mapper):
    solver = GroundStateEigensolver(mapper, NumPyMinimumEigensolver())
    return solver.solve(problem)