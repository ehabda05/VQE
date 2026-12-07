from qiskit_algorithms import NumPyMinimumEigensolver
from qiskit_nature.second_q.algorithms import GroundStateEigensolver


# Solves the electronic structure problem exactly using a classical eigensolver.
# The filter keeps the molecule's own electron numbers (and spin), the sector the UCCSD ansatz stays in;
# without it the solver searches the whole Jordan-Wigner space, which can hold lower energies with other electron counts
def solve_exact(problem, mapper):
    solver = GroundStateEigensolver(mapper, NumPyMinimumEigensolver(filter_criterion=problem.get_default_filter_criterion()))
    return solver.solve(problem)
