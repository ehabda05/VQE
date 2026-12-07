import numpy as np
import scipy.sparse as sp
from algorithms.shot_model import to_bit_masks, apply_readout_mitigation, group_commuting


# Number of set bits of each 32-bit word
def count_bits(words):
    words = words.astype(np.uint32)
    counts = np.zeros_like(words)
    for shift in range(32):
        counts += (words >> shift) & 1
    return counts

# Signed coefficients of an operator's Pauli strings, with each string's own phase folded in
def signed_coefficients(pauli_op):
    return pauli_op.coeffs * (-1j) ** pauli_op.paulis.phase

# Coefficients rescaled for readout-error mitigation, keeping their signs
def mitigated_coefficients(x_masks, z_masks, coefficients, readout_error):
    magnitudes = apply_readout_mitigation(x_masks, z_masks, np.abs(coefficients), readout_error)
    return coefficients * magnitudes / np.maximum(np.abs(coefficients), 1e-300)


# A stack of group operators O_p = sum_i c_i P_i, applied to vectors in the particle-number sector.
# A Pauli string with bit masks (x, z) maps basis state b to i^popcount(x & z) (-1)^popcount(b & z) |b ^ x>
class GroupOperators:
    def __init__(self, x_masks, z_masks, coefficients, group_of_string, num_groups, sector):
        dim = len(sector)
        columns = np.tile(np.arange(dim), len(x_masks))
        basis = np.tile(sector.astype(np.uint32), len(x_masks))
        x, z = np.repeat(x_masks, dim), np.repeat(z_masks, dim)
        values = np.repeat(coefficients, dim) * (1j) ** count_bits(x & z) * (-1.0) ** count_bits(basis & z)
        groups = np.repeat(group_of_string, dim).astype(np.int64)

        # One row per (group, output basis state), so strings of the same group that land on the same state add up
        keys, rows = np.unique(groups * (1 << 32) + (basis ^ x).astype(np.int64), return_inverse=True)
        self.matrix = sp.csr_matrix((values, (rows, columns)), shape=(len(keys), dim))
        self.row_group = keys >> 32
        output_state = keys & ((1 << 32) - 1)
        position = np.minimum(np.searchsorted(sector, output_state), dim - 1)
        self.row_sector = np.where(sector[position] == output_state, position, -1)
        self.num_groups = num_groups
        self.diagonal_variance = np.bincount(group_of_string, weights=np.abs(coefficients) ** 2, minlength=num_groups)

    # Variance of each group's estimate at the state, for the depolarized state f |psi><psi| + (1 - f) I / d
    # mitigated by dividing by f: (f <O^2> + (1 - f) sum c^2 - f^2 <O>^2) / f^2.
    # The diagonal model (sum c^2 / f^2) is exact for the maximally mixed state; a pure state adds covariances
    def variances(self, vector, fidelity=1.0):
        applied = self.matrix @ vector
        squared_norm = np.bincount(self.row_group, weights=np.abs(applied) ** 2, minlength=self.num_groups)
        in_sector = self.row_sector >= 0
        expectation = np.bincount(self.row_group[in_sector], minlength=self.num_groups,
                                  weights=(np.conj(vector[self.row_sector[in_sector]]) * applied[in_sector]).real)
        variance = fidelity * squared_norm + (1 - fidelity) * self.diagonal_variance - (fidelity * expectation) ** 2
        return np.maximum(variance, 0.0) / fidelity ** 2


# State-dependent shot costs, in units of shots x eps^2. Same commuting groups and optimal shot allocation as
# ShotModel, but each group's variance is computed at the measured state, covariances between the jointly
# measured strings included. Readout mitigation only rescales the coefficients (an approximation)
class StateShotModel:
    def __init__(self, qubit_hamiltonian, pool, sector, readout_error=0.0):
        qubit_hamiltonian = qubit_hamiltonian.simplify(atol=1e-12)

        # Energy: the same Hamiltonian groups as ShotModel
        x_masks, z_masks = to_bit_masks(qubit_hamiltonian)
        coefficients = mitigated_coefficients(x_masks, z_masks, signed_coefficients(qubit_hamiltonian), readout_error)
        keep = (x_masks | z_masks) != 0
        labels, num_groups = group_commuting(x_masks[keep], z_masks[keep], np.abs(coefficients[keep]))
        self.energy_groups = GroupOperators(x_masks[keep], z_masks[keep], coefficients[keep], labels, num_groups, sector)

        # Pool gradients: the commutator strings of all operators share one global grouping, as in ShotModel
        string_ids, operator_of, string_of, coefficient_of = {}, [], [], []
        for k, excitation in enumerate(pool):
            commutator = (-1j * (qubit_hamiltonian.compose(excitation.pauli_op)
                                 - excitation.pauli_op.compose(qubit_hamiltonian))).simplify(atol=1e-12)
            x_masks, z_masks = to_bit_masks(commutator)
            coefficients = mitigated_coefficients(x_masks, z_masks, signed_coefficients(commutator), readout_error)
            for x_mask, z_mask, c in zip(x_masks, z_masks, coefficients):
                operator_of.append(k)
                string_of.append(string_ids.setdefault((int(x_mask), int(z_mask)), len(string_ids)))
                coefficient_of.append(c)

        operator_of, string_of, coefficient_of = np.array(operator_of), np.array(string_of), np.array(coefficient_of)
        keys = np.array(list(string_ids.keys()), dtype=np.uint64)
        largest = np.zeros(len(keys))
        np.maximum.at(largest, string_of, np.abs(coefficient_of))
        string_group, self.num_groups = group_commuting(keys[:, 0].astype(np.uint32), keys[:, 1].astype(np.uint32), largest)

        # Per operator: the global groups it touches and its group operators, so a screen only touches what it measures
        self.operator_groups = []
        for k in range(len(pool)):
            rows = np.flatnonzero(operator_of == k)
            groups, local_group = np.unique(string_group[string_of[rows]], return_inverse=True)
            strings = keys[string_of[rows]]
            self.operator_groups.append((groups, GroupOperators(strings[:, 0].astype(np.uint32), strings[:, 1].astype(np.uint32),
                                                                coefficient_of[rows], local_group, len(groups), sector)))

    # Cost of one energy estimate at the state: (sum over groups of the group standard deviation)^2
    def energy_cost(self, vector, fidelity=1.0):
        return float(np.sqrt(self.energy_groups.variances(vector, fidelity)).sum() ** 2)

    # Cost of measuring the gradients of a subset of pool operators together at the state (shared groups measured once)
    def pool_cost(self, vector, indices, fidelity=1.0):
        cost_per_group = np.zeros(self.num_groups)

        for k in indices:
            groups, operators = self.operator_groups[int(k)]
            sigma = np.sqrt(operators.variances(vector, fidelity))
            np.maximum.at(cost_per_group, groups, sigma * sigma.sum())

        return float(cost_per_group.sum())
