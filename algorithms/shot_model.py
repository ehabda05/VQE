import numpy as np


# Parity lookup table for 16-bit words, used to test whether two Pauli strings commute
PARITY_TABLE = np.array([bin(i).count("1") & 1 for i in range(1 << 16)], dtype=np.uint8)


# Parity of the set bits of each 32-bit word
def bit_parity(words):
    words = words.astype(np.uint32)
    return PARITY_TABLE[words & 0xFFFF] ^ PARITY_TABLE[words >> 16]

# Encodes every Pauli string of an operator as a pair of bit masks (x part, z part)
def to_bit_masks(pauli_op):
    weights = 1 << np.arange(pauli_op.paulis.z.shape[1], dtype=np.uint32)
    x_masks = (pauli_op.paulis.x.astype(np.uint32) * weights).sum(axis=1).astype(np.uint32)
    z_masks = (pauli_op.paulis.z.astype(np.uint32) * weights).sum(axis=1).astype(np.uint32)
    return x_masks, z_masks

# Rescales coefficients for readout-error mitigation: a weight-w string is divided by (1 - 2q)^w
def apply_readout_mitigation(x_masks, z_masks, coefficients, readout_error):
    if not readout_error:
        return coefficients

    weights = np.array([bin(int(m)).count("1") for m in (x_masks | z_masks)])
    return coefficients * (1 - 2 * readout_error) ** (-weights.astype(float))

# Groups Pauli strings into mutually commuting sets (sorted-insertion greedy, largest coefficients first).
# Coefficients are rounded and ties broken by the bit masks, so the grouping is the same on every run.
def group_commuting(x_masks, z_masks, coefficients):
    labels = -np.ones(len(x_masks), dtype=np.int64)
    placed_x = np.zeros(len(x_masks), np.uint32)
    placed_z = np.zeros(len(x_masks), np.uint32)
    placed_group = np.zeros(len(x_masks), np.int64)
    num_placed, num_groups = 0, 0

    for i in np.lexsort((z_masks, x_masks, -np.round(coefficients, 10))):
        group_id = 0
        if num_placed:
            anticommutes = bit_parity((x_masks[i] & placed_z[:num_placed]) ^ (z_masks[i] & placed_x[:num_placed])).astype(bool)
            blocked = np.zeros(num_groups, bool)
            blocked[placed_group[:num_placed][anticommutes]] = True
            free_groups = np.flatnonzero(~blocked)
            group_id = int(free_groups[0]) if len(free_groups) else num_groups

        if group_id == num_groups:
            num_groups += 1

        labels[i] = group_id
        placed_x[num_placed], placed_z[num_placed], placed_group[num_placed] = x_masks[i], z_masks[i], group_id
        num_placed += 1

    return labels, num_groups


# Shot costs of energy and pool-gradient estimates, in units of shots x eps^2
# (divide by eps^2 for the number of shots that gives standard deviation eps)
class ShotModel:
    def __init__(self, qubit_hamiltonian, pool, readout_error=0.0):
        qubit_hamiltonian = qubit_hamiltonian.simplify(atol=1e-12)

        # Energy: commuting groups of the Hamiltonian with optimal shot allocation between groups
        x_masks, z_masks = to_bit_masks(qubit_hamiltonian)
        coefficients = apply_readout_mitigation(x_masks, z_masks, np.abs(qubit_hamiltonian.coeffs), readout_error)
        keep = (x_masks | z_masks) != 0
        labels, num_groups = group_commuting(x_masks[keep], z_masks[keep], coefficients[keep])
        group_sigma = np.sqrt(np.bincount(labels, weights=coefficients[keep] ** 2, minlength=num_groups))
        self.energy_cost = float(group_sigma.sum() ** 2)

        # Pool gradients: dE/dtheta_k = <i[H, A_k]>; all commutator strings share one global grouping
        string_ids, rows = {}, []
        for k, excitation in enumerate(pool):
            commutator = (-1j * (qubit_hamiltonian.compose(excitation.pauli_op)
                                 - excitation.pauli_op.compose(qubit_hamiltonian))).simplify(atol=1e-12)
            x_masks, z_masks = to_bit_masks(commutator)
            coefficients = apply_readout_mitigation(x_masks, z_masks, np.abs(commutator.coeffs), readout_error)
            for x_mask, z_mask, c in zip(x_masks, z_masks, coefficients):
                string_id = string_ids.setdefault((int(x_mask), int(z_mask)), len(string_ids))
                rows.append((k, string_id, c))

        rows = np.array(rows)
        operator_of, string_of, coefficient_of = rows[:, 0].astype(int), rows[:, 1].astype(int), rows[:, 2]
        keys = np.array(list(string_ids.keys()), dtype=np.uint64)
        largest = np.zeros(len(keys))
        np.maximum.at(largest, string_of, coefficient_of)
        string_group, self.num_groups = group_commuting(keys[:, 0].astype(np.uint32), keys[:, 1].astype(np.uint32), largest)

        # sigma_{k,g} = sqrt(sum of c^2 over operator k's strings in group g); optimal allocation per operator
        pair = operator_of * self.num_groups + string_group[string_of]
        unique_pairs, inverse = np.unique(pair, return_inverse=True)
        sigma = np.sqrt(np.bincount(inverse, weights=coefficient_of ** 2))
        self.pair_operator = unique_pairs // self.num_groups
        self.pair_group = unique_pairs % self.num_groups
        total_sigma = np.bincount(self.pair_operator, weights=sigma, minlength=len(pool))
        self.pair_cost = sigma * total_sigma[self.pair_operator]

        self.pairs_of_operator = {}
        for i, k in enumerate(self.pair_operator):
            self.pairs_of_operator.setdefault(int(k), []).append(i)
        self.pool_size = len(pool)

    # Cost of measuring the gradients of a subset of pool operators together (shared groups are measured once)
    def pool_cost(self, indices):
        if not len(indices):
            return 0.0

        pairs = np.concatenate([self.pairs_of_operator[int(k)] for k in indices])
        cost_per_group = np.zeros(self.num_groups)
        np.maximum.at(cost_per_group, self.pair_group[pairs], self.pair_cost[pairs])

        return float(cost_per_group.sum())
