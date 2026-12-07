import numpy as np


# Applies exp(theta A) to a state vector, using A^3 = -A
def apply_excitation(excitation, angle, vector):
    return vector + np.sin(angle) * (excitation.generator @ vector) + (1 - np.cos(angle)) * (excitation.generator_squared @ vector)

# Prepares the ansatz state exp(theta_K A_K) ... exp(theta_1 A_1) |HF>
def prepare_state(excitations, angles, hf_vector):
    vector = hf_vector.copy()

    for excitation, angle in zip(excitations, angles):
        vector = apply_excitation(excitation, angle, vector)

    return vector

# Exact energy <psi|H|psi> of the ansatz state
def exact_energy(hamiltonian, excitations, angles, hf_vector):
    vector = prepare_state(excitations, angles, hf_vector)
    return float(vector @ (hamiltonian @ vector))


# Simulated quantum estimates with Gaussian noise of standard deviation eps, plus cost bookkeeping.
# Hardware-style noise: global depolarizing with error cnot_error per CNOT, mitigated by rescaling with the
# known fidelity f = (1 - cnot_error)^CNOTs; at fixed precision each estimate then costs 1/f^2 more shots.
# state_shot_model (optional): also prices every estimate at the state it was measured on, covariances included
class NoisyEstimator:
    def __init__(self, hamiltonian, hf_vector, noise=1e-4, cnot_error=0.0, rng=None, state_shot_model=None):
        self.hamiltonian = hamiltonian
        self.hf_vector = hf_vector
        self.noise = noise
        self.cnot_error = cnot_error
        self.rng = rng if rng is not None else np.random.default_rng()

        self.energy_estimates = 0         # number of energy estimates
        self.weighted_energy_estimates = 0.0  # energy estimates weighted by 1/f^2
        self.pool_screens = []            # (pool indices, 1/f^2) of every pool-gradient measurement
        self.state_shot_model = state_shot_model
        self.state_cost = 0.0             # state-dependent cost of every estimate so far (shots x eps^2)

    # Fidelity of the ansatz circuit under global depolarizing noise
    def circuit_fidelity(self, excitations):
        if not self.cnot_error:
            return 1.0

        return (1.0 - self.cnot_error) ** sum(excitation.num_cnots for excitation in excitations)

    # Noisy estimate of the energy at the given angles
    def estimate_energy(self, excitations, angles):
        self.energy_estimates += 1
        self.weighted_energy_estimates += self.circuit_fidelity(excitations) ** -2
        vector = prepare_state(excitations, angles, self.hf_vector)
        energy = float(vector @ (self.hamiltonian @ vector))

        if self.state_shot_model is not None:
            self.state_cost += self.state_shot_model.energy_cost(vector, self.circuit_fidelity(excitations))

        if self.noise:
            energy += self.rng.normal(0.0, self.noise)

        return energy

    # Noisy estimates of dE/dtheta = 2 <psi|H A|psi> for appending each listed pool operator to the state
    def estimate_pool_gradients(self, vector, pool, indices, excitations):
        self.pool_screens.append((list(indices), self.circuit_fidelity(excitations) ** -2))
        if self.state_shot_model is not None:
            self.state_cost += self.state_shot_model.pool_cost(vector, indices, self.circuit_fidelity(excitations))
        h_vector = self.hamiltonian @ vector
        gradients = np.array([2.0 * float(h_vector @ (pool[j].generator @ vector)) for j in indices])

        if self.noise:
            gradients += self.rng.normal(0.0, self.noise, len(gradients))

        return gradients

    # Total shots so far (or up to a recorded checkpoint), using the shot model's costs.
    # Noiseless runs (noise 0) have no finite shot count, so this returns None
    def total_shots(self, shot_model, checkpoint=None):
        if not self.noise:
            return None

        weighted_energies, num_screens, _ = checkpoint if checkpoint else self.checkpoint()
        energy_shots = weighted_energies * shot_model.energy_cost
        pool_shots = sum(weight * shot_model.pool_cost(indices) for indices, weight in self.pool_screens[:num_screens])

        return (energy_shots + pool_shots) / self.noise ** 2

    # Total shots so far (or up to a checkpoint) with state-dependent group variances; None without a state shot model
    def total_state_shots(self, checkpoint=None):
        if not self.noise or self.state_shot_model is None:
            return None

        state_cost = checkpoint[2] if checkpoint else self.state_cost
        return state_cost / self.noise ** 2

    # Saves the current cost so it can be priced later (used to record shots to chemical accuracy)
    def checkpoint(self):
        return self.weighted_energy_estimates, len(self.pool_screens), self.state_cost
