import numpy as np


# Along one angle the energy is E(t) = a + b cos t + c sin t + d cos 2t + e sin 2t (ExcitationSolve,
# Jaeger et al. 2409.05939), so five energies at equally spaced shifts fix it exactly
SHIFTS = np.array([2, 4, 6, 8]) * np.pi / 5
GRID = np.linspace(0, 2 * np.pi, 721)[:-1]


# Trigonometric basis functions at angles t
def trig_basis(t):
    t = np.atleast_1d(t)
    return np.stack([np.ones_like(t), np.cos(t), np.sin(t), np.cos(2 * t), np.sin(2 * t)], axis=1)


FIT_MATRIX = np.linalg.inv(trig_basis(np.concatenate([[0.0], SHIFTS])))


# Finds the global minimum of the fitted curve: grid search, then Newton refinement
def minimize_trig_curve(coefficients):
    t = GRID[int(np.argmin(trig_basis(GRID) @ coefficients))]
    a, b, c, d, e = coefficients

    for _ in range(20):
        first = -b * np.sin(t) + c * np.cos(t) - 2 * d * np.sin(2 * t) + 2 * e * np.cos(2 * t)
        second = -b * np.cos(t) - c * np.sin(t) - 4 * d * np.cos(2 * t) - 4 * e * np.sin(2 * t)
        if second <= 0:
            break
        t -= first / second

    return t

# Re-solves one angle exactly from a trigonometric fit; returns new angles, new energy and the estimated gain.
# The current energy is reused when exact (4 new energies); under noise it is re-measured (5 energies).
def solve_single_angle(estimator, excitations, angles, index, current_energy):
    energies = [estimator.estimate_energy(excitations, angles) if estimator.noise else current_energy]

    for shift in SHIFTS:
        shifted = angles.copy()
        shifted[index] += shift
        energies.append(estimator.estimate_energy(excitations, shifted))

    coefficients = FIT_MATRIX @ np.array(energies)
    t = minimize_trig_curve(coefficients)
    new_energy = float((trig_basis(t) @ coefficients)[0])
    reference_energy = float((trig_basis(0.0) @ coefficients)[0]) if estimator.noise else current_energy

    if new_energy >= reference_energy:
        return angles, reference_energy, 0.0

    angles = angles.copy()
    angles[index] = (angles[index] + t + np.pi) % (2 * np.pi) - np.pi

    return angles, new_energy, reference_energy - new_energy

# Cyclic sweeps of single-angle solves until a whole sweep gains less than the tolerance
def sweep_all_angles(estimator, excitations, angles, energy, tolerance, order=None, gains=None, max_sweeps=50):
    order = list(range(len(excitations)))[::-1] if order is None else order

    for _ in range(max_sweeps if not estimator.noise else 5):
        total_gain = 0.0
        for index in order:
            angles, energy, gain = solve_single_angle(estimator, excitations, angles, index, energy)
            total_gain += gain
            if gains is not None:
                gains[index] = gain
        if total_gain < tolerance:
            break

    return angles, energy
