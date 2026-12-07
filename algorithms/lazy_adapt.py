import numpy as np
from algorithms.coordinate_solver import solve_single_angle, sweep_all_angles
from algorithms.noisy_estimator import exact_energy, prepare_state


CHEMICAL_ACCURACY = 1.6e-3  # Hartree


# Measures pool gradients lazily: re-measure the operators with the largest stale gradients in batches,
# and stop once the best fresh gradient beats the next stale one by the margin
def lazy_pool_screen(estimator, vector, pool, stale_gradients, excitations, batch_size, margin):
    order = list(np.argsort(-stale_gradients))
    fresh = {}
    position = 0

    while position < len(pool):
        batch = order[position:position + batch_size]
        for j, value in zip(batch, np.abs(estimator.estimate_pool_gradients(vector, pool, batch, excitations))):
            fresh[j] = value
            stale_gradients[j] = value
        position += batch_size
        next_stale = stale_gradients[order[position]] if position < len(pool) else 0.0
        if max(fresh.values()) >= margin * next_stale:
            break

    return fresh

# Gauss-Southwell step: the steepest pool direction is already in the ansatz, so re-solve that angle
# instead of appending a duplicate, plus every other in-ansatz operator whose measured gradient is above tolerance.
# Note: the pool gradient is for appending a copy at the end of the circuit, which differs from the existing angle's
# direction when later operators do not commute with it. If the re-solve cannot lower the energy, the same operator
# tops the next screen and the copy is appended then (costs one extra screen). Deciding by the re-solve's own fitted
# gain instead was tested and is worse under noise: on H4 it added ~30x more duplicates and 20-50% more shots
def gauss_southwell_step(estimator, excitations, angles, energy, best, measured, pool, gains, gradient_tolerance):
    latest_copy = {id(excitation): i for i, excitation in enumerate(excitations)}

    new_angles, new_energy, gain = solve_single_angle(estimator, excitations, angles, latest_copy[id(pool[best])], energy)
    if gain > 0:
        angles, energy = new_angles, new_energy
        if gains is not None:
            gains[latest_copy[id(pool[best])]] = gain

    for j, value in sorted(measured.items(), key=lambda item: -item[1]):
        if j == best or value < gradient_tolerance or id(pool[j]) not in latest_copy:
            continue
        index = latest_copy[id(pool[j])]
        new_angles, new_energy, gain = solve_single_angle(estimator, excitations, angles, index, energy)
        if gain > 0:
            angles, energy = new_angles, new_energy
            if gains is not None:
                gains[index] = gain

    return angles, energy

# Lazy coordinate sweeps: solve the new angle, then revisit old angles in order of their last gain (stale gain)
# until the next stale gain is below the revisit threshold; a full sweep every full_sweep_every additions
def lazy_reoptimize(estimator, excitations, angles, energy, gains, full_sweep_every, revisit_threshold, min_revisits, sweep_tolerance):
    num_ops = len(excitations)
    angles, energy, new_gain = solve_single_angle(estimator, excitations, angles, num_ops - 1, energy)
    gains.append(new_gain)

    if num_ops % full_sweep_every == 0:
        return sweep_all_angles(estimator, excitations, angles, energy, tolerance=sweep_tolerance, gains=gains)

    stale_gains = np.array(gains[:-1])
    for rank, index in enumerate(np.argsort(-stale_gains)):
        if gains[index] < revisit_threshold and rank >= min_revisits:
            break
        angles, energy, gains[index] = solve_single_angle(estimator, excitations, angles, int(index), energy)

    angles, energy, gains[-1] = solve_single_angle(estimator, excitations, angles, num_ops - 1, energy)

    return angles, energy

# Re-measures the gradient of the pool operator that topped a noisy screen. The top of many noisy estimates is
# biased upward (winner's curse), so near the stop this fresh, unbiased value decides whether it is worth adding
def confirm_pool_gradient(estimator, vector, pool, best, excitations):
    return abs(estimator.estimate_pool_gradients(vector, pool, [best], excitations)[0])

# Runs ADAPT-VQE with exact one-angle solves.
# method="lazy": lazy coordinate sweeps + lazy pool screening (the final configuration)
# method="sweeps": full sweeps over all angles after every addition and a full pool screen every step (baseline)
# Both use the practical stop (largest pool gradient below gradient_tolerance) and the Gauss-Southwell duplicate fix.
# max_duplicate_retries: at most this many Gauss-Southwell re-solves between two additions
# confirm_additions: re-measure the chosen operator's gradient before adding it (trying up to max_confirm_tries candidates
# measured above tolerance), and stop after two rejected steps in a row
# tail_sweeps (lazy only): once the largest pool gradient is below tail_factor * gradient_tolerance, screen the full pool
# and run full sweeps after every addition, like the baseline (keeps circuits shorter on strongly correlated cases)
def run_lazy_adapt(estimator, pool, exact_ground_energy, method="lazy", gradient_tolerance=2e-3, max_operators=80,
                   full_sweep_every=5, revisit_factor=0.5, min_revisits=3, pool_batch_size=10, pool_margin=1.5,
                   pool_refresh_every=5, confirm_additions=True, max_confirm_tries=3, max_duplicate_retries=10, tail_sweeps=False, tail_factor=4.0):
    lazy = method == "lazy"
    excitations, angles = [], np.zeros(0)
    energy = exact_energy(estimator.hamiltonian, [], [], estimator.hf_vector)
    gains = [] if lazy else None
    stale_gradients = None
    num_additions = 0
    confirm_with_full_screen = False
    stop_confirmed = False
    last_gauss_southwell, num_retries = None, 0
    ca_checkpoint, ops_at_ca = None, None
    num_rejections = 0
    num_confirm_measurements = 0
    stop_reason = None
    in_tail = False

    sweep_tolerance = max(1e-6, 2 * estimator.noise)
    revisit_threshold = max(1e-6, revisit_factor * estimator.noise)

    while True:
        # Bookkeeping only (not used for any decision): the cost when the true error first drops below chemical accuracy
        if excitations and ca_checkpoint is None and \
                exact_energy(estimator.hamiltonian, excitations, angles, estimator.hf_vector) - exact_ground_energy < CHEMICAL_ACCURACY:
            ca_checkpoint, ops_at_ca = estimator.checkpoint(), len(excitations)

        # Operator cap: stop before measuring anything more, since no operator can be added
        if len(excitations) >= max_operators:
            stop_reason = "max_operators"
            break

        vector = prepare_state(excitations, angles, estimator.hf_vector)
        full_screen = not lazy or stale_gradients is None or num_additions % pool_refresh_every == 0 or confirm_with_full_screen or in_tail

        if full_screen:
            gradients = np.abs(estimator.estimate_pool_gradients(vector, pool, range(len(pool)), excitations))
            stale_gradients = gradients.copy()
            measured = dict(enumerate(gradients))
            best = int(np.argmax(gradients))
        else:
            measured = lazy_pool_screen(estimator, vector, pool, stale_gradients, excitations, pool_batch_size, pool_margin)
            best = int(max(measured, key=measured.get))
            if measured[best] < gradient_tolerance:
                # The lazy estimate says converged: confirm with a full screen before stopping
                confirm_with_full_screen = True
                continue

        confirm_with_full_screen = False

        # Practical stop: the largest pool gradient is below tolerance (lazy runs confirm once more with a full screen)
        if measured[best] < gradient_tolerance:
            if lazy and excitations and not stop_confirmed:
                stop_confirmed = True
                confirm_with_full_screen = True
                continue
            stop_reason = "gradient_tolerance"
            break

        stop_confirmed = False
        in_tail = tail_sweeps and measured[best] < tail_factor * gradient_tolerance

        # Winner's-curse check: add a new operator only if a fresh measurement of its gradient is also above tolerance.
        # If the top candidate is rejected, the next new candidates measured above tolerance are tried in order
        # (at most max_confirm_tries in total) before the step counts as a rejection
        is_new = not any(excitation is pool[best] for excitation in excitations)
        if confirm_additions and excitations and is_new:
            in_ansatz = {id(excitation) for excitation in excitations}
            candidates = [j for j, value in sorted(measured.items(), key=lambda item: -item[1])
                          if value >= gradient_tolerance and id(pool[j]) not in in_ansatz][:max_confirm_tries]
            confirmed = None
            for candidate in candidates:
                fresh_gradient = confirm_pool_gradient(estimator, vector, pool, candidate, excitations)
                num_confirm_measurements += 1
                if stale_gradients is not None:
                    stale_gradients[candidate] = fresh_gradient
                if fresh_gradient >= gradient_tolerance:
                    confirmed = candidate
                    break
            if confirmed is None:
                num_rejections += 1
                if num_rejections >= 2:
                    stop_reason = "confirm_rejections"
                    break
                confirm_with_full_screen = True
                continue
            best = confirmed
        num_rejections = 0

        # Gauss-Southwell duplicate fix: re-solve an in-ansatz operator that tops the screen, and append a copy only if
        # it tops twice in a row. At most max_duplicate_retries re-solves between two additions, so operators that keep
        # alternating at the top cannot stall the run with repeated screens (after that, the top operator is appended)
        if any(excitation is pool[best] for excitation in excitations) and last_gauss_southwell is not pool[best] \
                and num_retries < max_duplicate_retries:
            last_gauss_southwell = pool[best]
            num_retries += 1
            angles, energy = gauss_southwell_step(estimator, excitations, angles, energy, best, measured, pool, gains, gradient_tolerance)
            continue

        last_gauss_southwell, num_retries = None, 0
        excitations = excitations + [pool[best]]
        angles = np.append(angles, 0.0)
        num_additions += 1

        if lazy and in_tail:
            gains.append(0.0)
            new_first = [len(excitations) - 1] + list(range(len(excitations) - 2, -1, -1))
            angles, energy = sweep_all_angles(estimator, excitations, angles, energy, tolerance=sweep_tolerance, order=new_first, gains=gains)
        elif lazy:
            angles, energy = lazy_reoptimize(estimator, excitations, angles, energy, gains, full_sweep_every,
                                             revisit_threshold, min_revisits, sweep_tolerance)
        else:
            new_first = [len(excitations) - 1] + list(range(len(excitations) - 2, -1, -1))
            angles, energy = sweep_all_angles(estimator, excitations, angles, energy, tolerance=sweep_tolerance, order=new_first)

    final_energy = exact_energy(estimator.hamiltonian, excitations, angles, estimator.hf_vector)

    return {
        "excitations": excitations,
        "angles": angles,
        "energy": final_energy,
        "error": final_energy - exact_ground_energy,
        "ca_checkpoint": ca_checkpoint,
        "ops_at_ca": ops_at_ca,
        "stop_reason": stop_reason,
        "confirm_measurements": num_confirm_measurements,
    }
