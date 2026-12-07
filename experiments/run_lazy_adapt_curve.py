import argparse
import os

# Single-threaded linear algebra, so every run gives bit-identical results
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
from utils.output_writer import build_output_path, save_console_output, save_results_csv
import numpy as np
from algorithms.excitation_pool import build_sector_basis, build_sector_hamiltonian, build_hartree_fock_vector, build_gsd_pool, solve_exact_in_sector
from algorithms.lazy_adapt import run_lazy_adapt, CHEMICAL_ACCURACY
from algorithms.noisy_estimator import NoisyEstimator
from algorithms.shot_model import ShotModel
from algorithms.state_shot_model import StateShotModel
from molecules.problem import prepare_problem
from molecules import CURVES


# Read the bond-length scan and the noise settings from command line arguments
parser = argparse.ArgumentParser()
parser.add_argument("curve", choices=CURVES.keys())
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--noise", type=float, default=1e-4, help="standard deviation of every estimate (Ha)")
parser.add_argument("--cnot_error", type=float, default=0.0, help="depolarizing error per CNOT, e.g. 3e-4")
parser.add_argument("--readout_error", type=float, default=0.0, help="bit-flip readout error, e.g. 0.01")
parser.add_argument("--methods", nargs="+", default=["sweeps", "lazy"], choices=["sweeps", "lazy"])
parser.add_argument("--max_operators", type=int, default=80, help="stop ADAPT after this many operators")
parser.add_argument("--gradient_tolerance", type=float, default=2e-3, help="stop ADAPT when the largest pool gradient is below this")
parser.add_argument("--confirm_methods", nargs="*", default=["lazy"], choices=["sweeps", "lazy"],
                    help="methods that re-measure the chosen operator's gradient before adding it (winner's-curse check)")
parser.add_argument("--tail_sweeps", action="store_true", help="lazy: switch to full pool screens and full sweeps once gradients are small")
parser.add_argument("--state_variance", action="store_true",
                    help="also price every estimate with state-dependent group variances (covariances included); slower")
parser.add_argument("--jitter", type=float, default=0.03, help="random shift of each bond length per seed (Angstrom)")
args = parser.parse_args()


# Formats a shot count, which is None for noiseless runs or when it was not reached or not computed
def format_shots(shots, missing="n/a"):
    return f"{shots:.3e}" if shots is not None else missing

config = CURVES[args.curve]

# Save everything printed from here on to the outputs folder as well
output_path = build_output_path("run_lazy_adapt_curve", args.curve)
save_console_output(output_path)

# Shift the bond lengths slightly per seed so different seeds see different geometries
jitter_rng = np.random.default_rng(1000 + args.seed)
bond_lengths = [round(d + jitter_rng.uniform(-args.jitter, args.jitter), 4) for d in config["bond_lengths"]]

rows = []
lines = {method: [] for method in args.methods}
totals = {method: {"shots": 0.0, "state_shots": 0.0, "solved": 0} for method in args.methods}

# One bond length at a time: prepare the Hamiltonian, Hartree-Fock state, pool and shot models, then run every method
# with the same noise seed. Points are prepared one by one so the state shot model (large) is freed after each point
for i, distance in enumerate(bond_lengths):
    problem, mapper, q_hamiltonian, _ = prepare_problem(
        molecule=config["builder"](distance),
        active_electrons=config["active_electrons"],
        active_orbitals=config["active_orbitals"]
    )
    sector = build_sector_basis(problem)
    hamiltonian = build_sector_hamiltonian(q_hamiltonian, sector)
    hf_vector = build_hartree_fock_vector(problem, sector)
    pool = build_gsd_pool(problem, mapper, sector)
    shot_model = ShotModel(q_hamiltonian, pool, readout_error=args.readout_error)
    state_shot_model = StateShotModel(q_hamiltonian, pool, sector, args.readout_error) if args.state_variance else None
    exact = solve_exact_in_sector(hamiltonian)

    for method in args.methods:
        estimator = NoisyEstimator(hamiltonian, hf_vector, noise=args.noise, cnot_error=args.cnot_error,
                                   rng=np.random.default_rng([args.seed, i, 7]), state_shot_model=state_shot_model)
        result = run_lazy_adapt(estimator, pool, exact, method=method, max_operators=args.max_operators,
                                gradient_tolerance=args.gradient_tolerance,
                                confirm_additions=method in args.confirm_methods, tail_sweeps=args.tail_sweeps)

        shots = estimator.total_shots(shot_model)
        shots_to_ca = estimator.total_shots(shot_model, result["ca_checkpoint"]) if result["ca_checkpoint"] else None
        state_shots = estimator.total_state_shots()
        state_shots_to_ca = estimator.total_state_shots(result["ca_checkpoint"]) if result["ca_checkpoint"] else None
        total = totals[method]
        total["shots"] = total["shots"] + shots if shots is not None and total["shots"] is not None else None
        total["state_shots"] = total["state_shots"] + state_shots if state_shots is not None and total["state_shots"] is not None else None
        total["solved"] += result["error"] < CHEMICAL_ACCURACY

        line = (f"R = {distance:.4f} A  error {result['error'] * 1e3:6.2f} mHa  operators {len(result['excitations']):3d}  "
                f"shots {format_shots(shots)}  shots to CA " + (format_shots(shots_to_ca) if result["ca_checkpoint"] else "not reached") +
                (f"  state-dependent shots {format_shots(state_shots)}" if state_shots is not None else "") +
                (f"  stopped by {result['stop_reason']}" if result["stop_reason"] != "gradient_tolerance" else ""))
        lines[method].append(line)
        print(f"[{method}] {line}", flush=True)
        rows.append({
            "curve": args.curve,
            "method": method,
            "seed": args.seed,
            "noise": args.noise,
            "cnot_error": args.cnot_error,
            "readout_error": args.readout_error,
            "max_operators": args.max_operators,
            "gradient_tolerance": args.gradient_tolerance,
            "confirm_additions": method in args.confirm_methods,
            "tail_sweeps": args.tail_sweeps and method == "lazy",
            "bond_length": distance,
            "adapt_energy": result["energy"],
            "exact_energy": exact,
            "error": result["error"],
            "operators": len(result["excitations"]),
            "shots": shots,
            "shots_to_chemical_accuracy": shots_to_ca,
            "chemical_accuracy": result["error"] < CHEMICAL_ACCURACY,
            "state_shots": state_shots,
            "state_shots_to_chemical_accuracy": state_shots_to_ca,
            "stop_reason": result["stop_reason"],
            "confirm_measurements": result["confirm_measurements"]
        })

    del state_shot_model

# Summary per method
for method in args.methods:
    print(f"\n========== {args.curve.upper()} {method} (seed {args.seed}) ==========")
    for line in lines[method]:
        print(line)
    print(f"Total shots: {format_shots(totals[method]['shots'])}")
    if args.state_variance and totals[method]["state_shots"] is not None:
        print(f"Total state-dependent shots: {format_shots(totals[method]['state_shots'])}")
    print(f"Points at chemical accuracy: {totals[method]['solved']}/{len(bond_lengths)}")
    print("========================================")

# Save one row per method and bond length as a CSV file
save_results_csv(output_path, rows)
print(f"Results saved to {output_path}.txt and .csv")
