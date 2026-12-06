# VQE
Researching optimization for the Variational Quantum Eigensolver (VQE).

This repository has two parts:
1. A plain VQE pipeline (Qiskit Nature + PySCF) that computes the ground state energy of small molecules.
2. **Lazy ADAPT-VQE**, a shot saver for noisy ADAPT-VQE. It reaches the same accuracy as standard ADAPT-VQE while measuring far less on the quantum computer.

Everything runs on a classical simulator. The "quantum computer" is a simulated noisy estimator that counts how many shots each measurement would cost.

## What is lazy ADAPT-VQE?
ADAPT-VQE grows its circuit one operator at a time. Every step it:
1. measures the energy gradient of **every** operator in the pool and adds the steepest one, then
2. re-optimizes **every** angle in the circuit.

Under shot noise, both steps are expensive, and both repeat work that has barely changed since the last step. Lazy ADAPT-VQE only redoes the parts that are likely to have changed.

- **Lazy pool screening.** Gradients from earlier steps are kept as "stale" estimates. Only the operators with the largest stale gradients are re-measured, 10 at a time, until the best fresh gradient beats the next stale one by a margin of 1.5x. The full pool is screened every 5 additions to keep the stale values honest.
- **Lazy coordinate sweeps.** Each angle is solved exactly in one dimension: along one angle the energy is a + b cos t + c sin t + d cos 2t + e sin 2t, so five energy estimates fix the curve and its minimum is found classically. After adding an operator, its angle is solved first, then old angles are revisited in order of how much they gained last time, until the next expected gain is below half the noise level (at least 3 revisits). A full sweep runs every 5 additions.

Three safeguards make it reliable under noise:
- **Gauss-Southwell duplicate fix.** If the steepest pool operator is already in the circuit, re-solve its angle instead of adding a copy.
- **Confirm before adding.** The top of hundreds of noisy gradients is biased upward (winner's curse). Before adding an operator, its gradient is measured once more, and it is added only if the fresh value is still above the tolerance. ADAPT stops after two rejections in a row.
- **Practical stop.** ADAPT stops when the largest pool gradient is below `--gradient_tolerance`, confirmed with a full screen.

The baseline (`sweeps`) is the same algorithm with a full pool screen and a full sweep over all angles after every addition. This is how ExcitationSolve-style ADAPT works today.

Optional: `--tail_sweeps` switches lazy to full screens and full sweeps once the gradients get small. It helps strongly correlated cases such as stretched N2 under hardware noise, and costs savings elsewhere.

## Installation
Use Python 3.10 or newer. In PowerShell, from the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`requirements.txt`:
```
numpy==2.5.5
scipy==1.18.1
qiskit==2.6.2
qiskit-nature==0.8.0
qiskit-algorithms==0.4.0
pyscf==2.15.1
matplotlib==3.11.2   # figures only
```

## Repository layout
```
algorithms/
    vqe.py                 standard VQE
    exact_solver.py        exact ground state energy
    excitation_pool.py     sparse Hamiltonian in the particle-number sector, Hartree-Fock state, GSD pool
    noisy_estimator.py     simulated quantum computer: noisy energies and gradients, shot bookkeeping
    shot_model.py          shots per estimate, with commuting Pauli groups and readout mitigation
    coordinate_solver.py   exact one-angle solves and full sweeps
    lazy_adapt.py          lazy ADAPT-VQE and the sweeps baseline
molecules/
    molecule.py            molecules at fixed and variable bond lengths
    problem.py             driver, active space, mapper and qubit Hamiltonian
    __init__.py            MOLECULES (fixed geometries) and CURVES (bond-length scans)
experiments/
    run_vqe.py             VQE on one molecule
    run_lazy_adapt.py      lazy ADAPT vs sweeps on one molecule
    run_lazy_adapt_curve.py lazy ADAPT vs sweeps along a bond-length scan
utils/
    output_writer.py       saves every run to outputs/
```

## Running the experiments
Run every command from the repository root.

### VQE on one molecule
```powershell
python -m experiments.run_vqe h2
```
Molecules: `h2`, `lih`, `h2o`, `n2`.

### Lazy ADAPT-VQE on one molecule
Runs both methods on one molecule at its fixed geometry (the same molecules and active spaces as `run_vqe`).
```powershell
python -m experiments.run_lazy_adapt h2
python -m experiments.run_lazy_adapt lih --cnot_error 3e-4 --readout_error 0.01
```

### Lazy ADAPT-VQE along a bond-length scan
This is the main experiment. Both methods run at every bond length with the same noise seed.
```powershell
python -m experiments.run_lazy_adapt_curve h4
python -m experiments.run_lazy_adapt_curve lihf --cnot_error 3e-4 --readout_error 0.01
```

| Curve | Molecule | Active space | Qubits | Bond lengths (Å) |
|---|---|---|---|---|
| `h4` | H4 chain | all electrons | 8 | 0.8 to 2.4 (9 points) |
| `lihf` | LiH | all electrons | 12 | 1.2 to 3.6 (9 points) |
| `h6` | H6 chain | all electrons | 12 | 1.0 to 2.0 (5 points) |
| `beh2` | BeH2 | 4e, 6o | 12 | 1.0 to 2.8 (7 points) |
| `h2o` | H2O (symmetric stretch, 104.5°) | 8e, 6o | 12 | 0.8 to 2.0 (7 points) |
| `n2` | N2 | 6e, 6o | 12 | 0.9 to 2.1 (7 points) |

Each seed shifts every bond length by up to ±0.03 Å (`--jitter`), so different seeds see slightly different geometries.

### Flags (both lazy runners)
| Flag | Default | What it does |
|---|---|---|
| `--seed` | `0` | noise seed (and bond-length shift for curves) |
| `--noise` | `1e-4` | standard deviation of every energy and gradient estimate, in Hartree |
| `--cnot_error` | `0` | depolarizing error per CNOT, e.g. `3e-4`. Turns on hardware-style noise |
| `--readout_error` | `0` | bit-flip readout error per qubit, e.g. `0.01` |
| `--methods` | `sweeps lazy` | which methods to run |
| `--gradient_tolerance` | `2e-3` | stop when the largest pool gradient is below this |
| `--max_operators` | `80` | stop after this many operators |
| `--confirm_methods` | `lazy` | methods that use the confirm-before-adding check. `lazy sweeps` gives it to both; leave it empty to turn it off |
| `--tail_sweeps` | off | lazy only: full screens and full sweeps once gradients are small |
| `--jitter` | `0.03` | curves only: random shift of each bond length per seed, in Å |

**Noise models.** With only `--noise`, every estimate has shot noise of 1e-4 Ha. With `--cnot_error 3e-4 --readout_error 0.01` ("hardware noise"), the circuit also loses fidelity f = (1 − p)^CNOTs. The result is corrected by rescaling, so each estimate costs 1/f² more shots for the same precision. Deeper circuits cost more.

### Recommended settings
For a fair comparison, give the baseline the confirm check too (`--confirm_methods lazy sweeps`).

```powershell
# Small molecules: defaults are fine
python -m experiments.run_lazy_adapt_curve h4 --confirm_methods lazy sweeps
python -m experiments.run_lazy_adapt_curve beh2 --confirm_methods lazy sweeps --cnot_error 3e-4 --readout_error 0.01

# H6 needs a tighter stop and more room to reach chemical accuracy when stretched
python -m experiments.run_lazy_adapt_curve h6 --gradient_tolerance 5e-4 --max_operators 300 --confirm_methods lazy sweeps

# N2: tighter stop, and tail sweeps for lazy
python -m experiments.run_lazy_adapt_curve n2 --gradient_tolerance 3e-4 --max_operators 300 --confirm_methods lazy sweeps --tail_sweeps
```

Three seeds in one go:
```powershell
foreach ($s in 0,1,2) { python -m experiments.run_lazy_adapt_curve h4 --seed $s --confirm_methods lazy sweeps }
```

**Run times.** H4 takes about 15 seconds per curve. LiH, BeH2, H2O and N2 take a few minutes, because the shot model builds every pool commutator. H6 with the tight stop takes around 10 minutes per run.

## Output
Every run prints its results and also saves them to `outputs/` (git ignores this folder):
- `outputs/<runner>_<molecule>_<timestamp>.txt`: everything printed to the console, starting with the arguments used.
- `outputs/<runner>_<molecule>_<timestamp>.csv`: one row per method (and per bond length for curves), with the energy, error, number of operators, total shots, shots to chemical accuracy, whether chemical accuracy was reached, and the settings used.
- `run_vqe` also writes `<...>_energies.csv` with the energy at every optimizer evaluation.

For each point the console shows:
```
R = 1.0123 A  error   0.42 mHa  operators  18  shots 1.234e+11  shots to CA 5.678e+10
```
then the total shots and the number of points at chemical accuracy (error below 1.6 mHa) for each method.

## Results
Three seeds per curve, STO-3G basis, noise 1e-4 Ha per estimate. Hardware noise is `--cnot_error 3e-4 --readout_error 0.01`. "Fewer shots" is the sweeps baseline's total divided by lazy's total, so higher is better.

| Curve | Points at chemical accuracy (sweeps / lazy) | Mean operators, lazy | Fewer shots, shot noise | Fewer shots, hardware noise |
|---|---|---|---|---|
| H4 | 24/27 / 27/27 | 18.5 | 1.5x | 1.4x |
| LiH (all electrons) | 27/27 / 27/27 | 30.9 | 2.5x | 2.5x |
| BeH2 | 21/21 / 21/21 | 25.1 | 2.1x | 1.9x |
| H2O | 21/21 / 21/21 | 30.6 | 2.8x | 2.8x |
| H6 (tolerance 5e-4) | 15/15 / 15/15 | 145.8 | 3.3x | 4.6x |
| N2 (tolerance 3e-4, tail sweeps) | 21/21 / 21/21 | 87 | 1.4x | 1.2x |

The baseline here is plain sweeps, except for N2, where both methods use the confirm check. On H6, if the baseline also gets the confirm check, lazy is still 2.9x cheaper with shot noise and 2.1x under hardware noise. On N2, lazy also reaches chemical accuracy 1.7x sooner with shot noise.

**Main findings**
- Lazy ADAPT-VQE needs **1.4x to 4.6x fewer shots** than full sweeps on six molecules, with the same or better accuracy.
- The saving is largest on the 12-qubit molecules with large pools (LiH, H2O, H6), because a lazy screen skips most of the pool.
- The confirm check was needed to make lazy work on H6 under hardware noise. Without it, lazy kept adding operators that only looked useful because of noise, and it used 1.5x **more** shots than sweeps. With it, lazy uses 4.6x fewer.

**Limitations**
- **Stretched N2 under hardware noise.** One-angle-at-a-time relaxation does not move strongly coupled angles together well, so lazy needs extra operators, and deeper circuits are expensive under gate noise. `--tail_sweeps` fixes this for N2 (lazy then uses 1.2x fewer shots than the baseline), but it lowers savings on the other molecules, so it is off by default.
- **Very small problems.** For H2 and LiH at a single geometry (4 and 6 qubits), the pool is so small that lazy screening has nothing to skip, and lazy uses about 1.3x more shots.
- **Simulator only.** Shot counts come from a noise and measurement model, not from real hardware.

## Related work
Lazy ADAPT-VQE builds on ADAPT-VQE (Grimsley et al., 2019) and exact one-angle solves (Rotosolve, ExcitationSolve). ExcitationSolve re-optimizes all angles every step, which is our baseline. GGA-VQE freezes old angles, and energy-based ADAPT, Param-ADAPT and HA-ADAPT re-optimize everything and study noiseless runs. None of these re-measure only the stale top of the pool or revisit angles by stale gain.

## License
MIT. See `LICENSE`.