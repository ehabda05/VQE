from .molecule import h2o, h2, n2, lih
from .molecule import build_hydrogen_chain, build_lih, build_n2, build_beh2, build_h2o


# List of molecules with their corresponding active space configurations
MOLECULES = {
    "h2": {"molecule": h2, "active_electrons": None, "active_orbitals": None},
    "lih": {"molecule": lih, "active_electrons": 2, "active_orbitals": 3},
    "h2o": {"molecule": h2o, "active_electrons": 4, "active_orbitals": 4},
    "n2": {"molecule": n2, "active_electrons": 6, "active_orbitals": 6}
}

# Bond-length scans used for the lazy ADAPT-VQE benchmarks (bond lengths in Angstrom)
CURVES = {
    "h4": {"builder": lambda d: build_hydrogen_chain(4, d), "bond_lengths": [0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4],
           "active_electrons": None, "active_orbitals": None},
    "lihf": {"builder": build_lih, "bond_lengths": [1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3.0, 3.3, 3.6],
             "active_electrons": None, "active_orbitals": None},
    "h6": {"builder": lambda d: build_hydrogen_chain(6, d), "bond_lengths": [1.0, 1.25, 1.5, 1.75, 2.0],
           "active_electrons": None, "active_orbitals": None},
    "beh2": {"builder": build_beh2, "bond_lengths": [1.0, 1.3, 1.6, 1.9, 2.2, 2.5, 2.8],
             "active_electrons": 4, "active_orbitals": 6},
    "h2o": {"builder": build_h2o, "bond_lengths": [0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0],
            "active_electrons": 8, "active_orbitals": 6},
    "n2": {"builder": build_n2, "bond_lengths": [0.9, 1.1, 1.3, 1.5, 1.7, 1.9, 2.1],
           "active_electrons": 6, "active_orbitals": 6}
}
