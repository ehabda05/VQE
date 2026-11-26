from .molecule import h2o, h2, n2, lih


# List of molecules with their corresponding active space configurations
MOLECULES = {
    "h2": {"molecule": h2, "active_electrons": None, "active_orbitals": None},
    "lih": {"molecule": lih, "active_electrons": 2, "active_orbitals": 3},
    "h2o": {"molecule": h2o, "active_electrons": 4, "active_orbitals": 4},
    "n2": {"molecule": n2, "active_electrons": 6, "active_orbitals": 6}
}