import math
from dataclasses import dataclass
from typing import List, Tuple


# Atomic representation of a molecule
@dataclass
class Atom:
    symbol: str
    position: Tuple[float, float, float]

# Molecular representation
@dataclass
class Molecule:
    name: str
    atoms: List[Atom]
    charge: int = 0
    spin: int = 0
    basis: str = "sto3g"

    def to_pyscf_string(self) -> str:
        return "; ".join(
            f"{atom.symbol} "
            f"{atom.position[0]} "
            f"{atom.position[1]} "
            f"{atom.position[2]}"
            for atom in self.atoms
        )

# Define specific molecules
h2 = Molecule(
    name="H2",
    atoms=[
        Atom("H", (0.0, 0.0, 0.0)),
        Atom("H", (0.0, 0.0, 0.735)),
    ],
    charge=0,
    spin=0,
    basis="sto3g",
)

h2o = Molecule(
    name="H2O",
    atoms=[
        Atom("O", (0.0, 0.0, 0.0)),
        Atom("H", (0.0, 0.0, 0.957)),
        Atom("H", (0.0, 0.957, 0.0)),
    ],
    charge=0,
    spin=0,
    basis="sto3g",
)

lih = Molecule(
    name="LiH",
    atoms=[
        Atom("Li", (0.0, 0.0, 0.0)),
        Atom("H", (0.0, 0.0, 1.6)),
    ],
    charge=0,
    spin=0,
    basis="sto3g",
)

n2 = Molecule(
    name="N2",
    atoms=[
        Atom("N", (0.0, 0.0, 0.0)),
        Atom("N", (0.0, 0.0, 1.10))
    ],
    charge=0,
    spin=0,
    basis="sto3g"
)

# Builds a linear chain of hydrogen atoms with equal spacing (in Angstrom)
def build_hydrogen_chain(num_atoms, distance):
    return Molecule(
        name=f"H{num_atoms}",
        atoms=[Atom("H", (0.0, 0.0, i * distance)) for i in range(num_atoms)],
        charge=0,
        spin=0,
        basis="sto3g",
    )

# Builds LiH at a given bond length
def build_lih(distance):
    return Molecule(
        name="LiH",
        atoms=[
            Atom("Li", (0.0, 0.0, 0.0)),
            Atom("H", (0.0, 0.0, distance)),
        ],
        charge=0,
        spin=0,
        basis="sto3g",
    )

# Builds N2 at a given bond length
def build_n2(distance):
    return Molecule(
        name="N2",
        atoms=[
            Atom("N", (0.0, 0.0, 0.0)),
            Atom("N", (0.0, 0.0, distance)),
        ],
        charge=0,
        spin=0,
        basis="sto3g",
    )

# Builds linear H-Be-H with both Be-H bonds at the given length
def build_beh2(distance):
    return Molecule(
        name="BeH2",
        atoms=[
            Atom("H", (0.0, 0.0, -distance)),
            Atom("Be", (0.0, 0.0, 0.0)),
            Atom("H", (0.0, 0.0, distance)),
        ],
        charge=0,
        spin=0,
        basis="sto3g",
    )

# Builds H2O with both O-H bonds at the given length and the equilibrium angle of 104.5 degrees
def build_h2o(distance, angle=104.5):
    half_angle = math.radians(angle / 2)
    return Molecule(
        name="H2O",
        atoms=[
            Atom("O", (0.0, 0.0, 0.0)),
            Atom("H", (0.0, distance * math.sin(half_angle), distance * math.cos(half_angle))),
            Atom("H", (0.0, -distance * math.sin(half_angle), distance * math.cos(half_angle))),
        ],
        charge=0,
        spin=0,
        basis="sto3g",
    )
