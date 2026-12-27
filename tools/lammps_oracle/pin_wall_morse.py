"""Print LAMMPS fixed Morse wall pins in metal units."""

from functools import partial

from pin_steele import cases
from pin_wall_lj import pin

if __name__ == "__main__":
    morse = partial(pin, "morse", coefficients="0.010338 1.25 3.6 12")
    for name, face, plane, xyz in cases():
        morse(name, [(face, plane)], xyz)
    morse("equilibrium", [("zlo", 0)], [[10, 10, 3.6]])
    morse("hi/on", [("zhi", 28)], [[10, 10, 28]])
    morse("hi/behind", [("zhi", 28)], [[10, 10, 29]])
    morse("corner", [("xlo", 4), ("zhi", 28)], [[7, 8, 23], [9, 7, 25]])
    morse("md", [("zlo", 4)], [[10, 10, 7]])
