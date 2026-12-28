// Overlap matrices, their bra derivatives and core-Hamiltonian elements in the
// def2-TZVPPD basis (def2-ECP for iodine), PySCF 2.15.1 / libcint 6.2.0.
// Atomic units; the overlap is the row-major lower triangle.
#pragma once
#include "../../../support/reference.h"
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace def2_tzvppd_reference {

struct Atom {
    int z;
    double bohr[3];
    int core;
    void read(atv_test::Reference& in) { in(z, bohr, core); }
};
struct CoreEntry {
    int i, j;
    double hartree;
    void read(atv_test::Reference& in) { in(i, j, hartree); }
};
struct AO {
    int atom, l, occurrence;
    std::string harmonic;
    void read(atv_test::Reference& in) { in(atom, l, occurrence, harmonic); }
};
struct Molecule {
    std::string name;
    std::vector<Atom> atoms;
    std::vector<AO> order;
    std::vector<double> overlap;
    int derivative_rows; // the functions of the first atom
    std::vector<double> bra_derivative;
    std::vector<CoreEntry> core;
    void read(atv_test::Reference& in) {
        in(name, atoms, order, overlap, derivative_rows, bra_derivative, core);
    }
};
/// "water", "methyl bromide", "methyl iodide" or "27 atoms".
inline const Molecule& molecule(std::string_view name) {
    static const auto all =
        atv_test::Reference::load<std::vector<Molecule>>("def2_tzvppd_overlap");
    for (const auto& m : all)
        if (m.name == name)
            return m;
    throw std::out_of_range("no such reference molecule");
}

} // namespace def2_tzvppd_reference
