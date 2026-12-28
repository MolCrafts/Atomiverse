#pragma once
#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "gfn1_basis.h"
#include <array>
#include <vector>

namespace ATV::cpu::semiempirical::internal {
struct Gfn1System {
    int n_at = 0;
    int n_ao = 0;
    int n_sh = 0;
    int n_occ = 0; // Doubly occupied spatial orbitals at zero temperature
    int unpaired = 0;
    std::vector<const basis_data::Gfn1Element*> el;
    std::vector<std::array<double, 3>> xyz; // Bohr
    std::vector<double> cn;
    std::vector<basis::Shell> sh;
    std::vector<int> atom_sh0; // first shell of atom
    linalg::RealMatrix S;
    linalg::RealMatrix H0;
    std::vector<double> gamma; // n_sh * n_sh
};

void prepare_basis(Gfn1System& sys, const int* type, int n_at, int charge,
                   int multiplicity);
void update_geometry(Gfn1System& sys, const StorageReal* x,
                     const StorageReal* y, const StorageReal* z,
                     const int* type, double length);
} // namespace ATV::cpu::semiempirical::internal
