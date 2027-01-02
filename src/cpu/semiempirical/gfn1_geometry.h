#pragma once
#include "gfn1_basis.h"
#include "xtb_input.h"
#include "xtb_system.h"

namespace ATV::cpu::semiempirical::internal
{
struct Gfn1System : ShellSystem<basis_data::Gfn1Element>
{
    int n_occ = 0; // Doubly occupied spatial orbitals at zero temperature
    int unpaired = 0;
    // Strict lower triangle of the three midpoint dipole integrals [Bohr].
    std::vector<std::array<double, 3>> centered_dipoles;
};

void prepare_basis(Gfn1System& sys, const int* type, int n_at, int charge, int multiplicity);
void update_geometry(Gfn1System& sys, const LaunchContext& rows, const StorageReal* x, const StorageReal* y,
                     const StorageReal* z, const int* type, double length, const std::array<double, 3>& field = {},
                     const XtbInput& input = {});
} // namespace ATV::cpu::semiempirical::internal
