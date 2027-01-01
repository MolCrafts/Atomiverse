#pragma once
#include "gfn1_basis.h"
#include "xtb_system.h"

namespace ATV::cpu::semiempirical::internal
{
struct Gfn1System : ShellSystem<basis_data::Gfn1Element>
{
    int n_occ = 0; // Doubly occupied spatial orbitals at zero temperature
    int unpaired = 0;
};

void prepare_basis(Gfn1System& sys, const int* type, int n_at, int charge, int multiplicity);
void update_geometry(Gfn1System& sys, const StorageReal* x, const StorageReal* y, const StorageReal* z, const int* type,
                     double length, const std::array<double, 3>& field = {});
} // namespace ATV::cpu::semiempirical::internal
