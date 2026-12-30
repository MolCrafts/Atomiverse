#pragma once
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include "support/mbd_trimer.h"

namespace atv_test::scf
{
// Load the geometry and its converged determinant together, without an SCF loop.
inline ATV::cpu::scf::SlaterDeterminant load_mbd_trimer(const MbdTrimer& pin, ATV::cpu::Frame& frame)
{
    using namespace ATV;
    using namespace ATV::cpu::scf;
    for (int i = 0; i < 9; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = i % 3 == 0 ? 8 : 1;
        frame.span(kAtom_x)[i] = pin.xyz[i][0] * units::kBohrInAngstrom;
        frame.span(kAtom_y)[i] = pin.xyz[i][1] * units::kBohrInAngstrom;
        frame.span(kAtom_z)[i] = pin.xyz[i][2] * units::kBohrInAngstrom;
    }
    RealMatrix orbitals = xt::empty<double>({21, 21});
    RealVector energies = xt::empty<double>({21});
    RealVector occupation = xt::zeros<double>({21});
    for (int i = 0; i < 21; ++i)
    {
        energies(i) = pin.orbital_energies[i];
        occupation(i) = i < 15 ? 1.0 : 0.0;
        for (int j = 0; j < 21; ++j)
            orbitals(i, j) = pin.coefficients[i][j];
    }
    return {orbitals, energies, occupation, 15};
}
} // namespace atv_test::scf
