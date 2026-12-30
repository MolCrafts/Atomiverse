#include "atomiverse/cpu/gpw/internal/geometry_dispersion.h"

#include <vector>

#include <gtest/gtest.h>

TEST(GeometryDispersion, GeometryDispersionEnergyUsesMbdVolumeRatios)
{
    // libMBD 0.16.0, cmbd_mbd_scs_energy (rsscs, beta=0.83, a=6, nfreq=15).
    // Distorted water [Bohr] with fixed Hirshfeld ratios, energy in Hartree.
    using namespace ATV::cpu::gpw::internal;
    std::vector<GpwAtom> atoms(3);
    atoms[0].z = 8;
    atoms[1].z = 1;
    atoms[1].pos[0] = 1.72;
    atoms[1].pos[1] = 0.28;
    atoms[1].pos[2] = 0.43;
    atoms[2].z = 1;
    atoms[2].pos[0] = -0.68;
    atoms[2].pos[1] = 1.66;
    atoms[2].pos[2] = -0.46;
    const std::vector<double> ratios{0.28265308500306546, 0.38946966823297374, 0.3441629368290025};
    const auto energy = geometry_dispersion_energy(atoms, {}, false, ATV::gpw::MBD{.hirshfeld = true}, ratios);
    EXPECT_NEAR(energy, -0.00020826906952864377, 1e-8);
}
