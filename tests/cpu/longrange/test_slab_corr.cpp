/// @file tests/cpu/longrange/test_slab_corr.cpp
/// @brief Unit tests of the quasi-2D slab correction (cpu/longrange/slab_corr.h,
///        Yeh–Berkowitz / LAMMPS `kspace_modify slab`): `slab_corr_energy`
///        and `slab_corr_add_forces` against their closed forms. The
///        correction inside `KSpaceEwald` is tested in test_ewald.cpp.

#include <gtest/gtest.h>

#include "atomiverse/core/precision.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/longrange/slab_corr.h"

using namespace ATV;

TEST(SlabCorr, SlabCorrEnergyOfNeutralCellIsDipoleSquared) {
    // Mz = 4*(+1)*5 + 4*(-1)*15 = −40; V' = 12*12*20*3 = 8640
    const double mz = -40.0;
    const double vol = 12.0 * 12.0 * 20.0 * 3.0;
    const double zprd = 20.0 * 3.0;
    const double e =
        longrange::slab_corr_energy(mz, /*Q=*/0.0, /*mz_r2=*/0.0, vol, zprd,
                                    /*qqrd2e=*/1.0);
    const double expect = units::UnitSystem::lj().coulomb_constant() * 2.0
                          * units::pi * mz * mz / vol;
    EXPECT_NEAR(e, expect, 1e-12);
}

TEST(SlabCorr, SlabCorrAddForcesMatchesEnergyGradient) {
    // Single movable +1 charge; fixed background −1 so Q=0, Mz depends on z.
    // E_slab = ke * 2π / V * (q1 z1 + q2 z2)²
    // dE/dz1 = ke * 4π / V * Mz * q1  ⇒  Fz1 = −dE/dz1 = −ke 4π Mz q1 / V
    const double vol = 1000.0;
    const double mz = 2.0 * 3.0 + (-1.0) * 1.0; // = 5
    double fz[1] = {0.0};
    StorageReal q[1] = {2.0};
    StorageReal z[1] = {3.0};
    longrange::slab_corr_add_forces(q, z, 1, mz, /*Q=*/1.0, vol, /*qqrd2e=*/1.0,
                                    fz);
    // ffact * q * (Mz − Q z) = ke*(-4π/V)*2*(5 − 1*3) = ke*(-4π/V)*2*2
    const double expect = units::UnitSystem::lj().coulomb_constant()
                          * (-4.0 * units::pi / vol) * 2.0 * (mz - 1.0 * 3.0);
    EXPECT_NEAR(fz[0], expect, 1e-12);
}
