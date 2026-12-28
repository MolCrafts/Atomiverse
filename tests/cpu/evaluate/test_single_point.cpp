/// @file tests/cpu/evaluate/test_single_point.cpp
/// @brief Unit tests of `cpu::single_point` (cpu/evaluate/single_point.h):
///        one borrowed RHF method driver on H2O/STO-3G, one SCF iteration.

#include <gtest/gtest.h>

#include "atomiverse/core/stage.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/evaluate/single_point.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/methods.h"

using namespace ATV;

namespace {

/// @brief H2, 0.74 Angstrom. Symmetry fixes its STO-3G orbitals, so the SCF
///        converges as soon as it can compare two energies.
cpu::Frame make_h2() {
    cpu::Frame f(2);
    f.span(kAtom_z)[1] = 0.74;
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_atomic_number)[i] = 1;
        f.span(kAtom_mass)[i] = 1.008;
    }
    f.box = cpu::Box::cubic(20.0);
    return f;
}

} // namespace

TEST(SinglePoint, SinglePointRunsBorrowedMethodAndPublishesItsEnergy) {
    auto frame = make_h2();
    cpu::scf::RHF direct{cpu::scf::BasisSet::STO3G};
    cpu::scf::RHF borrowed{cpu::scf::BasisSet::STO3G};
    for (auto* method : {&direct, &borrowed}) {
        method->with_gradient(false);
        method->set_threads(1);
    }
    direct.calc_energy(frame);
    frame.meta.get(kEnergy) = 0;
    cpu::single_point(frame, borrowed);
    EXPECT_NEAR(borrowed.energy(), direct.energy(), 1e-11); // [Hartree]
    EXPECT_NEAR(frame.meta.get(kEnergy),
                borrowed.energy() * units::kHartreeInEv, 1e-9);
}
