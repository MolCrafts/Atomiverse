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

cpu::Frame make_h2o() {
    cpu::Frame f(3);
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_x)[1] = 0.7572;
    f.span(kAtom_x)[2] = -0.7572;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_y)[2] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_z)[1] = -0.5860;
    f.span(kAtom_z)[2] = -0.5860;
    f.span(kAtom_atomic_number)[0] = 8;
    f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_atomic_number)[2] = 1;
    f.span(kAtom_mass)[0] = 15.999;
    f.span(kAtom_mass)[1] = 1.008;
    f.span(kAtom_mass)[2] = 1.008;
    f.box = cpu::Box::cubic(50.0);
    return f;
}

} // namespace

TEST(SinglePoint, SinglePointRunsBorrowedMethodAndPublishesItsEnergy) {
    auto frame = make_h2o();
    cpu::scf::RHF direct{cpu::scf::BasisSet::STO3G};
    cpu::scf::RHF borrowed{cpu::scf::BasisSet::STO3G};
    for (auto* method : {&direct, &borrowed}) {
        method->with_gradient(false);
        method->max_iter = 1;
        method->set_threads(1);
    }
    direct.run(frame);
    frame.meta.get(kEnergy) = 0;
    cpu::single_point(frame, borrowed);
    EXPECT_NEAR(borrowed.energy(), direct.energy(), 1e-11); // [Hartree]
    EXPECT_NEAR(frame.meta.get(kEnergy),
                borrowed.energy() * units::kHartreeInEv, 1e-9);
}
