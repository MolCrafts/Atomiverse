/// @file tests/cpu/evaluate/test_single_point.cpp
/// @brief Unit tests of `cpu::single_point` (cpu/evaluate/single_point.h):
///        one borrowed RHF method driver on H2O/STO-3G.

#include <gtest/gtest.h>

#include "atomiverse/core/stage.h"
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

TEST(SinglePoint, SinglePointMatchesDirectMethodRun) {
    auto frame = make_h2o();

    cpu::scf::RHF direct{cpu::scf::BasisSet::STO3G};
    direct.with_gradient(false);
    direct.run(frame);
    const double e_direct = direct.energy(); // [Hartree]

    cpu::scf::RHF via_eval{cpu::scf::BasisSet::STO3G};
    via_eval.with_gradient(false);
    cpu::single_point(frame, via_eval);

    EXPECT_NEAR(e_direct, via_eval.energy(), 1e-10);
}

TEST(SinglePoint, SinglePointConvergesBorrowedMethodAndPublishesEnergy) {
    auto frame = make_h2o();
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    rhf.with_gradient(false);
    cpu::single_point(frame, rhf);
    EXPECT_TRUE(rhf.converged());
    EXPECT_LT(frame.meta.get(kEnergy), 0.0);
}
