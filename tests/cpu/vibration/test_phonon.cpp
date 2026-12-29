/// @file tests/cpu/vibration/test_phonon.cpp
/// @brief Unit tests of `cpu::vib::Phonon` (cpu/vibration/phonon.h): build-time
///        wiring of a GPW force source without a NeighborList.
///
/// Full FD spectrum is the e2e regression `reg_gpw-fd-phonon-si` (6N SCF).

#include <gtest/gtest.h>

#include <utility>

#include "atomiverse/core/stage.h"
#ifdef ATV_HAS_GPW
#include "atomiverse/cpu/gpw/gaussian_basis.h"
#include "atomiverse/cpu/gpw/gpw_evaluator.h"
#include "atomiverse/cpu/gpw/gth_potential.h"
#endif
#include "atomiverse/cpu/vibration/phonon.h"

using namespace ATV;
using namespace ATV::cpu::vib;

#ifdef ATV_HAS_GPW
TEST(Phonon, BuildAcceptsGpwEvaluatorWithoutNeighborList)
{
    const cpu::gpw::Kind Si{molrs::Element::Si, cpu::gpw::GaussianBasis(molrs::Element::Si, "DZVP-MOLOPT-GTH"),
                            cpu::gpw::GthPotential(molrs::Element::Si, "GTH-PBE-q4")};
    cpu::gpw::GpwDft dft{{Si}, /*cutoff_ry=*/150.0, cpu::xc::XCType::PADE};
    dft.set_max_iter(20);
    dft.set_convergence(1e-6);
    dft.set_mixing(0.4);
    cpu::gpw::GPWEvaluator eval(std::move(dft), /*compute_forces=*/true);

    Phonon phonon(1, 1, 1);
    // No set_neighbor — GPW is not a NeighborConsumer.
    phonon.on(ATV::vib::Phase::force).add_ref(eval);
    EXPECT_NO_THROW(phonon.build());
}
#endif

namespace
{
class CountingForce : public cpu::Potential
{
  public:
    std::string name() const override { return "counting_force"; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        ++calls_;
        ctx.frame.span(kAtom_fx)[0] -= ctx.frame.span(kAtom_x)[0];
        if (fail_)
            throw std::runtime_error("failed displacement");
    }
    int calls() const { return calls_; }
    void fail() { fail_ = true; }

  private:
    int calls_ = 0;
    bool fail_ = false;
};
} // namespace

TEST(Phonon, RunEvaluatesOnlyDisplacementsAndPreservesInputOnFailure)
{
    cpu::Frame unit(1);
    unit.box = cpu::Box::cubic(4);
    unit.span(kAtom_atomic_number)[0] = 14;
    unit.span(kAtom_mass)[0] = 28.085;
    unit.span(kAtom_fx)[0] = 7;
    unit.span(kAtom_x)[0] = 0;
    CountingForce force;
    Phonon phonon;
    phonon.set_evaluator_ref(force);
    const auto result = phonon.run(unit);
    EXPECT_EQ(force.calls(), 6);
    EXPECT_NEAR(result.hessian(0, 0), 1, 1e-7);
    EXPECT_EQ(unit.span(kAtom_fx)[0], 7);
    force.fail();
    EXPECT_THROW(phonon.run(unit), std::runtime_error);
    EXPECT_EQ(force.calls(), 7);
    EXPECT_EQ(unit.span(kAtom_x)[0], 0);
    EXPECT_EQ(unit.span(kAtom_fx)[0], 7);
    EXPECT_EQ(phonon.last_result().hessian(0, 0), result.hessian(0, 0));
}
