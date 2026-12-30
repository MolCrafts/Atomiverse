/// @file tests/cpu/scf/test_mean_field_dynamics.cpp
/// @brief Unit tests of `MeanFieldMethod`: the nested launch in a parent loop (src/cpu/scf/mean_field_dynamics.cpp).

#include <stdexcept>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/electronic/aimd_method.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/methods.h"
#include "atomiverse/cpu/units/frame.h"

#ifdef ATV_HAS_EVALUATE
#include "atomiverse/cpu/evaluate/evaluate.h"
#endif

#include "cpu/scf/mean_field_helpers.h"

using namespace ATV;
using namespace ATV::cpu::scf;
using atv_test::scf::for_each_method;
using atv_test::scf::make_h2_frame;
using atv_test::scf::make_h2o;

// Car-Parrinello propagation cannot score a reversible trial: the nested
// entry refuses it before the cold seed (no SCF work) and leaves the trial
// flag of the caller's context untouched.
TEST(MeanFieldMethod, RunNestedRejectsTrialEvaluationUnderCarParrinello)
{
    cpu::electronic::CarParrinelloMethod<RHF> rhf(RHF{BasisSet::STO3G}, 400.0);
    cpu::Frame frame(0);
    cpu::Context ctx;
    ctx.exec.trial_evaluation = true;
    EXPECT_THROW(rhf.run_nested_erased(ctx, frame, 1), std::runtime_error);
    EXPECT_TRUE(ctx.exec.trial_evaluation);
}

#ifdef ATV_HAS_EVALUATE
namespace
{

constexpr double kH2Bond = 0.7122; ///< H–H separation [Å]

/// @brief Energy the classical stub contributes, per launch [eV].
constexpr double kStubEnergy = 1.5;

/// @brief Classical `+=` energy source, the co-author of the QM term.
class AccumulatingStub final : public cpu::Potential
{
  public:
    /// @param e Energy added to `kEnergy` on every launch [eV].
    explicit AccumulatingStub(double e) : e_(e) {}
    [[nodiscard]] std::string name() const override { return "accumulating_stub"; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        ++launches_;
        ctx.frame.meta.get(kEnergy) += e_;
    }
    /// Guards against a dead binding.
    [[nodiscard]] int launches() const { return launches_; }

  private:
    int launches_ = 0;
    double e_; ///< Contribution per launch [eV].
};

} // namespace

// A parent loop never reads converged(), so a mounted method must throw even
// when only the energy is wanted.
TEST(MeanFieldMethod, RunNestedRejectsUnconvergedScf)
{
    for_each_method([](auto method) {
        SCOPED_TRACE(method.name());
        for (const bool gradient : {false, true})
        {
            auto frame = make_h2o();
            method.set_max_iter(2);
            method.set_compute_force(gradient);
            cpu::Evaluate eval;
            eval.set_units("metal");
            eval.on(evaluate::Phase::evaluate).add_ref(method);
            eval.build();
            EXPECT_THROW(eval.run(frame), std::runtime_error);
        }
    });
}

// A budget below the method's own cap asks for the truncated energy.
TEST(MeanFieldMethod, RunNestedAcceptsSmallerBudget)
{
    auto frame = make_h2o();
    RHF rhf{BasisSet::STO3G};
    rhf.set_compute_force(false);
    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.on(evaluate::Phase::evaluate).add_ref(rhf, /*order=*/0, /*budget=*/2);
    eval.build();
    EXPECT_NO_THROW(eval.run(frame));
    EXPECT_FALSE(rhf.converged());
    EXPECT_EQ(rhf.iterations(), 2);
}

// After a pass co-bound with a classical source, `kEnergy` carries the sum
// but `kEnergyElectronic` carries the QM share alone. The classical stub
// deliberately does not touch `kEnergyElectronic`: the electronic term is a
// measurement, not a copy of `kEnergy`.
TEST(MeanFieldMethod, EvaluateWritesOnlyItsOwnShareToElectronicEnergy)
{
    cpu::Frame frame = make_h2_frame(kH2Bond);

    AccumulatingStub stub{kStubEnergy};
    RHF rhf{BasisSet::STO3G};
    rhf.set_compute_force(false);

    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.on(evaluate::Phase::evaluate).add_ref(stub, /*order=*/0);
    eval.on(evaluate::Phase::evaluate).add_ref(rhf, /*order=*/10);
    eval.set_threads(1);
    eval.build();
    eval.run(frame);

    ASSERT_EQ(stub.launches(), 1);

    const double electronic = rhf.energy() * units::kHartreeInEv;
    EXPECT_NEAR(frame.meta.get(kEnergy), kStubEnergy + electronic, 1e-10);
    EXPECT_NEAR(frame.meta.get(kEnergyElectronic), electronic, 1e-10);
}

// An RHF/STO-3G H2 evaluation in each run unit style gives the energy and
// forces of the native electronic run, written into the frame's own force
// buffer.
TEST(MeanFieldMethod, SetUnitsGivesSameEnergyAndForcesInEveryRunStyle)
{
    cpu::Frame native(2);
    units::annotate(native, "electronic");
    native.span(kAtom_x)[1] = .8;
    for (int i = 0; i < 2; ++i)
    {
        native.span(kAtom_atomic_number)[i] = 1;
        native.span(kAtom_mass)[i] = 1.008;
    }
    native.box = cpu::Box::cubic(20.);
    RHF reference{BasisSet::STO3G};
    reference.calc_forces(native);
    for (const auto* style : {"metal", "real", "si", "electron", "micro", "nano", "cgs"})
    {
        SCOPED_TRACE(style);
        auto work = units::convert(native, style);
        auto* const force = work.span(kAtom_fx).data();
        cpu::Evaluate evaluation;
        evaluation.set_units(style);
        RHF method{BasisSet::STO3G};
        method.set_units(style);
        evaluation.on(evaluate::Phase::evaluate).add(std::move(method));
        evaluation.build();
        evaluation.run(work);
        EXPECT_EQ(force, work.span(kAtom_fx).data());
        auto result = units::convert(work, "electronic");
        EXPECT_NEAR(result.meta.get(kEnergy), native.meta.get(kEnergy), 1.e-9);
        for (int i = 0; i < 2; ++i)
            EXPECT_NEAR(result.span(kAtom_fx)[i], native.span(kAtom_fx)[i], 1.e-8);
    }
}
#endif // ATV_HAS_EVALUATE
