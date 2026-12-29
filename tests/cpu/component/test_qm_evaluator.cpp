/// @file tests/cpu/component/test_qm_evaluator.cpp
/// @brief Unit tests of `cpu::QmEvaluator` (cpu/component/qm_evaluator.h): the
///        electrostatic-embedding capability probe is opt-in, and an engine
///        works on a private frame inside the Runtime of another one.
///
/// The Gaussian-method overrides (`MeanFieldMethod::as_embedding`, the
/// embedding-site setters) are tested with cpu/scf/mean_field_method.h.

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/qm_evaluator.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/semiempirical/am1.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_3ob_hubbard_derivs.h"
#include "atomiverse/cpu/semiempirical/dftb0.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
namespace qm = atv_test::semiempirical;

/// Engines that do not override `as_embedding()` (NDDO, DFTB) get the
/// default: no embedding capability.
TEST(QmEvaluator, AsEmbeddingDefaultsToNull)
{
    cpu::semiempirical::AM1 am1;
    cpu::semiempirical::DFTB2 dftb{cpu::semiempirical::DftbSkSet::MioSketch};
    cpu::semiempirical::DFTB0 dftb0;
    cpu::semiempirical::DFTB3 dftb3{cpu::semiempirical::DftbSkSet::MioSketch};
    cpu::semiempirical::GFN0 gfn0;
    cpu::QmEvaluator* engines[] = {&am1, &dftb, &dftb0, &dftb3, &gfn0};
    for (cpu::QmEvaluator* e : engines)
        EXPECT_EQ(e->as_embedding(), nullptr);
}

/// The parent Runtime is bound to a larger frame, as in a multiscale coupling.
TEST(QmEvaluator, EvaluateInParentRuntimeEqualsStandaloneForces)
{
    cpu::semiempirical::DFTB0 dftb0;
    cpu::semiempirical::DFTB3 sketch{cpu::semiempirical::DftbSkSet::MioSketch};
    cpu::semiempirical::DFTB3 threeob{cpu::semiempirical::DftbSkSet::ThreeOb};
    for (auto* dftb3 : {&sketch, &threeob})
        dftb3->set_hubbard_derivatives(cpu::semiempirical::basis_data::k3obHubbardDerivsHa);
    cpu::semiempirical::GFN0 gfn0;
    const auto check = [](auto& engine) {
        SCOPED_TRACE(engine.qm_evaluator_name());
        auto alone = qm::make_stretched_water();
        engine.calc_forces(alone);

        auto whole = qm::make_ch4();
        cpu::Runtime parent;
        parent.init();
        parent.set_frame(whole);
        auto region = qm::make_stretched_water();
        cpu::QmEvaluator& erased = engine;
        erased.prepare({parent.context(), region});
        erased.evaluate({parent.context(), region, 0, 0, true});
        EXPECT_NEAR(region.meta.get(kEnergy), alone.meta.get(kEnergy), 1e-9);
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            for (int i = 0; i < 3; ++i)
                EXPECT_NEAR(region.span(key)[i], alone.span(key)[i], 1e-8);
        }
    };
    check(dftb0);
    check(sketch);
    check(threeob);
    check(gfn0);
}
