/// @file tests/cpu/task/test_task_spec.cpp
/// @brief Unit tests of cpu/task/task_spec.h: the params-variant -> wire ID
///        map (`component_id` / `component_name`), the `PairLJCutParams`
///        form selector `typed()`, and the invariants the `TaskSpec`
///        constructors enforce before anything is packed.

#include <gtest/gtest.h>

#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>

#include "atomiverse/cpu/task/task_spec.h"

using namespace ATV;
using namespace ATV::cpu::task;

TEST(CoulLongParams, ConstructorDefaultsAllShellWeightsToOne)
{
    const CoulLongParams defaults{0.32, 7};
    EXPECT_EQ(defaults, (CoulLongParams{0.32, 7, 1, 1, 1}));
    EXPECT_NE(defaults, (CoulLongParams{0.32, 7, 0, 1, 1}));
    EXPECT_NE(defaults, (CoulLongParams{0.32, 7, 1, 0, 1}));
    EXPECT_NE(defaults, (CoulLongParams{0.32, 7, 1, 1, 0}));
}

// ── component_id / component_name ───────────────────────────────────────

// Structurally near-identical params (the three cell relaxers, the "four
// doubles" pair styles, the "two vectors" bonded styles, the electrostatic
// params that lead with alpha, the string-led recorder and PW payloads) still
// decode when an arm is swapped, into the wrong component with plausible
// numbers: pin the variant -> ID map for every one of them.
TEST(ComponentId, ComponentIdMapsMdParamsToTheirOwnId)
{
    EXPECT_EQ(component_id(MDComponentParams{VelocityVerletParams{}}), ComponentId::VelocityVerlet);
    EXPECT_EQ(component_id(MDComponentParams{AngleCosineParams{}}), ComponentId::AngleCosine);
    EXPECT_EQ(component_id(MDComponentParams{FixEfieldParams{}}), ComponentId::FixEfield);
    EXPECT_EQ(component_id(MDComponentParams{MrecRecorderParams{}}), ComponentId::MrecRecorder);
    EXPECT_EQ(component_id(MDComponentParams{PairMorseParams{}}), ComponentId::PairMorse);
    EXPECT_EQ(component_id(MDComponentParams{PairBuckParams{}}), ComponentId::PairBuck);
    EXPECT_EQ(component_id(MDComponentParams{PairBornParams{}}), ComponentId::PairBorn);
    EXPECT_EQ(component_id(MDComponentParams{PairYukawaParams{}}), ComponentId::PairYukawa);
    EXPECT_EQ(component_id(MDComponentParams{PairWcaParams{}}), ComponentId::PairWCA);
    EXPECT_EQ(component_id(MDComponentParams{PairDpdParams{}}), ComponentId::PairDpd);
    EXPECT_EQ(component_id(MDComponentParams{BondFeneParams{}}), ComponentId::BondFene);
    EXPECT_EQ(component_id(MDComponentParams{DihedralCharmmParams{}}), ComponentId::DihedralCharmm);
    EXPECT_EQ(component_id(MDComponentParams{ImproperHarmonicParams{}}), ComponentId::ImproperHarmonic);
    EXPECT_EQ(component_id(MDComponentParams{PairLJCutCoulLongParams{}}), ComponentId::PairLJCutCoulLong);
    EXPECT_EQ(component_id(MDComponentParams{PairCoulCutParams{}}), ComponentId::PairCoulCut);
    EXPECT_EQ(component_id(MDComponentParams{CoulLongParams{}}), ComponentId::CoulLong);
    EXPECT_EQ(component_id(MDComponentParams{KSpacePmeParams{}}), ComponentId::KSpacePME);
    EXPECT_EQ(component_id(MDComponentParams{XyzRecorderParams{}}), ComponentId::XyzRecorder);
    // One params struct, one ID, two legal homes: AM1 in an MD payload maps
    // to the same ID as in a SinglePoint payload.
    EXPECT_EQ(component_id(MDComponentParams{AM1Params{}}), ComponentId::AM1);
    EXPECT_EQ(component_id(MDComponentParams{PWParams{}}), ComponentId::PW);
}

TEST(ComponentId, ComponentIdMapsMinimizeParamsToTheirOwnId)
{
    EXPECT_EQ(component_id(MinimizeComponentParams{LBFGSParams{}}), ComponentId::LBFGS);
    EXPECT_EQ(component_id(MinimizeComponentParams{CGParams{}}), ComponentId::CG);
    EXPECT_EQ(component_id(MinimizeComponentParams{FIREParams{}}), ComponentId::FIRE);
    EXPECT_EQ(component_id(MinimizeComponentParams{IsotropicCellRelaxParams{}}), ComponentId::IsotropicCellRelax);
    EXPECT_EQ(component_id(MinimizeComponentParams{AnisotropicCellRelaxParams{}}), ComponentId::AnisotropicCellRelax);
    EXPECT_EQ(component_id(MinimizeComponentParams{TriclinicCellRelaxParams{}}), ComponentId::TriclinicCellRelax);
    EXPECT_EQ(component_id(MinimizeComponentParams{JointIsotropicRelaxParams{}}), ComponentId::JointIsotropicRelax);
}

TEST(ComponentId, ComponentNameSpellsTheComponent)
{
    EXPECT_STREQ(component_name(ComponentId::AngleCosine), "AngleCosine");
    EXPECT_STREQ(component_name(ComponentId::FixEfield), "FixEfield");
    EXPECT_STREQ(component_name(ComponentId::MrecRecorder), "MrecRecorder");
}

// ── PairLJCutParams::typed ──────────────────────────────────────────────

TEST(PairLJCutParams, TypedReportsWhichConstructorTheMirrorSelects)
{
    PairLJCutParams single{0.0104, 3.4, 6.0};
    EXPECT_FALSE(single.typed());
    PairLJCutParams table{0.0, 0.0, 6.0};
    table.coeffs = {{0, 0, 0.0104, 3.4}};
    EXPECT_TRUE(table.typed());
}

TEST(PairLJCutParams, TypedRejectsMixedFormsAndR4WithoutTable)
{
    PairLJCutParams table{0.0, 0.0, 6.0};
    table.coeffs = {{0, 0, 0.0104, 3.4}};
    PairLJCutParams both = table;
    both.epsilon = 0.0104;
    EXPECT_THROW((void)both.typed(), std::invalid_argument);
    PairLJCutParams r4_only{0.0104, 3.4, 6.0};
    r4_only.r4 = {{0, 0, 0.05, 2.5, 6.0}};
    EXPECT_THROW((void)r4_only.typed(), std::invalid_argument);
}

// ── TaskSpec constructors ───────────────────────────────────────────────

TEST(TaskSpec, ConstructorRejectsNegativeBudget)
{
    EXPECT_THROW(TaskSpec(MDTask{{}, -1}), std::invalid_argument);
    EXPECT_THROW(TaskSpec(MinimizeTask{{}, -1, {}}), std::invalid_argument);
}

TEST(TaskSpec, ConstructorRejectsLbfgsWithoutMemory)
{
    MinimizeTask bad_lbfgs{{MinimizeComponentEntry{LBFGSParams{0, 0.01, 10}, std::nullopt}}, 10, {}};
    EXPECT_THROW(TaskSpec(std::move(bad_lbfgs)), std::invalid_argument);
}

TEST(TaskSpec, ConstructorRejectsInvalidCriterionTolerance)
{
    // `convergence` is a criterion variant; a default-constructed one is the
    // `ForceConverged` arm, so the tolerance check has to reach INTO the
    // alternative.
    MinimizeTask bad_tol{{}, 10, {}};
    std::get<ForceConvergedParams>(bad_tol.convergence).ftol = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(TaskSpec(std::move(bad_tol)), std::invalid_argument);

    // The pressure / stress criteria carry their own invariant: the
    // TOLERANCE must be positive (`PressureConverged` / `StressConverged`
    // throw on it), and a spec must not be able to smuggle past that only to
    // blow up at materialization.
    MinimizeTask bad_ptol{{}, 10, PressureConvergedParams{0.0, 0.0}};
    EXPECT_THROW(TaskSpec(std::move(bad_ptol)), std::invalid_argument);

    MinimizeTask bad_stol{{}, 10, StressConvergedParams{UniformStress{}, -1e-4}};
    EXPECT_THROW(TaskSpec(std::move(bad_stol)), std::invalid_argument);
}

TEST(TaskSpec, ConstructorRejectsStressCriterionWithEveryAxisMasked)
{
    // `StressConverged` refuses an all-masked axis set (it would judge
    // nothing and declare victory); the wire mirror must refuse it too.
    MinimizeTask all_masked{{}, 10, StressConvergedParams{UniformStress{0, {false, false, false}}, 1e-4}};
    EXPECT_THROW(TaskSpec(std::move(all_masked)), std::invalid_argument);
}

TEST(TaskSpec, ConstructorRejectsCountPhaseSentinel)
{
    MDTask md{{MDComponentEntry{PairLJCutParams{1, 1, 2}, MDBinding{ATV::md::Phase::COUNT, 0}}}, 1};
    EXPECT_THROW(TaskSpec(std::move(md)), std::invalid_argument);

    MinimizeTask min{{MinimizeComponentEntry{LBFGSParams{}, MinimizeBinding{ATV::minimizer::Phase::COUNT, 0}}}, 1, {}};
    EXPECT_THROW(TaskSpec(std::move(min)), std::invalid_argument);
}

TEST(TaskSpec, ConstructorRejectsEmptyAndNonfiniteComponentTargets)
{
    MinimizeTask empty{{}, 1, StressConvergedParams{cpu::StressTarget::Components{}, 0.01}};
    EXPECT_THROW(TaskSpec(std::move(empty)), std::invalid_argument);
    TriclinicCellRelaxParams tri;
    tri.target[5] = std::numeric_limits<double>::infinity();
    MinimizeTask bad{{{tri, std::nullopt}}, 1, StressConvergedParams{}};
    EXPECT_THROW(TaskSpec(std::move(bad)), std::invalid_argument);
    AnisotropicCellRelaxParams ortho;
    ortho.target = cpu::StressTarget::Diagonal{};
    MinimizeTask frozen{{{ortho, std::nullopt}}, 1, StressConvergedParams{}};
    EXPECT_THROW(TaskSpec(std::move(frozen)), std::invalid_argument);
}
