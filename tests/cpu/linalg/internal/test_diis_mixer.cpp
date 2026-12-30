#include "atomiverse/cpu/linalg/internal/diis_mixer.h"
#include "cdiis_threads.h"
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
using ATV::cpu::linalg::RealMatrix;
using ATV::cpu::linalg::internal::DIISMixer;

TEST(DIISMixer, StepUsesOneCoefficientVectorForCoupledSpins)
{
    const cdiis_test::Threads threads;
    DIISMixer gpw(2);
    DIISMixer gaussian(2, 0, 0);
    const RealMatrix first_a = {{1, 0}, {0, 1}};
    const RealMatrix first_b = {{10, 0}, {0, 10}};
    const RealMatrix second_a = {{3, 0}, {0, 3}};
    const RealMatrix second_b = {{30, 0}, {0, 30}};
    const RealMatrix e1 = {{1, 0}, {0, 0}};
    const RealMatrix e2 = {{0, 0}, {0, 2}};
    for (auto* mixer : {&gpw, &gaussian})
    {
        SCOPED_TRACE(mixer == &gpw ? "GPW" : "Gaussian");
        mixer->step(first_a, e1, first_b, e2);
        const auto [a, b] = mixer->step(second_a, e2, second_b, e1);
        // The combined Gram matrix is diag(5,5): both weights are 1/2.
        // Separate alpha/beta minimizations would instead use 4/5 and 1/5.
        EXPECT_NEAR(a(0, 0), 2, 1e-14);
        EXPECT_NEAR(b(0, 0), 20, 1e-14);
    }
}

TEST(DIISMixer, StepResolvesSmallOrthogonalResidualsWithoutChangingHistory)
{
    const cdiis_test::Threads threads;
    DIISMixer mixer(2, 0, 0, 1e8);
    const RealMatrix f = {{1.}};
    const RealMatrix g = {{3.}};
    const RealMatrix zero = {{0.}};
    const RealMatrix a = {{1e-9}};
    const RealMatrix b = {{2e-9}};
    mixer.step(f, a, f, zero);
    const auto [alpha, beta] = mixer.step(g, zero, g, b);
    // min c1² + 4 c2² with c1+c2=1 gives weights 4/5 and 1/5.
    EXPECT_NEAR(alpha(0, 0), 1.4, 1e-12);
    EXPECT_NEAR(beta(0, 0), 1.4, 1e-12);
    EXPECT_DOUBLE_EQ(mixer.gram()(0, 0), 1e-18);
    EXPECT_DOUBLE_EQ(mixer.gram()(1, 1), 4e-18);
}

TEST(DIISMixer, StepRegularizesDependentResidualsByTheirOwnNorm)
{
    DIISMixer mixer(2, 0.25);
    RealMatrix a = {{0.125}};
    RealMatrix b = {{0.25}};
    for (bool reset : {false, true})
    {
        SCOPED_TRACE(reset);
        if (reset)
            mixer.reset();
        mixer.step(a, a);
        // With the shift, the dependent residuals give weights (4/3,-1/3).
        EXPECT_NEAR(mixer.step(b, b)(0, 0), 1. / 12., 1e-14);
    }
}

TEST(DIISMixer, ErrorIntoLeavesLinearMixingWithoutHistory)
{
    const cdiis_test::Threads threads;
    DIISMixer mixer(1);
    RealMatrix f = {{1., 0.}, {0., 2.}};
    const RealMatrix p = {{1., 1.}, {1., 1.}};
    const RealMatrix identity = {{1., 0.}, {0., 1.}};
    RealMatrix error;
    mixer.prepare(2, 2);
    mixer.error_into(f, p, identity, &identity, error);
    // With S = X = I the commutator is F P - P F.
    EXPECT_DOUBLE_EQ(error(0, 1), -1.);
    EXPECT_EQ(mixer.gram().size(), 0U);
    EXPECT_EQ(mixer.coefficients().size(), 0U);
    EXPECT_THROW(mixer.step_in_place(f, error), std::invalid_argument);
}

TEST(DIISMixer, PrepareHistoryReservesBothSpinsBeforeTheFirstStep)
{
    DIISMixer mixer(2);
    mixer.prepare_history(2, 1, 2);
    const auto* gram = mixer.gram().data();
    ASSERT_EQ(mixer.gram().size(), 4U);
    RealMatrix f = {{1., 0.}, {0., 2.}};
    RealMatrix b = f;
    const RealMatrix e = {{1.}};
    const RealMatrix eb = {{2.}};
    EXPECT_THROW(mixer.step_in_place(f, e), std::invalid_argument);
    EXPECT_THROW(mixer.step_in_place(f, e, &b), std::invalid_argument);
    mixer.step_in_place(f, e, &b, &eb);
    EXPECT_EQ(mixer.gram().data(), gram);
    EXPECT_DOUBLE_EQ(mixer.gram()(0, 0), 5.);
}

TEST(DIISMixer, StepInPlaceReusesStorageAndDropsTheOldestResidual)
{
    DIISMixer mixer(2);
    RealMatrix f = {{1., 0.}, {0., 1.}};
    const RealMatrix x = {{1., 0.}, {0., 0.}};
    const RealMatrix y = {{0., 0.}, {0., 2.}};
    EXPECT_THROW(mixer.step_in_place(f, x), std::invalid_argument);
    mixer.prepare_history(2, 2, 1);
    const auto* output = f.data();
    const auto* gram = mixer.gram().data();
    const auto* coefficients = mixer.coefficients().data();
    mixer.step_in_place(f, x);
    EXPECT_DOUBLE_EQ(f(0, 0), 1.);
    f(0, 0) = 6.;
    mixer.step_in_place(f, y);
    // Orthogonal errors of norms 1 and 2 give weights 4/5 and 1/5.
    EXPECT_NEAR(f(0, 0), 2., 1e-14);
    f(0, 0) = 11.;
    mixer.step_in_place(f, x);
    EXPECT_NEAR(f(0, 0), 10., 1e-14);
    f(0, 0) = 16.;
    mixer.step_in_place(f, x);
    EXPECT_DOUBLE_EQ(f(0, 0), 16.);
    EXPECT_EQ(f.data(), output);
    EXPECT_EQ(mixer.gram().data(), gram);
    EXPECT_EQ(mixer.coefficients().data(), coefficients);
}

TEST(DIISMixer, RejectsNonpositiveHistoryDepth)
{
    const cdiis_test::Threads threads;
    EXPECT_THROW(DIISMixer(0, 0, 0), std::invalid_argument);
    EXPECT_THROW(DIISMixer(-1, 0, 0), std::invalid_argument);
}

// ── DIIS (linalg::internal::DIISMixer) ───────────────────────────────────────

TEST(DIISMixer, SingleEntry_ReturnsSameMatrix)
{
    const cdiis_test::Threads threads;
    DIISMixer diis(6, 0, 0);
    RealMatrix F = {{1.0, 0.5}, {0.5, 2.0}};
    RealMatrix e = {{0.01, 0.0}, {0.0, -0.01}};
    auto result = diis.step(F, e);
    EXPECT_NEAR(result(0, 0), 1.0, 1e-12);
    EXPECT_NEAR(result(0, 1), 0.5, 1e-12);
    EXPECT_NEAR(result(1, 1), 2.0, 1e-12);
}

TEST(DIISMixer, TwoEntries_WeightsSmallError)
{
    const cdiis_test::Threads threads;
    DIISMixer diis(6, 0, 0);
    RealMatrix F1 = {{1.0, 0.0}, {0.0, 2.0}};
    RealMatrix e1 = {{0.1, 0.0}, {0.0, -0.1}};
    RealMatrix F2 = {{1.1, 0.0}, {0.0, 1.9}};
    RealMatrix e2 = {{0.01, 0.0}, {0.0, -0.01}};
    diis.step(F1, e1);               // push first pair
    auto result = diis.step(F2, e2); // push second + extrapolate
    EXPECT_NE(result(0, 0), F1(0, 0));
    EXPECT_NE(result(0, 0), F2(0, 0));
}

TEST(DIISMixer, DualChannel_BothExtracted)
{
    const cdiis_test::Threads threads;
    DIISMixer diis(6, 0, 0);
    RealMatrix Fa = {{1.0}};
    RealMatrix Fb = {{2.0}};
    RealMatrix ea = {{0.01}};
    RealMatrix eb = {{0.02}};
    auto [ra, rb] = diis.step(Fa, ea, Fb, eb);
    EXPECT_NEAR(ra(0, 0), 1.0, 1e-12);
    EXPECT_NEAR(rb(0, 0), 2.0, 1e-12);
}

TEST(DIISMixer, ResetClearsHistory)
{
    const cdiis_test::Threads threads;
    DIISMixer diis(6, 0, 0);
    RealMatrix F = {{1.0}};
    RealMatrix e = {{0.01}};
    diis.step(F, e);
    EXPECT_EQ(diis.size(), 1);
    diis.reset();
    EXPECT_EQ(diis.size(), 0);
}

TEST(DIISMixer, ExtrapolatesFromIndependentResiduals)
{
    const cdiis_test::Threads threads;
    DIISMixer diis(2, 0, 0);
    const RealMatrix H1 = {{1.0, 0.0}, {0.0, 2.0}};
    const RealMatrix H2 = {{3.0, 0.0}, {0.0, 4.0}};
    diis.step(H1, RealMatrix{{2.0, 0.0}, {0.0, 0.0}});
    const auto mixed = diis.step(H2, RealMatrix{{0.0, 0.0}, {0.0, 1.0}});
    EXPECT_NEAR(mixed(0, 0), 2.6, 1e-14);
    EXPECT_NEAR(mixed(1, 1), 3.6, 1e-14);
    diis.reset();
    EXPECT_EQ(diis.step(H1, H1)(0, 0), H1(0, 0));
}

#ifdef ATV_HAS_HF
#include "cdiis_reference.h"
#include <limits>
#include <omp.h>
namespace
{
void check_group(const std::string& group)
{
    const auto records = gaussian_cdiis_fixture::load();
    unsigned checked = 0;
    for (const auto& r : records)
    {
        if (r.group == group)
        {
            SCOPED_TRACE(r.name);
            EXPECT_NO_THROW(gaussian_cdiis_fixture::run(r));
            ++checked;
        }
    }
    EXPECT_GT(checked, 0u);
}
} // namespace
TEST(DIISMixer, GaussianRestrictedAndCoupledSpins)
{
    const cdiis_test::Threads threads;
    check_group("spins");
}
TEST(DIISMixer, GaussianEmptyAndSharedSpins)
{
    const cdiis_test::Threads threads;
    check_group("empty");
}
TEST(DiisMixer, CdiisCoefficientsProjectsClusteredChainResiduals)
{
    // water_chain8_11_plus, physical history slots. OpenBLAS 0.3.26
    // DSYEVR returned INFO=1 with all nine eigenvalues reported.
    const RealMatrix gram = {
        {6.5453705170410111e-15, 1.117499502294787e-16, 9.3214035874478423e-17, -9.7904996244329605e-13,
         2.8743769638578337e-13, 1.4078357360742183e-13, 5.7313029810554127e-14, 3.2164725736731828e-14},
        {1.117499502294787e-16, 1.4618490584630189e-17, 8.7364620457223162e-18, -8.3599587169955788e-14,
         5.6873207770602532e-15, 3.3094967424606004e-17, 3.2346426990909922e-16, 2.5606471220273572e-16},
        {9.3214035874478423e-17, 8.7364620457223162e-18, 5.6090493738198382e-18, -1.0962566242895461e-13,
         -7.7887071879156733e-15, -1.5796280458211128e-15, 1.6501613325313172e-16, 2.4096709654100475e-16},
        {-9.7904996244329605e-13, -8.3599587169955788e-14, -1.0962566242895461e-13, 9.518487981364623e-08,
         1.4303673255611212e-08, 1.9286992351999798e-09, 1.1267309117153963e-10, -1.8795824938565132e-12},
        {2.8743769638578337e-13, 5.6873207770602532e-15, -7.7887071879156733e-15, 1.4303673255611212e-08,
         5.6742677685759927e-09, 1.2023395956669398e-09, -2.0433692269582581e-11, -1.84427784813065e-12},
        {1.4078357360742183e-13, 3.3094967424606004e-17, -1.5796280458211128e-15, 1.9286992351999798e-09,
         1.2023395956669398e-09, 3.1052558765770457e-10, -6.4190415807371024e-12, 3.6725147477552267e-13},
        {5.7313029810554127e-14, 3.2346426990909922e-16, 1.6501613325313172e-16, 1.1267309117153963e-10,
         -2.0433692269582581e-11, -6.4190415807371024e-12, 1.9172971416373239e-12, 4.3322863687831645e-13},
        {3.2164725736731828e-14, 2.5606471220273572e-16, 2.4096709654100475e-16, -1.8795824938565132e-12,
         -1.84427784813065e-12, 3.6725147477552267e-13, 4.3322863687831645e-13, 1.9121900773110839e-13}};
    ATV::cpu::linalg::RealVector spectrum;
    bool projected = false;
    const auto c = ATV::cpu::linalg::internal::cdiis_coefficients(gram, &spectrum, &projected);
    ASSERT_TRUE(projected);
    ASSERT_EQ(spectrum.size(), 9u);
    // SciPy 1.18.1 eigh(driver="evd") on the bordered matrix.
    // Allow for roundoff at unit scale in the nearly null modes.
    constexpr double expected[] = {-2.8284271162333354, 1.18414311e-18, 3.19934655e-16,
                                   4.23303125e-14,      9.97546974e-13, 2.93561125e-11,
                                   3.07245410e-9,       8.10432263e-8,  2.828427133259047};
    for (std::size_t i = 0; i < spectrum.size(); ++i)
        EXPECT_NEAR(spectrum(i), expected[i], 5e-15);
    ASSERT_EQ(c.size(), 8u);
    double sum = 0.;
    for (std::size_t i = 0; i < c.size(); ++i)
    {
        ASSERT_TRUE(std::isfinite(c(i)));
        sum += c(i);
        double residual = 0.;
        for (std::size_t j = 0; j < c.size(); ++j)
            residual += gram(i, j) * c(j);
        EXPECT_NEAR(residual, 0., 5e-15);
    }
    EXPECT_NEAR(sum, 1., 5e-14);
}

TEST(DIISMixer, GaussianSingularHistorySourcePolicy)
{
    const cdiis_test::Threads threads;
    check_group("singular");
}
TEST(DIISMixer, GaussianRectangularOrthogonalization)
{
    const cdiis_test::Threads threads;
    check_group("rectangular");
}
TEST(DIISMixer, GaussianCircularHistoryAndReset)
{
    const cdiis_test::Threads threads;
    check_group("history");
}
TEST(DIISMixer, GaussianReuseAndGraph)
{
    const cdiis_test::Threads threads;
    check_group("reuse");
}
TEST(DIISMixer, GaussianRejectsInvalidInputs)
{
    const cdiis_test::Threads threads;
    const RealMatrix f = {{1., .3}, {.3, 2.}};
    const RealMatrix p = {{1., 0.}, {0., 0.}};
    const RealMatrix s = {{1., 0.}, {0., 1.}};
    const auto e = DIISMixer::error(f, p, s);
    DIISMixer d(2, 0, 0);
    DIISMixer control(2, 0, 0);
    d.step(f, e);
    control.step(f, e);
    auto bad = f;
    bad(0, 0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(d.step(bad, e), std::invalid_argument);
    EXPECT_EQ(d.head(), 1);
    EXPECT_EQ(d.size(), 1);
    EXPECT_THROW(d.step(RealMatrix{{1.}}, RealMatrix{{1.}}), std::invalid_argument);
    EXPECT_THROW(d.step(f, e, f, e), std::invalid_argument);
    EXPECT_THROW(DIISMixer::error(f, p, s, &bad), std::invalid_argument);
    EXPECT_THROW(DIISMixer::error(f, RealMatrix{{1.}}, s), std::invalid_argument);
    const auto wrong_x = RealMatrix::from_shape({3, 2});
    EXPECT_THROW(DIISMixer::error(f, p, s, &wrong_x), std::invalid_argument);
    auto huge = e;
    huge.fill(std::numeric_limits<double>::max());
    EXPECT_THROW(d.step(f, huge), std::invalid_argument);
    const auto a = d.step(2 * f, e);
    const auto b = control.step(2 * f, e);
    EXPECT_DOUBLE_EQ(gaussian_cdiis_fixture::difference(a, b), 0.);
    EXPECT_THROW(DIISMixer(2, 3, 0), std::invalid_argument);
    EXPECT_THROW(DIISMixer(2, -1, 0), std::invalid_argument);
    EXPECT_THROW(DIISMixer(2, 0, std::numeric_limits<double>::infinity()), std::invalid_argument);
    d.reset();
    EXPECT_NO_THROW(d.step(f, e, f, e));
    EXPECT_THROW(d.step(f, e, f, e, &bad, &f), std::invalid_argument);
    EXPECT_THROW(d.step(f, e, f, e, &f, nullptr), std::invalid_argument);
}

TEST(DIISMixer, GaussianGenericPolicyRemainsUnchanged)
{
    const cdiis_test::Threads threads;
    const RealMatrix zero = {{0.}};
    const RealMatrix first = {{1.}};
    const RealMatrix second = {{3.}};
    DIISMixer generic(2);
    DIISMixer gaussian(2, 0, 0);
    generic.step(first, zero);
    gaussian.step(first, zero);
    EXPECT_DOUBLE_EQ(generic.step(second, zero)(0, 0), 3.);
    EXPECT_NEAR(gaussian.step(second, zero)(0, 0), 2., 1e-14);
}

TEST(DIISMixer, GaussianPanelWorkspaceAndReuse)
{
    const cdiis_test::Threads threads;
    // Rectangular (5 AO x 3 orthonormal) source pins: first coupled step.
    const auto records = gaussian_cdiis_fixture::load();
    const auto row = std::ranges::find_if(records, [](const auto& q) { return q.name == "rectangular"; });
    ASSERT_NE(row, records.end());
    const auto& r = *row;
    const auto& s = r.steps.front();
    ASSERT_EQ(r.s.shape(0), 5u);
    ASSERT_EQ(r.x.shape(1), 3u);
    ASSERT_EQ(r.channels, 2u);
    DIISMixer d(8, 0, 0);
    d.prepare(r.s.shape(0), r.x.shape(1));
    RealMatrix ea;
    RealMatrix eb;
    d.error_into(s.f[0], s.p[0], r.s, &r.x, ea);
    d.error_into(s.f[1], s.p[1], r.s, &r.x, eb);
    EXPECT_LE(gaussian_cdiis_fixture::difference(ea, s.errors[0]), 1e-8);
    EXPECT_LE(gaussian_cdiis_fixture::difference(eb, s.errors[1]), 1e-8);
    auto [fa, fb] = d.step(s.f[0], ea, s.f[1], eb);
    EXPECT_LE(gaussian_cdiis_fixture::difference(fa, s.mixed[0]), 1e-8);
    EXPECT_LE(gaussian_cdiis_fixture::difference(fb, s.mixed[1]), 1e-8);
    const auto gram = d.gram();
    const auto slots = d.slots();
    auto* address = ea.data();
    d.error_into(s.f[0], s.p[0], r.s, &r.x, ea);
    EXPECT_EQ(address, ea.data());
    EXPECT_LE(gaussian_cdiis_fixture::difference(d.working_fock(fa, r.x), s.working[0]), 1e-8);
    EXPECT_LE(gaussian_cdiis_fixture::difference(d.working_fock(fb, r.x), s.working[1]), 1e-8);
    auto bad_x = r.x;
    bad_x(0, 0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(d.error_into(s.f[0], s.p[0], r.s, &bad_x, ea), std::invalid_argument);
    EXPECT_THROW(d.working_fock(fa, bad_x), std::invalid_argument);
    EXPECT_EQ(d.head(), 1);
    EXPECT_EQ(d.size(), 1);
    EXPECT_EQ(d.slots(), slots);
    EXPECT_EQ(gaussian_cdiis_fixture::difference(d.gram(), gram), 0.);
    d.reset();
    EXPECT_NO_THROW(d.error_into(s.f[0], s.p[0], r.s, &r.x, ea));
    EXPECT_EQ(d.head(), 0);
    EXPECT_EQ(d.size(), 0);
}

TEST(DIISMixer, GaussianPanelsInsideExistingTeam)
{
    const cdiis_test::Threads threads;
    // The same independent, rectangular source pins run from an existing
    // caller team. Each owner has distinct scratch, outputs and histories.
    const auto records = gaussian_cdiis_fixture::load();
    auto row = std::ranges::find_if(records, [](const auto& r) { return r.name == "rectangular"; });
    ASSERT_NE(row, records.end());
    std::array<bool, 2> passed{false, false};
#pragma omp parallel num_threads(2)
    {
        const auto id = omp_get_thread_num();
        try
        {
            gaussian_cdiis_fixture::run(*row);
            passed[id] = true;
        }
        catch (const std::exception&)
        {
            passed[id] = false;
        }
    }
    EXPECT_TRUE(passed[0]);
    EXPECT_TRUE(passed[1]);
}

#endif // ATV_HAS_HF
