#include "atomiverse/cpu/linalg/internal/diis_mixer.h"
#include "cdiis_threads.h"
#include <gtest/gtest.h>
using ATV::cpu::linalg::RealMatrix;
using ATV::cpu::linalg::internal::DIISMixer;

TEST(DIISMixer, StepUsesOneCoefficientVectorForCoupledSpins) {
    const cdiis_test::Threads threads;
    DIISMixer gpw(2);
    DIISMixer gaussian(2, 0, 0);
    const RealMatrix first_a = {{1, 0}, {0, 1}};
    const RealMatrix first_b = {{10, 0}, {0, 10}};
    const RealMatrix second_a = {{3, 0}, {0, 3}};
    const RealMatrix second_b = {{30, 0}, {0, 30}};
    const RealMatrix e1 = {{1, 0}, {0, 0}};
    const RealMatrix e2 = {{0, 0}, {0, 2}};
    for (auto* mixer : {&gpw, &gaussian}) {
        SCOPED_TRACE(mixer == &gpw ? "GPW" : "Gaussian");
        mixer->step(first_a, e1, first_b, e2);
        const auto [a, b] = mixer->step(second_a, e2, second_b, e1);
        // The combined Gram matrix is diag(5,5): both weights are 1/2.
        // Separate alpha/beta minimizations would instead use 4/5 and 1/5.
        EXPECT_NEAR(a(0, 0), 2, 1e-14);
        EXPECT_NEAR(b(0, 0), 20, 1e-14);
    }
}

TEST(DIISMixer, StepRegularizesDependentResidualsByTheirOwnNorm) {
    DIISMixer mixer(2, 0.25);
    RealMatrix a = {{0.125}}, b = {{0.25}};
    for (bool reset : {false, true}) {
        SCOPED_TRACE(reset);
        if (reset)
            mixer.reset();
        mixer.step(a, a);
        // With the shift, the dependent residuals give weights (4/3,-1/3).
        EXPECT_NEAR(mixer.step(b, b)(0, 0), 1. / 12., 1e-14);
    }
}

TEST(DIISMixer, RejectsNonpositiveHistoryDepth) {
    const cdiis_test::Threads threads;
    EXPECT_THROW(DIISMixer(0, 0, 0), std::invalid_argument);
    EXPECT_THROW(DIISMixer(-1, 0, 0), std::invalid_argument);
}

// ── DIIS (linalg::internal::DIISMixer) ───────────────────────────────────────

TEST(DIISMixer, SingleEntry_ReturnsSameMatrix) {
    const cdiis_test::Threads threads;
    DIISMixer diis(6, 0, 0);
    RealMatrix F = {{1.0, 0.5}, {0.5, 2.0}};
    RealMatrix e = {{0.01, 0.0}, {0.0, -0.01}};
    auto result = diis.step(F, e);
    EXPECT_NEAR(result(0, 0), 1.0, 1e-12);
    EXPECT_NEAR(result(0, 1), 0.5, 1e-12);
    EXPECT_NEAR(result(1, 1), 2.0, 1e-12);
}

TEST(DIISMixer, TwoEntries_WeightsSmallError) {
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

TEST(DIISMixer, DualChannel_BothExtracted) {
    const cdiis_test::Threads threads;
    DIISMixer diis(6, 0, 0);
    RealMatrix Fa = {{1.0}}, Fb = {{2.0}};
    RealMatrix ea = {{0.01}}, eb = {{0.02}};
    auto [ra, rb] = diis.step(Fa, ea, Fb, eb);
    EXPECT_NEAR(ra(0, 0), 1.0, 1e-12);
    EXPECT_NEAR(rb(0, 0), 2.0, 1e-12);
}

TEST(DIISMixer, ResetClearsHistory) {
    const cdiis_test::Threads threads;
    DIISMixer diis(6, 0, 0);
    RealMatrix F = {{1.0}}, e = {{0.01}};
    diis.step(F, e);
    EXPECT_EQ(diis.size(), 1);
    diis.reset();
    EXPECT_EQ(diis.size(), 0);
}

TEST(DIISMixer, ExtrapolatesFromIndependentResiduals) {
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
#include "../../../../tools/pyscf_oracle/gaussian_cdiis_fixture.h"
#include <filesystem>
#include <limits>
#include <omp.h>
namespace {
void check_group(const std::string& group) {
    const auto file =
        std::filesystem::path(__FILE__).parent_path()
        / "../../../../tools/pyscf_oracle/pins/gaussian_cdiis.bin";
    const auto records = gaussian_cdiis_fixture::read(file.string());
    unsigned checked = 0;
    for (const auto& r : records)
        if (r.group == group) {
            SCOPED_TRACE(r.name);
            EXPECT_NO_THROW(gaussian_cdiis_fixture::run(r));
            ++checked;
        }
    EXPECT_GT(checked, 0u);
}
} // namespace
TEST(DIISMixer, GaussianRestrictedAndCoupledSpins) {
    const cdiis_test::Threads threads;
    check_group("spins");
}
TEST(DIISMixer, GaussianEmptyAndSharedSpins) {
    const cdiis_test::Threads threads;
    check_group("empty");
}
TEST(DIISMixer, GaussianSingularHistorySourcePolicy) {
    const cdiis_test::Threads threads;
    check_group("singular");
}
TEST(DIISMixer, GaussianRectangularOrthogonalization) {
    const cdiis_test::Threads threads;
    check_group("rectangular");
}
TEST(DIISMixer, GaussianCircularHistoryAndReset) {
    const cdiis_test::Threads threads;
    check_group("history");
}
TEST(DIISMixer, GaussianReuseAndGraph) {
    const cdiis_test::Threads threads;
    check_group("reuse");
}
TEST(DIISMixer, GaussianRejectsInvalidInputs) {
    const cdiis_test::Threads threads;
    const RealMatrix f = {{1., .3}, {.3, 2.}}, p = {{1., 0.}, {0., 0.}},
                     s = {{1., 0.}, {0., 1.}};
    const auto e = DIISMixer::error(f, p, s);
    DIISMixer d(2, 0, 0), control(2, 0, 0);
    d.step(f, e);
    control.step(f, e);
    auto bad = f;
    bad(0, 0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(d.step(bad, e), std::invalid_argument);
    EXPECT_EQ(d.head(), 1);
    EXPECT_EQ(d.size(), 1);
    EXPECT_THROW(d.step(RealMatrix{{1.}}, RealMatrix{{1.}}),
                 std::invalid_argument);
    EXPECT_THROW(d.step(f, e, f, e), std::invalid_argument);
    EXPECT_THROW(DIISMixer::error(f, p, s, &bad), std::invalid_argument);
    EXPECT_THROW(DIISMixer::error(f, RealMatrix{{1.}}, s),
                 std::invalid_argument);
    const auto wrong_x = RealMatrix::from_shape({3, 2});
    EXPECT_THROW(DIISMixer::error(f, p, s, &wrong_x), std::invalid_argument);
    auto huge = e;
    huge.fill(std::numeric_limits<double>::max());
    EXPECT_THROW(d.step(f, huge), std::invalid_argument);
    const auto a = d.step(2 * f, e), b = control.step(2 * f, e);
    EXPECT_DOUBLE_EQ(gaussian_cdiis_fixture::difference(a, b), 0.);
    EXPECT_THROW(DIISMixer(2, 3, 0), std::invalid_argument);
    EXPECT_THROW(DIISMixer(2, -1, 0), std::invalid_argument);
    EXPECT_THROW(DIISMixer(2, 0, std::numeric_limits<double>::infinity()),
                 std::invalid_argument);
    d.reset();
    EXPECT_NO_THROW(d.step(f, e, f, e));
    EXPECT_THROW(d.step(f, e, f, e, &bad, &f), std::invalid_argument);
    EXPECT_THROW(d.step(f, e, f, e, &f, nullptr), std::invalid_argument);
}

TEST(DIISMixer, GaussianGenericPolicyRemainsUnchanged) {
    const cdiis_test::Threads threads;
    const RealMatrix zero = {{0.}}, first = {{1.}}, second = {{3.}};
    DIISMixer generic(2), gaussian(2, 0, 0);
    generic.step(first, zero);
    gaussian.step(first, zero);
    EXPECT_DOUBLE_EQ(generic.step(second, zero)(0, 0), 3.);
    EXPECT_NEAR(gaussian.step(second, zero)(0, 0), 2., 1e-14);
}

TEST(DIISMixer, GaussianPanelWorkspaceAndReuse) {
    const cdiis_test::Threads threads;
    // Rectangular (5 AO x 3 orthonormal) source pins: first coupled step.
    const auto path =
        std::filesystem::path(__FILE__).parent_path()
        / "../../../../tools/pyscf_oracle/pins/gaussian_cdiis.bin";
    const auto records = gaussian_cdiis_fixture::read(path.string());
    const auto row =
        std::find_if(records.begin(), records.end(),
                     [](const auto& q) { return q.name == "rectangular"; });
    ASSERT_NE(row, records.end());
    const auto& r = *row;
    const auto& s = r.steps.front();
    ASSERT_EQ(r.s.shape(0), 5u);
    ASSERT_EQ(r.x.shape(1), 3u);
    ASSERT_EQ(r.channels, 2u);
    DIISMixer d(8, 0, 0);
    d.prepare(r.s.shape(0), r.x.shape(1));
    RealMatrix ea, eb;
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
    EXPECT_LE(gaussian_cdiis_fixture::difference(d.working_fock(fa, r.x),
                                                 s.working[0]),
              1e-8);
    EXPECT_LE(gaussian_cdiis_fixture::difference(d.working_fock(fb, r.x),
                                                 s.working[1]),
              1e-8);
    auto bad_x = r.x;
    bad_x(0, 0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(d.error_into(s.f[0], s.p[0], r.s, &bad_x, ea),
                 std::invalid_argument);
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

TEST(DIISMixer, GaussianPanelsInsideExistingTeam) {
    const cdiis_test::Threads threads;
    // The same independent, rectangular source pins run from an existing
    // caller team. Each owner has distinct scratch, outputs and histories.
    const auto path =
        std::filesystem::path(__FILE__).parent_path()
        / "../../../../tools/pyscf_oracle/pins/gaussian_cdiis.bin";
    const auto records = gaussian_cdiis_fixture::read(path.string());
    auto row = std::find_if(records.begin(), records.end(), [](const auto& r) {
        return r.name == "rectangular";
    });
    ASSERT_NE(row, records.end());
    std::array<bool, 2> passed{false, false};
#pragma omp parallel num_threads(2)
    {
        const auto id = omp_get_thread_num();
        try {
            gaussian_cdiis_fixture::run(*row);
            passed[id] = true;
        } catch (const std::exception&) {
            passed[id] = false;
        }
    }
    EXPECT_TRUE(passed[0]);
    EXPECT_TRUE(passed[1]);
}

#endif // ATV_HAS_HF
