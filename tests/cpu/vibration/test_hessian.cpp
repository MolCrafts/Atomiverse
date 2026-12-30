/// @file tests/cpu/vibration/test_hessian.cpp
/// @brief Unit tests of `cpu::vib::Hessian` (cpu/vibration/hessian.h): the
///        Plan both constructors compile, the force kinds `build()` accepts,
///        and the per-displacement zeroing of the force / energy accumulators
///        in `run()`.
///
/// `Hessian::run()` replays `vib::Phase::force` `6N` times against ONE Frame.
/// Force sources in this tree ACCUMULATE (`f[i] += ...`, `kEnergy += ...`), so
/// unless the hosting driver zeroes `kAtom_f*` before each displacement pass the
/// evaluator writes into a running sum. Central-differencing a running sum of a
/// linear restoring force yields exactly HALF the true curvature.

#include <gtest/gtest.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/plan.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/frame/box.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/internal/search_axes.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cpu/vibration/hessian.h"
#include "atomiverse/cpu/vibration/hessian_accumulator.h"
#include "atomiverse/cpu/vibration/hessian_workspace.h"
#include "atomiverse/cpu/vibration/nist_constants.h"
#include "support/model_surfaces.h"
#if defined(ATV_HAS_POTENTIALS) && defined(ATV_HAS_NEIGHBOR)
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#endif
#ifdef ATV_HAS_SEMIEMPIRICAL
#include "atomiverse/cpu/semiempirical/gfn0.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"
#include "atomiverse/cpu/semiempirical/ipea.h"
#endif

#include "cpu/driver/driver_test_helpers.h"
#include "cpu/record/mrec_helpers.h"

namespace
{

/// @brief Force spring constant used by the harmonic stub [eV/Angstrom^2].
///
/// Deliberately not 1.0: `k/2` (the accumulating artifact) and `k` are then
/// distinct from each other AND from any accidental unit value.
constexpr double kSpring = 2.5;

/// @brief Isotropic harmonic stub centred on the origin, written the way every
///        real evaluator writes: `+=` into the accumulator channels.
///
/// `U = 1/2 k |r|^2`, `F = -k r`. A sole source, so with correct per-pass
/// zeroing the assembled Cartesian Hessian is exactly `k * I` (the force is
/// linear, so the central difference carries no truncation error).
class AccumulatingHarmonic : public ATV::cpu::Potential
{
  public:
    /// @brief Construct with a spring constant.
    /// @param k Spring constant [eV/Angstrom^2].
    explicit AccumulatingHarmonic(double k) : k_(k) {}
    void set_fail(bool fail) { fail_ = fail; }
    [[nodiscard]] double final_x() const { return final_x_; }

    [[nodiscard]] std::string name() const override { return "accumulating_harmonic"; }

    void launch(const ATV::cpu::LaunchContext& ctx) override
    {
        auto& f = ctx.frame;
        final_x_ = f.span(ATV::kAtom_x)[0];
        const int n = f.nlocal();
        double e = 0.0;
        for (int i = 0; i < n; ++i)
        {
            const double dx = f.span(ATV::kAtom_x)[i];
            const double dy = f.span(ATV::kAtom_y)[i];
            const double dz = f.span(ATV::kAtom_z)[i];
            e += 0.5 * k_ * (dx * dx + dy * dy + dz * dz);
            f.span(ATV::kAtom_fx)[i] += -k_ * dx;
            f.span(ATV::kAtom_fy)[i] += -k_ * dy;
            f.span(ATV::kAtom_fz)[i] += -k_ * dz;
        }
        f.meta.get(ATV::kEnergy) += e;
        if (fail_)
            throw std::runtime_error("force evaluation failed");
    }

  private:
    double k_; ///< Spring constant [eV/Angstrom^2].
    bool fail_ = false;
    double final_x_ = 0;
};

/// @brief One atom sitting exactly at the harmonic minimum (the origin).
/// @return A single-atom Frame in a box large enough never to bind.
ATV::cpu::Frame atom_at_origin()
{
    ATV::cpu::Frame f(1);
    f.span(ATV::kAtom_x)[0] = 0.0;
    f.span(ATV::kAtom_y)[0] = 0.0;
    f.span(ATV::kAtom_z)[0] = 0.0;
    f.span(ATV::kAtom_mass)[0] = 12.0;
    f.span(ATV::kAtom_atomic_number)[0] = 6;
    f.span(ATV::kAtom_tag)[0] = 1;
    f.box = ATV::cpu::Box::cubic(50.0);
    return f;
}

/// @brief Component-name sequence of one compiled Plan phase slot.
/// @param plan Compiled plan to read.
/// @param phase Slot index (the phase enum's integer value).
/// @return Names in execution order.
std::vector<std::string> slot_names(const ATV::Plan<ATV::cpu::Component>& plan, std::size_t phase)
{
    std::vector<std::string> names;
    for (const auto& op : plan.slots[phase].ops)
        names.push_back(op.component->name());
    return names;
}

#ifdef ATV_HAS_SEMIEMPIRICAL
/// @brief `build()` of a Hessian whose only force source is `method` must
///        succeed.
template <typename Method>
void expect_build_accepts_force_method(const char* label)
{
    SCOPED_TRACE(label);
    Method method;
    ATV::cpu::vib::Hessian hess(298.15, 1.01325, 1, 1, "", "");
    hess.on(ATV::vib::Phase::force).add(std::move(method));
    EXPECT_NO_THROW(hess.build());
}
#endif

} // namespace

// ─── build(): Plan of both constructors ─────────────────────────────────

TEST(Hessian, BuildCompilesDefaultPlanShape)
{
    ATV::cpu::vib::Hessian hess;
    atv_test::StubForceEvaluator force;
    hess.on(ATV::vib::Phase::force).add_ref(force);
    hess.build();

    const auto& plan = hess.plan();
    ASSERT_EQ(plan.slots.size(), static_cast<std::size_t>(ATV::vib::Phase::COUNT));
    using P = ATV::vib::Phase;
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(P::setup)),
              (std::vector<std::string>{"vib_reference_geometry"}));
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(P::displace)), (std::vector<std::string>{"vib_displace_step"}));
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(P::force)),
              (std::vector<std::string>{"zero_forces", "zero_energy", "stub_force"}))
        << "Hessian() must bind ZeroForces @ -1000 and ZeroEnergy @ -999 "
           "before the user force source";
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(P::accumulate)),
              (std::vector<std::string>{"vib_hessian_accumulator"}));
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(P::diagonalize)),
              (std::vector<std::string>{"vib_symmetrize", "vib_mass_weighting", "hessian_diagonalizer"}));
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(P::thermochem)), (std::vector<std::string>{"vib_thermochem"}));
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(P::end_of_step)),
              (std::vector<std::string>{"vib_frequency_report", "vib_normal_mode_writer"}));
}

/// Zeroing is a driver binding, so it must be there however the driver was
/// built; the test-only `WithoutAccumulator` ctor is a second wiring site that
/// can silently drift from the full chain.
TEST(Hessian, ConstructorWithoutAccumulatorBindsZeroForcesAndZeroEnergy)
{
    const std::vector<std::string> expected{"zero_forces", "zero_energy", "stub_force"};
    const auto force_slot = static_cast<std::size_t>(ATV::vib::Phase::force);

    // A caller-supplied accumulator gets it past validate_components() so the
    // compiled Plan is observable.
    ATV::cpu::vib::HessianWorkspace ws;
    ATV::cpu::vib::Hessian hess{ATV::cpu::vib::Hessian::WithoutAccumulator{}};
    hess.on(ATV::vib::Phase::accumulate).add(ATV::cpu::vib::HessianAccumulator{&ws}, 0);
    atv_test::StubForceEvaluator force;
    hess.on(ATV::vib::Phase::force).add_ref(force);
    hess.build();
    EXPECT_EQ(slot_names(hess.plan(), force_slot), expected)
        << "Hessian(WithoutAccumulator) must carry the same Zero bindings "
           "as the full chain";
}

#ifdef ATV_HAS_SEMIEMPIRICAL
/// Every xTB method is accepted as the
/// `vib::Phase::force` source (`validate_components` -> `require_force`).
TEST(Hessian, BuildAcceptsSemiempiricalForceSource)
{
    expect_build_accepts_force_method<ATV::cpu::semiempirical::GFN0>("GFN0");
    expect_build_accepts_force_method<ATV::cpu::semiempirical::GFN1>("GFN1");
    expect_build_accepts_force_method<ATV::cpu::semiempirical::GFN2>("GFN2");
    expect_build_accepts_force_method<ATV::cpu::semiempirical::IPEA>("IPEA");
}
#endif

// ─── run() ──────────────────────────────────────────────────────────────

/// An accumulating sole source must produce the analytic curvature `k`, not
/// the running-sum artifact `k/2`.
TEST(Hessian, RunYieldsAnalyticCurvatureForAccumulatingSource)
{
    ATV::cpu::Frame frame = atom_at_origin();

    ATV::cpu::vib::Hessian hess(
        /*temperature=*/298.15, /*pressure=*/1.01325,
        /*multiplicity=*/1, /*symmetry_number=*/1,
        /*frequency_tsv=*/atv_test::fresh_tmp_store("atv_test_hessian_zeroing_freq.tsv"),
        /*mode_xyz_prefix=*/atv_test::fresh_tmp_store("atv_test_hessian_zeroing_mode"));
    hess.on(ATV::vib::Phase::force).add(AccumulatingHarmonic{kSpring});
    hess.set_threads(1);
    hess.enable_profiling(ATV::ProfileLevel::off);
    hess.build();

    const ATV::cpu::vib::HessianResult res = hess.run(frame);

    ASSERT_EQ(res.n_atoms, 1);
    ASSERT_EQ(static_cast<int>(res.hessian.shape(0)), 3);
    ASSERT_EQ(static_cast<int>(res.hessian.shape(1)), 3);

    // Relative 1e-8 on the diagonal: a linear force differences exactly, so the
    // only error left is floating-point.
    const double tol = 1e-8 * kSpring;
    for (int c = 0; c < 3; ++c)
    {
        SCOPED_TRACE("Cartesian coordinate " + std::to_string(c));
        EXPECT_NEAR(res.hessian(c, c), kSpring, tol)
            << "H(" << c << "," << c << ") = " << res.hessian(c, c) << "; the analytic curvature is k = " << kSpring
            << ". Half of k means the driver let the accumulating evaluator "
               "sum forces across the 6N displacement passes.";
    }
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            if (i != j)
            {
                EXPECT_NEAR(res.hessian(i, j), 0.0, tol) << "off-diagonal H(" << i << "," << j << ")";
            }
        }
    }
}

TEST(Hessian, RunPreservesInputAcrossFailureAndRetry)
{
    using namespace ATV;
    auto frame = atom_at_origin();
    frame.span(kAtom_fx)[0] = 7;
    frame.span(kAtom_vy)[0] = 3;
    frame.meta.get(kEnergy) = 42;
    AccumulatingHarmonic force(kSpring);
    cpu::vib::Hessian driver(298.15, 1.01325, 1, 1, "", "");
    driver.on(vib::Phase::force).add_ref(force);
    driver.build();

    force.set_fail(true);
    EXPECT_THROW(driver.run(frame), std::runtime_error);
    EXPECT_EQ(frame.span(kAtom_x)[0], 0);
    EXPECT_EQ(frame.span(kAtom_fx)[0], 7);
    EXPECT_EQ(frame.meta.get(kEnergy), 42);
    EXPECT_FALSE(units::has_frame_units(frame));

    force.set_fail(false);
    frame.span(kAtom_atomic_number)[0] = 0;
    EXPECT_THROW(driver.run(frame), std::invalid_argument);
    EXPECT_EQ(frame.meta.get(kEnergy), 42);
    frame.span(kAtom_atomic_number)[0] = 6;

    for (const auto* const profile : {"metal", "real"})
    {
        units::annotate(frame, profile);
        frame.span(kAtom_x)[0] += 1;
        const auto x = frame.span(kAtom_x)[0];
        const auto result = driver.run(frame);
        EXPECT_EQ(result.frequencies.size(), 0u);
        EXPECT_EQ(result.normal_modes.shape(1), 0u);
        EXPECT_NEAR(result.hessian(0, 0), kSpring, 1e-10);
        EXPECT_EQ(frame.span(kAtom_x)[0], x);
        EXPECT_EQ(force.final_x(), x);
        EXPECT_EQ(frame.span(kAtom_fx)[0], 7);
        EXPECT_EQ(frame.span(kAtom_vy)[0], 3);
        EXPECT_EQ(frame.meta.get(kEnergy), 42);
        EXPECT_EQ(units::frame_profile(frame), profile);
    }
}

TEST(Hessian, RunPartialDisplacesOnlyFreeAxesAndPreservesCallerOnFailure)
{
    using namespace ATV;
    auto frame = atom_at_origin();
    frame.span(kAtom_y)[0] = 3;
    frame.span(kAtom_fx)[0] = 7;
    frame.meta.get(kEnergy) = 42;
    frame.blocks.emplace("fixed_axes", cpu::Block(1));
    const auto& columns = cpu::internal::axis_columns;
    for (auto key : columns)
        frame.block("fixed_axes").insert(key.key, {.dtype = ColDType::Int});
    for (int i = 0; i < 4; ++i)
        frame.span(columns[i])[0] = static_cast<int>(i == 0 || i == 2);

    int calls = 0;
    bool fail = true;
    atv_test::FrameFunction record{[&](cpu::Frame& f) {
        const double shift = calls % 2 == 0 ? 0.001 : -0.001;
        EXPECT_EQ(f.span(kAtom_y)[0], 3);
        EXPECT_EQ(f.span(kAtom_x)[0], static_cast<StorageReal>(calls < 2 ? shift : 0));
        EXPECT_EQ(f.span(kAtom_z)[0], static_cast<StorageReal>(calls >= 2 && calls < 4 ? shift : 0));
        EXPECT_EQ(f.span(kAtom_fx)[0], 0);
        EXPECT_EQ(f.span(kAtom_fy)[0], 0);
        EXPECT_EQ(f.span(kAtom_fz)[0], 0);
        EXPECT_EQ(f.meta.get(kEnergy), 0);
        ++calls;
        f.span(kAtom_fx)[0] -= kSpring * f.span(kAtom_x)[0];
        f.span(kAtom_fy)[0] += 17;
        f.span(kAtom_fz)[0] -= 2 * kSpring * f.span(kAtom_z)[0];
        f.meta.get(kEnergy) += 1;
        if (fail)
            throw std::runtime_error("force evaluation failed");
    }};
    cpu::vib::Hessian driver(298.15, 1.01325, 1, 1, "", "");
    driver.set_evaluator_ref(record);
    auto check_input = [&] {
        EXPECT_EQ(frame.span(kAtom_x)[0], 0);
        EXPECT_EQ(frame.span(kAtom_y)[0], 3);
        EXPECT_EQ(frame.span(kAtom_z)[0], 0);
        EXPECT_EQ(frame.span(kAtom_fx)[0], 7);
        EXPECT_EQ(frame.meta.get(kEnergy), 42);
        EXPECT_FALSE(units::has_frame_units(frame));
    };
    EXPECT_THROW(driver.run_partial(frame), std::runtime_error);
    EXPECT_EQ(calls, 1);
    check_input();
    fail = false;
    calls = 0;
    auto result = driver.run_partial(frame);
    EXPECT_EQ(calls, 5);
    check_input();
    EXPECT_EQ(result.mobile_coordinates, (std::vector<std::size_t>{0, 2}));
    EXPECT_NEAR(result.hessian(0, 0), kSpring, kSpring * 1e-8);
    EXPECT_NEAR(result.hessian(1, 1), 2 * kSpring, 2 * kSpring * 1e-8);
    EXPECT_EQ(result.normal_modes(1, 0), 0);
    EXPECT_EQ(result.normal_modes(1, 1), 0);
}

TEST(Hessian, RunRejectsEmptyFrame)
{
    ATV::cpu::Frame frame(0);
    ATV::cpu::vib::Hessian driver(298.15, 1.01325, 1, 1, "", "");
    driver.on(ATV::vib::Phase::force).add(AccumulatingHarmonic{kSpring});
    driver.build();
    EXPECT_THROW(driver.run(frame), std::invalid_argument);
}

TEST(Hessian, RunFromCartesianRejectsInvalidCurvature)
{
    ATV::cpu::Frame frame(1);
    frame.span(ATV::kAtom_atomic_number)[0] = 6;
    ATV::cpu::vib::Hessian driver;
    xt::xtensor<double, 2> h = xt::zeros<double>({3, 3});
    h(0, 2) = 1;
    EXPECT_THROW(driver.run_from_cartesian(frame, h), std::invalid_argument);
    h(2, 0) = h(0, 2) = std::numeric_limits<double>::infinity();
    EXPECT_THROW(driver.run_from_cartesian(frame, h), std::invalid_argument);
    h(2, 0) = h(0, 2) = 0;
    h(2, 2) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(driver.run_from_cartesian(frame, h), std::invalid_argument);
}

TEST(Hessian, RunFromCartesianResolvesSoftModesBesideStiffStretch)
{
    using namespace ATV;
    cpu::Frame frame(3);
    frame.box = cpu::Box::cubic(50);
    for (int i = 0; i < 3; ++i)
        frame.span(kAtom_atomic_number)[i] = 6;
    frame.span(kAtom_x)[1] = 1;
    frame.span(kAtom_y)[2] = 1;
    // The rank-one bond along x leaves two internal modes with curvature k.
    // Also resolve a split pair near machine precision. An extra y spring
    // on atom 2 is orthogonal to the stiff x bond. Projection removes 1/3
    // for translation and (1/3)^2/(4/3) for rotation, leaving 7/12.
    for (auto [k, extra] : {std::pair{0x1p-32, 0.0}, std::pair{0x1p-51, 1.0}})
    {
        xt::xtensor<double, 2> h = xt::zeros<double>({9, 9});
        for (int i = 0; i < 9; ++i)
            h(i, i) = k;
        h(0, 0) += 1;
        h(3, 3) += 1;
        h(0, 3) = h(3, 0) = -1;
        h(7, 7) += extra * k;
        cpu::vib::Hessian driver;
        const auto result = driver.run_from_cartesian(frame, std::move(h));
        ASSERT_EQ(result.frequencies.size(), 3u);
        namespace nist = cpu::vib::nist;
        const double soft = nist::au2wavenumber() * std::sqrt(k * nist::EV_PER_ANG2_TO_HARTREE_PER_BOHR2 / 12.011);
        EXPECT_NEAR(result.frequencies(0), soft, soft * 1e-9);
        EXPECT_NEAR(result.frequencies(1), soft * std::sqrt(1 + extra * 7 / 12), soft * 1e-9);
    }
}

TEST(Hessian, RunFromCartesianSnapshotsProjectionMassesInAtomOrder)
{
    using namespace ATV;
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(50);
    frame.span(kAtom_x)[1] = 1;
    frame.span(kAtom_atomic_number)[0] = 8;
    frame.span(kAtom_atomic_number)[1] = 1;
    cpu::vib::Hessian driver;
    const xt::xtensor<double, 2> flat = xt::zeros<double>({6, 6});
    const auto first = driver.run_from_cartesian(frame, flat);
    frame.span(kAtom_atomic_number)[0] = 6;
    const auto second = driver.run_from_cartesian(frame, flat);
    // IUPAC 2013 conventional atomic weights, in amu.
    EXPECT_EQ(first.mass_amu, (std::vector<double>{15.999, 1.008}));
    EXPECT_EQ(second.mass_amu, (std::vector<double>{12.011, 1.008}));
    EXPECT_EQ(driver.last_result().mass_amu, second.mass_amu);
}

TEST(Hessian, RunFromCartesianRetainsObliqueDimerStretch)
{
    using namespace ATV;
    cpu::Frame frame(2);
    frame.span(kAtom_atomic_number)[0] = 8;
    frame.span(kAtom_atomic_number)[1] = 1;
    frame.span(kAtom_x)[0] = 1;
    frame.span(kAtom_y)[0] = 2;
    frame.span(kAtom_z)[0] = 2;
    frame.span(kAtom_x)[1] = 0;
    frame.span(kAtom_y)[1] = 0;
    frame.span(kAtom_z)[1] = 0;
    frame.box = cpu::Box::cubic(50);
    xt::xtensor<double, 2> spring = xt::zeros<double>({6, 6});
    for (int i = 0; i < 3; ++i)
    {
        spring(i, i) = spring(i + 3, i + 3) = kSpring;
        spring(i, i + 3) = spring(i + 3, i) = -kSpring;
    }
    cpu::vib::Hessian driver;
    const auto result = driver.run_from_cartesian(frame, std::move(spring));
    EXPECT_TRUE(result.is_linear);
    ASSERT_EQ(result.frequencies.size(), 1u);
    EXPECT_GT(result.frequencies(0), 0);
}

#if defined(ATV_HAS_POTENTIALS) && defined(ATV_HAS_NEIGHBOR)
TEST(Hessian, BuildDisablesNeighborSortingForCartesianColumns)
{
    using namespace ATV;
    cpu::NeighborList<> neighbors{6.0, 0.0005};
    neighbors.set_atom_sort(1);
    cpu::vib::Hessian driver;
    driver.set_neighbor_ref(neighbors);
    driver.set_evaluator(cpu::PairLJCut{0.02, 2.0, 6.0});
    driver.build();

    cpu::Context ctx;
    neighbors.activate(ctx);
    ASSERT_NE(ctx.md.atom_sort, nullptr);
    EXPECT_FALSE(ctx.md.atom_sort->enabled());
}
#endif

TEST(Hessian, RunFromCartesianCachesEmptySpectrumForIsolatedAtom)
{
    using namespace ATV;
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 6;
    frame.box = cpu::Box::cubic(50);
    cpu::vib::Hessian driver;
    const auto result = driver.run_from_cartesian(frame, xt::zeros<double>({3, 3}));
    EXPECT_EQ(result.frequencies.size(), 0u);
    EXPECT_EQ(result.normal_modes.shape(0), 3u);
    EXPECT_EQ(result.normal_modes.shape(1), 0u);
    EXPECT_EQ(result.n_imaginary, 0);
    EXPECT_FALSE(result.is_linear);
    EXPECT_EQ(driver.last_result().n_atoms, 1);
    EXPECT_EQ(driver.last_result().normal_modes.shape(), result.normal_modes.shape());
}
