/// @file tests/cpu/dynamics/test_const_pot_bo.cpp
/// @brief Unit tests of `cpu::md::ConstPotBO` (cpu/dynamics/const_pot_bo.h):
///        electrode registration, the checks of the setters, those of build(), and what one `launch()` solves and writes — constant
///        potential, constant charge, finite field, per-group Gaussian
///        width, per-site Thomas–Fermi volume, CG against dense and the
///        ASPC warm start — plus the charge-history
///        guard of `initialize_forces()`.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <new>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/const_pot_bo.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/frame/frame.h"
#include "cpu/dynamics/electrode_registration_helpers.h"
#include "support/reference.h"

// This file has its own executable: in atv_tests this operator new would replace that of every
// suite, and AddressSanitizer would no longer see a new that is released by the wrong delete.
namespace
{
thread_local std::size_t allocations = 0;
}

void* operator new(std::size_t bytes)
{
    ++allocations;
    // NOLINTNEXTLINE(cppcoreguidelines-no-malloc,cppcoreguidelines-owning-memory): this is the allocator itself
    if (void* ptr = std::malloc(bytes != 0 ? bytes : 1))
        return ptr;
    throw std::bad_alloc();
}
void* operator new(std::size_t bytes, const std::nothrow_t& /*unused*/) noexcept
{
    ++allocations;
    // NOLINTNEXTLINE(cppcoreguidelines-no-malloc,cppcoreguidelines-owning-memory): this is the allocator itself
    return std::malloc(bytes ? bytes : 1);
}
// GCC inlines operator new and then sees free() on its result, without seeing that new is replaced by malloc.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
// NOLINTNEXTLINE(cppcoreguidelines-no-malloc,cppcoreguidelines-owning-memory): this is the allocator itself
void operator delete(void* ptr) noexcept { std::free(ptr); }
// NOLINTNEXTLINE(cppcoreguidelines-no-malloc,cppcoreguidelines-owning-memory): this is the allocator itself
void operator delete(void* ptr, std::size_t /*unused*/) noexcept { std::free(ptr); }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

using namespace ATV;
using md::ElectrodeNeutrality;

namespace
{

constexpr double kSqrt2OverPi = 0.79788456080286535588; // sqrt(2/π)
constexpr double kSiteDensity = 0.0593;                 ///< [1/Å³] fixed-density twin.

/// Madelung-like 4-atom geometry, primary cell only (no 2D images).
cpu::Frame madelung_primary()
{
    cpu::Frame f(4);
    // bot electrode, top electrode, bot elyt, top elyt
    // Centered in Lz=20 so full 3D PBC cannot wrap the slab (see regression).
    const double z[4] = {8.0, 12.0, 9.0, 11.0};
    const double q0[4] = {0.0, 0.0, 0.5, -0.5};
    const int typ[4] = {1, 2, 3, 3};
    for (int i = 0; i < 4; ++i)
    {
        f.span(kAtom_x)[i] = 0.0;
        f.span(kAtom_y)[i] = 0.0;
        f.span(kAtom_z)[i] = z[i];
        f.span(kAtom_charge)[i] = q0[i];
        f.span(kAtom_type)[i] = typ[i];
        f.span(kAtom_mass)[i] = (typ[i] < 3) ? 196.97 : 1.0;
        f.span(kAtom_tag)[i] = i + 1;
    }
    f.box = cpu::Box::orthorhombic(1.0, 1.0, 20.0);
    return f;
}

/// Two one-atom electrodes in vacuum (no electrolyte, big box, R=0 path).
cpu::Frame two_site_vacuum(double sep)
{
    cpu::Frame f(2);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_x)[i] = 0.0;
        f.span(kAtom_y)[i] = 0.0;
        f.span(kAtom_z)[i] = i * sep;
        f.span(kAtom_charge)[i] = 0.0;
        f.span(kAtom_type)[i] = i + 1;
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_tag)[i] = i + 1;
    }
    f.box = cpu::Box::orthorhombic(100.0, 100.0, 100.0);
    return f;
}

/// 2x2 sites per plate + asymmetric electrolyte pair (10 atoms total).
cpu::Frame multi_site_plates()
{
    cpu::Frame f(10);
    int n = 0;
    auto put = [&](double x, double y, double z, int type, double q) {
        f.span(kAtom_x)[n] = x;
        f.span(kAtom_y)[n] = y;
        f.span(kAtom_z)[n] = z;
        f.span(kAtom_charge)[n] = q;
        f.span(kAtom_type)[n] = type;
        f.span(kAtom_mass)[n] = 1.0;
        f.span(kAtom_tag)[n] = n + 1;
        ++n;
    };
    for (double x : {0.0, 1.0})
    {
        for (double y : {0.0, 1.0})
            put(x, y, 8.0, 1, 0.0); // bottom plate
    }
    for (double x : {0.0, 1.0})
    {
        for (double y : {0.0, 1.0})
            put(x, y, 12.0, 2, 0.0); // top plate
    }
    put(0.3, 0.2, 9.5, 3, 0.4);   // asymmetric electrolyte +
    put(0.7, 1.1, 10.5, 3, -0.4); // asymmetric electrolyte −
    f.box = cpu::Box::orthorhombic(2.0, 2.0, 20.0);
    return f;
}

/// Vacuum single electrode site at (0,0,z).
cpu::Frame vacuum_site(double z)
{
    cpu::Frame f(1);
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_z)[0] = z;
    f.span(kAtom_charge)[0] = 0.0;
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_mass)[0] = 196.97;
    f.span(kAtom_tag)[0] = 1;
    f.box = cpu::Box::cubic(20.0);
    return f;
}

double A_self(double eta) { return units::UnitSystem::lj().coulomb_constant() * eta * kSqrt2OverPi; }

/// Two single-site plates at |Δz| = 4 Å in a large vacuum box (no wrap).
cpu::Frame vacuum_pair()
{
    cpu::Frame f(2);
    const double z[2] = {18.0, 22.0};
    const int typ[2] = {1, 2};
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_x)[i] = 0.0;
        f.span(kAtom_y)[i] = 0.0;
        f.span(kAtom_z)[i] = z[i];
        f.span(kAtom_charge)[i] = 0.0;
        f.span(kAtom_type)[i] = typ[i];
        f.span(kAtom_mass)[i] = 196.97;
        f.span(kAtom_tag)[i] = i + 1;
    }
    f.box = cpu::Box::cubic(40.0);
    return f;
}

/// One electrode site (type 1) + one point charge q = 0.5 e at r = 3 Å.
cpu::Frame single_site_plus_ion()
{
    cpu::Frame f(2);
    const double z[2] = {15.0, 12.0};
    const double q0[2] = {0.0, 0.5};
    const int typ[2] = {1, 2};
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_x)[i] = 0.0;
        f.span(kAtom_y)[i] = 0.0;
        f.span(kAtom_z)[i] = z[i];
        f.span(kAtom_charge)[i] = q0[i];
        f.span(kAtom_type)[i] = typ[i];
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0.0;
    }
    f.box = cpu::Box::cubic(30.0);
    return f;
}

/// Two-plate 4-site toy with an electrolyte pair (types 1/2 electrodes).
cpu::Frame plate_toy()
{
    cpu::Frame f(6);
    const double z[6] = {6.0, 8.0, 12.0, 14.0, 9.0, 11.0};
    const int typ[6] = {1, 1, 2, 2, 3, 3};
    const double q0[6] = {0.0, 0.0, 0.0, 0.0, 0.5, -0.5};
    for (int i = 0; i < 6; ++i)
    {
        f.span(kAtom_x)[i] = 0.0;
        f.span(kAtom_y)[i] = 0.0;
        f.span(kAtom_z)[i] = z[i];
        f.span(kAtom_charge)[i] = q0[i];
        f.span(kAtom_type)[i] = typ[i];
        f.span(kAtom_mass)[i] = (typ[i] < 3) ? 196.97 : 1.0;
        f.span(kAtom_tag)[i] = i + 1;
    }
    f.box = cpu::Box::orthorhombic(4.0, 4.0, 20.0);
    return f;
}

/// n_side x n_side sites per wall + 4 staggered ions: walls large enough that
/// the CG iteration counts of a cold and a warm start can differ.
cpu::Frame multi_site_walls(int n_side)
{
    const int n_per = n_side * n_side;
    const int n_ions = 4;
    const int N = 2 * n_per + n_ions;
    cpu::Frame f(N);
    const double Lxy = 6.0;
    int idx = 0;
    for (int wall = 0; wall < 2; ++wall)
    {
        const double z = (wall == 0) ? 4.0 : 16.0;
        const int typ = (wall == 0) ? 1 : 2;
        for (int ix = 0; ix < n_side; ++ix)
        {
            for (int iy = 0; iy < n_side; ++iy)
            {
                f.span(kAtom_x)[idx] = (ix + 0.5) * (Lxy / n_side);
                f.span(kAtom_y)[idx] = (iy + 0.5) * (Lxy / n_side);
                f.span(kAtom_z)[idx] = z;
                f.span(kAtom_type)[idx] = typ;
                f.span(kAtom_charge)[idx] = 0.0;
                f.span(kAtom_mass)[idx] = 12.0;
                f.span(kAtom_tag)[idx] = idx + 1;
                ++idx;
            }
        }
    }
    for (int i = 0; i < n_ions; ++i)
    {
        const bool pos = (i % 2 == 0);
        const int row = i / 2;
        f.span(kAtom_x)[idx] = (0.5 + (i % 2) * 0.4) * Lxy;
        f.span(kAtom_y)[idx] = (0.3 + row * 0.4) * Lxy;
        f.span(kAtom_z)[idx] = pos ? 8.0 : 12.0;
        f.span(kAtom_type)[idx] = 3;
        f.span(kAtom_charge)[idx] = pos ? 0.5 : -0.5;
        f.span(kAtom_mass)[idx] = 1.0;
        f.span(kAtom_tag)[idx] = idx + 1;
        ++idx;
    }
    f.box = cpu::Box::orthorhombic(Lxy, Lxy, 20.0);
    return f;
}

/// Conductor with Thomas–Fermi length 2 Å and `hardness`, a density or the volumes.
template <class Hardness>
cpu::md::ConstPotBO tf_conp(Hardness hardness)
{
    cpu::md::ConstPotBO conp(2.0);
    conp.add_electrode(1, 0.0);
    conp.add_electrode(2, 1.0);
    conp.set_xy_image_range(2);
    conp.set_thomas_fermi(2.0, std::move(hardness));
    return conp;
}

void run_once(cpu::md::ConstPotBO& conp, cpu::Frame& f)
{
    cpu::Context ctx;
    conp.build({ctx, f});
    conp.launch({ctx, f, /*stage=*/0, /*step=*/0});
}

/// Volumes of `plate_toy()` rows equal to the uniform density.
std::vector<double> uniform_volumes(std::size_t rows = 6) { return std::vector<double>(rows, 1.0 / kSiteDensity); }

/// @brief A force replay flagged by `flag` neither consumes nor extends the
///        ASPC charge history: the predictor still starts on the third
///        production launch, and a flagged replay in between leaves it armed.
void expect_flagged_replay_keeps_charge_history(cpu::md::ConstPotBO& solver, bool cpu::ExecServices::* flag)
{
    auto frame = madelung_primary();
    solver.add_electrode(1, 0.0);
    solver.add_electrode(2, 1.0);
    solver.set_solver(cpu::md::ConstPotBO::Solver::ConjugateGradient);
    solver.set_predictor(1);
    cpu::Context context;
    solver.build({context, frame});
    context.exec.*flag = true;
    for (int i = 0; i < 3; ++i)
    {
        solver.initialize_forces({context, frame, 0, 0});
        EXPECT_FALSE(solver.last_used_predictor());
    }
    context.exec.*flag = false;
    solver.launch({context, frame, 0, 0});
    EXPECT_FALSE(solver.last_used_predictor());
    solver.launch({context, frame, 0, 1});
    EXPECT_FALSE(solver.last_used_predictor());
    solver.launch({context, frame, 0, 2});
    ASSERT_TRUE(solver.last_used_predictor());
    context.exec.*flag = true;
    solver.initialize_forces({context, frame, 0, 2});
    EXPECT_FALSE(solver.last_used_predictor());
    context.exec.*flag = false;
    solver.launch({context, frame, 0, 3});
    EXPECT_TRUE(solver.last_used_predictor());
    solver.destroy({context, frame});
}

} // namespace

// ── Accessors and registration ────────────────────────────────────────────

TEST(ConstPotBO, NameIsConstPotBo)
{
    cpu::md::ConstPotBO conp(2.0);
    EXPECT_EQ(conp.name(), "const_pot_bo");
    cpu::md::ConstPotBO conq(2.0);
    conq.add_electrode_charge(1, -0.5);
    conq.add_electrode_charge(2, 0.5);
    EXPECT_EQ(conq.name(), "const_pot_bo");
}

TEST(ConstPotBO, UpdatesOwnedChargesIsDeclared)
{
    cpu::md::ConstPotBO c(2.0);
    EXPECT_TRUE(c.updates_owned_charges());
}

TEST(ConstPotBO, DeltaPsiIsAppliedDifferenceBeforeSolve)
{
    cpu::md::ConstPotBO conp(2.0);
    conp.add_electrode(1, 0.0);
    conp.add_electrode(2, 1.0);
    EXPECT_DOUBLE_EQ(conp.delta_psi(), 1.0);
    // Const-Q groups have no applied potential: zero until solved.
    cpu::md::ConstPotBO conq(2.0);
    conq.add_electrode_charge(1, -0.5);
    conq.add_electrode_charge(2, 0.5);
    EXPECT_DOUBLE_EQ(conq.delta_psi(), 0.0);
}

TEST(ConstPotBO, ElectrodePotentialIsZeroBeforeConstChargeSolve)
{
    cpu::md::ConstPotBO conq(2.0);
    conq.add_electrode_charge(1, -0.5);
    conq.add_electrode_charge(2, 0.5);
    // Before any solve, const-Q groups report a zero (unsolved) potential.
    EXPECT_DOUBLE_EQ(conq.electrode_potential(0), 0.0);
    EXPECT_DOUBLE_EQ(conq.electrode_potential(1), 0.0);
}

TEST(ConstPotBO, ElectrodePotentialRejectsUnknownGroup)
{
    cpu::md::ConstPotBO conq(2.0);
    conq.add_electrode_charge(1, -0.5);
    conq.add_electrode_charge(2, 0.5);
    EXPECT_THROW((void)conq.electrode_potential(2), std::out_of_range);
}

TEST(ConstPotBO, AddElectrodeChargeRejectsNonfiniteTarget)
{
    cpu::md::ConstPotBO conq(2.0);
    EXPECT_THROW(conq.add_electrode_charge(1, std::numeric_limits<double>::infinity()), std::invalid_argument);
}

TEST(ConstPotBO, AddElectrodeRejectsNonPositiveGroupEta)
{
    cpu::md::ConstPotBO conp(2.0);
    conp.add_electrode(1, 0.0, 0.955); // valid per-group width
    EXPECT_THROW(conp.add_electrode(2, 1.0, 0.0), std::invalid_argument);
    EXPECT_THROW(conp.add_electrode(2, 1.0, -1.5), std::invalid_argument);
}

TEST(ConstPotBO, AddElectrodeWithSharedEtaMatchesTwoArgumentOverload)
{
    // Registering every group at the shared value via the 3-arg overload must
    // reproduce the 2-arg (shared-η) charges exactly.
    auto f_shared = vacuum_pair();
    cpu::md::ConstPotBO shared(2.0);
    shared.add_electrode(1, 0.0);
    shared.add_electrode(2, 1.0);
    run_once(shared, f_shared);

    auto f_twin = vacuum_pair();
    cpu::md::ConstPotBO twin(2.0);
    twin.add_electrode(1, 0.0, 2.0);
    twin.add_electrode(2, 1.0, 2.0);
    run_once(twin, f_twin);

    ASSERT_EQ(shared.n_electrode(), twin.n_electrode());
    for (std::size_t i = 0; i < shared.charges().size(); ++i)
        EXPECT_NEAR(twin.charges()[i], shared.charges()[i], 1e-14);
}

TEST(ConstPotBO, MatrixConditionIsRatioOfGroupEtas)
{
    // A_ii = k √(2/π) η_i ⇒ diag ratio = η_max/η_min (no images, no TF).
    auto f = vacuum_pair();
    cpu::md::ConstPotBO conp(2.0); // shared member unused by these groups
    conp.add_electrode(1, 0.0, 1.979);
    conp.add_electrode(2, 1.0, 0.955);
    run_once(conp, f);
    EXPECT_NEAR(conp.matrix_condition(), 1.979 / 0.955, 1e-12);
}

// ── build(): group and Thomas–Fermi inputs ──────────────────────────────────────────

TEST(ConstPotBO, BuildRejectsUnmatchedGroupAmongMatchingTypes)
{
    auto f = madelung_primary();
    cpu::md::ConstPotBO conp(2.0);
    conp.add_electrode(1, 0.0);
    conp.add_electrode(9, 1.0);
    cpu::Context ctx;
    EXPECT_THROW(conp.build({ctx, f}), std::runtime_error);
}

TEST(ConstPotBO, SetThomasFermiRejectsMissingDensityOrVolume)
{
    cpu::md::ConstPotBO conp(2.0);
    EXPECT_THROW(conp.set_thomas_fermi(1.0, 0.0), std::invalid_argument);
    EXPECT_THROW(conp.set_thomas_fermi(1.0, std::vector<double>{}), std::invalid_argument);
    EXPECT_THROW(conp.set_thomas_fermi(-1.0, kSiteDensity), std::invalid_argument);
    EXPECT_THROW(conp.set_thomas_fermi(std::nan(""), kSiteDensity), std::invalid_argument);
    EXPECT_EQ(conp.l_tf(), 0.0);
}

TEST(ConstPotBO, SetThomasFermiKeepsOneHardnessSource)
{
    auto conp = tf_conp(kSiteDensity);
    EXPECT_EQ(conp.site_density(), kSiteDensity);
    conp.set_thomas_fermi(2.0, uniform_volumes());
    EXPECT_EQ(conp.site_density(), 0.0);
    EXPECT_EQ(conp.site_volume(), uniform_volumes());
    conp.set_thomas_fermi(2.0, kSiteDensity);
    EXPECT_TRUE(conp.site_volume().empty());
}

TEST(ConstPotBO, SetThomasFermiRebuildsTheMatrix)
{
    auto f = plate_toy();
    cpu::Context ctx;
    auto conp = tf_conp(kSiteDensity);
    conp.build({ctx, f});
    conp.launch({ctx, f, 0, 0});
    conp.set_thomas_fermi(1.0, kSiteDensity);
    conp.launch({ctx, f, 0, 1});

    auto fresh_frame = plate_toy();
    auto fresh = tf_conp(kSiteDensity);
    fresh.set_thomas_fermi(1.0, kSiteDensity);
    run_once(fresh, fresh_frame);
    EXPECT_NEAR(conp.total_charge(1), fresh.total_charge(1), 1e-12);
}

TEST(ConstPotBO, ForceRevisionTracksSolverControls)
{
    cpu::md::ConstPotBO bo(1.0);
    const auto dense = bo.force_revision();
    bo.set_solver(cpu::md::ConstPotBO::Solver::ConjugateGradient);
    const auto iterative = bo.force_revision();
    EXPECT_NE(iterative, dense);
    bo.set_convergence(1e-13);
    const auto tight = bo.force_revision();
    EXPECT_NE(tight, iterative);
    bo.set_max_iter(10);
    const auto limited = bo.force_revision();
    EXPECT_NE(limited, tight);
    bo.set_solver(cpu::md::ConstPotBO::Solver::ConjugateGradient);
    bo.set_convergence(1e-13);
    bo.set_max_iter(10);
    EXPECT_EQ(bo.force_revision(), limited);
}

TEST(ConstPotBO, ForceRevisionTracksImageRange)
{
    cpu::md::ConstPotBO bo(0.35);
    const auto minimum = bo.force_revision();
    bo.set_xy_image_range(1);
    const auto nine_cells = bo.force_revision();
    EXPECT_NE(nine_cells, minimum);
    bo.set_xy_image_range(1);
    EXPECT_EQ(bo.force_revision(), nine_cells);
    bo.set_xy_image_range(2);
    const auto twenty_five_cells = bo.force_revision();
    EXPECT_NE(twenty_five_cells, nine_cells);
    bo.set_xy_image_range(0);
    EXPECT_NE(bo.force_revision(), twenty_five_cells);
}

TEST(ConstPotBO, ForceRevisionTracksSlabField)
{
    cpu::md::ConstPotBO bo(1, .4, 9, 1e-16);
    const auto grounded = bo.force_revision();
    bo.set_field(0, 0, 0.125);
    const auto positive = bo.force_revision();
    EXPECT_NE(positive, grounded);
    bo.set_field(0, 0, 0.125);
    EXPECT_EQ(bo.force_revision(), positive);
    EXPECT_THROW(bo.set_field(1, 0, 0), std::invalid_argument);
    EXPECT_EQ(bo.force_revision(), positive);
    bo.set_field(0, 0, -0.125);
    EXPECT_NE(bo.force_revision(), positive);
}

TEST(ConstPotBO, ForceRevisionTracksSwitchToSiteVolumesAfterImageEdit)
{
    cpu::md::ConstPotBO bo(0.35);
    bo.set_xy_image_range(1);
    const auto unscreened = bo.force_revision();
    // Lowering the range must not cancel a screening edit between runs.
    bo.set_xy_image_range(0);
    bo.set_thomas_fermi(0.75, 0.0625);
    const auto uniform = bo.force_revision();
    EXPECT_NE(uniform, unscreened);
    bo.set_thomas_fermi(0.75, {10.0, 25.0});
    EXPECT_NE(bo.force_revision(), uniform);
}

TEST(ConstPotBO, ForceRevisionTracksCombinedScreeningAndImageEdits)
{
    cpu::md::ConstPotBO bo(0.35);
    bo.set_xy_image_range(1);
    const auto images = bo.force_revision();

    // Opposite edits between runs must not cancel in the force cache key.
    bo.set_xy_image_range(0);
    bo.set_thomas_fermi(1.0, kSiteDensity);
    const auto screened = bo.force_revision();
    EXPECT_NE(screened, images);
    bo.set_xy_image_range(1);
    EXPECT_NE(bo.force_revision(), screened);
    EXPECT_NE(bo.force_revision(), images);
}

TEST(ConstPotBO, SettersRejectOutOfRangeValues)
{
    const double nan = std::nan("");
    EXPECT_THROW(cpu::md::ConstPotBO(0.0), std::invalid_argument);
    EXPECT_THROW(cpu::md::ConstPotBO{nan}, std::invalid_argument);
    cpu::md::ConstPotBO conp(2.0);
    EXPECT_THROW(conp.set_convergence(0.0), std::invalid_argument);
    EXPECT_THROW(conp.set_convergence(nan), std::invalid_argument);
    EXPECT_THROW(conp.set_max_iter(0), std::invalid_argument);
    EXPECT_THROW(conp.set_xy_image_range(-1), std::invalid_argument);
    EXPECT_THROW(conp.set_predictor(-1), std::invalid_argument);
    EXPECT_THROW(conp.set_field(0.0, 0.0, nan), std::invalid_argument);
    EXPECT_THROW(conp.add_electrode(1, nan), std::invalid_argument);
}

TEST(ConstPotBO, SettersRejectFiniteCellOptionsInSlab)
{
    cpu::md::ConstPotBO bo(1, .4, 9, 1e-16);
    EXPECT_EQ(bo.neutrality(), ElectrodeNeutrality::System);
    EXPECT_THROW(bo.set_neutrality(ElectrodeNeutrality::Electrodes), std::invalid_argument);
    EXPECT_THROW(bo.set_write_electrode_forces(true), std::invalid_argument);
    EXPECT_THROW(bo.set_xy_image_range(1), std::invalid_argument);
    bo.set_predictor(2);
    EXPECT_THROW(bo.set_predictor(-1), std::invalid_argument);
    EXPECT_THROW(bo.set_predictor(31), std::overflow_error);
    EXPECT_EQ(bo.predictor_order(), 2);
    EXPECT_EQ(bo.solver(), cpu::md::ConstPotBO::Solver::Cholesky);
    bo.set_solver(cpu::md::ConstPotBO::Solver::ConjugateGradient);
    EXPECT_EQ(bo.solver(), cpu::md::ConstPotBO::Solver::ConjugateGradient);
    bo.set_field(0.0, 0.0, 0.1);
    EXPECT_THROW(bo.set_field(0.1, 0.0, 0.0), std::invalid_argument);
    EXPECT_THROW(bo.set_field(0.0, 0.1, 0.0), std::invalid_argument);
    EXPECT_EQ(bo.Ez(), 0.1);
    EXPECT_THROW(bo.set_thomas_fermi(1.0, 0.0), std::invalid_argument);
    EXPECT_THROW(bo.add_electrode_charge(1, 0.1), std::invalid_argument);
}

TEST(ConstPotBO, BuildRejectsSiteVolumeOfWrongSize)
{
    auto f = plate_toy();
    auto conp = tf_conp(uniform_volumes(4)); // frame has 6 rows
    cpu::Context ctx;
    EXPECT_THROW(conp.build({ctx, f}), std::invalid_argument);
}

TEST(ConstPotBO, BuildRejectsNonPositiveElectrodeSiteVolume)
{
    auto f = plate_toy();
    auto volumes = uniform_volumes();
    volumes[2] = 0.0; // an electrode row (type 2)
    auto conp = tf_conp(std::move(volumes));
    cpu::Context ctx;
    EXPECT_THROW(conp.build({ctx, f}), std::invalid_argument);
}

TEST(ConstPotBO, BuildRejectsInfiniteElectrodeSiteVolume)
{
    auto f = plate_toy();
    auto volumes = uniform_volumes();
    volumes[2] = std::numeric_limits<double>::infinity();
    auto conp = tf_conp(std::move(volumes));
    cpu::Context ctx;
    EXPECT_THROW(conp.build({ctx, f}), std::invalid_argument);
}

// ── launch(): constant potential ──────────────────────────────────────────

TEST(ConstPotBO, LaunchProjectsElectrodeChargeToNeutrality)
{
    auto f = madelung_primary();
    cpu::md::ConstPotBO conp(2.0);
    conp.add_electrode(1, 0.0);
    conp.add_electrode(2, 1.0);
    conp.set_neutrality(ElectrodeNeutrality::Electrodes);
    run_once(conp, f);
    EXPECT_LE(conp.neutrality_residual(), 1e-10);
    EXPECT_NEAR(conp.total_charge(0) + conp.total_charge(1), 0.0, 1e-10);
}

TEST(ConstPotBO, LaunchMatchesPrimaryCellAnalyticChargeAndWritesItToFrame)
{
    // Independent analytic: no images, eta=2, Ψ=(0,1), q_elyt=(0.5,-0.5)
    // Q from BO + neutrality in lj units (qqrd2e = 1, see agent pin
    // script). The metal-unit value (k_e = 14.399645) was 0.27175356.
    constexpr double kQTop = 0.61748665;
    auto f = madelung_primary();
    cpu::md::ConstPotBO conp(2.0);
    conp.add_electrode(1, 0.0);
    conp.add_electrode(2, 1.0);
    run_once(conp, f);
    EXPECT_NEAR(conp.total_charge(1), kQTop, 1e-6);
    EXPECT_NEAR(conp.total_charge(0), -kQTop, 1e-6);
    // Positive ΔΨ (top − bot) ⇒ top electrode draws opposite electrolyte
    // polarization; with +0.5 near bot and −0.5 near top, Q_top > 0.
    EXPECT_GT(conp.total_charge(1), 0.0);
    EXPECT_LT(conp.total_charge(0), 0.0);
    EXPECT_DOUBLE_EQ(static_cast<double>(f.span(kAtom_charge)[0]), conp.total_charge(0));
    EXPECT_DOUBLE_EQ(static_cast<double>(f.span(kAtom_charge)[1]), conp.total_charge(1));
}

TEST(ConstPotBO, LaunchLeavesElectrolyteChargesUntouched)
{
    {
        auto f = madelung_primary();
        cpu::md::ConstPotBO conp(2.0);
        conp.add_electrode(1, 0.0);
        conp.add_electrode(2, 1.0);
        run_once(conp, f);
        EXPECT_DOUBLE_EQ(static_cast<double>(f.span(kAtom_charge)[2]), 0.5);
        EXPECT_DOUBLE_EQ(static_cast<double>(f.span(kAtom_charge)[3]), -0.5);
    }
    {
        auto f = multi_site_plates();
        cpu::md::ConstPotBO conq(2.0);
        conq.add_electrode_charge(1, -0.3);
        conq.add_electrode_charge(2, 0.3);
        run_once(conq, f);
        EXPECT_DOUBLE_EQ(static_cast<double>(f.span(kAtom_charge)[8]), 0.4);
        EXPECT_DOUBLE_EQ(static_cast<double>(f.span(kAtom_charge)[9]), -0.4);
    }
}

TEST(ConstPotBO, LaunchMatchesAnalyticMixedEtaPairCharge)
{
    // Q = ΔΨ / (A11 + A22 − 2 A12), A_ii = k√(2/π)η_i,
    // A12 = k erf(η12 d)/d, η12 = η1η2/√(η1²+η2²)
    // (Reed–Lanning–Madden JCP 126, 084704 (2007); Scalfi et al. 2020).
    const double eta1 = 1.979;
    const double eta2 = 0.955;
    const double d = 4.0;
    const double dpsi = 1.0;
    auto f = vacuum_pair();
    cpu::md::ConstPotBO conp(2.0);
    conp.add_electrode(1, 0.0, eta1);
    conp.add_electrode(2, dpsi, eta2);
    conp.set_neutrality(ElectrodeNeutrality::Electrodes);
    run_once(conp, f);

    const double k = units::UnitSystem::lj().coulomb_constant();
    const double a11 = k * kSqrt2OverPi * eta1;
    const double a22 = k * kSqrt2OverPi * eta2;
    const double eta12 = eta1 * eta2 / std::sqrt(eta1 * eta1 + eta2 * eta2);
    const double a12 = k * std::erf(eta12 * d) / d;
    const double q_expect = dpsi / (a11 + a22 - 2.0 * a12);

    // Hard-coded sanity in lj units (k = qqrd2e = 1). The metal-unit
    // value (k = 14.399645) was 0.037722100829787 = this / 14.399645.
    EXPECT_NEAR(q_expect, 0.543184860603138, 1e-12);
    EXPECT_NEAR(conp.total_charge(1), q_expect, 1e-10);
    EXPECT_NEAR(conp.total_charge(0), -q_expect, 1e-10);
    EXPECT_LE(conp.neutrality_residual(), 1e-12);
}

TEST(ConstPotBO, LaunchUsesGroupEtaInElectrolyteRhs)
{
    // Ψ = 0, no neutrality: A Q = −b ⇒ Q = −q erf(η_g r)/r / (√(2/π) η_g).
    // Shared member η deliberately different — the group width must win.
    const double eta_g = 0.955;
    const double qj = 0.5;
    const double r = 3.0;
    auto f = single_site_plus_ion();
    cpu::md::ConstPotBO conp(3.0); // shared ≠ group
    conp.add_electrode(1, 0.0, eta_g);
    conp.set_neutrality(ElectrodeNeutrality::None);
    run_once(conp, f);

    const double q_expect = -(qj * std::erf(eta_g * r) / r) / (kSqrt2OverPi * eta_g);
    EXPECT_NEAR(q_expect, -0.21871735012424745, 1e-12); // hard-coded sanity
    EXPECT_NEAR(conp.total_charge(0), q_expect, 1e-10);
}

TEST(ConstPotBO, LaunchWritesElectrodeForceFromRhsKernelGradient)
{
    // F_z = Q E_z with E = −∇[k q erf(η_g r)/r] — the gradient of the SAME
    // kernel the RHS used (pins the α = η/√2 → η_i fix).
    const double eta_g = 0.955;
    const double qj = 0.5;
    const double r = 3.0;
    auto f = single_site_plus_ion();
    cpu::md::ConstPotBO conp(3.0);
    conp.add_electrode(1, 0.0, eta_g);
    conp.set_neutrality(ElectrodeNeutrality::None);
    conp.set_write_electrode_forces(true);
    run_once(conp, f);

    const double k = units::UnitSystem::lj().coulomb_constant();
    constexpr double kSqrtPi = 1.7724538509055160273;
    const double ar = eta_g * r;
    const double dPhi_dr = k * qj * (2.0 * eta_g / kSqrtPi * std::exp(-ar * ar) / r - std::erf(ar) / (r * r));
    // Electrode sits ABOVE the ion (dz = +3): r_hat = +z, E_z = −dΦ/dr.
    const double fz_expect = conp.total_charge(0) * (-dPhi_dr);
    EXPECT_NEAR(static_cast<double>(f.span(kAtom_fz)[0]), fz_expect, 1e-10);
    EXPECT_NE(fz_expect, 0.0);
}

// ── launch(): Thomas–Fermi hardness ───────────────────────────────────────

TEST(ConstPotBO, LaunchIgnoresSiteDensityAtZeroThomasFermiLength)
{
    // A6: l_tf = 0 must match the perfect-metal path bit-for-bit even if
    // site_density is set (hardness only applies when l_tf > 0).
    auto f = madelung_primary();
    cpu::md::ConstPotBO perfect(2.0);
    perfect.add_electrode(1, 0.0);
    perfect.add_electrode(2, 1.0);
    run_once(perfect, f);
    const double q_ref = perfect.total_charge(1);

    auto f2 = madelung_primary();
    cpu::md::ConstPotBO conp(2.0);
    conp.add_electrode(1, 0.0);
    conp.add_electrode(2, 1.0);
    conp.set_thomas_fermi(0.0, 0.0593); // ignored when l_tf == 0
    run_once(conp, f2);
    EXPECT_NEAR(conp.total_charge(1), q_ref, 1e-12);
    EXPECT_NEAR(conp.total_charge(1), 0.61748665, 1e-6); // lj units
}

TEST(ConstPotBO, LaunchThomasFermiHardnessReducesChargeAndCapacitance)
{
    auto f = madelung_primary();
    cpu::md::ConstPotBO perfect(2.0);
    perfect.add_electrode(1, 0.0);
    perfect.add_electrode(2, 1.0);
    run_once(perfect, f);
    const double q0 = perfect.total_charge(1);

    auto f2 = madelung_primary();
    cpu::md::ConstPotBO tf(2.0);
    tf.add_electrode(1, 0.0);
    tf.add_electrode(2, 1.0);
    tf.set_thomas_fermi(2.0, 0.0593);
    run_once(tf, f2);
    const double q_tf = tf.total_charge(1);
    EXPECT_GT(q0, 0.0);
    EXPECT_GT(q_tf, 0.0);
    EXPECT_LT(q_tf, q0);
    EXPECT_LT(tf.capacitance(), perfect.capacitance());
    EXPECT_LE(tf.neutrality_residual(), 1e-10);
}

TEST(ConstPotBO, LaunchMatchesAnalyticThomasFermiTwoSiteCharge)
{
    // Two electrode atoms, vacuum, no images, neutrality.
    // A = [[a0+h, a01], [a01, a0+h]], psi = (0, 1), b = 0.
    // With neutrality Q1 = -Q0 and solve for |Q|.
    constexpr double kEta = 2.0;
    constexpr double kLtf = 1.0;
    constexpr double kD = 0.1;
    constexpr double kSep = 5.0; // Å along z
    const double ke = units::UnitSystem::lj().coulomb_constant();
    const double a0 = ke * kEta * std::sqrt(2.0 / std::numbers::pi);
    const double a01 = ke * std::erf(kEta / std::numbers::sqrt2 * kSep) / kSep;
    const double h = 4.0 * std::numbers::pi * ke * kLtf * kLtf * kD;
    // A Q = psi - lambda * e  with e^T Q = 0.
    // For 2 sites: Q = (q, -q). From (a0+h)q - a01 q = 0 - lambda
    // and -a01 q + (a0+h)(-q wait): second eq with psi=1:
    // actually neutrality projector form:
    // A_eff = [[a0+h, a01],[a01, a0+h]]
    // inv applied to (0,1) then project.
    const double det = (a0 + h) * (a0 + h) - a01 * a01;
    // inv = (1/det) [[a0+h, -a01], [-a01, a0+h]]
    // v = A^{-1} psi = (1/det) * (-a01, a0+h)
    // u = A^{-1} e = (1/det) * (a0+h-a01, a0+h-a01)
    // e·v = (1/det)*(-a01 + a0+h), e·u = 2(a0+h-a01)/det
    // scale = e·v / e·u
    // Q = v - scale * u
    const double v0 = -a01 / det;
    const double v1 = (a0 + h) / det;
    const double u0 = (a0 + h - a01) / det;
    const double u1 = u0;
    const double scale = (v0 + v1) / (u0 + u1);
    const double q1_analytic = v1 - scale * u1;

    cpu::Frame f(2);
    f.span(kAtom_x)[0] = f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_x)[1] = f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_z)[1] = kSep;
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_type)[1] = 2;
    f.span(kAtom_charge)[0] = f.span(kAtom_charge)[1] = 0.0;
    f.span(kAtom_mass)[0] = f.span(kAtom_mass)[1] = 1.0;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    // Large L so min-image is primary (R=0 path).
    f.box = cpu::Box::orthorhombic(100.0, 100.0, 100.0);

    cpu::md::ConstPotBO conp(kEta);
    conp.add_electrode(1, 0.0);
    conp.add_electrode(2, 1.0);
    conp.set_thomas_fermi(kLtf, kD);
    run_once(conp, f);
    EXPECT_NEAR(conp.total_charge(1), q1_analytic, 1e-10);
    EXPECT_NEAR(conp.total_charge(0), -q1_analytic, 1e-10);
}

TEST(ConstPotBO, LaunchUniformSiteVolumeMatchesSiteDensity)
{
    auto fd = plate_toy();
    auto dens = tf_conp(kSiteDensity);
    run_once(dens, fd);

    auto fv = plate_toy();
    auto vol = tf_conp(uniform_volumes());
    run_once(vol, fv);

    ASSERT_EQ(dens.charges().size(), vol.charges().size());
    for (std::size_t i = 0; i < dens.charges().size(); ++i)
        EXPECT_NEAR(vol.charges()[i], dens.charges()[i], 1e-12);
}

TEST(ConstPotBO, LaunchIgnoresSiteVolumeOfNonElectrodeRows)
{
    // Zero volume on electrolyte rows (types 3) must not throw or change Q.
    auto fa = plate_toy();
    auto a = tf_conp(uniform_volumes());
    run_once(a, fa);

    auto fb = plate_toy();
    auto volumes = uniform_volumes();
    volumes[4] = volumes[5] = 0.0;
    auto b = tf_conp(std::move(volumes));
    run_once(b, fb);

    for (std::size_t i = 0; i < a.charges().size(); ++i)
        EXPECT_NEAR(b.charges()[i], a.charges()[i], 1e-14);
}

TEST(ConstPotBO, CapacitanceDecreasesWithSmallerSiteVolume)
{
    auto f1 = plate_toy();
    auto bulk = tf_conp(uniform_volumes());
    run_once(bulk, f1);

    auto f2 = plate_toy();
    auto dense = tf_conp(2.0 * kSiteDensity); // halved volume per site, harder diagonal
    run_once(dense, f2);

    EXPECT_LT(dense.capacitance(), bulk.capacitance());
    EXPECT_GT(dense.capacitance(), 0.0);
}

// ── launch(): constant charge ─────────────────────────────────────────────

TEST(ConstPotBO, LaunchHoldsConstChargeGroupTotalsAtTargets)
{
    auto f = two_site_vacuum(5.0);
    cpu::md::ConstPotBO conq(2.0);
    conq.add_electrode_charge(1, -0.25);
    conq.add_electrode_charge(2, 0.25);
    run_once(conq, f);
    EXPECT_NEAR(conq.total_charge(0), -0.25, 1e-13);
    EXPECT_NEAR(conq.total_charge(1), 0.25, 1e-13);
    EXPECT_NEAR(static_cast<double>(f.span(kAtom_charge)[0]), -0.25, 1e-13);
    EXPECT_NEAR(static_cast<double>(f.span(kAtom_charge)[1]), 0.25, 1e-13);
    EXPECT_LE(conq.solve_residual(), 1e-10);
}

TEST(ConstPotBO, LaunchSolvesAnalyticTwoSiteConstChargePotential)
{
    // Vacuum, one atom per electrode: ψ = A Q with
    // A_ii = k η √(2/π), A_01 = k erf(η/√2 · r)/r (equal η product width).
    constexpr double kEta = 2.0;
    constexpr double kSep = 5.0;
    constexpr double kQ = 0.25;
    const double ke = units::UnitSystem::lj().coulomb_constant();
    const double a_self = ke * kEta * std::sqrt(2.0 / std::numbers::pi);
    const double a01 = ke * std::erf(kEta / std::numbers::sqrt2 * kSep) / kSep;
    const double psi_bot = a_self * (-kQ) + a01 * kQ;
    const double psi_top = a01 * (-kQ) + a_self * kQ;

    auto f = two_site_vacuum(kSep);
    cpu::md::ConstPotBO conq(kEta);
    conq.add_electrode_charge(1, -kQ);
    conq.add_electrode_charge(2, kQ);
    run_once(conq, f);
    EXPECT_NEAR(conq.electrode_potential(0), psi_bot, 1e-12);
    EXPECT_NEAR(conq.electrode_potential(1), psi_top, 1e-12);
    EXPECT_NEAR(conq.delta_psi(), psi_top - psi_bot, 1e-12);
    EXPECT_GT(conq.delta_psi(), 0.0); // +Q on top ⇒ higher potential
}

TEST(ConstPotBO, LaunchConstChargePotentialIsLinearInCharge)
{
    // No electrolyte ⇒ ΔΨ(Q) = Q/C exactly linear in Q.
    auto f1 = two_site_vacuum(5.0);
    cpu::md::ConstPotBO c1(2.0);
    c1.add_electrode_charge(1, -0.1);
    c1.add_electrode_charge(2, 0.1);
    run_once(c1, f1);
    auto f2 = two_site_vacuum(5.0);
    cpu::md::ConstPotBO c2(2.0);
    c2.add_electrode_charge(1, -0.2);
    c2.add_electrode_charge(2, 0.2);
    run_once(c2, f2);
    EXPECT_NEAR(c2.delta_psi(), 2.0 * c1.delta_psi(), 1e-12);
    EXPECT_GT(c1.delta_psi(), 0.0);
}

TEST(ConstPotBO, LaunchConstChargeReproducesConstPotentialDistribution)
{
    // conp at ΔΨ = 1 V (neutrality on) → totals Q_e*; conq fed Q_e* must
    // reproduce the SAME per-site distribution and ΔΨ = 1 V (linear-algebra
    // duality of the constrained BO solve).
    auto fp = multi_site_plates();
    cpu::md::ConstPotBO conp(2.0);
    conp.add_electrode(1, 0.0);
    conp.add_electrode(2, 1.0);
    conp.set_neutrality(ElectrodeNeutrality::Electrodes);
    run_once(conp, fp);
    const double q_bot = conp.total_charge(0);
    const double q_top = conp.total_charge(1);

    auto fq = multi_site_plates();
    cpu::md::ConstPotBO conq(2.0);
    conq.add_electrode_charge(1, q_bot);
    conq.add_electrode_charge(2, q_top);
    run_once(conq, fq);

    EXPECT_NEAR(conq.total_charge(0), q_bot, 1e-10);
    EXPECT_NEAR(conq.total_charge(1), q_top, 1e-10);
    for (int i = 0; i < 8; ++i)
    {
        EXPECT_NEAR(static_cast<double>(fq.span(kAtom_charge)[i]), static_cast<double>(fp.span(kAtom_charge)[i]), 1e-8)
            << "site " << i;
    }
    EXPECT_NEAR(conq.delta_psi(), 1.0, 1e-8);
}

TEST(ConstPotBO, LaunchDistributesConstChargeNonuniformlyForAsymmetricElectrolyte)
{
    auto f = multi_site_plates();
    cpu::md::ConstPotBO conq(2.0);
    conq.add_electrode_charge(1, -0.3);
    conq.add_electrode_charge(2, 0.3);
    run_once(conq, f);
    // Off-center electrolyte ⇒ per-site charges on a plate differ.
    double qmin = 1e300;
    double qmax = -1e300;
    for (int i = 0; i < 4; ++i)
    {
        const double qi = static_cast<double>(f.span(kAtom_charge)[i]);
        qmin = std::min(qmin, qi);
        qmax = std::max(qmax, qi);
    }
    EXPECT_GT(qmax - qmin, 1e-4);
    EXPECT_NEAR(conq.total_charge(0), -0.3, 1e-12);
}

TEST(ConstPotBO, LaunchConstChargeCgMatchesDense)
{
    auto fd = multi_site_plates();
    cpu::md::ConstPotBO dense(2.0);
    dense.add_electrode_charge(1, -0.3);
    dense.add_electrode_charge(2, 0.3);
    run_once(dense, fd);

    auto fc = multi_site_plates();
    cpu::md::ConstPotBO cg(2.0);
    cg.add_electrode_charge(1, -0.3);
    cg.add_electrode_charge(2, 0.3);
    cg.set_solver(cpu::md::ConstPotBO::Solver::ConjugateGradient);
    cg.set_convergence(1e-12);
    run_once(cg, fc);

    for (int i = 0; i < 8; ++i)
        EXPECT_NEAR(static_cast<double>(fc.span(kAtom_charge)[i]), static_cast<double>(fd.span(kAtom_charge)[i]), 1e-8);
    EXPECT_NEAR(cg.delta_psi(), dense.delta_psi(), 1e-8);
    EXPECT_NEAR(cg.total_charge(1), 0.3, 1e-10);
}

TEST(ConstPotBO, LaunchSolvesMixedConstPotentialAndConstChargeGroups)
{
    // Bottom plate held at Ψ = 0 (const-Ψ), top plate at fixed Q (const-Q):
    // the const-Q total is exact and the joint solve is consistent.
    auto f = multi_site_plates();
    cpu::md::ConstPotBO mixed(2.0);
    mixed.add_electrode(1, 0.0);
    mixed.add_electrode_charge(2, 0.2);
    run_once(mixed, f);
    EXPECT_NEAR(mixed.total_charge(1), 0.2, 1e-12);
    EXPECT_LE(mixed.solve_residual(), 1e-9);
    // Const-Ψ group still reports its applied potential.
    EXPECT_DOUBLE_EQ(mixed.electrode_potential(0), 0.0);
}

TEST(ConstPotBO, LaunchIsStationaryOnRepeatedConstChargeSolve)
{
    // Static geometry + static electrolyte: a second launch must reproduce
    // the same charges and solved potentials (base Ψ reset each launch).
    auto f = multi_site_plates();
    cpu::md::ConstPotBO conq(2.0);
    conq.add_electrode_charge(1, -0.3);
    conq.add_electrode_charge(2, 0.3);
    cpu::Context ctx;
    conq.build({ctx, f});
    conq.launch({ctx, f, 0, 0});
    const double dpsi1 = conq.delta_psi();
    const double q0_1 = static_cast<double>(f.span(kAtom_charge)[0]);
    conq.launch({ctx, f, 0, 1});
    EXPECT_NEAR(conq.delta_psi(), dpsi1, 1e-12);
    EXPECT_NEAR(static_cast<double>(f.span(kAtom_charge)[0]), q0_1, 1e-12);
    EXPECT_NEAR(conq.total_charge(1), 0.3, 1e-12);
}

// ── launch(): CG solve and ASPC warm start ────────────────────────────────

TEST(ConstPotBO, LaunchConstPotentialCgMatchesDense)
{
    auto f_dense = madelung_primary();
    auto f_cg = madelung_primary();

    cpu::md::ConstPotBO dense(2.0);
    dense.add_electrode(1, 0.0);
    dense.add_electrode(2, 1.0);
    dense.set_neutrality(ElectrodeNeutrality::Electrodes);
    dense.set_solver(cpu::md::ConstPotBO::Solver::Cholesky);
    run_once(dense, f_dense);

    cpu::md::ConstPotBO cg(2.0);
    cg.add_electrode(1, 0.0);
    cg.add_electrode(2, 1.0);
    cg.set_neutrality(ElectrodeNeutrality::Electrodes);
    cg.set_solver(cpu::md::ConstPotBO::Solver::ConjugateGradient);
    cg.set_convergence(1e-12);
    run_once(cg, f_cg);

    EXPECT_NEAR(cg.total_charge(0), dense.total_charge(0), 1e-8);
    EXPECT_NEAR(cg.total_charge(1), dense.total_charge(1), 1e-8);
    EXPECT_LE(cg.neutrality_residual(), 1e-8);
    EXPECT_GT(cg.last_iters(), 0);
}

// Prescribed ion moves (no integrator) over 16 launches: cold CG restarts
// from 0, ASPC K=2 warm-starts from the 4th launch on and needs fewer
// iterations on average.
TEST(ConstPotBO, LaunchWarmStartReducesCgIterations)
{
    auto make = [] {
        cpu::md::ConstPotBO c(2.0);
        c.add_electrode(1, 0.0);
        c.add_electrode(2, 1.0);
        c.set_neutrality(ElectrodeNeutrality::Electrodes);
        c.set_solver(cpu::md::ConstPotBO::Solver::ConjugateGradient);
        c.set_convergence(1e-10);
        return c;
    };

    auto cold = make();
    auto warm = make();
    warm.set_predictor(2);

    auto f_cold = multi_site_walls(3);
    auto f_warm = multi_site_walls(3);
    cpu::Context ctx;
    cold.build({ctx, f_cold});
    warm.build({ctx, f_warm});

    // Ion local rows: last 4 atoms
    const int n = f_cold.nlocal();
    const int ion0 = n - 4;

    long sum_cold = 0;
    long sum_warm = 0;
    int n_post = 0;
    constexpr int n_steps = 16;
    for (int s = 0; s < n_steps; ++s)
    {
        const double dz = 0.03 * (s + 1);
        for (auto* f : {&f_cold, &f_warm})
        {
            for (int k = 0; k < 4; ++k)
            {
                const double z0 = (k % 2 == 0) ? 8.0 : 12.0;
                const double sign = (k % 2 == 0) ? 1.0 : -0.5;
                f->span(kAtom_z)[ion0 + k] = z0 + sign * dz;
            }
        }
        cold.launch({ctx, f_cold, 0, s});
        warm.launch({ctx, f_warm, 0, s});
        if (s >= 3)
        {
            sum_cold += cold.last_iters();
            sum_warm += warm.last_iters();
            ++n_post;
            EXPECT_TRUE(warm.last_used_predictor());
        }
    }
    ASSERT_GT(n_post, 0);
    const double mean_cold = static_cast<double>(sum_cold) / n_post;
    const double mean_warm = static_cast<double>(sum_warm) / n_post;
    EXPECT_LT(mean_warm, mean_cold) << "mean_warm=" << mean_warm << " mean_cold=" << mean_cold;
    EXPECT_LE(warm.neutrality_residual(), 1e-8);
}

// ── launch(): finite field ────────────────────────────────────────────────

TEST(ConstPotBO, LaunchPolarizesNeutralSlabInNormalField)
{
    // Planar Poisson kernel convolved with two Gaussian plates (k = 1).
    // G(z) = -pi/2 [z erf(bz) + exp(-b²z²)/(b sqrt(pi))], b = 0.2/sqrt(2).
    // s = 6 Ez / (2 [G(0) - G(6)]). Nonzero planar modes are below 1e-23.
    auto f = two_site_vacuum(6);
    f.box = cpu::Box::orthorhombic(2, 2, 20);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_x)[i] = 1;
        f.span(kAtom_y)[i] = 1;
        f.span(kAtom_z)[i] += 7;
    }
    cpu::md::ConstPotBO bo(0.2, 0.4, 9, 1e-20);
    bo.add_electrode(1, 0);
    bo.add_electrode(2, 0);
    bo.set_field(0, 0, 0.125);
    cpu::Context ctx;
    bo.build({ctx, f});
    bo.launch({ctx, f, 0, 0});
    constexpr double s = 0.09283413304040727;
    EXPECT_NEAR(bo.total_charge(0), -s, 1e-12);
    EXPECT_NEAR(bo.total_charge(1), s, 1e-12);
    EXPECT_NEAR(bo.potential_offset(), -1.25, 1e-12);
    EXPECT_NEAR(bo.solve_residual(), 1.25, 1e-12);
    EXPECT_LT(bo.constrained_residual(), 1e-12);

    // Reuse the same factorization at fixed geometry with a new right-hand side.
    bo.set_field(0, 0, -0.125);
    bo.launch({ctx, f, 0, 1});
    EXPECT_NEAR(bo.total_charge(0), s, 1e-12);
    EXPECT_NEAR(bo.total_charge(1), -s, 1e-12);
    EXPECT_NEAR(bo.potential_offset(), 1.25, 1e-12);
}

TEST(ConstPotBO, LaunchAddsFiniteFieldToVacuumSiteRhs)
{
    constexpr double eta = 2.0;
    constexpr double z = 10.0; // Å
    constexpr double Psi = 0.0;
    const double Aii = A_self(eta);
    double q[2] = {0.0, 0.0};
    int k = 0;
    for (const double Ez : {0.1, -0.1})
    {                                              // V/Å
        const double Q_pin = (Psi + Ez * z) / Aii; // AQ = Ψ + E·r

        auto f = vacuum_site(z);
        cpu::md::ConstPotBO conp(eta);
        conp.add_electrode(1, Psi);
        conp.set_field(0.0, 0.0, Ez);
        conp.set_neutrality(ElectrodeNeutrality::None);
        run_once(conp, f);

        EXPECT_NEAR(conp.total_charge(0), Q_pin, 1e-12) << "Ez " << Ez;
        EXPECT_NEAR(static_cast<double>(f.span(kAtom_charge)[0]), Q_pin, 1e-12) << "Ez " << Ez;
        q[k++] = conp.total_charge(0);
    }
    // Reversing the field reverses the charge.
    EXPECT_NEAR(q[0], -q[1], 1e-12);
}

TEST(ConstPotBO, LaunchPolarizesOneNeutralElectrodeInFiniteField)
{
    // Reed Gaussian dimer in reduced units (k = 1). Subtracting the site
    // equations eliminates the common potential and neutrality multiplier.
    constexpr double eta = 1.2;
    constexpr double d = 4.0;
    constexpr double Ez = 0.1;
    const double mutual = std::erf(eta * d / std::numbers::sqrt2) / d;
    const double charge = Ez * d / (2 * (A_self(eta) - mutual));

    auto f = vacuum_pair();
    f.span(kAtom_type)[1] = 1;
    cpu::md::ConstPotBO conp(eta);
    conp.add_electrode(1, 1.25);
    conp.set_neutrality(ElectrodeNeutrality::Electrodes);
    conp.set_field(0.0, 0.0, Ez);
    run_once(conp, f);

    EXPECT_NEAR(f.span(kAtom_charge)[0], -charge, 1e-12);
    EXPECT_NEAR(f.span(kAtom_charge)[1], charge, 1e-12);
    EXPECT_NEAR(conp.total_charge(0), 0.0, 1e-12);
}

TEST(ConstPotBO, LaunchLeavesVacuumSiteUnchargedWithoutField)
{
    auto f = vacuum_site(10.0);
    cpu::md::ConstPotBO conp(2.0);
    conp.add_electrode(1, 0.0);
    conp.set_neutrality(ElectrodeNeutrality::None);
    // Ex=Ey=Ez default 0
    run_once(conp, f);
    EXPECT_NEAR(conp.total_charge(0), 0.0, 1e-14);
}

TEST(ConstPotBO, LaunchSubtractsElectrolytePotentialFromFiniteFieldRhs)
{
    // Electrode at z=10, ion q=+1 at z=15; vacuum formula plus Gaussian b.
    constexpr double eta = 2.0;
    constexpr double Ez = 0.1;
    constexpr double z_e = 10.0;
    constexpr double z_i = 15.0;
    constexpr double q_i = 1.0;
    const double r = std::abs(z_e - z_i);
    const double b = units::UnitSystem::lj().coulomb_constant() * q_i * std::erf(eta * r) / r;
    const double Aii = A_self(eta);
    const double Q_pin = (0.0 - b + Ez * z_e) / Aii;

    cpu::Frame f(2);
    f.span(kAtom_x)[0] = f.span(kAtom_x)[1] = 0.0;
    f.span(kAtom_y)[0] = f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_z)[0] = z_e;
    f.span(kAtom_z)[1] = z_i;
    f.span(kAtom_charge)[0] = 0.0;
    f.span(kAtom_charge)[1] = q_i;
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_type)[1] = 2;
    f.span(kAtom_mass)[0] = 196.97;
    f.span(kAtom_mass)[1] = 1.0;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.box = cpu::Box::cubic(20.0);

    cpu::md::ConstPotBO conp(eta);
    conp.add_electrode(1, 0.0);
    conp.set_field(0.0, 0.0, Ez);
    conp.set_neutrality(ElectrodeNeutrality::None);
    run_once(conp, f);
    EXPECT_NEAR(conp.total_charge(0), Q_pin, 1e-10);
    // Electrolyte charge must not be overwritten.
    EXPECT_DOUBLE_EQ(static_cast<double>(f.span(kAtom_charge)[1]), q_i);
}

// ── initialize_forces(): charge history ───────────────────────────────────

TEST(ConstPotBO, InitializeForcesDoesNotPredictOrRecordChargeHistory)
{
    cpu::md::ConstPotBO finite(2.0);
    cpu::md::ConstPotBO slab(2.0, 0.5, 10, 1e-20);
    expect_flagged_replay_keeps_charge_history(finite, &cpu::ExecServices::initializing_forces);
    expect_flagged_replay_keeps_charge_history(slab, &cpu::ExecServices::initializing_forces);
}

TEST(ConstPotBO, InitializeForcesDoesNotPredictOrRecordChargeHistoryInTrialEvaluation)
{
    cpu::md::ConstPotBO finite(2.0);
    cpu::md::ConstPotBO slab(2.0, 0.5, 10, 1e-20);
    expect_flagged_replay_keeps_charge_history(finite, &cpu::ExecServices::trial_evaluation);
    expect_flagged_replay_keeps_charge_history(slab, &cpu::ExecServices::trial_evaluation);
}

TEST(ConstPotBO, BuildRejectsAmbiguousOrUnmatchedTypes)
{
    auto f = vacuum_pair();
    cpu::Context ctx;
    atv_test::check_electrode_types<cpu::md::ConstPotBO, std::runtime_error>(cpu::BuildContext{ctx, f});
}

TEST(ConstPotBO, BuildRejectsSingularOrNonfiniteElastance)
{
    cpu::Context ctx;
    for (double r : {0.0, 1e-9, std::numeric_limits<double>::quiet_NaN()})
    {
        auto f = two_site_vacuum(r);
        cpu::md::ConstPotBO bo(1.0);
        bo.add_electrode(1, 0.0);
        bo.add_electrode(2, 1.0);
        EXPECT_THROW(bo.build({ctx, f}), std::runtime_error);
    }
}

TEST(ConstPotBO, LaunchRejectsNonfiniteSolutionBeforePublication)
{
    auto f = single_site_plus_ion();
    f.span(kAtom_charge)[1] = std::numeric_limits<double>::infinity();
    cpu::md::ConstPotBO bo(1.0);
    bo.add_electrode(1, 0.0);
    EXPECT_THROW(run_once(bo, f), std::runtime_error);
    EXPECT_EQ(f.span(kAtom_charge)[0], 0.0);
}

TEST(ConstPotBO, LaunchGlobalTargetTracksIonChargeAcrossSolves)
{
    auto f = single_site_plus_ion();
    cpu::Context ctx;
    cpu::md::ConstPotBO bo(1.0);
    bo.add_electrode(1, 0.0);
    bo.set_neutrality(ElectrodeNeutrality::System);
    bo.build({ctx, f});
    for (double q : {0.5, -0.25})
    {
        f.span(kAtom_charge)[1] = q;
        bo.launch({ctx, f, 0, 0});
        EXPECT_DOUBLE_EQ(bo.neutrality_target(), -q);
        EXPECT_NEAR(bo.total_charge(0), -q, 1e-12);
        EXPECT_NEAR(bo.neutrality_residual(), std::abs(q), 1e-12);
        EXPECT_GT(bo.solve_residual(), 0.0);
    }
}

TEST(ConstPotBO, LaunchIncludesExplicitImagesInPointIonField)
{
    auto f = single_site_plus_ion();
    cpu::md::ConstPotBO bo(3.0);
    bo.add_electrode_charge(1, 1.0);
    bo.set_xy_image_range(1);
    bo.set_write_electrode_forces(true);
    run_once(bo, f);
    // eta*r >= 9, so the Gaussian correction is below 1e-33.
    // One central cell, four side neighbours and four corners.
    const double field = 1.5 * (1.0 / 27 + 4 / std::pow(909., 1.5) + 4 / std::pow(1809., 1.5));
    EXPECT_NEAR(f.span(kAtom_fz)[0], field, 1e-12);
}

TEST(ConstPotBO, LaunchUsesFiniteOverlapLimitForDistinctWidths)
{
    auto f = two_site_vacuum(0);
    cpu::md::ConstPotBO bo(2.0);
    bo.add_electrode(1, 0.0, 1.0);
    bo.add_electrode_charge(2, 0.25);
    run_once(bo, f);
    EXPECT_NEAR(bo.total_charge(0), -0.25 * std::sqrt(8.0 / 5.0), 1e-12);
}

TEST(ConstPotBO, LaunchKeepsThomasFermiVolumesWithSitesAfterSort)
{
    auto f = vacuum_pair();
    cpu::Context ctx;
    cpu::md::ConstPotBO bo(1.0);
    bo.add_electrode(1, 1.0);
    bo.add_electrode(2, -1.0);
    bo.set_neutrality(ElectrodeNeutrality::None);
    bo.set_thomas_fermi(0.75, {10.0, 25.0});
    bo.set_rebuild_matrix_every_step(true);
    bo.build({ctx, f});
    const TagInt order[] = {2, 1};
    ASSERT_TRUE(f.restore_import_order(order, 2));
    const auto before = allocations;
    bo.launch({ctx, f, 0, 0});
    const auto count = allocations - before;
    EXPECT_EQ(count, 0u);

    // Gaussian pair (Reed 2007) with Scalfi (2020) hardness, k = 1 in reduced units.
    // Invert the two-site elastance for potentials (+1, -1) without projection.
    const double h = 4 * std::numbers::pi * 0.75 * 0.75;
    const double a = kSqrt2OverPi + h / 10;
    const double b = kSqrt2OverPi + h / 25;
    const double g = std::erf(4 / std::numbers::sqrt2) / 4;
    const double det = a * b - g * g;
    EXPECT_NEAR(f.span(kAtom_charge)[1], (b + g) / det, 1e-12);
    EXPECT_NEAR(f.span(kAtom_charge)[0], -(a + g) / det, 1e-12);
}

TEST(ConstPotBO, LaunchRefactorsAfterElectrodeMotionWhenRequested)
{
    for (bool prescribed : {false, true})
    {
        auto f = vacuum_pair();
        cpu::Context ctx;
        cpu::md::ConstPotBO bo(1);
        bo.add_electrode(1, 1);
        if (prescribed)
        {
            bo.add_electrode_charge(2, -0.25);
        }
        else
        {
            bo.add_electrode(2, -1);
        }
        bo.set_rebuild_matrix_every_step(true);
        bo.set_predictor(2);
        bo.build({ctx, f});
        for (int step = 0; step < 12; ++step)
        {
            bo.set_solver(step > 0 && step < 11 ? cpu::md::ConstPotBO::Solver::ConjugateGradient
                                                : cpu::md::ConstPotBO::Solver::Cholesky);
            if (step == 6)
                bo.set_predictor(1);
            const double r = 4 - 0.125 * step;
            if (step == 1)
            {
                const TagInt order[] = {2, 1};
                ASSERT_TRUE(f.restore_import_order(order, 2));
            }
            f.span(kAtom_z)[step == 0 ? 1 : 0] = 18 + r;
            const auto before = allocations;
            bo.launch({ctx, f, step, 0});
            const auto count = allocations - before;
            EXPECT_EQ(count, 0u);
            EXPECT_EQ(bo.last_used_predictor(), step >= 3 && step < 11 && step != 6 && step != 7);
            const double c = std::erf(r / std::numbers::sqrt2) / r;
            const double q = prescribed ? (1 + c * .25) / kSqrt2OverPi : 1 / (kSqrt2OverPi - c);
            EXPECT_NEAR(bo.total_charge(0), q, 1e-12);
            EXPECT_NEAR(f.span(kAtom_charge)[step == 0 ? 0 : 1], q, 1e-12);
        }
    }
}

TEST(ConstPotBO, LaunchProjectsOnlyTheCommonNeutralityShift)
{
    // Reed et al. (2007), equal widths and h=(0,1). After one update
    // v=(0,1/a), a=A11=A22, c=A12. Neutrality leaves errors -1/2 ± c/(2a).
    auto f = vacuum_pair();
    cpu::Context ctx;
    cpu::md::ConstPotBO bo(1.0);
    bo.add_electrode(1, 0.0);
    bo.add_electrode(2, 1.0);
    bo.set_solver(cpu::md::ConstPotBO::Solver::ConjugateGradient);
    bo.set_convergence(0.4);
    bo.build({ctx, f});
    bo.launch({ctx, f, 0, 0});
    EXPECT_EQ(bo.last_iters(), 1);
    EXPECT_NEAR(bo.potential_offset(), -0.5, 1e-13);
    EXPECT_NEAR(bo.constrained_residual(), 0.1566543436606536, 1e-13);
    EXPECT_NEAR(bo.solve_residual(), 0.6566543436606536, 1e-13);

    bo.set_neutrality(ElectrodeNeutrality::None);
    bo.launch({ctx, f, 1, 0});
    EXPECT_DOUBLE_EQ(bo.potential_offset(), 0.0);
    EXPECT_NEAR(bo.constrained_residual(), 0.3133086873213072, 1e-13);
    EXPECT_DOUBLE_EQ(bo.constrained_residual(), bo.solve_residual());
}

TEST(ConstPotBO, SetConvergenceRefreshesCachedNeutralityResponse)
{
    // Unequal widths make (1,1) excite both modes. Only the loose solve can
    // stop after one update. The neutral minimum is 1/(A11+A22-2*A12)
    // in reduced units, as in LaunchMatchesAnalyticMixedEtaPairCharge.
    auto f = vacuum_pair();
    cpu::Context ctx;
    cpu::md::ConstPotBO bo(1.979);
    bo.add_electrode(1, 0.0);
    bo.add_electrode(2, 1.0, 0.955);
    bo.set_solver(cpu::md::ConstPotBO::Solver::ConjugateGradient);
    bo.set_convergence(0.4);
    bo.build({ctx, f});
    bo.launch({ctx, f, 0, 0});
    EXPECT_EQ(bo.last_iters(), 1);
    bo.set_convergence(1e-13);
    bo.launch({ctx, f, 1, 0});
    EXPECT_NEAR(bo.total_charge(1), 0.543184860603138, 1e-12);
    EXPECT_LE(bo.constrained_residual(), 1e-12);
}

TEST(ConstPotBO, LaunchInvalidatesCachedProjectionWhenControlsChange)
{
    auto f = single_site_plus_ion();
    cpu::Context ctx;
    cpu::md::ConstPotBO bo(1.0);
    bo.add_electrode(1, 0.5);
    bo.build({ctx, f});
    EXPECT_DOUBLE_EQ(bo.electrode_potential(0), 0.5);
    bo.set_solver(cpu::md::ConstPotBO::Solver::ConjugateGradient);
    bo.set_neutrality(ElectrodeNeutrality::None);
    bo.launch({ctx, f, 0, 0});
    EXPECT_GT(bo.total_charge(0), 0.0);
    bo.set_solver(cpu::md::ConstPotBO::Solver::Cholesky);
    bo.set_neutrality(ElectrodeNeutrality::Electrodes);
    bo.launch({ctx, f, 1, 0});
    EXPECT_NEAR(bo.total_charge(0), 0.0, 1e-12);
}

TEST(ConstPotBO, LaunchSwitchesSlabSolverWithoutAllocating)
{
    using Solver = cpu::md::ConstPotBO::Solver;
    auto f = multi_site_plates();
    f.box = cpu::Box::orthorhombic(6, 6, 20);
    f.span(kAtom_charge)[9] = -0.1;
    cpu::Context ctx;
    cpu::md::ConstPotBO bo(1.4, 0.5, 10, 1e-20);
    bo.add_electrode(1, -0.35);
    bo.add_electrode(2, 0.6, 1.9);
    bo.set_convergence(0.1); // Slab potential accuracy must still hold.
    bo.build({ctx, f});
    bo.launch({ctx, f, 0, 0});
    const auto matrix = bo.last_matrix();
    const auto lower = bo.total_charge(0);
    for (auto solver : {Solver::ConjugateGradient, Solver::ConjugateGradient, Solver::Cholesky})
    {
        bo.set_solver(solver);
        const auto before = allocations;
        bo.launch({ctx, f, 0, 0});
        const auto count = allocations - before;
        EXPECT_EQ(count, 0u);
        EXPECT_EQ(bo.last_matrix(), matrix);
        EXPECT_EQ(bo.last_iters() > 0, solver == Solver::ConjugateGradient);
        EXPECT_NEAR(bo.total_charge(0), lower, 1e-12);
        EXPECT_LE(bo.neutrality_residual(), 1e-12);
        EXPECT_LE(bo.constrained_residual(), 1e-12);
    }
}

TEST(ConstPotBO, LaunchProjectsSlabPredictionOntoChangedIonTotalWithoutAllocating)
{
    auto f = madelung_primary();
    f.box = cpu::Box::orthorhombic(6, 6, 20);
    cpu::Context ctx;
    cpu::md::ConstPotBO bo(1.4, 0.5, 10, 1e-20);
    bo.add_electrode(1, 0);
    bo.add_electrode(2, 0);
    bo.set_predictor(2);
    bo.build({ctx, f});
    // The Cholesky solutions are antisymmetric by reflection and charge inversion.
    for (int step = 1; step <= 3; ++step)
    {
        bo.launch({ctx, f, 0, step});
        EXPECT_FALSE(bo.last_used_predictor());
        EXPECT_EQ(bo.predictor_history_size(), step);
    }
    const double lower = bo.total_charge(0);
    ASSERT_LT(lower, 0.0);
    bo.set_solver(cpu::md::ConstPotBO::Solver::ConjugateGradient);
    // A physical change of ion charge during a step changes the target to -0.25 e.
    f.span(kAtom_charge)[3] = -0.25;
    const auto before = allocations;
    bo.launch({ctx, f, 0, 4});
    const auto count = allocations - before;
    EXPECT_EQ(count, 0u);
    ASSERT_TRUE(bo.last_used_predictor());
    const auto guess = bo.last_slab_guess();
    ASSERT_EQ(guess.size(), 2u);
    EXPECT_NEAR(guess[0], lower - 0.125, 1e-12);
    EXPECT_NEAR(guess[1], -lower - 0.125, 1e-12);
    EXPECT_NEAR(bo.total_charge(0) + bo.total_charge(1), -0.25, 1e-12);
    EXPECT_LE(bo.constrained_residual(), 1e-12);
    bo.invalidate_inputs(InputChange::Cell, {ctx, f});
    EXPECT_EQ(bo.predictor_history_size(), 0);
    EXPECT_FALSE(bo.last_used_predictor());
    EXPECT_TRUE(bo.last_slab_guess().empty());
}

TEST(ConstPotBO, LaunchPredictsSlabChargesForMovingIon)
{
    // Parry, Surf. Sci. 49, 433 (1975), correction 54, 195 (1976). Aligned zero-volt
    // sites at z=2,6 Å and a +0.3 e ion at z=2.5+step/8 Å in a 6x6 Å plane.
    // For the planar Gaussian Green function G including the zero mode and diagonal,
    // a=eta/sqrt(2), Qlower-Qupper=0.3*(G(eta,z-6)-G(eta,z-2))/(G(a,0)-G(a,4)).
    // Qlower+Qupper=-0.3 e. Python 3.12.3 math.fsum/erf/erfc, |nx|,|ny|<=32 (checked at 24).
    // Kolafa, J. Comput. Chem. 25, 335 (2004), Eq. 10 on the preceding K+1 exact pairs.
    // Charges are in electrode order (lower, upper), guesses in tag order (17, 42).
    using Pair = std::array<double, 2>;
    struct Pins
    {
        std::array<Pair, 11> charges;
        std::array<Pair, 8> order2;
        std::array<Pair, 5> order5;
        void read(atv_test::Reference& in) { in(charges, order2, order5); }
    };
    const auto pins = atv_test::Reference::load<Pins>("electrode_slab_aspc");
    for (const auto& [order, reset] : {std::pair{2, 0}, std::pair{5, 0}, std::pair{2, 8}})
    {
        SCOPED_TRACE(testing::Message() << "order=" << order << " reset=" << reset);
        cpu::Frame f(3);
        f.box = cpu::Box::orthorhombic(6, 6, 18);
        constexpr TagInt tags[] = {42, 17, 91};
        constexpr double z[] = {2, 6, 2.5};
        for (int i = 0; i < 3; ++i)
        {
            f.span(kAtom_tag)[i] = tags[i];
            f.span(kAtom_type)[i] = i + 1;
            f.span(kAtom_mass)[i] = 1;
            f.span(kAtom_x)[i] = 1;
            f.span(kAtom_y)[i] = 2;
            f.span(kAtom_z)[i] = z[i];
            f.span(kAtom_charge)[i] = i == 2 ? 0.3 : 0;
        }
        cpu::Context ctx;
        ctx.units = units::from_style("metal");
        cpu::md::ConstPotBO bo(1.4, 0.5, 10, 1e-20);
        bo.add_electrode(1, 0);
        bo.add_electrode(2, 0);
        bo.set_solver(cpu::md::ConstPotBO::Solver::ConjugateGradient);
        bo.set_convergence(1e-13);
        bo.set_predictor(order);
        bo.build({ctx, f});
        int count = 0;
        for (BigInt step = 1; step <= std::ssize(pins.charges); ++step)
        {
            SCOPED_TRACE(step);
            if (step == reset)
            {
                ASSERT_TRUE(bo.last_used_predictor());
                const auto guess = bo.last_slab_guess();
                const auto iters = bo.last_iters();
                EXPECT_GT(iters, 0);
                bo.set_predictor(order);
                EXPECT_TRUE(bo.last_used_predictor());
                EXPECT_EQ(bo.last_slab_guess(), guess);
                EXPECT_EQ(bo.last_iters(), iters);
                bo.set_predictor(0);
                EXPECT_FALSE(bo.last_used_predictor());
                EXPECT_TRUE(bo.last_slab_guess().empty());
                EXPECT_EQ(bo.predictor_history_size(), 0);
                EXPECT_EQ(bo.last_iters(), iters);
                count = 0;
            }
            bo.set_predictor(order);
            const double ion_z = 2.5 + step / 8.0;
            f.span(kAtom_z)[2] = ion_z;
            bo.launch({ctx, f, 0, step});
            ++count;
            EXPECT_EQ(bo.predictor_history_size(), std::min(count, order + 2));
            ASSERT_EQ(bo.last_used_predictor(), count >= order + 2);
            const auto guess = bo.last_slab_guess();
            if (bo.last_used_predictor())
            {
                const auto index = step - order - 2;
                const auto& expected = order == 2 ? pins.order2[index] : pins.order5[index];
                ASSERT_EQ(guess.size(), expected.size());
                for (int i = 0; i < 2; ++i)
                    EXPECT_NEAR(guess[i], expected[i], 1e-8 * std::abs(expected[i]));
                EXPECT_NEAR(guess[0] + guess[1] + 0.3, 0, 1e-12);
            }
            else
            {
                EXPECT_TRUE(guess.empty());
            }
            const auto q = f.span(kAtom_charge);
            const auto& charges = pins.charges[step - 1];
            for (int i = 0; i < 2; ++i)
            {
                EXPECT_EQ(f.span(kAtom_tag)[i], tags[i]);
                EXPECT_NEAR(q[i], charges[i], 1e-8 * std::abs(charges[i]));
                EXPECT_NEAR(bo.total_charge(i), charges[i], 1e-8 * std::abs(charges[i]));
            }
            EXPECT_EQ(f.span(kAtom_tag)[2], 91);
            EXPECT_NEAR(f.span(kAtom_z)[2], ion_z, 1e-8 * ion_z);
            EXPECT_EQ(q[2], 0.3);
            EXPECT_NEAR(q[0] + q[1] + q[2], 0, 1e-12);
            EXPECT_NEAR(bo.neutrality_residual(), 0, 1e-12);
            EXPECT_NEAR(bo.constrained_residual(), 0, 1e-12);
        }
    }
}

TEST(ConstPotBO, LaunchStationarySlabNeedsNoWarmUpdates)
{
    auto f = two_site_vacuum(4);
    f.box = cpu::Box::orthorhombic(6, 6, 18);
    cpu::Context ctx;
    cpu::md::ConstPotBO bo(1.4, 0.5, 10, 1e-20);
    bo.add_electrode(1, 0);
    bo.add_electrode(2, 1);
    bo.set_solver(cpu::md::ConstPotBO::Solver::ConjugateGradient);
    bo.set_predictor(2);
    bo.build({ctx, f});
    for (int step = 1; step <= 4; ++step)
    {
        bo.launch({ctx, f, 0, step});
        EXPECT_EQ(bo.last_iters(), step == 4 ? 0 : 1);
        EXPECT_EQ(bo.last_used_predictor(), step == 4);
        EXPECT_GT(bo.total_charge(1), 0);
    }
    // Cancel the voltage difference exactly. The reduced RHS now vanishes.
    bo.set_field(0, 0, -0.25);
    bo.launch({ctx, f, 0, 5});
    EXPECT_EQ(bo.last_iters(), 0);
    EXPECT_FALSE(bo.last_used_predictor());
    EXPECT_DOUBLE_EQ(bo.total_charge(1), 0);
}

TEST(ConstPotBO, LaunchFailedSlabSolveLeavesHistoryUnchanged)
{
    auto f = multi_site_plates();
    f.box = cpu::Box::orthorhombic(6, 6, 20);
    cpu::Context ctx;
    cpu::md::ConstPotBO bo(1.4, 0.5, 10, 1e-20);
    bo.add_electrode(1, 0);
    bo.add_electrode(2, 1);
    bo.set_predictor(1);
    bo.build({ctx, f});
    bo.launch({ctx, f, 0, 1});
    bo.launch({ctx, f, 0, 2});
    bo.set_solver(cpu::md::ConstPotBO::Solver::ConjugateGradient);
    bo.set_max_iter(1);
    f.span(kAtom_x)[8] += 0.25;
    EXPECT_THROW(bo.launch({ctx, f, 0, 3}), std::runtime_error);
    EXPECT_EQ(bo.predictor_history_size(), 2);
    EXPECT_FALSE(bo.last_used_predictor());
    EXPECT_TRUE(bo.last_slab_guess().empty());
}

TEST(ConstPotBO, LaunchSlabCgBalancesSingleSiteWithoutIterations)
{
    auto f = two_site_vacuum(4);
    f.box = cpu::Box::orthorhombic(6, 6, 18);
    f.span(kAtom_charge)[1] = 0.25;
    cpu::Context ctx;
    cpu::md::ConstPotBO bo(1.4, 0.5, 10, 1e-20);
    bo.set_solver(cpu::md::ConstPotBO::Solver::ConjugateGradient);
    bo.add_electrode(1, 0.6);
    bo.set_predictor(1);
    bo.build({ctx, f});
    for (int step = 1; step <= 3; ++step)
        bo.launch({ctx, f, 0, step});
    EXPECT_EQ(bo.predictor_history_size(), 3);
    EXPECT_FALSE(bo.last_used_predictor());
    EXPECT_TRUE(bo.last_slab_guess().empty());
    EXPECT_EQ(bo.last_iters(), 0);
    EXPECT_DOUBLE_EQ(bo.total_charge(0), -0.25);
    EXPECT_DOUBLE_EQ(f.span(kAtom_charge)[1], 0.25);
}

TEST(ConstPotBO, LaunchSlabCgSharesIonChargeByReflection)
{
    auto f = madelung_primary();
    f.box = cpu::Box::orthorhombic(6, 6, 20);
    f.span(kAtom_charge)[3] = 0.5;
    cpu::Context ctx;
    cpu::md::ConstPotBO bo(1.4, 0.5, 10, 1e-20);
    bo.set_solver(cpu::md::ConstPotBO::Solver::ConjugateGradient);
    bo.add_electrode(1, 0);
    bo.add_electrode(2, 0);
    bo.build({ctx, f});
    bo.launch({ctx, f, 0, 0});
    // Equal potentials and reflection about z=10 give Q1=Q2. Neutrality fixes their sum to -1.
    EXPECT_NEAR(bo.total_charge(0), -0.5, 1e-12);
    EXPECT_NEAR(bo.total_charge(1), -0.5, 1e-12);
}

TEST(ConstPotBO, LaunchRefreshesNeutralSlabAfterSiteMotion)
{
    auto f = two_site_vacuum(4);
    f.box = cpu::Box::orthorhombic(6, 7, 20);
    cpu::Context ctx;
    cpu::md::ConstPotBO bo(1, .4, 9, 1e-16);
    bo.add_electrode(1, 0);
    bo.add_electrode(2, 1);
    bo.build({ctx, f});
    bo.launch({ctx, f, 0, 0});
    double old = bo.last_matrix()[1];
    f.span(kAtom_z)[1] += 1;
    const auto before = allocations;
    bo.launch({ctx, f, 0, 1});
    const auto count = allocations - before;
    EXPECT_EQ(count, 0u);
    EXPECT_LT(bo.last_matrix()[1], old);
    EXPECT_NEAR(bo.total_charge(0) + bo.total_charge(1), 0, 1e-12);
    EXPECT_NEAR(bo.constrained_residual(), 0, 1e-12);
}

TEST(ConstPotBO, BuildRejectsInvalidScreenedSlabVolumes)
{
    auto f = two_site_vacuum(4);
    f.box = cpu::Box::orthorhombic(6, 7, 20);
    cpu::Context ctx;
    cpu::md::ConstPotBO bo(1, .4, 9, 1e-16);
    bo.add_electrode(1, 0);
    bo.set_thomas_fermi(1, std::vector<double>{12});
    EXPECT_THROW(bo.build({ctx, f}), std::invalid_argument);
    for (double v : {0.0, -1.0, std::numeric_limits<double>::infinity(), std::nan("")})
    {
        bo.set_thomas_fermi(1, std::vector<double>{v, 12});
        EXPECT_THROW(bo.build({ctx, f}), std::invalid_argument);
    }
}

TEST(ConstPotBO, LaunchScreensSingleSlabSiteAndIgnoresIonVolume)
{
    auto f = two_site_vacuum(4);
    f.box = cpu::Box::orthorhombic(6, 7, 20);
    f.span(kAtom_charge)[1] = 0.25;
    cpu::Context ctx;
    cpu::md::ConstPotBO bo(1, .4, 9, 1e-16);
    bo.add_electrode(1, 0);
    bo.build({ctx, f});
    const double bare = bo.last_matrix().front();
    bo.set_thomas_fermi(1, std::vector<double>{12, std::nan("")});
    bo.launch({ctx, f, 0, 0});
    // Scalfi et al. (2020), h = 4π k_e l² / volume. Neutrality fixes the only site.
    const double diagonal = bare + 4 * std::numbers::pi * ctx.units.coulomb_constant() / 12;
    EXPECT_NEAR(bo.last_matrix().front(), diagonal, 1e-12);
    EXPECT_DOUBLE_EQ(bo.total_charge(0), -0.25);
    EXPECT_NEAR(bo.potential_offset(), bo.ion_potentials().front() - 0.25 * diagonal, 1e-12);
}

TEST(ConstPotBO, LaunchKeepsStaticSlabVolumesWithTagsAcrossRebuilds)
{
    auto f = two_site_vacuum(4);
    f.box = cpu::Box::orthorhombic(6, 7, 20);
    cpu::Context ctx;
    cpu::md::ConstPotBO bo(1, .4, 9, 1e-16);
    bo.add_electrode(1, 0);
    bo.add_electrode(2, 1);
    bo.build({ctx, f});
    const auto bare = bo.last_matrix();
    // Scalfi et al. (2020), l = 1 Å. Self terms are independent of position.
    const double pref = 4 * std::numbers::pi * ctx.units.coulomb_constant();
    bo.set_thomas_fermi(1, 1.0 / 16);
    bo.launch({ctx, f, 0, 0});
    EXPECT_NEAR(bo.last_matrix()[0], bare[0] + pref / 16, 1e-12);
    bo.set_thomas_fermi(1, std::vector<double>{12, 24});
    bo.launch({ctx, f, 0, 1});
    EXPECT_NEAR(bo.last_matrix()[0], bare[0] + pref / 12, 1e-12);

    const TagInt reversed[] = {2, 1};
    ASSERT_TRUE(f.restore_import_order(reversed, 2));
    f.span(kAtom_z)[0] += 1;
    bo.launch({ctx, f, 0, 2});
    EXPECT_LT(bo.last_matrix()[1], bare[1]);
    EXPECT_NEAR(bo.last_matrix()[0], bare[0] + pref / 12, 1e-12);
    EXPECT_NEAR(bo.last_matrix()[3], bare[3] + pref / 24, 1e-12);
    EXPECT_DOUBLE_EQ(f.span(kAtom_charge)[0], static_cast<StorageReal>(bo.total_charge(1)));
    bo.set_thomas_fermi(0, 0);
    bo.launch({ctx, f, 0, 3});
    EXPECT_DOUBLE_EQ(bo.last_matrix()[0], bare[0]);
    EXPECT_DOUBLE_EQ(bo.last_matrix()[3], bare[3]);
}

TEST(ConstPotBO, ForceRevisionRefreshesScreenedSlabBeforeFirstKick)
{
    for (bool per_site : {false, true})
    {
        auto f = two_site_vacuum(4);
        auto fresh = two_site_vacuum(4);
        f.box = fresh.box = cpu::Box::orthorhombic(6, 7, 20);
        cpu::md::ConstPotBO bo(1, .4, 9, 1e-16);
        bo.add_electrode(1, 0);
        bo.add_electrode(2, 1);
        cpu::md::MD sim;
        sim.set_units("metal");
        sim.set_integrator(cpu::md::VelocityVerlet{0.001});
        sim.set_observer_ref(bo);
        sim.run(f, 0);
        const auto bare = bo.total_charge(1);

        if (per_site)
        {
            bo.set_thomas_fermi(1, std::vector<double>{12, 24});
        }
        else
        {
            bo.set_thomas_fermi(1, 1.0 / 16);
        }
        sim.run(f, 0);
        // Q = ΔΨ / (A11 + A22 - 2 A12) decreases when the diagonals increase.
        EXPECT_LT(bo.total_charge(1), bare);
        sim.run(fresh, 0);
        EXPECT_EQ(f.span(kAtom_charge)[1], fresh.span(kAtom_charge)[1]);
        EXPECT_EQ(f.span(kAtom_fz)[1], fresh.span(kAtom_fz)[1]);
    }
}
