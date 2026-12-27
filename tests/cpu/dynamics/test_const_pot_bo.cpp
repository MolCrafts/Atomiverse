/// @file tests/cpu/dynamics/test_const_pot_bo.cpp
/// @brief Unit tests of `cpu::md::ConstPotBO` (cpu/dynamics/const_pot_bo.h):
///        electrode registration, the build-time checks of the Thomas–Fermi
///        inputs, and what one `launch()` solves and writes — constant
///        potential, constant charge, finite field, per-group Gaussian
///        width, per-site Thomas–Fermi volume, CG against dense and the
///        ASPC warm start — plus the charge-history
///        guard of `initialize_forces()`.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/const_pot_bo.h"
#include "atomiverse/cpu/frame/frame.h"
#include "cpu/dynamics/electrode_registration_helpers.h"

// This file has its own executable so no other suite replaces operator new.
namespace {
thread_local std::size_t allocations = 0;
}

void* operator new(std::size_t bytes) {
    ++allocations;
    if (void* ptr = std::malloc(bytes ? bytes : 1))
        return ptr;
    throw std::bad_alloc();
}
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }

using namespace ATV;

namespace {

constexpr double kSqrt2OverPi = 0.79788456080286535588; // sqrt(2/π)
constexpr double kSiteDensity = 0.0593; ///< [1/Å³] fixed-density twin.

/// Madelung-like 4-atom geometry, primary cell only (no 2D images).
cpu::Frame madelung_primary() {
    cpu::Frame f(4);
    // bot electrode, top electrode, bot elyt, top elyt
    // Centered in Lz=20 so full 3D PBC cannot wrap the slab (see regression).
    const double z[4] = {8.0, 12.0, 9.0, 11.0};
    const double q0[4] = {0.0, 0.0, 0.5, -0.5};
    const int typ[4] = {1, 2, 3, 3};
    for (int i = 0; i < 4; ++i) {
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
cpu::Frame two_site_vacuum(double sep) {
    cpu::Frame f(2);
    for (int i = 0; i < 2; ++i) {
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
cpu::Frame multi_site_plates() {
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
        for (double y : {0.0, 1.0})
            put(x, y, 8.0, 1, 0.0); // bottom plate
    for (double x : {0.0, 1.0})
        for (double y : {0.0, 1.0})
            put(x, y, 12.0, 2, 0.0); // top plate
    put(0.3, 0.2, 9.5, 3, 0.4);      // asymmetric electrolyte +
    put(0.7, 1.1, 10.5, 3, -0.4);    // asymmetric electrolyte −
    f.box = cpu::Box::orthorhombic(2.0, 2.0, 20.0);
    return f;
}

/// Vacuum single electrode site at (0,0,z).
cpu::Frame vacuum_site(double z) {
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

double A_self(double eta) {
    return units::UnitSystem::lj().coulomb_constant() * eta * kSqrt2OverPi;
}

/// Two single-site plates at |Δz| = 4 Å in a large vacuum box (no wrap).
cpu::Frame vacuum_pair() {
    cpu::Frame f(2);
    const double z[2] = {18.0, 22.0};
    const int typ[2] = {1, 2};
    for (int i = 0; i < 2; ++i) {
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
cpu::Frame single_site_plus_ion() {
    cpu::Frame f(2);
    const double z[2] = {15.0, 12.0};
    const double q0[2] = {0.0, 0.5};
    const int typ[2] = {1, 2};
    for (int i = 0; i < 2; ++i) {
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
cpu::Frame plate_toy() {
    cpu::Frame f(6);
    const double z[6] = {6.0, 8.0, 12.0, 14.0, 9.0, 11.0};
    const int typ[6] = {1, 1, 2, 2, 3, 3};
    const double q0[6] = {0.0, 0.0, 0.0, 0.0, 0.5, -0.5};
    for (int i = 0; i < 6; ++i) {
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
cpu::Frame multi_site_walls(int n_side) {
    const int n_per = n_side * n_side;
    const int n_ions = 4;
    const int N = 2 * n_per + n_ions;
    cpu::Frame f(N);
    const double Lxy = 6.0;
    int idx = 0;
    for (int wall = 0; wall < 2; ++wall) {
        const double z = (wall == 0) ? 4.0 : 16.0;
        const int typ = (wall == 0) ? 1 : 2;
        for (int ix = 0; ix < n_side; ++ix)
            for (int iy = 0; iy < n_side; ++iy) {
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
    for (int i = 0; i < n_ions; ++i) {
        const bool pos = (i % 2 == 0);
        f.span(kAtom_x)[idx] = (0.5 + (i % 2) * 0.4) * Lxy;
        f.span(kAtom_y)[idx] = (0.3 + (i / 2) * 0.4) * Lxy;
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

cpu::md::ConstPotBO tf_conp() {
    cpu::md::ConstPotBO conp(2.0);
    conp.add_electrode(1, 0.0).add_electrode(2, 1.0);
    conp.xy_image_range = 2;
    conp.l_tf = 2.0;
    return conp;
}

void run_once(cpu::md::ConstPotBO& conp, cpu::Frame& f) {
    cpu::Context ctx;
    conp.build({ctx, f});
    conp.launch({ctx, f, /*stage=*/0, /*step=*/0});
}

/// @brief A force replay flagged by `flag` neither consumes nor extends the
///        ASPC charge history: the predictor still starts on the third
///        production launch, and a flagged replay in between leaves it armed.
void expect_flagged_replay_keeps_charge_history(
    bool cpu::ExecServices::* flag) {
    auto frame = madelung_primary();
    cpu::md::ConstPotBO solver(2.0);
    solver.add_electrode(1, 0.0).add_electrode(2, 1.0);
    solver.use_cg = true;
    solver.predictor_order = 1;
    solver.xy_image_range = 0;
    cpu::Context context;
    solver.build({context, frame});
    context.exec.*flag = true;
    for (int i = 0; i < 3; ++i) {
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

TEST(ConstPotBO, NameIsConstPotBo) {
    cpu::md::ConstPotBO conp(2.0);
    EXPECT_EQ(conp.name(), "const_pot_bo");
    cpu::md::ConstPotBO conq = cpu::md::ConstPotBO(2.0)
                                   .add_electrode_charge(1, -0.5)
                                   .add_electrode_charge(2, 0.5);
    EXPECT_EQ(conq.name(), "const_pot_bo");
}

TEST(ConstPotBO, UpdatesOwnedChargesIsDeclared) {
    cpu::md::ConstPotBO c(2.0);
    EXPECT_TRUE(c.updates_owned_charges());
}

TEST(ConstPotBO, DeltaPsiIsAppliedDifferenceBeforeSolve) {
    cpu::md::ConstPotBO conp(2.0);
    conp.add_electrode(1, 0.0).add_electrode(2, 1.0);
    EXPECT_DOUBLE_EQ(conp.delta_psi(), 1.0);
    // Const-Q groups have no applied potential: zero until solved.
    cpu::md::ConstPotBO conq = cpu::md::ConstPotBO(2.0)
                                   .add_electrode_charge(1, -0.5)
                                   .add_electrode_charge(2, 0.5);
    EXPECT_DOUBLE_EQ(conq.delta_psi(), 0.0);
}

TEST(ConstPotBO, ElectrodePotentialIsZeroBeforeConstChargeSolve) {
    cpu::md::ConstPotBO conq = cpu::md::ConstPotBO(2.0)
                                   .add_electrode_charge(1, -0.5)
                                   .add_electrode_charge(2, 0.5);
    // Before any solve, const-Q groups report a zero (unsolved) potential.
    EXPECT_DOUBLE_EQ(conq.electrode_potential(0), 0.0);
    EXPECT_DOUBLE_EQ(conq.electrode_potential(1), 0.0);
}

TEST(ConstPotBO, ElectrodePotentialRejectsUnknownGroup) {
    cpu::md::ConstPotBO conq = cpu::md::ConstPotBO(2.0)
                                   .add_electrode_charge(1, -0.5)
                                   .add_electrode_charge(2, 0.5);
    EXPECT_THROW(conq.electrode_potential(2), std::out_of_range);
}

TEST(ConstPotBO, AddElectrodeChargeRejectsNonfiniteTargetOnTemporary) {
    EXPECT_THROW(cpu::md::ConstPotBO(2.0).add_electrode_charge(
                     1, std::numeric_limits<double>::infinity()),
                 std::invalid_argument);
}

TEST(ConstPotBO, AddElectrodeRejectsNonPositiveGroupEta) {
    cpu::md::ConstPotBO conp(2.0);
    conp.add_electrode(1, 0.0, 0.955); // valid per-group width
    EXPECT_THROW(conp.add_electrode(2, 1.0, 0.0), std::invalid_argument);
    EXPECT_THROW(conp.add_electrode(2, 1.0, -1.5), std::invalid_argument);
}

TEST(ConstPotBO, AddElectrodeWithSharedEtaMatchesTwoArgumentOverload) {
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

TEST(ConstPotBO, MatrixConditionIsRatioOfGroupEtas) {
    // A_ii = k √(2/π) η_i ⇒ diag ratio = η_max/η_min (no images, no TF).
    auto f = vacuum_pair();
    cpu::md::ConstPotBO conp(2.0); // shared member unused by these groups
    conp.add_electrode(1, 0.0, 1.979);
    conp.add_electrode(2, 1.0, 0.955);
    run_once(conp, f);
    EXPECT_NEAR(conp.matrix_condition(), 1.979 / 0.955, 1e-12);
}

// ── build(): group and Thomas–Fermi inputs ──────────────────────────────────────────

TEST(ConstPotBO, BuildRejectsUnmatchedGroupAmongMatchingTypes) {
    auto f = madelung_primary();
    cpu::md::ConstPotBO conp(2.0);
    conp.add_electrode(1, 0.0).add_electrode(9, 1.0);
    cpu::Context ctx;
    EXPECT_THROW(conp.build({ctx, f}), std::runtime_error);
}

TEST(ConstPotBO, BuildRejectsThomasFermiWithoutDensityOrVolume) {
    {
        auto f = madelung_primary();
        cpu::md::ConstPotBO conp(2.0);
        conp.add_electrode(1, 0.0);
        conp.add_electrode(2, 1.0);
        conp.l_tf = 1.0;
        conp.site_density = 0.0;
        cpu::Context ctx;
        EXPECT_THROW(conp.build({ctx, f}), std::invalid_argument);
    }
    {
        auto f = plate_toy();
        auto conp = tf_conp();
        cpu::Context ctx;
        EXPECT_THROW(conp.build({ctx, f}), std::invalid_argument);
    }
}

TEST(ConstPotBO, BuildRejectsBothSiteDensityAndSiteVolume) {
    auto f = plate_toy();
    auto conp = tf_conp();
    conp.site_density = kSiteDensity;
    conp.site_volume.assign(6, 1.0 / kSiteDensity);
    cpu::Context ctx;
    EXPECT_THROW(conp.build({ctx, f}), std::invalid_argument);
}

TEST(ConstPotBO, BuildRejectsSiteVolumeOfWrongSize) {
    auto f = plate_toy();
    auto conp = tf_conp();
    conp.site_volume.assign(4, 1.0 / kSiteDensity); // frame has 6 rows
    cpu::Context ctx;
    EXPECT_THROW(conp.build({ctx, f}), std::invalid_argument);
}

TEST(ConstPotBO, BuildRejectsNonPositiveElectrodeSiteVolume) {
    auto f = plate_toy();
    auto conp = tf_conp();
    conp.site_volume.assign(6, 1.0 / kSiteDensity);
    conp.site_volume[2] = 0.0; // an electrode row (type 2)
    cpu::Context ctx;
    EXPECT_THROW(conp.build({ctx, f}), std::invalid_argument);
}

// ── launch(): constant potential ──────────────────────────────────────────

TEST(ConstPotBO, LaunchProjectsElectrodeChargeToNeutrality) {
    auto f = madelung_primary();
    cpu::md::ConstPotBO conp(2.0);
    conp.add_electrode(1, 0.0);
    conp.add_electrode(2, 1.0);
    conp.electroneutrality = true;
    conp.xy_image_range = 0;
    run_once(conp, f);
    EXPECT_LE(conp.neutrality_residual(), 1e-10);
    EXPECT_NEAR(conp.total_charge(0) + conp.total_charge(1), 0.0, 1e-10);
}

TEST(ConstPotBO, LaunchMatchesPrimaryCellAnalyticChargeAndWritesItToFrame) {
    // Independent analytic: no images, eta=2, Ψ=(0,1), q_elyt=(0.5,-0.5)
    // Q from BO + neutrality in lj units (qqrd2e = 1, see agent pin
    // script). The metal-unit value (k_e = 14.399645) was 0.27175356.
    constexpr double kQTop = 0.61748665;
    auto f = madelung_primary();
    cpu::md::ConstPotBO conp(2.0);
    conp.add_electrode(1, 0.0);
    conp.add_electrode(2, 1.0);
    conp.xy_image_range = 0;
    run_once(conp, f);
    EXPECT_NEAR(conp.total_charge(1), kQTop, 1e-6);
    EXPECT_NEAR(conp.total_charge(0), -kQTop, 1e-6);
    // Positive ΔΨ (top − bot) ⇒ top electrode draws opposite electrolyte
    // polarization; with +0.5 near bot and −0.5 near top, Q_top > 0.
    EXPECT_GT(conp.total_charge(1), 0.0);
    EXPECT_LT(conp.total_charge(0), 0.0);
    EXPECT_DOUBLE_EQ(static_cast<double>(f.span(kAtom_charge)[0]),
                     conp.total_charge(0));
    EXPECT_DOUBLE_EQ(static_cast<double>(f.span(kAtom_charge)[1]),
                     conp.total_charge(1));
}

TEST(ConstPotBO, LaunchLeavesElectrolyteChargesUntouched) {
    {
        auto f = madelung_primary();
        cpu::md::ConstPotBO conp(2.0);
        conp.add_electrode(1, 0.0).add_electrode(2, 1.0);
        run_once(conp, f);
        EXPECT_DOUBLE_EQ(static_cast<double>(f.span(kAtom_charge)[2]), 0.5);
        EXPECT_DOUBLE_EQ(static_cast<double>(f.span(kAtom_charge)[3]), -0.5);
    }
    {
        auto f = multi_site_plates();
        cpu::md::ConstPotBO conq(2.0);
        conq.add_electrode_charge(1, -0.3).add_electrode_charge(2, 0.3);
        run_once(conq, f);
        EXPECT_DOUBLE_EQ(static_cast<double>(f.span(kAtom_charge)[8]), 0.4);
        EXPECT_DOUBLE_EQ(static_cast<double>(f.span(kAtom_charge)[9]), -0.4);
    }
}

TEST(ConstPotBO, LaunchMatchesAnalyticMixedEtaPairCharge) {
    // Q = ΔΨ / (A11 + A22 − 2 A12), A_ii = k√(2/π)η_i,
    // A12 = k erf(η12 d)/d, η12 = η1η2/√(η1²+η2²)
    // (Reed–Lanning–Madden JCP 126, 084704 (2007); Scalfi et al. 2020).
    const double eta1 = 1.979, eta2 = 0.955, d = 4.0, dpsi = 1.0;
    auto f = vacuum_pair();
    cpu::md::ConstPotBO conp(2.0);
    conp.add_electrode(1, 0.0, eta1);
    conp.add_electrode(2, dpsi, eta2);
    conp.electroneutrality = true;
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

TEST(ConstPotBO, LaunchUsesGroupEtaInElectrolyteRhs) {
    // Ψ = 0, no neutrality: A Q = −b ⇒ Q = −q erf(η_g r)/r / (√(2/π) η_g).
    // Shared member η deliberately different — the group width must win.
    const double eta_g = 0.955, qj = 0.5, r = 3.0;
    auto f = single_site_plus_ion();
    cpu::md::ConstPotBO conp(3.0); // shared ≠ group
    conp.add_electrode(1, 0.0, eta_g);
    conp.electroneutrality = false;
    run_once(conp, f);

    const double q_expect =
        -(qj * std::erf(eta_g * r) / r) / (kSqrt2OverPi * eta_g);
    EXPECT_NEAR(q_expect, -0.21871735012424745, 1e-12); // hard-coded sanity
    EXPECT_NEAR(conp.total_charge(0), q_expect, 1e-10);
}

TEST(ConstPotBO, LaunchWritesElectrodeForceFromRhsKernelGradient) {
    // F_z = Q E_z with E = −∇[k q erf(η_g r)/r] — the gradient of the SAME
    // kernel the RHS used (pins the α = η/√2 → η_i fix).
    const double eta_g = 0.955, qj = 0.5, r = 3.0;
    auto f = single_site_plus_ion();
    cpu::md::ConstPotBO conp(3.0);
    conp.add_electrode(1, 0.0, eta_g);
    conp.electroneutrality = false;
    conp.write_electrode_forces = true;
    run_once(conp, f);

    const double k = units::UnitSystem::lj().coulomb_constant();
    constexpr double kSqrtPi = 1.7724538509055160273;
    const double ar = eta_g * r;
    const double dPhi_dr = k * qj
                           * (2.0 * eta_g / kSqrtPi * std::exp(-ar * ar) / r
                              - std::erf(ar) / (r * r));
    // Electrode sits ABOVE the ion (dz = +3): r_hat = +z, E_z = −dΦ/dr.
    const double fz_expect = conp.total_charge(0) * (-dPhi_dr);
    EXPECT_NEAR(static_cast<double>(f.span(kAtom_fz)[0]), fz_expect, 1e-10);
    EXPECT_NE(fz_expect, 0.0);
}

// ── launch(): Thomas–Fermi hardness ───────────────────────────────────────

TEST(ConstPotBO, LaunchIgnoresSiteDensityAtZeroThomasFermiLength) {
    // A6: l_tf = 0 must match the perfect-metal path bit-for-bit even if
    // site_density is set (hardness only applies when l_tf > 0).
    auto f = madelung_primary();
    cpu::md::ConstPotBO perfect(2.0);
    perfect.add_electrode(1, 0.0);
    perfect.add_electrode(2, 1.0);
    perfect.xy_image_range = 0;
    run_once(perfect, f);
    const double q_ref = perfect.total_charge(1);

    auto f2 = madelung_primary();
    cpu::md::ConstPotBO conp(2.0);
    conp.add_electrode(1, 0.0);
    conp.add_electrode(2, 1.0);
    conp.xy_image_range = 0;
    conp.l_tf = 0.0;
    conp.site_density = 0.0593; // ignored when l_tf == 0
    run_once(conp, f2);
    EXPECT_NEAR(conp.total_charge(1), q_ref, 1e-12);
    EXPECT_NEAR(conp.total_charge(1), 0.61748665, 1e-6); // lj units
}

TEST(ConstPotBO, LaunchThomasFermiHardnessReducesChargeAndCapacitance) {
    auto f = madelung_primary();
    cpu::md::ConstPotBO perfect(2.0);
    perfect.add_electrode(1, 0.0);
    perfect.add_electrode(2, 1.0);
    perfect.xy_image_range = 0;
    run_once(perfect, f);
    const double q0 = perfect.total_charge(1);

    auto f2 = madelung_primary();
    cpu::md::ConstPotBO tf(2.0);
    tf.add_electrode(1, 0.0);
    tf.add_electrode(2, 1.0);
    tf.xy_image_range = 0;
    tf.l_tf = 2.0;
    tf.site_density = 0.0593;
    run_once(tf, f2);
    const double q_tf = tf.total_charge(1);
    EXPECT_GT(q0, 0.0);
    EXPECT_GT(q_tf, 0.0);
    EXPECT_LT(q_tf, q0);
    EXPECT_LT(tf.capacitance(), perfect.capacitance());
    EXPECT_LE(tf.neutrality_residual(), 1e-10);
}

TEST(ConstPotBO, LaunchMatchesAnalyticThomasFermiTwoSiteCharge) {
    // Two electrode atoms, vacuum, no images, neutrality.
    // A = [[a0+h, a01], [a01, a0+h]], psi = (0, 1), b = 0.
    // With neutrality Q1 = -Q0 and solve for |Q|.
    constexpr double kEta = 2.0;
    constexpr double kLtf = 1.0;
    constexpr double kD = 0.1;
    constexpr double kSep = 5.0; // Å along z
    const double ke = units::UnitSystem::lj().coulomb_constant();
    const double a0 = ke * kEta * std::sqrt(2.0 / 3.14159265358979323846);
    const double a01 = ke * std::erf(kEta / std::sqrt(2.0) * kSep) / kSep;
    const double h = 4.0 * 3.14159265358979323846 * ke * kLtf * kLtf * kD;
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
    conp.xy_image_range = 0;
    conp.l_tf = kLtf;
    conp.site_density = kD;
    run_once(conp, f);
    EXPECT_NEAR(conp.total_charge(1), q1_analytic, 1e-10);
    EXPECT_NEAR(conp.total_charge(0), -q1_analytic, 1e-10);
}

TEST(ConstPotBO, LaunchUniformSiteVolumeMatchesSiteDensity) {
    auto fd = plate_toy();
    auto dens = tf_conp();
    dens.site_density = kSiteDensity;
    run_once(dens, fd);

    auto fv = plate_toy();
    auto vol = tf_conp();
    vol.site_volume.assign(6, 1.0 / kSiteDensity); // v_i = 1/d on every row
    run_once(vol, fv);

    ASSERT_EQ(dens.charges().size(), vol.charges().size());
    for (std::size_t i = 0; i < dens.charges().size(); ++i)
        EXPECT_NEAR(vol.charges()[i], dens.charges()[i], 1e-12);
}

TEST(ConstPotBO, LaunchIgnoresSiteVolumeOfNonElectrodeRows) {
    // Zero volume on electrolyte rows (types 3) must not throw or change Q.
    auto fa = plate_toy();
    auto a = tf_conp();
    a.site_volume.assign(6, 1.0 / kSiteDensity);
    run_once(a, fa);

    auto fb = plate_toy();
    auto b = tf_conp();
    b.site_volume.assign(6, 1.0 / kSiteDensity);
    b.site_volume[4] = 0.0;
    b.site_volume[5] = 0.0;
    run_once(b, fb);

    for (std::size_t i = 0; i < a.charges().size(); ++i)
        EXPECT_NEAR(b.charges()[i], a.charges()[i], 1e-14);
}

TEST(ConstPotBO, CapacitanceDecreasesWithSmallerSiteVolume) {
    auto f1 = plate_toy();
    auto bulk = tf_conp();
    bulk.site_volume.assign(6, 1.0 / kSiteDensity);
    run_once(bulk, f1);

    auto f2 = plate_toy();
    auto dense = tf_conp();
    dense.site_volume.assign(
        6, 0.5 / kSiteDensity); // halved volume -> harder diagonal
    run_once(dense, f2);

    EXPECT_LT(dense.capacitance(), bulk.capacitance());
    EXPECT_GT(dense.capacitance(), 0.0);
}

// ── launch(): constant charge ─────────────────────────────────────────────

TEST(ConstPotBO, LaunchHoldsConstChargeGroupTotalsAtTargets) {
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

TEST(ConstPotBO, LaunchSolvesAnalyticTwoSiteConstChargePotential) {
    // Vacuum, one atom per electrode: ψ = A Q with
    // A_ii = k η √(2/π), A_01 = k erf(η/√2 · r)/r (equal η product width).
    constexpr double kEta = 2.0;
    constexpr double kSep = 5.0;
    constexpr double kQ = 0.25;
    const double ke = units::UnitSystem::lj().coulomb_constant();
    const double a_self = ke * kEta * std::sqrt(2.0 / 3.14159265358979323846);
    const double a01 = ke * std::erf(kEta / std::sqrt(2.0) * kSep) / kSep;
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

TEST(ConstPotBO, LaunchConstChargePotentialIsLinearInCharge) {
    // No electrolyte ⇒ ΔΨ(Q) = Q/C exactly linear in Q.
    auto f1 = two_site_vacuum(5.0);
    cpu::md::ConstPotBO c1(2.0);
    c1.add_electrode_charge(1, -0.1).add_electrode_charge(2, 0.1);
    run_once(c1, f1);
    auto f2 = two_site_vacuum(5.0);
    cpu::md::ConstPotBO c2(2.0);
    c2.add_electrode_charge(1, -0.2).add_electrode_charge(2, 0.2);
    run_once(c2, f2);
    EXPECT_NEAR(c2.delta_psi(), 2.0 * c1.delta_psi(), 1e-12);
    EXPECT_GT(c1.delta_psi(), 0.0);
}

TEST(ConstPotBO, LaunchConstChargeReproducesConstPotentialDistribution) {
    // conp at ΔΨ = 1 V (neutrality on) → totals Q_e*; conq fed Q_e* must
    // reproduce the SAME per-site distribution and ΔΨ = 1 V (linear-algebra
    // duality of the constrained BO solve).
    auto fp = multi_site_plates();
    cpu::md::ConstPotBO conp(2.0);
    conp.add_electrode(1, 0.0);
    conp.add_electrode(2, 1.0);
    conp.electroneutrality = true;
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
        EXPECT_NEAR(static_cast<double>(fq.span(kAtom_charge)[i]),
                    static_cast<double>(fp.span(kAtom_charge)[i]), 1e-8)
            << "site " << i;
    EXPECT_NEAR(conq.delta_psi(), 1.0, 1e-8);
}

TEST(ConstPotBO,
     LaunchDistributesConstChargeNonuniformlyForAsymmetricElectrolyte) {
    auto f = multi_site_plates();
    cpu::md::ConstPotBO conq(2.0);
    conq.add_electrode_charge(1, -0.3);
    conq.add_electrode_charge(2, 0.3);
    run_once(conq, f);
    // Off-center electrolyte ⇒ per-site charges on a plate differ.
    double qmin = 1e300, qmax = -1e300;
    for (int i = 0; i < 4; ++i) {
        const double qi = static_cast<double>(f.span(kAtom_charge)[i]);
        qmin = std::min(qmin, qi);
        qmax = std::max(qmax, qi);
    }
    EXPECT_GT(qmax - qmin, 1e-4);
    EXPECT_NEAR(conq.total_charge(0), -0.3, 1e-12);
}

TEST(ConstPotBO, LaunchConstChargeCgMatchesDense) {
    auto fd = multi_site_plates();
    cpu::md::ConstPotBO dense(2.0);
    dense.add_electrode_charge(1, -0.3).add_electrode_charge(2, 0.3);
    run_once(dense, fd);

    auto fc = multi_site_plates();
    cpu::md::ConstPotBO cg(2.0);
    cg.add_electrode_charge(1, -0.3).add_electrode_charge(2, 0.3);
    cg.use_cg = true;
    cg.cg_tol = 1e-12;
    run_once(cg, fc);

    for (int i = 0; i < 8; ++i)
        EXPECT_NEAR(static_cast<double>(fc.span(kAtom_charge)[i]),
                    static_cast<double>(fd.span(kAtom_charge)[i]), 1e-8);
    EXPECT_NEAR(cg.delta_psi(), dense.delta_psi(), 1e-8);
    EXPECT_NEAR(cg.total_charge(1), 0.3, 1e-10);
}

TEST(ConstPotBO, LaunchSolvesMixedConstPotentialAndConstChargeGroups) {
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

TEST(ConstPotBO, LaunchIsStationaryOnRepeatedConstChargeSolve) {
    // Static geometry + static electrolyte: a second launch must reproduce
    // the same charges and solved potentials (base Ψ reset each launch).
    auto f = multi_site_plates();
    cpu::md::ConstPotBO conq(2.0);
    conq.add_electrode_charge(1, -0.3).add_electrode_charge(2, 0.3);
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

TEST(ConstPotBO, LaunchConstPotentialCgMatchesDense) {
    auto f_dense = madelung_primary();
    auto f_cg = madelung_primary();

    cpu::md::ConstPotBO dense(2.0);
    dense.add_electrode(1, 0.0).add_electrode(2, 1.0);
    dense.electroneutrality = true;
    dense.xy_image_range = 0;
    dense.use_cg = false;
    run_once(dense, f_dense);

    cpu::md::ConstPotBO cg(2.0);
    cg.add_electrode(1, 0.0).add_electrode(2, 1.0);
    cg.electroneutrality = true;
    cg.xy_image_range = 0;
    cg.use_cg = true;
    cg.cg_tol = 1e-12;
    cg.predictor_order = 0;
    run_once(cg, f_cg);

    EXPECT_NEAR(cg.total_charge(0), dense.total_charge(0), 1e-8);
    EXPECT_NEAR(cg.total_charge(1), dense.total_charge(1), 1e-8);
    EXPECT_LE(cg.neutrality_residual(), 1e-8);
    EXPECT_GT(cg.last_iters(), 0);
}

// Prescribed ion moves (no integrator) over 16 launches: cold CG restarts
// from 0, ASPC K=2 warm-starts from the 4th launch on and needs fewer
// iterations on average.
TEST(ConstPotBO, LaunchWarmStartReducesCgIterations) {
    auto make = []() {
        cpu::md::ConstPotBO c(2.0);
        c.add_electrode(1, 0.0);
        c.add_electrode(2, 1.0);
        c.electroneutrality = true;
        c.xy_image_range = 0;
        c.use_cg = true;
        c.cg_tol = 1e-10;
        c.max_cg_iters = 500;
        return c;
    };

    auto cold = make();
    cold.predictor_order = 0;
    auto warm = make();
    warm.predictor_order = 2;

    auto f_cold = multi_site_walls(3);
    auto f_warm = multi_site_walls(3);
    cpu::Context ctx;
    cold.build({ctx, f_cold});
    warm.build({ctx, f_warm});

    // Ion local rows: last 4 atoms
    const int n = f_cold.nlocal();
    const int ion0 = n - 4;

    long sum_cold = 0, sum_warm = 0;
    int n_post = 0;
    constexpr int n_steps = 16;
    for (int s = 0; s < n_steps; ++s) {
        const double dz = 0.03 * (s + 1);
        for (auto* f : {&f_cold, &f_warm}) {
            for (int k = 0; k < 4; ++k) {
                const double z0 = (k % 2 == 0) ? 8.0 : 12.0;
                const double sign = (k % 2 == 0) ? 1.0 : -0.5;
                f->span(kAtom_z)[ion0 + k] = z0 + sign * dz;
            }
        }
        cold.launch({ctx, f_cold, 0, s});
        warm.launch({ctx, f_warm, 0, s});
        if (s >= 3) {
            sum_cold += cold.last_iters();
            sum_warm += warm.last_iters();
            ++n_post;
            EXPECT_TRUE(warm.last_used_predictor());
        }
    }
    ASSERT_GT(n_post, 0);
    const double mean_cold = static_cast<double>(sum_cold) / n_post;
    const double mean_warm = static_cast<double>(sum_warm) / n_post;
    EXPECT_LT(mean_warm, mean_cold)
        << "mean_warm=" << mean_warm << " mean_cold=" << mean_cold;
    EXPECT_LE(warm.neutrality_residual(), 1e-8);
}

// ── launch(): finite field ────────────────────────────────────────────────

TEST(ConstPotBO, LaunchAddsFiniteFieldToVacuumSiteRhs) {
    constexpr double eta = 2.0;
    constexpr double z = 10.0; // Å
    constexpr double Psi = 0.0;
    const double Aii = A_self(eta);
    double q[2] = {0.0, 0.0};
    int k = 0;
    for (const double Ez : {0.1, -0.1}) {          // V/Å
        const double Q_pin = (Psi + Ez * z) / Aii; // AQ = Ψ + E·r

        auto f = vacuum_site(z);
        cpu::md::ConstPotBO conp(eta);
        conp.add_electrode(1, Psi);
        conp.Ez = Ez;
        conp.electroneutrality = false;
        run_once(conp, f);

        EXPECT_NEAR(conp.total_charge(0), Q_pin, 1e-12) << "Ez " << Ez;
        EXPECT_NEAR(static_cast<double>(f.span(kAtom_charge)[0]), Q_pin, 1e-12)
            << "Ez " << Ez;
        q[k++] = conp.total_charge(0);
    }
    // Reversing the field reverses the charge.
    EXPECT_NEAR(q[0], -q[1], 1e-12);
}

TEST(ConstPotBO, LaunchLeavesVacuumSiteUnchargedWithoutField) {
    auto f = vacuum_site(10.0);
    cpu::md::ConstPotBO conp(2.0);
    conp.add_electrode(1, 0.0);
    conp.electroneutrality = false;
    // Ex=Ey=Ez default 0
    run_once(conp, f);
    EXPECT_NEAR(conp.total_charge(0), 0.0, 1e-14);
}

TEST(ConstPotBO, LaunchSubtractsElectrolytePotentialFromFiniteFieldRhs) {
    // Electrode at z=10, ion q=+1 at z=15; vacuum formula plus Gaussian b.
    constexpr double eta = 2.0;
    constexpr double Ez = 0.1;
    constexpr double z_e = 10.0;
    constexpr double z_i = 15.0;
    constexpr double q_i = 1.0;
    const double r = std::abs(z_e - z_i);
    const double b = units::UnitSystem::lj().coulomb_constant() * q_i
                     * std::erf(eta * r) / r;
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
    conp.Ez = Ez;
    conp.electroneutrality = false;
    run_once(conp, f);
    EXPECT_NEAR(conp.total_charge(0), Q_pin, 1e-10);
    // Electrolyte charge must not be overwritten.
    EXPECT_DOUBLE_EQ(static_cast<double>(f.span(kAtom_charge)[1]), q_i);
}

// ── initialize_forces(): charge history ───────────────────────────────────

TEST(ConstPotBO, InitializeForcesDoesNotPredictOrRecordChargeHistory) {
    expect_flagged_replay_keeps_charge_history(
        &cpu::ExecServices::initializing_forces);
}

TEST(ConstPotBO,
     InitializeForcesDoesNotPredictOrRecordChargeHistoryInTrialEvaluation) {
    expect_flagged_replay_keeps_charge_history(
        &cpu::ExecServices::trial_evaluation);
}

TEST(ConstPotBO, BuildRejectsAmbiguousOrUnmatchedTypes) {
    auto f = vacuum_pair();
    cpu::Context ctx;
    atv_test::check_electrode_types<cpu::md::ConstPotBO, std::runtime_error>(
        cpu::BuildContext{ctx, f});
}

TEST(ConstPotBO, BuildRejectsSingularOrNonfiniteElastance) {
    cpu::Context ctx;
    for (double r : {0.0, 1e-9, std::numeric_limits<double>::quiet_NaN()}) {
        auto f = two_site_vacuum(r);
        cpu::md::ConstPotBO bo(1.0);
        bo.add_electrode(1, 0.0).add_electrode(2, 1.0);
        EXPECT_THROW(bo.build({ctx, f}), std::runtime_error);
    }
}

TEST(ConstPotBO, LaunchRejectsNonfiniteSolutionBeforePublication) {
    auto f = single_site_plus_ion();
    f.span(kAtom_charge)[1] = std::numeric_limits<double>::infinity();
    cpu::md::ConstPotBO bo(1.0);
    bo.add_electrode(1, 0.0);
    EXPECT_THROW(run_once(bo, f), std::runtime_error);
    EXPECT_EQ(f.span(kAtom_charge)[0], 0.0);
}

TEST(ConstPotBO, LaunchGlobalTargetTracksIonChargeAcrossSolves) {
    auto f = single_site_plus_ion();
    cpu::Context ctx;
    cpu::md::ConstPotBO bo(1.0);
    bo.add_electrode(1, 0.0);
    bo.electroneutrality = bo.global_electroneutrality = true;
    bo.build({ctx, f});
    for (double q : {0.5, -0.25}) {
        f.span(kAtom_charge)[1] = q;
        bo.launch({ctx, f, 0, 0});
        EXPECT_DOUBLE_EQ(bo.neutrality_target(), -q);
        EXPECT_NEAR(bo.total_charge(0), -q, 1e-12);
        EXPECT_NEAR(bo.neutrality_residual(), std::abs(q), 1e-12);
        EXPECT_GT(bo.solve_residual(), 0.0);
    }
}

TEST(ConstPotBO, LaunchIncludesExplicitImagesInPointIonField) {
    auto f = single_site_plus_ion();
    cpu::md::ConstPotBO bo(3.0);
    bo.add_electrode_charge(1, 1.0);
    bo.xy_image_range = 1;
    bo.write_electrode_forces = true;
    run_once(bo, f);
    // eta*r >= 9, so the Gaussian correction is below 1e-33.
    // One central cell, four side neighbours and four corners.
    const double field =
        1.5 * (1.0 / 27 + 4 / std::pow(909., 1.5) + 4 / std::pow(1809., 1.5));
    EXPECT_NEAR(f.span(kAtom_fz)[0], field, 1e-12);
}

TEST(ConstPotBO, LaunchUsesFiniteOverlapLimitForDistinctWidths) {
    auto f = two_site_vacuum(0);
    cpu::md::ConstPotBO bo(2.0);
    bo.add_electrode(1, 0.0, 1.0).add_electrode_charge(2, 0.25);
    run_once(bo, f);
    EXPECT_NEAR(bo.total_charge(0), -0.25 * std::sqrt(8.0 / 5.0), 1e-12);
}

TEST(ConstPotBO, LaunchRefactorsAfterElectrodeMotionWhenRequested) {
    for (bool prescribed : {false, true}) {
        auto f = vacuum_pair();
        cpu::Context ctx;
        cpu::md::ConstPotBO bo(1);
        bo.add_electrode(1, 1);
        if (prescribed)
            bo.add_electrode_charge(2, -0.25);
        else
            bo.add_electrode(2, -1);
        bo.rebuild_matrix_every_step = true;
        bo.predictor_order = 2;
        bo.build({ctx, f});
        for (int step = 0; step < 12; ++step) {
            bo.use_cg = step > 0 && step < 11;
            if (step == 6)
                bo.predictor_order = 1;
            const double r = 4 - 0.125 * step;
            if (step == 1) {
                const TagInt order[] = {2, 1};
                ASSERT_TRUE(f.restore_import_order(order, 2));
            }
            f.span(kAtom_z)[step == 0 ? 1 : 0] = 18 + r;
            const auto before = allocations;
            bo.launch({ctx, f, step, 0});
            const auto count = allocations - before;
            EXPECT_EQ(count, 0u);
            EXPECT_EQ(bo.last_used_predictor(),
                      step >= 3 && step < 11 && step != 6 && step != 7);
            const double c = std::erf(r / std::sqrt(2.)) / r;
            const double q = prescribed ? (1 + c * .25) / kSqrt2OverPi
                                        : 1 / (kSqrt2OverPi - c);
            EXPECT_NEAR(bo.total_charge(0), q, 1e-12);
            EXPECT_NEAR(f.span(kAtom_charge)[step == 0 ? 0 : 1], q, 1e-12);
        }
    }
}

TEST(ConstPotBO, LaunchInvalidatesCachedProjectionWhenControlsChange) {
    auto f = single_site_plus_ion();
    cpu::Context ctx;
    cpu::md::ConstPotBO bo(1.0);
    bo.add_electrode(1, 0.5);
    bo.build({ctx, f});
    EXPECT_DOUBLE_EQ(bo.electrode_potential(0), 0.5);
    bo.use_cg = true;
    bo.electroneutrality = false;
    bo.launch({ctx, f, 0, 0});
    EXPECT_GT(bo.total_charge(0), 0.0);
    bo.use_cg = false;
    bo.electroneutrality = true;
    bo.launch({ctx, f, 1, 0});
    EXPECT_NEAR(bo.total_charge(0), 0.0, 1e-12);
}

TEST(ConstPotBO, BuildRejectsPartialForceOptionInSlab) {
    auto f = two_site_vacuum(4);
    cpu::Context ctx;
    cpu::md::ConstPotBO bo(1, .4, 9, 1e-16);
    bo.add_electrode(1, 0).add_electrode(2, 1);
    bo.write_electrode_forces = true;
    EXPECT_THROW(bo.build({ctx, f}), std::invalid_argument);
}
TEST(ConstPotBO, LaunchRefreshesNeutralSlabAfterSiteMotion) {
    auto f = two_site_vacuum(4);
    f.box = cpu::Box::orthorhombic(6, 7, 20);
    cpu::Context ctx;
    cpu::md::ConstPotBO bo(1, .4, 9, 1e-16);
    bo.add_electrode(1, 0).add_electrode(2, 1);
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
