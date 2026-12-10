/// @file tests/cpu/longrange/test_pme.cpp
/// @brief Unit tests of smooth Particle-Mesh Ewald `cpu::KSpacePME`
///        (cpu/longrange/pme.h), evaluated with its real-space half
///        `CoulLong` on small boxes: energy against the Madelung constant
///        and direct Ewald, F = −∇E, the reciprocal virial, the lifecycle of
///        the FFT plans and mesh, and launch-context requests. Built only
///        with ATV_BUILD_KSPACE (FFTW3).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/component/long_range_protocol.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/longrange/ewald.h"
#include "atomiverse/cpu/longrange/pme.h"
#include "atomiverse/cpu/potentials/coul_long.h"

#include "cpu/longrange/kspace_test_helpers.h"
#include "cpu/longrange/periodic_rocksalt.h"

using namespace ATV;
using ATV::test::electrostatic_energy;
using ATV::test::make_rocksalt;
using ATV::test::PeriodicRockSalt;
using ATV::test::zero_force_energy_stress;

namespace lr_test = atv_test::longrange;

namespace {

// Reciprocal-only PME: isolates self + recip + net from the real-space half.
// Returns energy; leaves system virial in f.meta.get(kStress).
double pme_reciprocal(cpu::Frame& f, double alpha, double spacing = 0.5,
                      int order = 6) {
    zero_force_energy_stress(f);
    cpu::Context ctx;
    cpu::KSpacePME pme(alpha, spacing, order);
    pme.build({ctx, f});
    pme.launch({ctx, f, 0, 0});
    pme.destroy({ctx, f});
    return f.meta.get(ATV::kEnergy);
}

// Affine uniaxial strain along axis a: L_a and r_a scale by (1+eps).
// Fractional coordinates stay fixed → ∂E/∂ε_a = virial_aa.
void apply_uniaxial_strain(cpu::Frame& f, int axis, double eps) {
    const double s = 1.0 + eps;
    auto x = f.span(ATV::kAtom_x);
    auto y = f.span(ATV::kAtom_y);
    auto z = f.span(ATV::kAtom_z);
    for (int i = 0; i < f.nlocal(); ++i) {
        if (axis == 0)
            x[i] *= s;
        else if (axis == 1)
            y[i] *= s;
        else
            z[i] *= s;
    }
    double sx = 1.0, sy = 1.0, sz = 1.0;
    if (axis == 0)
        sx = s;
    else if (axis == 1)
        sy = s;
    else
        sz = s;
    f.box.scale_diagonal(sx, sy, sz);
}

} // namespace

// ── launch: energy, forces, requests ─────────────────────────────────────

/// Rock-salt NaCl at moderate α (the grid resolves k-space): the total
/// energy matches the Madelung constant and the direct Ewald sum.
TEST(KSpacePME, LaunchMatchesNaClMadelungAndEwaldEnergy) {
    const double d = 2.82;
    const int n = 4;
    const double cutoff = 1.9 * d;
    PeriodicRockSalt rs(d, n, cutoff);

    const double alpha = 3.5 / cutoff;
    const double e_pme = electrostatic_energy(
        rs.frame, rs.context, alpha, cutoff, cpu::KSpacePME(alpha, 0.5, 6));

    const double e_expected = lr_test::nacl_madelung_energy(d, n);
    EXPECT_NEAR(e_pme / e_expected, 1.0, 5e-4)
        << "E=" << e_pme << " expected=" << e_expected;

    const double e_ewald = electrostatic_energy(
        rs.frame, rs.context, alpha, cutoff, cpu::KSpaceEwald(alpha, 1e-8));
    EXPECT_NEAR(e_pme / e_ewald, 1.0, 5e-4)
        << "ewald=" << e_ewald << " pme=" << e_pme;
}

TEST(KSpacePME, LaunchForcesMatchFiniteDifferenceEnergy) {
    lr_test::expect_forces_match_finite_difference(
        [] { return cpu::KSpacePME(0.45, 0.7, 6); }, 2e-3);
}

TEST(KSpacePME, LaunchHonoursForceAndStressRequestsIndependently) {
    lr_test::expect_force_and_stress_requests_independent(
        cpu::KSpacePME{0.5, 0.7, 6});
}

#ifdef _OPENMP
TEST(KSpacePME, LaunchIsBitReproduciblePerThreadCount) {
    lr_test::expect_launch_bit_reproducible_per_thread_count(
        [] { return cpu::KSpacePME(0.35, /*spacing=*/0.47, /*order=*/5); });
}
#endif

// ── launch: reciprocal virial ────────────────────────────────────────────

TEST(KSpacePME, LaunchVirialTraceIsNegativeAffineEnergyDerivative) {
    lr_test::expect_virial_trace_is_negative_affine_energy_derivative(
        [](double s) { return cpu::KSpacePME{0.5, 0.7 * s, 6}; });
}

TEST(KSpacePME, LaunchStressMatchesEwaldOnRockSalt) {
    const double d = 2.82;
    const int n = 4;
    const double cutoff = 1.9 * d;
    const double alpha = 3.5 / cutoff;
    PeriodicRockSalt pme_rs(d, n, cutoff);
    PeriodicRockSalt ew_rs(d, n, cutoff);

    // Full electrostatics (real + reciprocal) so the comparison is what NPT
    // would actually see: pair virial + reciprocal virial.
    electrostatic_energy(pme_rs.frame, pme_rs.context, alpha, cutoff,
                         cpu::KSpacePME(alpha, 0.5, 6));
    electrostatic_energy(ew_rs.frame, ew_rs.context, alpha, cutoff,
                         cpu::KSpaceEwald(alpha, 1e-8));

    for (int s = 0; s < 6; ++s) {
        const double p = pme_rs.frame.meta.get(ATV::kStress)[s];
        const double e = ew_rs.frame.meta.get(ATV::kStress)[s];
        // Rock-salt: diagonal ~ equal magnitude, off-diagonal ~ 0. Grid
        // discretization dominates; 1% relative on the large diagonal, and
        // an absolute floor for the near-zero shear components.
        const double scale = std::max(1.0, std::fabs(e));
        EXPECT_NEAR(p, e, 5e-3 * scale)
            << "Voigt component " << s << " pme=" << p << " ewald=" << e;
    }
}

TEST(KSpacePME, LaunchStressMatchesFiniteStrainEnergyDerivative) {
    // Reciprocal-only: self is volume-independent and the cell is neutral.
    // Affine uniaxial strain at fixed fractional coordinates gives the
    // force-virial convention used by CoulLong / barostats:
    //   V_αα = −∂E/∂ε_α
    // (cohesive Madelung: expand → energy rises, ∂E/∂ε > 0, virial < 0).
    const double d = 2.82;
    auto frame0 = make_rocksalt(d, /*n=*/4);
    const double alpha = 3.5 / (1.9 * d);

    pme_reciprocal(frame0, alpha, 0.5, 6);
    double vir[3] = {frame0.meta.get(ATV::kStress)[0],
                     frame0.meta.get(ATV::kStress)[1],
                     frame0.meta.get(ATV::kStress)[2]};

    // Off-diagonal reciprocal virial vanishes by cubic symmetry.
    for (int s = 3; s < 6; ++s)
        EXPECT_NEAR(frame0.meta.get(ATV::kStress)[s], 0.0, 1e-4)
            << "Voigt shear " << s;

    const double h = 1e-5;
    for (int axis = 0; axis < 3; ++axis) {
        auto fp = make_rocksalt(d, 4);
        auto fm = make_rocksalt(d, 4);
        apply_uniaxial_strain(fp, axis, +h);
        apply_uniaxial_strain(fm, axis, -h);
        const double ep = pme_reciprocal(fp, alpha, 0.5, 6);
        const double em = pme_reciprocal(fm, alpha, 0.5, 6);
        const double dE_deps = (ep - em) / (2.0 * h);
        const double fd_virial = -dE_deps;
        // Grid+spline discretization + finite-h truncation; 1% of |virial|.
        const double tol = 1e-2 * std::max(1.0, std::fabs(vir[axis]));
        EXPECT_NEAR(vir[axis], fd_virial, tol)
            << "axis " << axis << " virial=" << vir[axis]
            << " -dE/dε=" << fd_virial;
    }
}

TEST(KSpacePME, LaunchAfterCellScaleMatchesFreshBuild) {
    // ac-003: cell refresh must recompute energy/force/stress to match a
    // freshly built component at the new cell (no stale influence data).
    const double d = 2.82;
    auto frame = make_rocksalt(d, /*n=*/4);
    const double alpha = 3.5 / (1.9 * d);
    cpu::Context ctx;
    cpu::KSpacePME pme(alpha, 0.5, 6);
    pme.build({ctx, frame});

    auto eval = [&](cpu::Frame& f) {
        zero_force_energy_stress(f);
        pme.launch({ctx, f, 0, 0});
        return f.meta.get(ATV::kEnergy);
    };

    // Reference at original cell via the persistent component.
    const double e0 = eval(frame);
    double s0[6];
    for (int s = 0; s < 6; ++s)
        s0[s] = frame.meta.get(ATV::kStress)[s];

    // Uniform scale that keeps the FFT shape (same grid dimensions).
    frame.box.scale_isotropic(0.99);
    for (int i = 0; i < frame.nlocal(); ++i) {
        frame.span(ATV::kAtom_x)[i] *= 0.99;
        frame.span(ATV::kAtom_y)[i] *= 0.99;
        frame.span(ATV::kAtom_z)[i] *= 0.99;
    }
    const double e_reused = eval(frame);
    double s_reused[6];
    for (int s = 0; s < 6; ++s)
        s_reused[s] = frame.meta.get(ATV::kStress)[s];

    // Fresh component at the scaled cell.
    auto fresh = make_rocksalt(d, 4);
    fresh.box.scale_isotropic(0.99);
    for (int i = 0; i < fresh.nlocal(); ++i) {
        fresh.span(ATV::kAtom_x)[i] *= 0.99;
        fresh.span(ATV::kAtom_y)[i] *= 0.99;
        fresh.span(ATV::kAtom_z)[i] *= 0.99;
    }
    const double e_fresh = pme_reciprocal(fresh, alpha, 0.5, 6);

    EXPECT_NE(e_reused, e0); // cell change must move the energy
    EXPECT_NEAR(e_reused, e_fresh, 1e-10 * std::max(1.0, std::fabs(e_fresh)));
    for (int s = 0; s < 6; ++s) {
        EXPECT_NEAR(s_reused[s], fresh.meta.get(ATV::kStress)[s],
                    1e-10 * std::max(1.0, std::fabs(s_reused[s])))
            << "Voigt " << s;
        // And stress itself must have changed under the scale.
        if (s < 3)
            EXPECT_NE(s_reused[s], s0[s]);
    }
    EXPECT_EQ(pme.lifecycle_stats().cell_refreshes, 1u);
    pme.destroy({ctx, frame});
}

// ── build / launch / destroy lifecycle ───────────────────────────────────

TEST(KSpacePME, BuildRecordsOneBuildAndAllocatesMesh) {
    cpu::Frame frame(0);
    frame.box = cpu::Box::cubic(8.0);
    cpu::Context ctx;
    cpu::KSpacePME pme(0.4, 1.0, 6);

    pme.build({ctx, frame});
    EXPECT_EQ(pme.lifecycle_stats().builds, 1u);
    EXPECT_EQ(pme.lifecycle_stats().cell_refreshes, 0u);
    EXPECT_EQ(pme.lifecycle_stats().capacity_rebuilds, 0u);
    EXPECT_GT(pme.memory_bytes(), 0u);
    pme.destroy({ctx, frame});
}

/// An unchanged Box revision is a no-op; a cell change that keeps the FFT
/// shape is a cell refresh; a larger cell crosses the mesh capacity and
/// replans once.
TEST(KSpacePME, LaunchSeparatesCellRefreshFromCapacityRebuild) {
    cpu::Frame frame(0);
    frame.box = cpu::Box::cubic(8.0);
    cpu::Context ctx;
    cpu::LaunchContext launch_ctx{ctx, frame, 0, 0};
    cpu::KSpacePME pme(0.4, 1.0, 6);
    pme.build({ctx, frame});

    pme.launch(launch_ctx);
    EXPECT_EQ(pme.lifecycle_stats().cell_refreshes, 0u);
    EXPECT_EQ(pme.lifecycle_stats().capacity_rebuilds, 0u);

    // 8.0 -> 7.92 Angstrom retains the same 8^3 FFT shape.
    frame.box.scale_isotropic(0.99);
    pme.launch(launch_ctx);
    EXPECT_EQ(pme.lifecycle_stats().cell_refreshes, 1u);
    EXPECT_EQ(pme.lifecycle_stats().capacity_rebuilds, 0u);

    frame.box.scale_isotropic(2.0);
    pme.launch(launch_ctx);
    EXPECT_EQ(pme.lifecycle_stats().cell_refreshes, 1u);
    EXPECT_EQ(pme.lifecycle_stats().capacity_rebuilds, 1u);

    pme.destroy({ctx, frame});
}

// ac-008: after warmup, same-shape cell refresh is replan-free and does not
// grow KSpace-owned storage. Capacity rebuild is a separate, counted event.
TEST(KSpacePME, LaunchKeepsMemoryOnStableGridRefresh) {
    cpu::Frame frame(8);
    // Nonzero charges so the hot path is real (not a zero-charge no-op).
    for (int i = 0; i < 8; ++i) {
        frame.span(ATV::kAtom_x)[i] = 0.5 * (i % 2);
        frame.span(ATV::kAtom_y)[i] = 0.5 * ((i / 2) % 2);
        frame.span(ATV::kAtom_z)[i] = 0.5 * (i / 4);
        frame.span(ATV::kAtom_charge)[i] = (i % 2 == 0) ? 1.0 : -1.0;
        frame.span(ATV::kAtom_mass)[i] = 1.0;
        frame.span(ATV::kAtom_type)[i] = 0;
        frame.span(ATV::kAtom_tag)[i] = i + 1;
    }
    frame.box = cpu::Box::cubic(10.0);
    cpu::Context ctx;
    cpu::KSpacePME pme(/*alpha=*/0.4, /*grid_spacing=*/1.0, /*order=*/6);
    pme.build({ctx, frame});
    // Warmup launches (steady storage).
    for (int i = 0; i < 3; ++i)
        pme.launch({ctx, frame, 0, 0});

    const auto after_warm = pme.lifecycle_stats();
    const auto bytes_warm = pme.memory_bytes();
    EXPECT_EQ(after_warm.builds, 1u);
    EXPECT_EQ(after_warm.capacity_rebuilds, 0u);
    EXPECT_GT(bytes_warm, 0u);

    // Same FFT shape: 10 → 9.9 Å keeps mesh; only cell_refresh.
    frame.box.scale_isotropic(0.99);
    for (int i = 0; i < frame.nlocal(); ++i) {
        frame.span(ATV::kAtom_x)[i] *= 0.99;
        frame.span(ATV::kAtom_y)[i] *= 0.99;
        frame.span(ATV::kAtom_z)[i] *= 0.99;
    }
    for (int i = 0; i < 5; ++i)
        pme.launch({ctx, frame, 0, 0});

    const auto after_refresh = pme.lifecycle_stats();
    EXPECT_EQ(after_refresh.builds, 1u);
    EXPECT_EQ(after_refresh.capacity_rebuilds, 0u);
    EXPECT_GE(after_refresh.cell_refreshes, 1u);
    EXPECT_EQ(pme.memory_bytes(), bytes_warm)
        << "stable-grid refresh must not grow KSpace storage";

    // Intentional mesh crossing: capacity_rebuild increments; plans recreated.
    frame.box.scale_isotropic(2.0);
    pme.launch({ctx, frame, 0, 0});
    EXPECT_EQ(pme.lifecycle_stats().capacity_rebuilds, 1u);
    EXPECT_GE(pme.memory_bytes(), bytes_warm);

    pme.destroy({ctx, frame});
}

TEST(KSpacePME, LaunchRefreshesCellForOtherFrameWithEqualBoxRevision) {
    cpu::Frame first(0);
    cpu::Frame second(0);
    first.box = cpu::Box::cubic(8.0);
    second.box = cpu::Box::cubic(8.0);
    ASSERT_EQ(first.box.revision(), second.box.revision());
    ASSERT_NE(&first.box, &second.box);

    cpu::Context ctx;
    cpu::KSpacePME pme(0.4, 1.0, 6);
    pme.build({ctx, first});
    pme.launch({ctx, second, 0, 0});
    EXPECT_EQ(pme.lifecycle_stats().cell_refreshes, 1u);
    EXPECT_EQ(pme.lifecycle_stats().capacity_rebuilds, 0u);
    pme.destroy({ctx, second});
}

/// Also after a cell refresh and a capacity rebuild replanned the mesh.
TEST(KSpacePME, DestroyReleasesAllMemory) {
    cpu::Frame frame(0);
    frame.box = cpu::Box::cubic(8.0);
    cpu::Context ctx;
    cpu::LaunchContext launch_ctx{ctx, frame, 0, 0};
    cpu::KSpacePME pme(0.4, 1.0, 6);
    pme.build({ctx, frame});
    pme.launch(launch_ctx);
    frame.box.scale_isotropic(0.99);
    pme.launch(launch_ctx);
    frame.box.scale_isotropic(2.0);
    pme.launch(launch_ctx);
    pme.destroy({ctx, frame});
    EXPECT_EQ(pme.memory_bytes(), 0u);
}

TEST(KSpacePME, MoveConstructorTransfersBuiltPlansToOneOwner) {
    cpu::Frame frame(0);
    frame.box = cpu::Box::cubic(8.0);
    cpu::Context ctx;
    cpu::KSpacePME source(0.4, 1.0, 6);
    source.build({ctx, frame});
    const auto bytes = source.memory_bytes();

    cpu::KSpacePME destination(std::move(source));
    EXPECT_EQ(destination.memory_bytes(), bytes);
    destination.launch({ctx, frame, 0, 0});
    destination.destroy({ctx, frame});
    EXPECT_EQ(destination.memory_bytes(), 0u);
}

/// The reciprocal half of the long-range pair, at its own alpha: what the
/// driver's long-range contract check pairs with CoulLong (a mismatch with
/// CoulLong's alpha is refused there).
TEST(KSpacePME, AsLongRangeParticipantDeclaresReciprocalRoleAndAlpha) {
    cpu::KSpacePME pme(0.4, 1.0, 6);
    const auto* lr = pme.as_long_range_participant();
    ASSERT_NE(lr, nullptr);
    EXPECT_EQ(lr->long_range_contract().role,
              cpu::LongRangeRole::ReciprocalSpace);
    EXPECT_DOUBLE_EQ(lr->long_range_contract().alpha, 0.4);
}
