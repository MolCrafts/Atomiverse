/// @file tests/cpu/longrange/test_pppm.cpp
/// @brief Unit tests of Hockney–Eastwood PPPM (cpu/longrange/pppm.h):
///        `cpu::KSpacePPPM`, evaluated with its real-space half `CoulLong`
///        on small boxes, and the pure mesh-arm selector
///        `pppm_select_mesh_arm` (no MPI, no FFT, no env). Built only with
///        ATV_BUILD_KSPACE.
///
/// The energy, forces and virial of one launch equal a literal LAMMPS
/// make_rho / fieldforce_ik reference (tests/core/pppm_lammps_reference.h)
/// for odd and even orders and meshes: the centred charge-assignment stencil.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/longrange_math.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/pppm_ik.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/component/long_range_protocol.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/longrange/ewald.h"
#include "atomiverse/cpu/longrange/pme.h"
#include "atomiverse/cpu/longrange/pppm.h"
#include "atomiverse/cpu/potentials/coul_long.h"
#include "atomiverse/cpu/potentials/pair_lj_cut_tip4p_long.h"

#include "core/pppm_lammps_reference.h"
#include "cpu/longrange/kspace_test_helpers.h"
#include "cpu/longrange/periodic_rocksalt.h"

using namespace ATV;
using ATV::test::electrostatic_energy;
#ifdef ATV_HAS_MPI
using ATV::test::make_rocksalt;
#endif
using ATV::test::PeriodicRockSalt;
using ATV::test::zero_force_energy_stress;

namespace lr_test = atv_test::longrange;

namespace
{

// Ten charges at fixed fractional coordinates; ±0.8 e, neutral.
constexpr int kStencilAtoms = 10;
std::vector<double> stencil_frac()
{
    std::vector<double> s(std::size_t{3} * kStencilAtoms);
    for (int i = 0; i < kStencilAtoms; ++i)
    {
        s[3 * i + 0] = std::fmod(0.137 + 0.618034 * i, 1.0);
        s[3 * i + 1] = std::fmod(0.291 + 0.414214 * i, 1.0);
        s[3 * i + 2] = std::fmod(0.533 + 0.732051 * i, 1.0);
    }
    return s;
}
std::vector<double> stencil_charge()
{
    std::vector<double> q(kStencilAtoms);
    for (int i = 0; i < kStencilAtoms; ++i)
        q[i] = i % 2 ? -0.8 : 0.8;
    return q;
}

// cpu::KSpacePPPM against the LAMMPS reference (full complex mesh, real part
// of each ik transform): energy, forces and the six-component virial. The
// odd 9×9×15 mesh has no Nyquist planes; the even 8×8×12 one has all three,
// at a spacing coarse enough (G at the Nyquist index ≈ 1e-2 of the peak) for
// a wrong Nyquist fold to show at the 1e-3 level.
void check_stencil_against_lammps(const double* cell, int order, double spacing, const int (&K_expect)[3])
{
    SCOPED_TRACE("order " + std::to_string(order) + ", mesh " + std::to_string(K_expect[0]) + "x" +
                 std::to_string(K_expect[1]) + "x" + std::to_string(K_expect[2]));
    constexpr double kAlpha = 0.9;
    const double kSpacing = spacing;
    const std::vector<double> frac = stencil_frac();
    const std::vector<double> q = stencil_charge();
    cpu::Frame f(kStencilAtoms);
    Mat3 h;
    for (int r = 0; r < 3; ++r)
    {
        for (int c = 0; c < 3; ++c)
            h(r, c) = cell[3 * r + c];
    }
    f.box = cpu::Box(h);
    const ColKey<StorageReal>* axis[3] = {&kAtom_x, &kAtom_y, &kAtom_z};
    double qsq = 0.0;
    for (int i = 0; i < kStencilAtoms; ++i)
    {
        for (int r = 0; r < 3; ++r)
        {
            double x = 0.0;
            for (int c = 0; c < 3; ++c)
                x += cell[3 * r + c] * frac[3 * i + c];
            f.span(*axis[r])[i] = x;
        }
        f.span(kAtom_charge)[i] = q[i];
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_tag)[i] = i + 1;
        qsq += q[i] * q[i];
    }
    int K[3];
    for (int d = 0; d < 3; ++d)
        K[d] = longrange::pppm_fft_size(static_cast<int>(std::ceil(f.box.lengths()[d] / kSpacing)));
    for (int d = 0; d < 3; ++d)
        ASSERT_EQ(K[d], K_expect[d]);

    cpu::KSpacePPPM solver(kAlpha, kSpacing, order);
    cpu::Context runtime;
    solver.build({runtime, f});
    zero_force_energy_stress(f);
    solver.launch({runtime, f, 0, 0});
    const double e_atv = f.meta.get(kEnergy) - longrange::self_energy_prefactor(kAlpha, 1.0) * qsq;
    double stress_atv[6];
    for (int c = 0; c < 6; ++c)
        stress_atv[c] = f.meta.get(kStress)[c];
    solver.destroy({runtime, f});

    namespace ref = ATV::test::lammps_pppm;
    const ref::Result lammps = ref::solve(cell, frac, q, K, kAlpha, order);
    double fmax = 0.0;
    double dfmax = 0.0;
    for (int i = 0; i < kStencilAtoms; ++i)
    {
        for (int r = 0; r < 3; ++r)
        {
            const AccReal* fr[3] = {f.span(kAtom_fx), f.span(kAtom_fy), f.span(kAtom_fz)};
            fmax = std::max(fmax, std::abs(lammps.force[3 * i + r]));
            dfmax = std::max(dfmax, std::abs(fr[r][i] - lammps.force[3 * i + r]));
        }
    }
    EXPECT_NEAR(e_atv, lammps.energy, 1e-12 * std::abs(lammps.energy));
    EXPECT_LT(dfmax, 1e-11 * fmax);
    double wmax = 0.0;
    double dwmax = 0.0;
    for (int c = 0; c < 6; ++c)
    {
        wmax = std::max(wmax, std::abs(lammps.virial[c]));
        dwmax = std::max(dwmax, std::abs(stress_atv[c] - lammps.virial[c]));
    }
    EXPECT_GT(wmax, 0.0);
    EXPECT_LT(dwmax, 1e-12 * wmax);

    // The reference separates the stencils: the one-sided smooth-PME
    // placement (u − order/2) is the same discretization for even orders and
    // a different one for odd orders.
    const ref::Result one_sided = ref::solve(cell, frac, q, K, kAlpha, order, 0.5 * order);
    const double de = std::abs(one_sided.energy - lammps.energy) / std::abs(lammps.energy);
    if (order % 2)
    {
        EXPECT_GT(de, 1e-6);
    }
    else
    {
        EXPECT_LT(de, 1e-12);
    }
}

#ifdef ATV_HAS_MPI
/// Restores the caller's explicit `ATV_PPPM_ALLREDUCE` mesh choice, also on
/// assertion failure; unset while the test runs.
struct EnvRestore
{
    bool present = std::getenv("ATV_PPPM_ALLREDUCE") != nullptr;
    std::string value = present ? std::getenv("ATV_PPPM_ALLREDUCE") : "";
    EnvRestore() { unsetenv("ATV_PPPM_ALLREDUCE"); }
    ~EnvRestore()
    {
        if (present)
            setenv("ATV_PPPM_ALLREDUCE", value.c_str(), 1);
        else
            unsetenv("ATV_PPPM_ALLREDUCE");
    }
};

/// Synthetic published Runtime metadata of a two-rank run whose x axis has
/// non-uniform cut planes; nothing here calls MPI or FFT.
struct NonuniformCuts
{
    cpu::md::mpi::DomainDecomposition dd;
    cpu::Context ctx;
    NonuniformCuts()
    {
        dd.dims[0] = 2;
        dd.dims[1] = dd.dims[2] = 1;
        dd.cart_comm = MPI_COMM_WORLD;
        dd.cuts[0] = {0.0, 0.3, 1.0};
        ctx.mpi_size = 2;
        ctx.md.dd = &dd;
    }
};
#endif

} // namespace

// ═════════════════════════════════════════════════════════════════════════
// KSpacePPPM
// ═════════════════════════════════════════════════════════════════════════

/// Rock-salt NaCl at moderate α and a fine mesh so the HE G(k) resolves
/// the lattice: the total energy matches the Madelung constant, direct
/// Ewald and SPME on the same system.
TEST(KSpacePPPM, LaunchMatchesNaClMadelungEwaldAndPmeEnergy)
{
    const double d = 2.82;
    const int n = 4;
    const double cutoff = 1.9 * d;
    PeriodicRockSalt rs(d, n, cutoff);

    const double alpha = 3.5 / cutoff;
    const double e_pppm = electrostatic_energy(rs.frame, rs.context, alpha, cutoff,
                                               cpu::KSpacePPPM(alpha, /*grid_spacing=*/0.5, /*order=*/5));

    const double e_expected = lr_test::nacl_madelung_energy(d, n);
    EXPECT_NEAR(e_pppm / e_expected, 1.0, 1e-3) << "E=" << e_pppm << " expected=" << e_expected;

    const double e_ewald = electrostatic_energy(rs.frame, rs.context, alpha, cutoff, cpu::KSpaceEwald(alpha, 1e-8));
    EXPECT_NEAR(e_pppm / e_ewald, 1.0, 1e-3) << "ewald=" << e_ewald << " pppm=" << e_pppm;

    const double e_pme = electrostatic_energy(rs.frame, rs.context, alpha, cutoff, cpu::KSpacePME(alpha, 0.5, 6));
    EXPECT_NEAR(e_pppm / e_pme, 1.0, 2e-3) << "pme=" << e_pme << " pppm=" << e_pppm;
}

TEST(KSpacePPPM, LaunchTotalEnergyIsIndependentOfAlpha)
{
    const double d = 2.82;
    const int n = 4;
    const double cutoff = 1.9 * d;
    PeriodicRockSalt rs(d, n, cutoff);

    // Fine mesh so both α values are well-resolved.
    const double e1 =
        electrostatic_energy(rs.frame, rs.context, 3.0 / cutoff, cutoff, cpu::KSpacePPPM(3.0 / cutoff, 0.4, 5));
    const double e2 =
        electrostatic_energy(rs.frame, rs.context, 5.0 / cutoff, cutoff, cpu::KSpacePPPM(5.0 / cutoff, 0.4, 5));
    EXPECT_NEAR(e1, e2, 5e-2 * std::max(1.0, std::fabs(e1))) << "e1=" << e1 << " e2=" << e2;
}

TEST(KSpacePPPM, LaunchForcesMatchFiniteDifferenceEnergy)
{
    lr_test::expect_forces_match_finite_difference([] { return cpu::KSpacePPPM(0.45, 0.6, 5); }, 5e-3);
}

TEST(KSpacePPPM, LaunchHonoursForceAndStressRequestsIndependently)
{
    lr_test::expect_force_and_stress_requests_independent(cpu::KSpacePPPM{0.5, 0.7, 6});
    lr_test::expect_force_and_stress_requests_independent(
        cpu::KSpacePPPM{0.5, 0.7, 6, std::nullopt, std::nullopt, true});
}

TEST(KSpacePPPM, LaunchVirialTraceIsNegativeAffineEnergyDerivative)
{
    lr_test::expect_virial_trace_is_negative_affine_energy_derivative(
        [](double s) { return cpu::KSpacePPPM{0.5, 0.7 * s, 6}; });
}

#ifdef _OPENMP
/// 512 ions, 48³ mesh: the threaded spread, Green's sum and gather all run
/// with a full team; the energy / virial sums are folded in a fixed chunk
/// order.
TEST(KSpacePPPM, LaunchIsBitReproduciblePerThreadCount)
{
    lr_test::expect_launch_bit_reproducible_per_thread_count(
        [] { return cpu::KSpacePPPM(0.35, /*grid_spacing=*/0.47, /*order=*/5); });
    lr_test::expect_launch_bit_reproducible_per_thread_count(
        [] { return cpu::KSpacePPPM(0.35, 0.47, 5, std::nullopt, std::nullopt, true); });
}
#endif

TEST(KSpacePPPM, LaunchMatchesLammpsReferenceOnOrthorhombicOddMesh)
{
    const double cell[9] = {6.3, 0, 0, 0, 6.3, 0, 0, 0, 10.4};
    for (int order : {3, 4, 5, 6, 7})
        check_stencil_against_lammps(cell, order, 0.7, {9, 9, 15});
}

TEST(KSpacePPPM, LaunchMatchesLammpsReferenceOnTriclinicOddMesh)
{
    const double cell[9] = {6.3, 0.7, -0.6, 0, 6.25, 0.9, 0, 0, 10.4};
    for (int order : {4, 5, 7})
        check_stencil_against_lammps(cell, order, 0.7, {9, 9, 15});
}

// Even meshes: LAMMPS's ik derivative along a Nyquist index cancels in the
// real part of its complex transform; the r2c fold must reproduce that, and
// the energy and virial of the conjugate pair.
TEST(KSpacePPPM, LaunchMatchesLammpsReferenceOnEvenMeshNyquistPlanes)
{
    const double cell[9] = {6.4, 0, 0, 0, 6.4, 0, 0, 0, 9.6};
    for (int order : {3, 4, 5, 6, 7})
        check_stencil_against_lammps(cell, order, 0.8, {8, 8, 12});
}

TEST(KSpacePPPM, LaunchMatchesLammpsReferenceOnTriclinicEvenMeshNyquistPlanes)
{
    const double cell[9] = {6.4, 0.7, -0.6, 0, 6.35, 0.9, 0, 0, 9.5};
    for (int order : {4, 5, 6})
        check_stencil_against_lammps(cell, order, 0.8, {8, 8, 12});
}

#ifdef ATV_HAS_MPI
/// Non-uniform distributed cuts are refused at build, before any collective.
TEST(KSpacePPPM, BuildRejectsNonuniformDistributedCuts)
{
    EnvRestore restore;
    auto frame = make_rocksalt(2.8, 2);
    NonuniformCuts run;
    cpu::KSpacePPPM mesh(0.3, 0.8, 4);
    EXPECT_THROW(mesh.build({run.ctx, frame}), std::invalid_argument);
}

/// A launch on such a run is refused too, and leaves the energy untouched.
TEST(KSpacePPPM, LaunchRejectsNonuniformDistributedCutsBeforeWriting)
{
    EnvRestore restore;
    auto frame = make_rocksalt(2.8, 2);
    NonuniformCuts run;
    cpu::KSpacePPPM mesh(0.3, 0.8, 4);
    frame.meta.get(kEnergy) = 17.0;
    try
    {
        mesh.build({run.ctx, frame}); // refused: see the build test
    }
    catch (const std::invalid_argument&)
    {
    }
    EXPECT_THROW(mesh.launch({run.ctx, frame, 0, 0}), std::invalid_argument);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 17.0);
}
#endif

TEST(KSpacePPPM, AsLongRangeParticipantDeclaresReciprocalRole)
{
    cpu::KSpacePPPM pppm(0.4, 1.0, 5);
    const auto* lr = pppm.as_long_range_participant();
    ASSERT_NE(lr, nullptr);
    EXPECT_EQ(lr->long_range_contract().role, cpu::LongRangeRole::ReciprocalSpace);
}

/// The solver is selected and reported by this name.
TEST(KSpacePPPM, NameIsPppm)
{
    cpu::KSpacePPPM pppm(0.4, 1.0, 5);
    EXPECT_EQ(pppm.name(), "pppm");
}

// ═════════════════════════════════════════════════════════════════════════
// pppm_select_mesh_arm
// ═════════════════════════════════════════════════════════════════════════

TEST(Pppm, PppmSelectMeshArmReplicatesOnSingleRank)
{
    EXPECT_EQ(cpu::pppm_select_mesh_arm(32, 1, 1), cpu::PppmMeshArm::Replicated);
    EXPECT_EQ(cpu::pppm_select_mesh_arm(31, 1, 1), cpu::PppmMeshArm::Replicated);
}

TEST(Pppm, PppmSelectMeshArmUsesBrickWorldWhenAllRanksRunFft)
{
    EXPECT_EQ(cpu::pppm_select_mesh_arm(32, 16, 16), cpu::PppmMeshArm::BrickWorld);
    EXPECT_EQ(cpu::pppm_select_mesh_arm(32, 32, 32), cpu::PppmMeshArm::BrickWorld);
}

TEST(Pppm, PppmSelectMeshArmUsesBrickSubgroupForFewerFftRanks)
{
    // The arm depends on the mesh planes and ranks only: 32 planes on 64 ranks is a subgroup.
    EXPECT_EQ(cpu::pppm_select_mesh_arm(32, 64, 32), cpu::PppmMeshArm::BrickSubgroup);
    EXPECT_EQ(cpu::pppm_select_mesh_arm(32, 256, 32), cpu::PppmMeshArm::BrickSubgroup);
    EXPECT_EQ(cpu::pppm_select_mesh_arm(31, 8, 1), cpu::PppmMeshArm::BrickSubgroup);
}

TEST(Pppm, PppmSelectMeshArmRejectsMoreFftRanksThanProcesses)
{
    EXPECT_THROW(cpu::pppm_select_mesh_arm(32, 16, 32), std::invalid_argument);
    EXPECT_THROW(cpu::pppm_select_mesh_arm(32, 4, 8), std::invalid_argument);
}

TEST(KSpacePPPM, ConstructorCopiesImplicitChargeMapAcrossMove)
{
    ATV::cpu::KSpacePPPM mesh(ATV::cpu::PairLJCutTip4pLong{1, 2, .15, .9572, 1.8, 1, 3, 5, 6, .4}, {16, 16, 16}, 5,
                              2.5);
    ATV::cpu::KSpacePPPM moved(std::move(mesh));
    EXPECT_EQ(moved.slab_factor(), 2.5);
    auto split = moved.long_range_contract();
    EXPECT_DOUBLE_EQ(split.alpha, .4);
    EXPECT_EQ(split.sites.oxygen, 1);
    EXPECT_EQ(split.sites.hydrogen, 2);
    EXPECT_DOUBLE_EQ(split.sites.bisector, .15 / (.9572 * std::cos(.9)));
    EXPECT_TRUE(moved.requires_tag_index());
}

TEST(KSpacePPPM, ConstructorRejectsUnsupportedStaggeredOrder)
{
    EXPECT_FALSE(cpu::KSpacePPPM(0.32, 2.0, 8).staggered());
    for (int order : {2, 8})
        EXPECT_THROW(cpu::KSpacePPPM(0.32, 2.0, order, std::nullopt, std::nullopt, true), std::invalid_argument);
}

TEST(KSpacePPPM, LaunchAveragesStaggeredMeshesAfterMove)
{
    // LAMMPS 22 Jul 2025 Update 4, metal, dielectric 14.399645/14.399645478487878,
    // coul/long 10, pppm/stagger 1e-5, ik, order 5, gewald .32, mesh 15^3.
    // run 0 pe, fx and pxx * volume / 1.6021765e6. The second position
    // of the pair exchanges the meshes by translating both ions by (1,1,1).
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(28);
    cpu::Context ctx;
    ctx.units = units::from_style(units::Style::metal);
    cpu::KSpacePPPM original(0.32, 2.0, 5, std::nullopt, std::nullopt, true);
    original.build({ctx, frame});
    cpu::KSpacePPPM mesh(std::move(original));
    ASSERT_TRUE(mesh.staggered());
    frame.box.set_cell(Mat3::diagonal(30, 30, 30)); // Refresh the influence after moving the plans.
    for (int shift : {0, 1})
    {
        for (int i = 0; i < 2; ++i)
        {
            frame.span(kAtom_x)[i] = 4 + 12 * i + shift;
            frame.span(kAtom_y)[i] = 6 + shift;
            frame.span(kAtom_z)[i] = 8 + shift;
            frame.span(kAtom_charge)[i] = 1 - 2 * i;
        }
        zero_force_energy_stress(frame);
        frame.meta.get(kEnergy) = 3;
        frame.span(kAtom_fx)[0] = 1;
        frame.meta.get(kStress)[0] = 2;
        mesh.launch({ctx, frame, 0, 0});
        EXPECT_NEAR(frame.meta.get(kEnergy) - 3, -1.4010100179646705, 1.4e-8);
        EXPECT_NEAR(frame.span(kAtom_fx)[0] - 1, 0.05879889959508987, 5.8e-10);
        EXPECT_NEAR(frame.meta.get(kStress)[0] - 2, -1.495628494510889, 1.49e-8);
    }
    mesh.destroy({ctx, frame});
}

TEST(KSpacePPPM, LaunchRejectsTiltAfterStaggeredSetup)
{
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(30);
    cpu::Context ctx;
    cpu::KSpacePPPM mesh(0.32, {15, 15, 15}, 5, std::nullopt, std::nullopt, true);
    mesh.build({ctx, frame});
    auto cell = frame.box.cell();
    cell(0, 1) = 1.0;
    frame.box = cpu::Box(cell);
    EXPECT_THROW(mesh.launch({ctx, frame, 0, 0}), std::invalid_argument);
    mesh.destroy({ctx, frame});
}

TEST(KSpacePPPM, BuildRejectsOpenStaggeredCell)
{
    cpu::Frame frame(2);
    frame.box = cpu::Box(Mat3::diagonal(30, 30, 30), {true, true, false});
    cpu::Context ctx;
    cpu::KSpacePPPM mesh(0.32, 2.0, 5, std::nullopt, std::nullopt, true);
    EXPECT_THROW(mesh.build({ctx, frame}), std::invalid_argument);
}

#ifdef ATV_HAS_MPI
TEST(KSpacePPPM, BuildRejectsDistributedStaggeredMeshBeforeExchange)
{
    NonuniformCuts run;
    run.dd.cuts[0] = {0.0, 0.5, 1.0};
    auto frame = make_rocksalt(2.8, 2);
    cpu::KSpacePPPM mesh(0.32, 2.0, 5, std::nullopt, std::nullopt, true);
    EXPECT_THROW(mesh.build({run.ctx, frame}), std::invalid_argument);
}
#endif

TEST(KSpacePPPM, ConstructorRejectsNonfiniteChargeThreshold)
{
    EXPECT_THROW(cpu::KSpacePPPM(0.9, 1.0, 5, std::nullopt, std::numeric_limits<double>::infinity()),
                 std::invalid_argument);
    EXPECT_THROW(cpu::KSpacePPPM(0.9, {16, 16, 16}, 5, std::nullopt, std::numeric_limits<double>::quiet_NaN()),
                 std::invalid_argument);
}

TEST(KSpacePPPM, LaunchRefreshesSelectionAndCorrectionsAfterMove)
{
    auto frame = ATV::test::make_rocksalt(2.82, 2);
    frame.span(kAtom_x)[3] += 0.25;
    cpu::Context runtime;
    cpu::KSpacePPPM initial(0.9, 0.5, 6, std::nullopt, -0.125);
    initial.build({runtime, frame});
    const auto bytes = initial.memory_bytes();
    cpu::KSpacePPPM solver(std::move(initial));
    EXPECT_EQ(solver.charge_threshold(), 0.125);
    EXPECT_EQ(solver.memory_bytes(), bytes);
    for (int step : {0, 1, 2})
    {
        zero_force_energy_stress(frame);
        auto q = frame.span(kAtom_charge);
        std::fill_n(q.data(), frame.nlocal(), 0.0);
        q[0] = 0.125;
        q[2] = -0.0625;
        if (step == 1)
        {
            q[3] = 1;
            q[7] = -1;
        }
        frame.span(kAtom_fx)[0] = 2;
        solver.launch({runtime, frame, 0, step, true, true});
        EXPECT_EQ(frame.span(kAtom_fx)[0], 2);
        if (step == 1)
        {
            EXPECT_GT(std::abs(frame.span(kAtom_fx)[3]), 1e-8);
            continue;
        }
        // Empty mesh: only the Gaussian self term and neutralizing background
        // remain. Only the latter depends on the cell volume.
        const double self = -0.9 * (0.125 * 0.125 + 0.0625 * 0.0625) / std::sqrt(units::pi);
        const double background = -units::pi * 0.0625 * 0.0625 / (2 * 0.9 * 0.9 * frame.box.volume());
        EXPECT_NEAR(frame.meta.get(kEnergy), self + background, 1e-14);
        EXPECT_NEAR(frame.meta.get(kStress)[0], background, 1e-14);
        EXPECT_EQ(frame.span(kAtom_fx)[3], 0);
    }
    solver.destroy({runtime, frame});
    EXPECT_EQ(solver.memory_bytes(), 0U);
}

TEST(KSpacePPPM, ConstructorRejectsInvalidSlabFactors)
{
    const cpu::PairLJCutTip4pLong pair{1, 2, .15, .9572, 1.8, 1, 3, 5, 6, .4};
    for (double factor : {-1., 1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(cpu::KSpacePPPM(pair, {16, 16, 48}, 5, factor), std::invalid_argument);
}

TEST(KSpacePPPM, ConstructorRejectsAnEvaluatorWithoutChargeSites)
{
    const cpu::KSpacePPPM atoms(.4, std::array{16, 16, 16});
    EXPECT_THROW(cpu::KSpacePPPM(atoms, {16, 16, 16}), std::invalid_argument);
}

TEST(KSpacePPPM, BuildRequiresPeriodicPlaneAndOpenNormalForSlab)
{
    const cpu::PairLJCutTip4pLong pair{1, 2, .15, .9572, 1.8, 1, 3, 5, 6, .4};
    cpu::KSpacePPPM mesh(pair, {16, 16, 48}, 5, 3.);
    cpu::Context runtime;
    cpu::Frame frame(3);
    for (auto pbc : {std::array{true, true, true}, std::array{false, true, false}, std::array{true, false, false}})
    {
        frame.box = cpu::Box(Mat3::diagonal(16, 16, 16), pbc);
        EXPECT_THROW(mesh.build({runtime, frame}), std::invalid_argument);
    }
    frame.box = cpu::Box(Mat3::diagonal(16, 16, 16), {true, true, false});
    cpu::KSpacePPPM periodic(pair, {16, 16, 16});
    EXPECT_FALSE(periodic.slab_factor());
    EXPECT_THROW(periodic.build({runtime, frame}), std::invalid_argument);
    mesh.build({runtime, frame});
    frame.box = cpu::Box::cubic(16);
    EXPECT_THROW(mesh.launch({runtime, frame}), std::invalid_argument);
}

TEST(KSpacePPPM, LaunchCorrectsNeutralSiteDipoleAfterCellRefresh)
{
    // One idealized water with q=(-1,1/2,1/2), z=(2,3,3).
    // Compare with a periodic mesh on the already extended cell. The
    // difference is the Yeh–Berkowitz term (JCP 111, 3155), D = 1-b.
    const cpu::PairLJCutTip4pLong pair{1, 2, .15, .9572, 1.8, 1, 3, 5, 6, .4};
    cpu::KSpacePPPM slab(pair, {16, 16, 48}, 5, 3.);
    cpu::KSpacePPPM control(pair, {16, 16, 48});
    cpu::Context runtime;
    cpu::Frame frame(3);
    frame.box = cpu::Box(Mat3::diagonal(16, 16, 16), {true, true, false});
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_type)[i] = i == 0 ? 1 : 2;
        frame.span(kAtom_charge)[i] = i == 0 ? -1 : .5;
        frame.span(kAtom_x)[i] = i;
        frame.span(kAtom_y)[i] = 1;
        frame.span(kAtom_z)[i] = i == 0 ? 2 : 3;
    }
    frame.rebuild_tag_index(0, 3);
    slab.build({runtime, frame});
    frame.box.scale_axis(2, 1.25);
    const double volume = 3 * frame.box.volume();
    const double dipole = 1 - .15 / (.9572 * std::cos(.9));
    const double correction = 2 * units::pi * runtime.units.coulomb_constant() * dipole * dipole / volume;
    zero_force_energy_stress(frame);
    frame.meta.get(kEnergyPair) = 0;
    slab.launch({runtime, frame, 0, 0, false, false});
    const double energy = frame.meta.get(kEnergy);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyPair), energy);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 0);
    EXPECT_EQ(slab.lifecycle_stats().cell_refreshes, 1);
    zero_force_energy_stress(frame);
    slab.launch({runtime, frame});
    EXPECT_NEAR(frame.meta.get(kEnergy), energy, 1e-13);
    std::array<double, 3> normal{};
    std::copy_n(frame.span(kAtom_fz).data(), 3, normal.begin());
    frame.span(kAtom_charge)[1] = .51;
    EXPECT_THROW(slab.launch({runtime, frame}), std::invalid_argument);
    frame.span(kAtom_charge)[1] = .5;
    frame.box = cpu::Box::orthorhombic(16, 16, 60);
    control.build({runtime, frame});
    zero_force_energy_stress(frame);
    control.launch({runtime, frame});
    EXPECT_NEAR(energy - frame.meta.get(kEnergy), correction, 1e-13);
    for (int i = 0; i < 3; ++i)
        EXPECT_NEAR(normal[i] - frame.span(kAtom_fz)[i], (i == 0 ? 2 : -1) * correction, 1e-13);
}
