/// @file tests/cpu/scf/internal/test_kpoint_hf.cpp
/// @brief Unit tests of the FFTDF k-point HF free functions of
///        cpu/scf/internal/kpoint_hf.h: `ewald_nuclear`,
///        `fft_mesh_orthorhombic`, `require_full_mesh`, `KpointFft`, the assembled
///        arrays and one cycle at a time (no SCF loop).
///
/// Ewald and the FFT mesh are the PySCF 2.14.0 numbers for the H₂
/// cell in a 4 Bohr cube.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/kpoint_hf.h"
#include "atomiverse/cpu/scf/internal/krhf_fermi.h"
#include "support/reference.h"

using ATV::cpu::scf::internal::ewald_nuclear;
using ATV::cpu::scf::internal::fft_mesh_orthorhombic;
using ATV::cpu::scf::internal::KpointFft;
using ATV::cpu::scf::internal::PgtoSpec;

using namespace ATV;

TEST(KpointHf, EwaldNuclearMatchesPyscfForH2Cell)
{
    const double Z[2] = {1.0, 1.0};
    const double R[2][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 1.4}};
    const auto L = cpu::Box::cubic(4.);
    // pyscf.pbc.gto.cell.ewald on this cell (precision 1e-8).
    const double got = ewald_nuclear(Z, R, 2, L, 1e-8);
    EXPECT_NEAR(got, -0.6281049380287604, 1e-10);
}

TEST(KpointHf, FftMeshOrthorhombicMatchesPyscfForSto3gHydrogen)
{
    // libcint contraction coeffs of H STO-3G after cell.build (l = 0).
    const PgtoSpec prims[] = {
        {0, 3.42525091, 0.98170675},
        {0, 0.62391373, 0.94946401},
        {0, 0.16885540, 0.29590645},
    };
    const double L[3] = {4.0, 4.0, 4.0};
    const auto mesh = fft_mesh_orthorhombic(L, prims, 3, 1e-8);
    EXPECT_EQ(mesh[0], 31);
    EXPECT_EQ(mesh[1], 31);
    EXPECT_EQ(mesh[2], 31);
}

TEST(KpointHf, RequireFullMeshNamesTheOwnerAndTheField)
{
    using cpu::scf::internal::require_full_mesh;
    EXPECT_NO_THROW(require_full_mesh({.mesh = {2, 1, 1}, .time_reversal = false}, "KRHF"));
    EXPECT_THROW(require_full_mesh({.mesh = {2, 0, 1}, .time_reversal = false}, "KRHF"), std::invalid_argument);
    try
    {
        require_full_mesh({.mesh = {2, 1, 1}}, "KRHF");
        FAIL() << "accepted a folded mesh";
    }
    catch (const std::invalid_argument& error)
    {
        const std::string what = error.what();
        EXPECT_NE(what.find("KRHF"), std::string::npos);
        EXPECT_NE(what.find("time_reversal = false"), std::string::npos);
    }
}

TEST(KpointHf, RequireFullMeshChecksExchangeIndexRangeBeforeSampling)
{
    using cpu::scf::internal::require_full_mesh;
    // With no fixed grid, even a single grid point needs nk² entries.
    EXPECT_NO_THROW(require_full_mesh({.mesh = {46340, 1, 1}, .time_reversal = false}, "KRHF"));
    ASSERT_THROW(require_full_mesh({.mesh = {46341, 1, 1}, .time_reversal = false}, "KRHF"), std::invalid_argument);
    constexpr int limit = std::numeric_limits<int>::max();
    EXPECT_THROW(require_full_mesh({.mesh = {limit, limit, limit}, .time_reversal = false}, "KUHF"),
                 std::invalid_argument);
}

// Forward transform of a constant: all weight in the zero-frequency bin.
TEST(KpointFft, TransformMapsConstantToZeroFrequency)
{
    const int n = 8;
    std::vector<std::complex<double>> f(static_cast<std::size_t>(n * n * n), {2.5, 0.0});
    auto g = f;
    KpointFft fft({n, n, n});
    fft.transform(g, false);
    EXPECT_NEAR(g[0].real(), 2.5 * n * n * n, 1e-9);
    EXPECT_NEAR(g[0].imag(), 0.0, 1e-9);
    double rest = 0.0;
    for (std::size_t i = 1; i < g.size(); ++i)
        rest += std::abs(g[i]);
    EXPECT_LT(rest, 1e-8);
}

// Forward then inverse restores the input.
TEST(KpointFft, TransformInverseUndoesForward)
{
    const int n = 8;
    std::vector<std::complex<double>> f(static_cast<std::size_t>(n * n * n), {2.5, 0.0});
    auto g = f;
    KpointFft fft({n, n, n});
    fft.transform(g, false);
    fft.transform(g, true);
    for (std::size_t i = 0; i < f.size(); ++i)
    {
        EXPECT_NEAR(g[i].real(), f[i].real(), 1e-9);
        EXPECT_NEAR(g[i].imag(), 0.0, 1e-9);
    }
}

TEST(KpointFft, TransformPlacesShiftedImpulseInCOrder)
{
    KpointFft fft({2, 3, 5});
    std::vector<std::complex<double>> input(30);
    std::vector<std::complex<double>> output(30);
    input[(1 * 3 + 2) * 5 + 3] = {0, 1};
    fft.transform(input, output, false);
    for (int x = 0; x < 2; ++x)
    {
        for (int y = 0; y < 3; ++y)
        {
            for (int z = 0; z < 5; ++z)
            {
                const double angle = 2 * std::acos(-1.) * (x / 2. + 2 * y / 3. + 3 * z / 5.);
                const std::complex<double> expected{std::sin(angle), std::cos(angle)};
                EXPECT_LT(std::abs(output[(x * 3 + y) * 5 + z] - expected), 1e-12);
            }
        }
    }
}

TEST(KpointFft, TransformReusesWorkspaceAcrossUnequalAxesAndSlices)
{
    constexpr int ng = 16 * 17 * 19;
    KpointFft fft({16, 17, 19});
    std::vector<std::complex<double>> grid(std::size_t{2} * ng);
    grid[0] = {1, 2};
    grid[2 * ng - 1] = {-3, 4};
    const auto original = grid;
    for (int offset : {0, ng})
    {
        auto slice = std::span(grid).subspan(offset, ng);
        fft.transform(slice, false);
        fft.transform(slice, true);
    }
    for (std::size_t i = 0; i < grid.size(); ++i)
        EXPECT_LT(std::abs(grid[i] - original[i]), 1e-9);
}

namespace
{
struct HydrogenCell
{
    cpu::Frame frame{1};
    const ATV::electronic::MonkhorstPack mesh{{1, 1, 1}, true, false};
    static constexpr auto basis = cpu::scf::BasisSet::STO3G;

    HydrogenCell()
    {
        frame.span(kAtom_atomic_number)[0] = 1;
        frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0;
        frame.box = cpu::Box::cubic(4 * units::kBohrInAngstrom);
    }
};
} // namespace

TEST(KpointHf, KuhfAssembleAllowsOddMeshPopulation)
{
    HydrogenCell h;
    const auto packed = cpu::scf::internal::kuhf_assemble(h.frame, HydrogenCell::basis, h.mesh, 1, 0, 0);
    EXPECT_EQ(packed.nmo, std::vector<int>{1});
    EXPECT_EQ(packed.ao.size(), packed.ng);
    EXPECT_EQ(packed.H.size(), 1u);
    EXPECT_EQ(packed.X.size(), 1u);
}

TEST(KpointHf, KrhfAssemblePreservesBlochPhaseAcrossCellBoundary)
{
    using namespace cpu::scf::internal;
    HydrogenCell h;
    const double a = units::kBohrInAngstrom;
    h.frame.box = cpu::Box::orthorhombic(4 * a, 4 * a, 6 * a);
    const ATV::electronic::MonkhorstPack mesh{{1, 1, 2}, true, false};
    const auto origin = krhf_assemble(h.frame, HydrogenCell::basis, mesh, 0);
    h.frame.span(kAtom_z)[0] = 6 * a;
    const auto shifted = krhf_assemble(h.frame, HydrogenCell::basis, mesh, 0);
    // Moving the center by L multiplies its Bloch sum by exp(-ikL). The
    // points are Γ and kL = π.
    ASSERT_EQ(origin.kpts[0][2], 0);
    ASSERT_NEAR(origin.kpts[1][2], std::acos(-1.) / 6, 1e-14);
    for (int k = 0; k < 2; ++k)
    {
        const double phase = k == 0 ? 1.0 : -1.0;
        double error = 0;
        for (int g = 0; g < origin.ng; ++g)
        {
            const auto i = k * origin.ng + g;
            error = std::max(error, std::abs(shifted.ao[i] - phase * origin.ao[i]));
        }
        EXPECT_LT(error, 1e-10);
        EXPECT_LT(std::abs(shifted.H[k] - origin.H[k]), 1e-10);
    }
}

namespace
{

/// Two hydrogen atoms in a 4 bohr cube, on a 2×1×1 mesh with or without Γ.
struct KpointHfMesh : ::testing::TestWithParam<std::pair<bool, double>>
{
    KpointHfMesh() : mesh{{2, 1, 1}, GetParam().first, /*time_reversal=*/false}, energy(GetParam().second)
    {
        for (int i = 0; i < 2; ++i)
        {
            frame.span(kAtom_atomic_number)[i] = 1;
            frame.span(kAtom_x)[i] = frame.span(kAtom_y)[i] = 0;
            frame.span(kAtom_z)[i] = i * 1.4 * units::kBohrInAngstrom;
        }
        frame.box = cpu::Box::cubic(4 * units::kBohrInAngstrom);
    }

    cpu::Frame frame{2};
    ATV::electronic::MonkhorstPack mesh;
    double energy; ///< [Ha]
};

} // namespace

TEST_P(KpointHfMesh, KrhfCycleEnergyMatchesPyscf)
{
    auto cycle = cpu::scf::internal::krhf_cycle_open(frame, HydrogenCell::basis, mesh, 0);
    cpu::scf::internal::krhf_cycle_fock(*cycle);
    EXPECT_NEAR(cpu::scf::internal::krhf_cycle_energy(*cycle), energy, 1e-6);
}

TEST_P(KpointHfMesh, KuhfCycleEnergyMatchesPyscf)
{
    auto cycle = cpu::scf::internal::kuhf_cycle_open(frame, HydrogenCell::basis, mesh, 2, 2, 0);
    cpu::scf::internal::kuhf_cycle_fock(*cycle);
    EXPECT_NEAR(cpu::scf::internal::kuhf_cycle_energy(*cycle), energy, 1e-6);
}

// The energy of the density of the core Hamiltonian. PySCF 2.14.0 gives it as
// `mf.energy_tot(mf.get_init_guess(key="1e"))` with `make_kpts(mesh,
// with_gamma_point=...)`, FFTDF and exxdiv="ewald".
INSTANTIATE_TEST_SUITE_P(CenteredAndShifted, KpointHfMesh,
                         ::testing::Values(std::pair{true, -1.4471748215213551},
                                           std::pair{false, -1.4751374324036228}));

TEST(KpointHf, KrhfAssembleRejectsOddMeshPopulation)
{
    HydrogenCell h;
    EXPECT_THROW(cpu::scf::internal::krhf_assemble(h.frame, h.basis, h.mesh, 0), std::runtime_error);
}

TEST(KpointHf, KuhfAssembleRejectsInconsistentSpinCounts)
{
    HydrogenCell h;
    EXPECT_THROW(cpu::scf::internal::kuhf_assemble(h.frame, h.basis, h.mesh, 1, 1, 0), std::runtime_error);
    EXPECT_THROW(cpu::scf::internal::kuhf_assemble(h.frame, h.basis, h.mesh, 2, 0, -1), std::runtime_error);
}

TEST(KpointHf, KrhfCycleDensityOverwritesPreviousFractionalDensity)
{
    using namespace cpu::scf::internal;
    HydrogenCell h;
    const ATV::electronic::MonkhorstPack mesh{{1, 1, 2}, true, false};
    auto cycle = krhf_cycle_open(h.frame, HydrogenCell::basis, mesh, 0, 0.1);
    krhf_cycle_fock(*cycle);
    const double first = krhf_cycle_energy(*cycle);
    // With unchanged orbitals, neither density nor J/K may accumulate.
    krhf_cycle_density(*cycle);
    krhf_cycle_fock(*cycle);
    EXPECT_NEAR(krhf_cycle_energy(*cycle), first, 1e-12);
}

TEST(KpointHf, KuhfCycleDeltaStartsAtInfinity)
{
    HydrogenCell h;
    auto cycle = cpu::scf::internal::kuhf_cycle_open(h.frame, HydrogenCell::basis, h.mesh, 1, 0, 0);
    EXPECT_EQ(kuhf_cycle_delta(*cycle), std::numeric_limits<double>::infinity());
    EXPECT_EQ(kuhf_cycle_delta(*cycle), 0);
}

TEST(KpointHf, KuhfCycleOpenRejectsOccupationOfDiscardedOverlapMode)
{
    // Nearly coincident H centers have two AOs but only one independent
    // Bloch orbital at Gamma. The triplet cannot fit in the retained space.
    cpu::Frame frame(2);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = frame.span(kAtom_y)[i] = 0;
        frame.span(kAtom_z)[i] = i * 1e-5 * units::kBohrInAngstrom;
    }
    frame.box = cpu::Box::cubic(4 * units::kBohrInAngstrom);
    const ATV::electronic::MonkhorstPack mesh{{1, 1, 1}, true, false};
    using namespace cpu::scf::internal;
    const auto basis = cpu::scf::BasisSet::STO3G;
    ASSERT_EQ(kuhf_assemble(frame, basis, mesh, 1, 1, 0).nmo, std::vector<int>{1});
    EXPECT_THROW(kuhf_cycle_open(frame, basis, mesh, 2, 0, 0), std::runtime_error);
}

TEST(KpointHf, KrhfCycleFockKeepsEvaluatedFillingAfterDensityUpdate)
{
    using namespace cpu::scf::internal;
    HydrogenCell h;
    const ATV::electronic::MonkhorstPack mesh{{1, 1, 2}, true, false};
    auto cycle = krhf_cycle_open(h.frame, HydrogenCell::basis, mesh, 0, 0.2);
    krhf_cycle_fock(*cycle);
    const auto snapshot = krhf_cycle_filling(*cycle);
    ASSERT_TRUE(snapshot.mu);
    EXPECT_GT(snapshot.entropy, 0);
    krhf_cycle_diagonalize(*cycle);
    krhf_cycle_density(*cycle);
    EXPECT_GT(krhf_cycle_residual(*cycle), 1e-10);
    const auto& evaluated = krhf_cycle_filling(*cycle);
    EXPECT_EQ(snapshot.occupations, evaluated.occupations);
    EXPECT_EQ(snapshot.mu, evaluated.mu);
    EXPECT_EQ(snapshot.entropy, evaluated.entropy);
}

TEST(KpointHf, EwaldNuclearAddsTheCellGradientOnce)
{
    // PySCF 2.15.1 grad.krhf.grad_nuc, H2 in a 4 Bohr cube, precision 1e-8.
    const double z[] = {1, 1};
    const double r[][3] = {{.13, .28, .31}, {.42, .51, 1.66}};
    const auto lengths = cpu::Box::cubic(4.);
    const double expected[] = {.09722363430366084, .07726320286924986, .3764830820263404};
    double gradient[6] = {1, 1, 1, 1, 1, 1};
    ewald_nuclear(z, r, 2, lengths, 1e-8, gradient);
    for (int d = 0; d < 3; ++d)
    {
        EXPECT_NEAR(gradient[d], 1 + expected[d], 1e-9);
        EXPECT_NEAR(gradient[3 + d], 1 - expected[d], 1e-9);
    }
}

namespace
{
// PySCF 2.15.1 FFTDF, Gamma H4/STO-3G, 6 Bohr cube, 47^3, Ewald exchange.
// norm(mf.get_grad(C,occ)) for the core guess before the first Fock update.
struct OrbitalGradient : ::testing::Test
{
    cpu::Frame frame{4};
    const electronic::MonkhorstPack mesh{{1, 1, 1}, false, false};
    static constexpr auto basis = cpu::scf::BasisSet::STO3G;

    void SetUp() override
    {
        const double xyz[][3] = {{.11, .23, .39}, {.55, .31, 1.87}, {2.68, 2.03, .38}, {3.03, 2.4, 2.31}};
        frame.box = cpu::Box::cubic(6 * units::kBohrInAngstrom);
        for (int i = 0; i < 4; ++i)
        {
            frame.span(kAtom_atomic_number)[i] = 1;
            frame.span(kAtom_x)[i] = xyz[i][0] * units::kBohrInAngstrom;
            frame.span(kAtom_y)[i] = xyz[i][1] * units::kBohrInAngstrom;
            frame.span(kAtom_z)[i] = xyz[i][2] * units::kBohrInAngstrom;
        }
    }
};
} // namespace

TEST_F(OrbitalGradient, KrhfCycleResidualUsesEvaluatedOrbitals)
{
    using namespace cpu::scf::internal;
    auto cycle = krhf_cycle_open(frame, basis, mesh, 0, 0, std::array{47, 47, 47});
    krhf_cycle_fock(*cycle);
    krhf_cycle_diagonalize(*cycle);
    krhf_cycle_density(*cycle);
    EXPECT_NEAR(krhf_cycle_residual(*cycle), .07748109660990536, 1e-8);
}

TEST_F(OrbitalGradient, KuhfCycleResidualJoinsBothEvaluatedSpins)
{
    using namespace cpu::scf::internal;
    auto cycle = kuhf_cycle_open(frame, basis, mesh, 3, 1, 0, std::array{47, 47, 47});
    kuhf_cycle_fock(*cycle);
    kuhf_cycle_diagonalize(*cycle);
    kuhf_cycle_density(*cycle);
    EXPECT_NEAR(kuhf_cycle_residual(*cycle), .0800850262891927, 1e-8);
}

namespace
{
// PySCF 2.15.1 FFTDF, bare H/STO-3G, precision 1e-8, Ewald exchange,
// k = (±1/4,0,0), core guess, no DIIS, dE < 1e-11 Ha, orbital norm < 1e-8.
// Start from get_fock(dm=make_rdm1()) after kernel() so one Fock evaluation
// tests the full derivative without iterating. Stored as (real, imaginary)
// pairs in spin, k, AO row, AO column order for KRHF then KUHF.
struct TiltedHydrogen
{
    cpu::Frame frame;
    const electronic::MonkhorstPack mesh{{2, 1, 1}, false, false};
    static constexpr auto basis = cpu::scf::BasisSet::STO3G;
    std::vector<std::complex<double>> fock;

    TiltedHydrogen(double length, std::span<const Vec3> xyz, size_t filling) : frame(static_cast<int>(xyz.size()))
    {
        Mat3 tilt{};
        tilt(0, 0) = 1.;
        tilt(0, 1) = .063;
        tilt(0, 2) = -.041;
        tilt(1, 1) = 1.02;
        tilt(1, 2) = .052;
        tilt(2, 2) = 1.04;
        frame.box = cpu::Box(tilt * (length * units::kBohrInAngstrom));
        for (size_t i = 0; i < xyz.size(); ++i)
        {
            const auto r = tilt * xyz[i];
            frame.span(kAtom_atomic_number)[i] = 1;
            frame.span(kAtom_x)[i] = r[0] * units::kBohrInAngstrom;
            frame.span(kAtom_y)[i] = r[1] * units::kBohrInAngstrom;
            frame.span(kAtom_z)[i] = r[2] * units::kBohrInAngstrom;
        }
        using Matrices = std::array<std::vector<std::array<double, 2>>, 2>;
        const auto matrices = atv_test::Reference::load<Matrices>("kpoint_hf_stress_fock");
        for (const auto& [re, im] : matrices.at(filling))
            fock.emplace_back(re, im);
    }

    // -d(kernel())/d(strain)/volume at fixed fractional positions and k.
    // Symmetric half shear, Richardson extrapolation of central differences
    // at 0.001 and 0.0005. Order xx, yy, zz, xy, xz, yz [Ha/Bohr³].
    void expect_stress(const std::array<double, 6>& expected) const
    {
        const auto pressure = cpu::scf::internal::kpoint_pressure(frame);
        constexpr double b = units::kBohrInAngstrom;
        for (size_t d = 0; d < expected.size(); ++d)
            EXPECT_NEAR(pressure[d] * b * b * b / units::kHartreeInEv, expected[d], 2e-6) << d;
    }
};
} // namespace

TEST(KpointHf, PublishKpointStressMatchesTiltedKrhf)
{
    using namespace cpu::scf::internal;
    const Vec3 xyz[] = {{.13, .28, .31}, {.42, .51, 1.66}};
    TiltedHydrogen h(4., xyz, 0);
    auto cycle = krhf_cycle_open(h.frame, TiltedHydrogen::basis, h.mesh, 0, 0., std::array{31, 33, 35},
                                 KpointDerivative::Stress, h.fock);
    krhf_cycle_fock(*cycle);
    publish_kpoint_stress(h.frame, *cycle);
    EXPECT_NEAR(krhf_cycle_energy(*cycle), -1.4526943735029951, 1e-6);
    h.expect_stress({-0.001449871402450481, -0.005694712586046078, -0.0047742972024858235, -0.0001773517139358867,
                     0.0006523480262885067, 0.000502127396247205});
}

TEST(KpointHf, PublishKpointStressMatchesTiltedKuhf)
{
    using namespace cpu::scf::internal;
    const Vec3 xyz[] = {{.11, .23, .39}, {.55, .31, 1.87}, {2.68, 2.03, .38}, {3.03, 2.4, 2.31}};
    TiltedHydrogen h(6., xyz, 1);
    auto cycle = kuhf_cycle_open(h.frame, TiltedHydrogen::basis, h.mesh, 6, 2, 0, std::array{47, 49, 51},
                                 KpointDerivative::Stress, h.fock);
    kuhf_cycle_fock(*cycle);
    publish_kpoint_stress(h.frame, *cycle);
    EXPECT_NEAR(kuhf_cycle_energy(*cycle), -1.9232200211893713, 1e-6);
    h.expect_stress({0.00022237132410780992, -0.0006845281985506012, 0.0018664576459917965, 6.873401152115488e-05,
                     2.7665693914909027e-05, 0.00027428753747059793});
}

TEST(KpointHf, KuhfCycleOpenRejectsMissingSpinBlock)
{
    using namespace cpu::scf::internal;
    HydrogenCell h;
    const std::array<std::complex<double>, 1> alpha{};
    EXPECT_THROW(kuhf_cycle_open(h.frame, HydrogenCell::basis, h.mesh, 1, 0, 0, std::array{3, 3, 3},
                                 KpointDerivative::None, alpha),
                 std::invalid_argument);
}
