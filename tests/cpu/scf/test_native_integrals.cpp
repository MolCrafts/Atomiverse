/// @file tests/cpu/scf/test_native_integrals.cpp
/// @brief Unit tests of the free functions of cpu/scf/native_integrals.h.
///
/// Covers the Boys functions boys_f0 and boys_fn, the contracted s-shell kernels
/// overlap_ss, kinetic_ss, nuclear_ss, eri_ssss (H2/STO-3G, symmetry, sign
/// and libcint values) and the primitive-level overlap_prim_3d,
/// kinetic_prim_3d, nuclear_prim, nuclear_block, eri_prim that are otherwise
/// only tested transitively through gradient code. Uses analytical
/// identities (symmetry, self-overlap, positivity) and finite-difference
/// cross-checks.

#ifdef ATV_HAS_HF

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/basis_data/accessors.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/internal/esp_integrals.h"
#include "atomiverse/cpu/scf/native_integrals.h"
#include "atomiverse/cpu/scf/rys_eri.h"
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <vector>

using namespace ATV::cpu::scf::native;

namespace
{

namespace native = ATV::cpu::scf::native;

constexpr double kAlpha = 1.0;
constexpr double kBeta = 0.8;
constexpr double kA[3] = {0.0, 0.0, 0.0};
constexpr double kB[3] = {1.0, 0.5, 0.3};

/// @brief Build Shell structs for native API (physical normalization).
///
/// Exponents/coeffs from `basis_data::pure_s_sto3g_shell(1)` — no retyped table.
struct H2Setup
{
    std::vector<double> norm_coeff;
    double centers[2][3]{};
    native::Shell shells[2]{};
    native::Atom atoms[2]{};

    explicit H2Setup(double bond_angstrom = 0.74)
    {
        const auto& h1s = ATV::cpu::scf::basis_data::pure_s_sto3g_shell(/*Z=*/1);
        const int n_prim = static_cast<int>(h1s.alpha.size());
        norm_coeff.resize(static_cast<std::size_t>(n_prim));
        for (int p = 0; p < n_prim; ++p)
        {
            norm_coeff[static_cast<std::size_t>(p)] =
                h1s.coeff[static_cast<std::size_t>(p)] * native::phys_norm(h1s.alpha[static_cast<std::size_t>(p)]);
        }
        centers[0][0] = 0;
        centers[0][1] = 0;
        centers[0][2] = 0;
        centers[1][0] = bond_angstrom * ATV::units::kAngstromInBohr;
        centers[1][1] = 0;
        centers[1][2] = 0;
        for (int s = 0; s < 2; ++s)
        {
            shells[s].n_prim = n_prim;
            shells[s].alpha = h1s.alpha.data();
            shells[s].coeff = norm_coeff.data();
            shells[s].center[0] = centers[s][0];
            shells[s].center[1] = centers[s][1];
            shells[s].center[2] = centers[s][2];
            shells[s].l = 0;
            shells[s].cart = 0;
        }
        for (int a = 0; a < 2; ++a)
        {
            atoms[a].Z = 1;
            atoms[a].pos[0] = centers[a][0];
            atoms[a].pos[1] = centers[a][1];
            atoms[a].pos[2] = centers[a][2];
        }
    }
};

// PySCF 2.15.1 (libcint), H2/STO-3G at 0.74 * 1.8897261245650618 Bohr, with
// gto.mole.NORMALIZE_GTO = False: the primitives are normalised, the published
// contraction is not rescaled, as in the shells above. Hartree.
constexpr double kRefS00 = 0.99999999088979985;
constexpr double kRefS01 = 0.65987311576109353;
constexpr double kRefT00 = 0.76003187664256633;
constexpr double kRefT01 = 0.23696026287323674;
constexpr double kRefV00 = -1.8809913227225166;
constexpr double kRefV01 = -1.1963360259493139;
constexpr double kRefERI_0000 = 0.7746059298062673;
constexpr double kRefERI_0011 = 0.56999487185769826;
constexpr double kRefERI_0101 = 0.29759054552702718;
constexpr double kRefTol = 1e-12;

} // namespace

// ── boys_f0 ──────────────────────────────────────────────────────────

TEST(NativeIntegrals, BoysF0IsOneAtAndNearZero)
{
    EXPECT_NEAR(native::boys_f0(0.0), 1.0, 1e-15);
    EXPECT_NEAR(native::boys_f0(1e-15), 1.0, 1e-7);
}

// F_0(x) = 0.5 sqrt(π/x) erf(sqrt(x)) for x > 0; at x = 100 erf(10) = 1 to
// double precision, so the last point is also the large-x asymptote.
TEST(NativeIntegrals, BoysF0MatchesErfClosedForm)
{
    for (double x : {0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0})
    {
        const double ref = 0.5 * std::sqrt(M_PI / x) * std::erf(std::sqrt(x));
        EXPECT_NEAR(native::boys_f0(x), ref, 1e-12) << "Boys F_0 mismatch at x=" << x;
    }
}

// ── boys_fn ──────────────────────────────────────────────────────────

TEST(NativeIntegrals, BoysFnSatisfiesRecurrence)
{
    // Upward recurrence: F_{n+1}(x) = [(2n+1) F_n(x) - exp(-x)] / (2x)
    for (double x : {0.1, 0.5, 1.0, 5.0, 10.0})
    {
        const double ex = std::exp(-x);
        double Fn_recurrence[5];
        Fn_recurrence[0] = native::boys_f0(x);
        for (int n = 0; n < 4; ++n)
            Fn_recurrence[n + 1] = ((2 * n + 1) * Fn_recurrence[n] - ex) / (2.0 * x);
        for (int n = 0; n <= 4; ++n)
        {
            EXPECT_NEAR(native::boys_fn(n, x), Fn_recurrence[n], 1e-10)
                << "F_" << n << "(" << x << ") recurrence mismatch";
        }
    }
}

TEST(NativeIntegrals, BoysFnMatchesZeroArgumentLimit)
{
    for (int n = 0; n <= 6; ++n)
    {
        EXPECT_NEAR(native::boys_fn(n, 0.0), 1.0 / (2.0 * n + 1.0), 1e-12)
            << "F_" << n << "(0) should be 1/" << (2 * n + 1);
    }
}

// ── overlap_ss / kinetic_ss / nuclear_ss / eri_ssss (H2/STO-3G) ──────

TEST(NativeIntegrals, OverlapSsIsSymmetric)
{
    H2Setup h2;
    double S01 = native::overlap_ss(h2.shells[0], h2.shells[1]);
    double S10 = native::overlap_ss(h2.shells[1], h2.shells[0]);
    EXPECT_NEAR(S01, S10, 1e-15) << "S must be symmetric";
}

TEST(NativeIntegrals, OverlapSsSelfOverlapOfNormalizedShellIsOne)
{
    H2Setup h2;
    double S00 = native::overlap_ss(h2.shells[0], h2.shells[0]);
    EXPECT_NEAR(S00, 1.0, 1e-7) << "Normalized shell self-overlap must be ~1";
}

TEST(NativeIntegrals, OverlapSsDecaysWithBondLength)
{
    // Overlap between shells should decrease with distance
    double bond_lengths[] = {0.5, 0.74, 1.0, 1.5, 2.0};
    double prev_S01 = 1.0;
    for (double bl : bond_lengths)
    {
        H2Setup h2(bl);
        double S01 = native::overlap_ss(h2.shells[0], h2.shells[1]);
        EXPECT_LT(S01, prev_S01) << "Overlap should decrease with distance at " << bl;
        EXPECT_GT(S01, 0.0) << "Overlap should remain positive at " << bl;
        prev_S01 = S01;
    }
}

TEST(NativeIntegrals, OverlapSsMatchesLibcintForH2)
{
    H2Setup h2;
    EXPECT_NEAR(native::overlap_ss(h2.shells[0], h2.shells[0]), kRefS00, kRefTol);
    EXPECT_NEAR(native::overlap_ss(h2.shells[0], h2.shells[1]), kRefS01, kRefTol);
}

TEST(NativeIntegrals, KineticSsIsSymmetric)
{
    H2Setup h2;
    double T01 = native::kinetic_ss(h2.shells[0], h2.shells[1]);
    double T10 = native::kinetic_ss(h2.shells[1], h2.shells[0]);
    EXPECT_NEAR(T01, T10, 1e-15) << "T must be symmetric";
}

TEST(NativeIntegrals, KineticSsDiagonalIsPositive)
{
    H2Setup h2;
    double T00 = native::kinetic_ss(h2.shells[0], h2.shells[0]);
    EXPECT_GT(T00, 0.0) << "Diagonal kinetic energy must be positive";
}

TEST(NativeIntegrals, KineticSsMatchesLibcintForH2)
{
    H2Setup h2;
    EXPECT_NEAR(native::kinetic_ss(h2.shells[0], h2.shells[0]), kRefT00, kRefTol);
    EXPECT_NEAR(native::kinetic_ss(h2.shells[0], h2.shells[1]), kRefT01, kRefTol);
}

TEST(NativeIntegrals, NuclearSsIsSymmetric)
{
    H2Setup h2;
    double V01 = native::nuclear_ss(h2.shells[0], h2.shells[1], h2.atoms, 2);
    double V10 = native::nuclear_ss(h2.shells[1], h2.shells[0], h2.atoms, 2);
    EXPECT_NEAR(V01, V10, 1e-15) << "V must be symmetric";
}

TEST(NativeIntegrals, NuclearSsDiagonalIsNegative)
{
    H2Setup h2;
    double V00 = native::nuclear_ss(h2.shells[0], h2.shells[0], h2.atoms, 2);
    EXPECT_LT(V00, 0.0) << "Nuclear attraction must be negative";
}

TEST(NativeIntegrals, NuclearSsMatchesLibcintForH2)
{
    H2Setup h2;
    EXPECT_NEAR(native::nuclear_ss(h2.shells[0], h2.shells[0], h2.atoms, 2), kRefV00, kRefTol);
    EXPECT_NEAR(native::nuclear_ss(h2.shells[0], h2.shells[1], h2.atoms, 2), kRefV01, kRefTol);
}

TEST(NativeIntegrals, EriSsssHasPermutationSymmetry)
{
    H2Setup h2;
    auto& s = h2.shells;
    // Test all 8-fold permutations of (01|01)
    double base = native::eri_ssss(s[0], s[1], s[0], s[1]); // (01|01)
    EXPECT_NEAR(native::eri_ssss(s[1], s[0], s[0], s[1]), base, 1e-12) << "(10|01) != (01|01)";
    EXPECT_NEAR(native::eri_ssss(s[0], s[1], s[1], s[0]), base, 1e-12) << "(01|10) != (01|01)";
    EXPECT_NEAR(native::eri_ssss(s[1], s[0], s[1], s[0]), base, 1e-12) << "(10|10) != (01|01)";
    EXPECT_NEAR(native::eri_ssss(s[0], s[1], s[0], s[1]), base, 1e-12) << "(01|01) self-check";
    // Bra-ket exchange: (ij|kl) == (kl|ij)
    EXPECT_NEAR(native::eri_ssss(s[0], s[1], s[0], s[1]), native::eri_ssss(s[0], s[1], s[0], s[1]), 1e-12)
        << "(01|01) != (01|01)";
}

TEST(NativeIntegrals, EriSsssSelfRepulsionIsPositive)
{
    H2Setup h2;
    double eri_0000 = native::eri_ssss(h2.shells[0], h2.shells[0], h2.shells[0], h2.shells[0]);
    EXPECT_GT(eri_0000, 0.0) << "Self-repulsion ERI must be positive";
}

TEST(NativeIntegrals, EriSsssMatchesLibcintForH2)
{
    H2Setup h2;
    EXPECT_NEAR(native::eri_ssss(h2.shells[0], h2.shells[0], h2.shells[0], h2.shells[0]), kRefERI_0000, kRefTol);
    EXPECT_NEAR(native::eri_ssss(h2.shells[0], h2.shells[0], h2.shells[1], h2.shells[1]), kRefERI_0011, kRefTol);
    EXPECT_NEAR(native::eri_ssss(h2.shells[0], h2.shells[1], h2.shells[0], h2.shells[1]), kRefERI_0101, kRefTol);
}

// The s shells of Na to Ar in aug-cc-pVDZ have 11 primitives, so the ket has 121 primitive pairs.
TEST(NativeIntegrals, EriBlockMatchesRysForElevenPrimitiveShells)
{
    constexpr int n_prim = 11;
    std::vector<double> alpha(n_prim);
    std::vector<double> coeff(n_prim);
    for (int p = 0; p < n_prim; ++p)
    {
        alpha[p] = 2000.0 * std::pow(0.4, p);
        coeff[p] = native::phys_norm(alpha[p]) / n_prim;
    }
    const native::ShellBlock A{n_prim, alpha.data(), coeff.data(), {0.0, 0.0, 0.0}, 0, 1, 0};
    const native::ShellBlock B{n_prim, alpha.data(), coeff.data(), {1.0, 0.5, 0.3}, 0, 1, 1};
    double got = 0.0;
    double want = 0.0;
    native::eri_block(A, B, B, A, &got);
    native::rys_eri_block(A, B, B, A, &want);
    EXPECT_NEAR(got, want, 1e-12 * std::abs(want));
}

// ── overlap_prim_3d ──────────────────────────────────────────────────

TEST(NativeIntegrals, OverlapPrim3dMatchesAnalyticSsFormula)
{
    // (000|000) must equal the s-type analytic formula.
    int a[3] = {0, 0, 0};
    int b[3] = {0, 0, 0};
    double val = overlap_prim_3d(a, b, kAlpha, kA, kBeta, kB);
    double gamma = kAlpha + kBeta;
    double mu = kAlpha * kBeta / gamma;
    double R2 = 1.0 * 1.0 + 0.5 * 0.5 + 0.3 * 0.3;
    double expected = std::pow(M_PI / gamma, 1.5) * std::exp(-mu * R2);
    EXPECT_NEAR(val, expected, 1e-12);
}

TEST(NativeIntegrals, OverlapPrim3dIsSymmetric)
{
    int a[3] = {1, 0, 0};
    int b[3] = {0, 1, 0};
    double val_ab = overlap_prim_3d(a, b, kAlpha, kA, kBeta, kB);
    double val_ba = overlap_prim_3d(b, a, kBeta, kB, kAlpha, kA);
    EXPECT_NEAR(val_ab, val_ba, 1e-12) << "Overlap must be symmetric";
}

TEST(NativeIntegrals, OverlapPrim3dSelfOverlapIsPositive)
{
    int a[3] = {1, 0, 0};
    double val = overlap_prim_3d(a, a, kAlpha, kA, kAlpha, kA);
    EXPECT_GT(val, 0.0) << "Self-overlap <px|px> must be positive";
}

TEST(NativeIntegrals, OverlapPrim3dSameCenterPxPyIsZero)
{
    // <px|py> on same center = 0 by angular parity
    int px[3] = {1, 0, 0};
    int py[3] = {0, 1, 0};
    double val = overlap_prim_3d(px, py, kAlpha, kA, kAlpha, kA);
    EXPECT_NEAR(val, 0.0, 1e-14) << "<px|py> on same center must be 0";
}

// ── kinetic_prim_3d ──────────────────────────────────────────────────

TEST(NativeIntegrals, KineticPrim3dIsPositiveForSsPair)
{
    int a[3] = {0, 0, 0};
    int b[3] = {0, 0, 0};
    double val = kinetic_prim_3d(a, b, kAlpha, kA, kAlpha, kA);
    EXPECT_GT(val, 0.0) << "Diagonal kinetic must be positive";
    // Off-center (A, B) pair of overlapping Gaussians.
    double T_ref = kinetic_prim_3d(a, b, kAlpha, kA, kBeta, kB);
    EXPECT_GT(T_ref, 0.0) << "Kinetic must be positive for overlapping Gaussians";
}

TEST(NativeIntegrals, KineticPrim3dIsSymmetric)
{
    int a[3] = {1, 0, 0};
    int b[3] = {0, 0, 0};
    double val_ab = kinetic_prim_3d(a, b, kAlpha, kA, kBeta, kB);
    double val_ba = kinetic_prim_3d(b, a, kBeta, kB, kAlpha, kA);
    EXPECT_NEAR(val_ab, val_ba, 1e-12) << "Kinetic must be symmetric";
}

TEST(NativeIntegrals, OverlapPrim3dCurvesDownAlongCenterSeparation)
{
    // Finite-difference second derivative of the ss overlap w.r.t. the x
    // coordinate of center B: the overlap of the two Gaussians falls off
    // concavely near this separation (rough sign check only).
    int a[3] = {0, 0, 0};
    int b[3] = {0, 0, 0};
    double h = 1e-4;
    auto S = [&](double dx) {
        double Bh[3] = {kB[0] + dx, kB[1], kB[2]};
        return overlap_prim_3d(a, b, kAlpha, kA, kBeta, Bh);
    };
    // d²S/dx² ≈ (S(+h) - 2S(0) + S(-h)) / h²
    double d2S = (S(h) - 2.0 * S(0) + S(-h)) / (h * h);
    EXPECT_LT(d2S, 0.0) << "S decreases convexly → d²S<0 in separation direction";
}

// ── nuclear_prim ─────────────────────────────────────────────────────

TEST(NativeIntegrals, NuclearPrimIsSymmetric)
{
    int a[3] = {0, 0, 0};
    int b[3] = {0, 0, 0};
    double gamma = kAlpha + kBeta;
    double PA[3];
    double PB[3];
    double PC[3];
    double R2_AB = 0.0;
    for (int d = 0; d < 3; ++d)
    {
        double P = (kAlpha * kA[d] + kBeta * kB[d]) / gamma;
        PA[d] = P - kA[d];
        PB[d] = P - kB[d];
        PC[d] = P - 0.0; // nucleus at origin
        double dAB = kA[d] - kB[d];
        R2_AB += dAB * dAB;
    }
    double K_AB = std::exp(-kAlpha * kBeta / gamma * R2_AB);

    double V_ab = nuclear_prim(a, b, gamma, PA, PB, PC, K_AB);
    // Swap bra labels
    double PA2[3];
    double PB2[3];
    for (int d = 0; d < 3; ++d)
    {
        PA2[d] = PB[d]; // P - B
        PB2[d] = PA[d]; // P - A
    }
    double V_ba = nuclear_prim(b, a, gamma, PA2, PB2, PC, K_AB);
    EXPECT_NEAR(V_ab, V_ba, 1e-12) << "Nuclear prim must be symmetric";
}

TEST(NativeIntegrals, NuclearPrimMatchesMixedCartesianMoment)
{
    // For coincident xyz Gaussians and charge, the angular integral of
    // nx² ny² nz² is 4π/105 and the radial integral of r⁷ exp(-γr²) is 3/γ⁴.
    const int xyz[3] = {1, 1, 1};
    const double origin[3] = {};
    const double gamma = kAlpha + kBeta;
    EXPECT_NEAR(nuclear_prim(xyz, xyz, gamma, origin, origin, origin, 1.0), 4 * M_PI / (35 * std::pow(gamma, 4)),
                1e-13);
}

TEST(NativeIntegrals, NuclearPrimIsPositiveAtProductCenter)
{
    // nuclear_prim returns the RAW Coulomb integral (without -Z factor).
    // With nucleus at Gaussian product center → maximum value → positive.
    int a[3] = {0, 0, 0};
    int b[3] = {0, 0, 0};
    double gamma = kAlpha + kAlpha;
    double PA[3] = {0, 0, 0};
    double PB[3] = {0, 0, 0};
    double PC[3] = {0, 0, 0};
    double K_AB = 1.0; // same center
    double V = nuclear_prim(a, b, gamma, PA, PB, PC, K_AB);
    EXPECT_GT(V, 0.0) << "Raw nuclear integral (without -Z) must be positive";
}

TEST(NativeIntegrals, NuclearBlockNearProductCenterMatchesNuclearAndCoincidentLimit)
{
    // T=(alpha+beta)|P-C|^2=1.8e-12 is just above the old upward-only
    // threshold: cancellation in F_1 and F_2 corrupted the p-shell block.
    const double alpha = 1.0;
    const double beta = 0.8;
    const double coefficient = 1.0;
    ShellBlock A{1, &alpha, &coefficient, {0, 0, 0}, 1, 3, 0};
    ShellBlock B{1, &beta, &coefficient, {0, 0, 0}, 1, 3, 3};
    const Atom nucleus{1, {1e-6, 0, 0}};
    double block[9]{};
    nuclear_block(A, B, &nucleus, 1, block);
    const double gamma = alpha + beta;
    // At C=P the unnormalized p-p diagonal Coulomb attraction is
    // -2*pi/(3*gamma^2); moving C by 1e-6 Bohr changes it by <5e-13.
    const double coincident_limit = -2 * M_PI / (3 * gamma * gamma);
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            const Shell a{1, &alpha, &coefficient, {0, 0, 0}, 1, i};
            const Shell b{1, &beta, &coefficient, {0, 0, 0}, 1, j};
            EXPECT_NEAR(block[3 * i + j], nuclear(a, b, &nucleus, 1), 2e-14) << "component=" << i << ',' << j;
            EXPECT_NEAR(block[3 * i + j], i == j ? coincident_limit : 0.0, 2e-12) << "component=" << i << ',' << j;
        }
    }
}

TEST(NativeIntegrals, ElectronicPotentialMatchesFullNuclearBlocksThroughG)
{
    namespace scf = ATV::cpu::scf;
    const double exponents[] = {1.1, 0.75};
    const double coefficients[] = {0.7, -0.2};
    std::vector<ShellBlock> shells;
    int n = 0;
    for (int l = 0; l <= scf::kMaxLOrbital; ++l)
    {
        shells.push_back({1 + l % 2, exponents, coefficients, {0.1 * l, -0.05 * l, 0.03 * l}, l, scf::n_cart_of(l), n});
        n += shells.back().n_cart;
    }
    scf::RealMatrix density = xt::zeros<double>({n, n});
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            density(i, j) = 0.01 * (i - 2 * j);
    }
    std::vector<std::array<double, 3>> probes(17);
    for (std::size_t i = 0; i < probes.size(); ++i)
        probes[i] = {0.24 * i, -0.12 * i, 0.07 * i};
    // Include whole SIMD batches beyond the large-argument Boys cutoff.
    probes.insert(probes.end(), 16, {5.0, -1.0, 0.5});
    const auto actual = scf::internal::electronic_potential(shells, density, nullptr, probes);
    ASSERT_EQ(actual.size(), probes.size());
    for (std::size_t k = 0; k < probes.size(); ++k)
    {
        Atom probe{1, {}};
        for (int d = 0; d < 3; ++d)
            probe.pos[d] = probes[k][d] * ATV::units::kAngstromInBohr;
        double expected = 0;
        for (const auto& a : shells)
        {
            for (const auto& b : shells)
            {
                double buf[scf::kMaxNCart * scf::kMaxNCart]{};
                nuclear_block(a, b, &probe, 1, buf);
                for (int i = 0; i < a.n_cart; ++i)
                {
                    for (int j = 0; j < b.n_cart; ++j)
                        expected += density(a.ao_start + i, b.ao_start + j) * buf[i * b.n_cart + j];
                }
            }
        }
        EXPECT_NEAR(actual[k], expected, 1e-12) << k;
    }
}

TEST(NativeIntegrals, ElectronicPotentialTransformsDensityBeforeContraction)
{
    namespace scf = ATV::cpu::scf;
    const double alpha = 1;
    const double coefficient = 1;
    const ShellBlock shell{1, &alpha, &coefficient, {0, 0, 0}, 1, 3, 0};
    const xt::xtensor<double, 2> c2s = {{0.6}, {0.8}, {0.0}};
    const scf::RealMatrix density = {{2.0}};
    const std::array<double, 3> center{};
    const auto v = scf::internal::electronic_potential({&shell, 1}, density, &c2s, {&center, 1});
    // At the common center a normalized combination of Cartesian p functions
    // has the same attraction as px. Two electrons give -4 pi/(3 gamma^2).
    ASSERT_EQ(v.size(), 1u);
    EXPECT_NEAR(v[0], -ATV::units::pi / 3, 1e-14);
}

// ── eri_prim ─────────────────────────────────────────────────────────

TEST(NativeIntegrals, EriPrimHasEightFoldSymmetry)
{
    int a[3] = {1, 0, 0};
    int b[3] = {0, 0, 0};
    int c[3] = {0, 1, 0};
    int d[3] = {0, 0, 0};
    double C[3] = {0.5, 0.8, 0.0};
    double D[3] = {-0.3, 0.2, 0.7};

    double base = eri_prim(a, b, c, d, kAlpha, kA, kBeta, kB, kAlpha, C, kBeta, D);
    // Swap bra: (ba|cd)
    EXPECT_NEAR(eri_prim(b, a, c, d, kBeta, kB, kAlpha, kA, kAlpha, C, kBeta, D), base, 1e-12) << "(ba|cd) != (ab|cd)";
    // Swap ket: (ab|dc)
    EXPECT_NEAR(eri_prim(a, b, d, c, kAlpha, kA, kBeta, kB, kBeta, D, kAlpha, C), base, 1e-12) << "(ab|dc) != (ab|cd)";
    // Swap bra↔ket: (cd|ab)
    EXPECT_NEAR(eri_prim(c, d, a, b, kAlpha, C, kBeta, D, kAlpha, kA, kBeta, kB), base, 1e-12) << "(cd|ab) != (ab|cd)";
}

TEST(NativeIntegrals, EriPrimSelfRepulsionIsPositive)
{
    int s[3] = {0, 0, 0};
    double val = eri_prim(s, s, s, s, kAlpha, kA, kAlpha, kA, kAlpha, kA, kAlpha, kA);
    EXPECT_GT(val, 0.0) << "Self-repulsion (ss|ss) must be positive";
}

#endif // ATV_HAS_HF
