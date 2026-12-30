/// @file tests/cpu/vibration/test_phonon_dispersion.cpp
/// @brief Unit tests of `cpu::vib::PhononDispersion`
///        (cpu/vibration/phonon_dispersion.h): q-path set-up, Fourier
///        force constants C(q) and frequencies ω(q).

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>
#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#if defined(ATV_HAS_POTENTIALS) && defined(ATV_HAS_NEIGHBOR)
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cpu/vibration/phonon.h"
#endif
#include "atomiverse/cpu/vibration/phonon_dispersion.h"
#include "atomiverse/cpu/vibration/supercell.h"

using namespace ATV;
using namespace ATV::cpu::vib;

namespace
{

/// @brief 1-atom cubic cell (mass via Z=14).
cpu::Frame mono_cubic(double a)
{
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = 14;
    f.span(kAtom_mass)[0] = 28.085;
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_y)[0] = 0;
    f.span(kAtom_z)[0] = 0;
    f.span(kAtom_tag)[0] = 1;
    f.box = cpu::Box::cubic(a);
    return f;
}

/// @brief Translationally invariant on-site spring IFC for a 1×1×1 monoatomic
///        cell: Φ = k * (3I − 11ᵀ) style acoustic ASR — actually for 1 atom
///        with only self terms, acoustic modes require row-sum 0, so
///        Φ_αβ = 0 for pure acoustic. Use a finite optical-like isotropic
///        spring that still has 3 zero modes via Φ = 0 (trivial).
///
///        Better: 2×1×1 supercell of 1-atom unit with nearest-neighbour
///        springs along a that obey ASR.
///
///        Unit: 1 atom. Supercell 2×1×1 → N_sc=2.
///        Φ between 0 and 1: -k on diagonal Cartesian (same α);
///        self: +k (ASR).
xt::xtensor<double, 2> nn_spring_hessian_2x1x1(double k)
{
    // N_sc = 2, dim = 6
    xt::xtensor<double, 2> H = xt::zeros<double>({6, 6});
    for (int a = 0; a < 3; ++a)
    {
        // self
        H(a, a) = k;
        H(3 + a, 3 + a) = k;
        // cross (atom 0 ↔ atom 1)
        H(a, 3 + a) = -k;
        H(3 + a, a) = -k;
    }
    return H;
}

} // namespace

TEST(PhononDispersion, SetDiamondPathSamplesEverySegmentFromGamma)
{
    PhononDispersion path;
    path.set_diamond_path(3);
    // 5 segments × (3-1) + 1 start = 5*2 + 1 = 11 points
    ASSERT_EQ(path.qfrac().size(), 11u);
    const std::array<double, 3> gamma{0.0, 0.0, 0.0};
    const std::array<double, 3> k{0.375, 0.375, 0.75};
    EXPECT_EQ(path.qfrac().front(), gamma);
    EXPECT_EQ(path.qfrac().back(), k);
    EXPECT_THROW(path.set_diamond_path(1), std::invalid_argument);
}

TEST(PhononDispersion, SetQfracRejectsNonfiniteCoordinates)
{
    PhononDispersion path;
    EXPECT_THROW(path.set_qfrac({{0.0, std::numeric_limits<double>::infinity(), 0.0}}), std::invalid_argument);
    EXPECT_TRUE(path.qfrac().empty());
}

TEST(PhononDispersion, ComputeRejectsBadHessianShapeOrSupercell)
{
    cpu::Frame unit = mono_cubic(5.0);
    xt::xtensor<double, 2> bad = xt::zeros<double>({3, 3});
    PhononDispersion path;
    EXPECT_THROW((void)path.compute(bad, unit, 2, 1, 1), std::invalid_argument);
    EXPECT_THROW((void)path.compute(bad, unit, 0, 1, 1), std::invalid_argument);
    EXPECT_THROW((void)path.compute(bad, unit, 65536, 65536, 1), std::invalid_argument);
    EXPECT_THROW((void)path.compute(bad, unit, 65536, 65536, 1, false, true), std::invalid_argument);
}

TEST(PhononDispersion, FrequenciesAtQVanishAtGammaAndAreFiniteAtZoneBoundary)
{
    // 1-atom unit, 2×1×1 supercell, NN springs → acoustic branch at Γ is 0,
    // and finite frequency at the zone-boundary q = (0.5, 0, 0).
    cpu::Frame unit = mono_cubic(4.0);
    const double k = 10.0; // eV/Å²
    auto H = nn_spring_hessian_2x1x1(k);

    PhononDispersion path;
    auto wG = path.frequencies_at_q(H, unit, 2, 1, 1, {0.0, 0.0, 0.0});
    ASSERT_EQ(wG.size(), 3u);
    for (double w : wG)
        EXPECT_NEAR(w, 0.0, 1e-4) << "Gamma acoustic must vanish";

    auto wX = path.frequencies_at_q(H, unit, 2, 1, 1, {0.5, 0.0, 0.0});
    ASSERT_EQ(wX.size(), 3u);
    // All three Cartesian springs equal → three equal finite modes at X.
    for (double w : wX)
    {
        EXPECT_GT(w, 50.0) << "zone-boundary mode should be finite";
        EXPECT_TRUE(std::isfinite(w));
    }
    EXPECT_NEAR(wX[0], wX[1], 1e-6);
    EXPECT_NEAR(wX[1], wX[2], 1e-6);
}

TEST(PhononDispersion, ComputeUsesDefaultPathWhenQfracEmpty)
{
    cpu::Frame unit = mono_cubic(4.0);
    auto H = nn_spring_hessian_2x1x1(5.0);
    PhononDispersion path; // qfrac empty
    auto r = path.compute(H, unit, 2, 1, 1);
    EXPECT_GE(r.qfrac.size(), 5u);
    EXPECT_EQ(r.n_atoms_unit, 1);
    EXPECT_EQ(r.n_branches, 3);
    EXPECT_EQ(r.frequencies_cm.size(), r.qfrac.size());
    for (const auto& br : r.frequencies_cm)
    {
        ASSERT_EQ(br.size(), 3u);
        for (double w : br)
            EXPECT_TRUE(std::isfinite(w));
    }
}

// Analytic monatomic nearest-neighbor chain: C(q)=2k[1−cos(2πq)].
// The raw on-site supercell block is 2k, which is NOT C(X)=4k.
TEST(PhononDispersion, ForceConstantsAtQMatchesAnalyticSpringChain)
{
    const auto unit = mono_cubic(4.0);
    constexpr int cells = 4;
    constexpr double spring = 7.5; // eV/Å²; output must remain unweighted
    xt::xtensor<double, 2> H = xt::zeros<double>({12, 12});
    for (int cell = 0; cell < cells; ++cell)
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            const int a = 3 * cell + axis;
            const int b = 3 * ((cell + 1) % cells) + axis;
            H(a, a) += spring;
            H(b, b) += spring;
            H(a, b) -= spring;
            H(b, a) -= spring;
        }
    }
    PhononDispersion path;
    for (double q : {0.0, 0.125, 0.25, 0.5})
    {
        double asym = 0;
        const auto C = path.force_constants_at_q(H, unit, cells, 1, 1, {q, 0, 0}, &asym);
        const double want = 2 * spring * (1 - std::cos(2 * std::numbers::pi * q));
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
            {
                EXPECT_NEAR(C(i, j).real(), i == j ? want : 0.0, 2e-13);
                EXPECT_NEAR(C(i, j).imag(), 0.0, 2e-13);
            }
        }
        EXPECT_NEAR(asym, 0.0, 2e-13);
    }
}

// Alternating A/B chain: C_AB(q)=−k(1+exp(−2πiq)),
// C_BA=conj(C_AB), while C_AA=C_BB=2k. This also checks the imaginary
// observable, which cannot be obtained from the top-left primitive block.
TEST(PhononDispersion, ForceConstantsAtQRetainsComplexPhaseAndRawAsymmetry)
{
    cpu::Frame unit(2);
    unit.span(kAtom_atomic_number)[0] = unit.span(kAtom_atomic_number)[1] = 14;
    unit.box = cpu::Box::cubic(4.0);
    constexpr int cells = 4;
    unit.span(kAtom_x)[1] = 2;
    constexpr double spring = 3.25;
    xt::xtensor<double, 2> H = xt::zeros<double>({24, 24});
    auto bond = [&](int a, int b) {
        H(3 * a, 3 * a) += spring;
        H(3 * b, 3 * b) += spring;
        H(3 * a, 3 * b) -= spring;
        H(3 * b, 3 * a) -= spring;
    };
    for (int cell = 0; cell < cells; ++cell)
    {
        bond(2 * cell, 2 * cell + 1);
        bond(2 * cell + 1, 2 * ((cell + 1) % cells));
    }
    PhononDispersion path;
    const auto C = path.force_constants_at_q(H, unit, cells, 1, 1, {0.25, 0, 0});
    EXPECT_NEAR(C(0, 0).real(), 2 * spring, 2e-13);
    EXPECT_NEAR(C(3, 3).real(), 2 * spring, 2e-13);
    EXPECT_NEAR(std::abs(C(0, 3) - std::complex<double>(-spring, spring)), 0.0, 2e-13);
    EXPECT_NEAR(std::abs(C(3, 0) - std::conj(C(0, 3))), 0.0, 2e-13);
    // A deliberately nonsymmetric IFC proves publication is raw, with the
    // asymmetry diagnostic retaining the discarded-information magnitude.
    const auto pos = path.force_constants_at_q(H, unit, cells, 1, 1, {0.125, 0, 0});
    const auto neg = path.force_constants_at_q(H, unit, cells, 1, 1, {-0.125, 0, 0});
    const auto expected = -spring * (1.0 + std::polar(1.0, -std::numbers::pi / 4));
    EXPECT_NEAR(std::abs(pos(0, 3) - expected), 0, 2e-13);
    EXPECT_NEAR(std::abs(neg(0, 3) - std::conj(pos(0, 3))), 0, 2e-13);
    // With B half a cell to the right, B in cell +2 is closer via
    // -2. Ignoring the basis offset would incorrectly split the weight.
    H(0, 15) = 1;
    const auto shifted = path.force_constants_at_q(H, unit, cells, 1, 1, {0.125, 0, 0});
    EXPECT_NEAR(std::abs(shifted(0, 3) - expected + std::complex<double>(0, 1)), 0, 2e-13);
    H(0, 15) = 0;
    H(0, 3) += 0.02;
    double asym = 0;
    const auto raw = path.force_constants_at_q(H, unit, cells, 1, 1, {0.25, 0, 0}, &asym);
    EXPECT_NEAR((raw(0, 3) - C(0, 3)).real(), 0.02, 2e-13);
    EXPECT_NEAR(asym, 0.01, 2e-13);
}

TEST(PhononDispersion, ForceConstantsAtQAveragesEquidistantImagesInSkewCell)
{
    auto unit = mono_cubic(4);
    auto cell = unit.box.cell();
    cell(0, 1) = 3;
    unit.box.set_cell(cell);
    // b-a and b+a are inequivalent in length. Of the images of b
    // modulo (2a,2b), the shortest are b and -b.
    xt::xtensor<double, 2> H = xt::zeros<double>({12, 12});
    H(0, 3) = 2;
    PhononDispersion path;
    auto C = path.force_constants_at_q(H, unit, 2, 2, 1, {0.125, 0.125, 0});
    EXPECT_NEAR(C(0, 0).real(), std::sqrt(2.0), 2e-13);
    EXPECT_NEAR(C(0, 0).imag(), 0, 2e-13);
    // a+b maps to ±(a-b), so phases at equal q components are unity.
    H(0, 3) = 0;
    H(0, 9) = 2;
    C = path.force_constants_at_q(H, unit, 2, 2, 1, {0.125, 0.125, 0});
    EXPECT_NEAR(std::abs(C(0, 0) - 2.0), 0, 2e-13);
}

TEST(PhononDispersion, GammaFrequenciesCmSplitsOneOpticalMode)
{
    cpu::Frame unit(2);
    unit.box = cpu::Box::cubic(5);
    unit.span(kAtom_atomic_number)[0] = 11;
    unit.span(kAtom_atomic_number)[1] = 17;
    const auto h = nn_spring_hessian_2x1x1(2);
    using Tensor = std::array<std::array<double, 3>, 3>;
    const Tensor positive{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    const Tensor negative{{{-1, 0, 0}, {0, -1, 0}, {0, 0, -1}}};
    const Tensor eps{{{4, 0, 0}, {0, 4, 0}, {0, 0, 4}}};
    const auto rows = PhononDispersion{}.gamma_frequencies_cm(h, unit, 1, 1, 1, {{1, 2, 3}}, {positive, negative}, eps);
    // Gonze & Lee (1997), 5 Å Na/Cl cell, ±I, ε=4I, k=2 eV/Å².
    // CODATA 2014 and IUPAC 2013. Two k S roots and one (k + π/Ω) S, in atomic units.
    constexpr double to = 8.09616102829325e-7;
    constexpr std::array<double, 6> expected{0, 0, 0, to, to, 9.56117173014657e-7};
    ASSERT_EQ(rows.size(), 1u);
    ASSERT_EQ(rows.front().size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i)
    {
        const double w = rows.front()[i] / 219474.63111558533;
        EXPECT_NEAR(w * std::abs(w), expected[i], 1e-12);
    }
}

TEST(PhononDispersion, GammaFrequenciesCmRejectsOpenCellsAndNonfiniteForceConstants)
{
    auto unit = mono_cubic(5);
    const std::array<std::array<double, 3>, 3> eps{{{4, 0, 0}, {0, 4, 0}, {0, 0, 4}}};
    xt::xtensor<double, 2> h = xt::zeros<double>({3, 3});
    const auto solve = [&] {
        return PhononDispersion{}.gamma_frequencies_cm(h, unit, 1, 1, 1, {{1, 0, 0}}, {{}}, eps);
    };
    unit.box = cpu::Box(Mat3::diagonal(5, 5, 5), {true, true, false});
    EXPECT_THROW(solve(), std::invalid_argument);
    unit.box = cpu::Box{};
    EXPECT_THROW(solve(), std::invalid_argument);
    unit.box = cpu::Box::cubic(5);
    h(0, 0) = std::numeric_limits<double>::infinity();
    EXPECT_THROW(solve(), std::invalid_argument);
}

TEST(PhononDispersion, ComputeFromCartesianSplitsSignedSpringOverTiedImages)
{
    auto unit = mono_cubic(4);
    unit.span(kAtom_atomic_number)[0] = 6;
    const auto repeated = expand_supercell(unit, 2, 1, 1);
    // Two folded bonds k = -1.25 eV/Å². At q=1/8, lambda =
    // 4 k sin²(pi/8) / 12.011. CODATA 2014 SI conversion to cm^-1.
    const auto h = nn_spring_hessian_2x1x1(-2.5);
    PhononDispersion path;
    path.set_qfrac({{0.125, 0, 0}});
    const auto bands = path.compute_from_cartesian(unit, repeated, h, 2, 1, 1);
    ASSERT_EQ(bands.frequencies_cm.at(0).size(), 3u);
    for (double mode : bands.frequencies_cm.front())
        EXPECT_NEAR(mode, -128.7553126444312, 1e-8 * 128.7553126444312);
}

TEST(PhononDispersion, ComputeFromCartesianRejectsInconsistentSupercell)
{
    const auto unit = mono_cubic(4);
    auto repeated = expand_supercell(unit, 2, 1, 1);
    auto h = nn_spring_hessian_2x1x1(2);
    PhononDispersion path;
    EXPECT_THROW((void)path.compute_from_cartesian(unit, repeated, h, 65536, 65536, 1), std::invalid_argument);
    EXPECT_THROW((void)path.compute_from_cartesian(unit, repeated, h, 3, 1, 1), std::invalid_argument);
    EXPECT_THROW((void)path.compute_from_cartesian(unit, repeated, h, 1, 2, 1), std::invalid_argument);
    EXPECT_THROW((void)path.compute_from_cartesian(unit, unit, h, 2, 1, 1), std::invalid_argument);
    h(5, 5) += 0.25;
    EXPECT_THROW((void)path.compute_from_cartesian(unit, repeated, h, 2, 1, 1), std::invalid_argument);
    h(5, 5) -= 0.25;
    h(0, 1) = 0.5;
    EXPECT_THROW((void)path.compute_from_cartesian(unit, repeated, h, 2, 1, 1), std::invalid_argument);
    h(0, 1) = 0;
    repeated.box = cpu::Box(repeated.box.cell(), {true, false, true});
    EXPECT_THROW((void)path.compute_from_cartesian(unit, repeated, h, 2, 1, 1), std::invalid_argument);
}

TEST(PhononDispersion, ComputeFromCartesianRejectsUnrepresentableImage)
{
    cpu::Frame unit(2);
    unit.box = cpu::Box::cubic(1);
    unit.span(kAtom_atomic_number)[0] = unit.span(kAtom_atomic_number)[1] = 6;
    unit.span(kAtom_x)[1] = 1.e12;
    PhononDispersion path;
    path.set_qfrac({{0.125, 0, 0}});
    const auto h = nn_spring_hessian_2x1x1(1);
    EXPECT_THROW((void)path.compute_from_cartesian(unit, unit, h, 1, 1, 1), std::invalid_argument);
}

namespace
{
// IUPAC 2013 masses, CODATA 2014 (Bohr = 1/1.8897261245650618 Å).
// eV/Å² to Hartree/Bohr² and sqrt(eV/Å²/amu) to cm^-1.
constexpr double chain_scale = 0.010290858417989178;
constexpr double chain_cm = 521.4709003339824;
// Diatomic spring ring. Each direction reduces to a two-site block under
// u(l,s) = v(s) exp(2πi q l) / sqrt(m_s). Use its quadratic roots and
// P_± = (D - λ_∓ I)/(λ_± - λ_∓), independent of any numerical eigensolve.
void check_chain_block(const PhononDispersionResult& modes, std::size_t q, bool transverse, double sign,
                       std::array<double, 2> springs)
{
    using Complex = std::complex<double>;
    ASSERT_TRUE(modes.dynamical_matrices);
    ASSERT_TRUE(modes.normal_modes);
    const auto& D = *modes.dynamical_matrices;
    const auto& V = *modes.normal_modes;
    const auto& w = modes.frequencies_cm.at(q);
    const auto phase = std::polar(1.0, -2 * std::numbers::pi * modes.qfrac.at(q)[0]);
    constexpr double m = 12.011;
    constexpr double M = 28.085;
    const auto [k1, k2] = springs;
    const double a = (k1 + k2) / m;
    const double d = (k1 + k2) / M;
    const Complex b = -(k1 + k2 * phase) / std::sqrt(m * M);
    const double gap = std::hypot(a - d, 2 * std::abs(b));
    const double root = (a + d + sign * gap) / 2;
    const double other = (a + d - sign * gap) / 2;
    const double expected = std::copysign(chain_cm * std::sqrt(std::abs(root)), root);
    std::vector<int> columns;
    for (int k = 0; k < 6; ++k)
    {
        if (std::abs(w[k] - expected) <= 1e-8 * std::abs(expected))
            columns.push_back(k);
    }
    ASSERT_EQ(columns.size(), transverse ? 2u : 1u);
    for (int i = 0; i < 6; ++i)
    {
        for (int j = 0; j < 6; ++j)
        {
            Complex projector{};
            if (i % 3 == j % 3 && (i % 3 != 0) == transverse)
            {
                const Complex entry = i == j ? Complex(i < 3 ? a : d) : (i < 3 ? b : std::conj(b));
                EXPECT_LE(std::abs(D(q, i, j) - chain_scale * entry), 1e-8 * chain_scale * std::abs(entry));
                projector = (entry - (i == j ? other : 0.)) / (root - other);
            }
            Complex actual{};
            Complex reversed{};
            for (int k : columns)
            {
                actual += V(q, i, k) * std::conj(V(q, j, k));
                reversed += V(q ^ 1, i, k) * std::conj(V(q ^ 1, j, k));
            }
            EXPECT_LE(std::abs(actual - projector), 1e-13 + 1e-10 * std::abs(projector));
            EXPECT_LE(std::abs(actual - std::conj(reversed)), 1e-10);
        }
    }
}

void check_chain_modes(const PhononDispersion& path, const cpu::Frame& unit, const xt::xtensor<double, 2>& h,
                       std::array<double, 2> longitudinal, std::array<double, 2> transverse)
{
    using Complex = std::complex<double>;
    const auto plain = path.compute(h, unit, 4, 1, 1);
    EXPECT_FALSE(plain.dynamical_matrices);
    EXPECT_FALSE(plain.normal_modes);
    const auto modes = path.compute(h, unit, 4, 1, 1, false, true);
    ASSERT_TRUE(modes.dynamical_matrices);
    ASSERT_TRUE(modes.normal_modes);
    const auto& D = *modes.dynamical_matrices;
    const auto& V = *modes.normal_modes;
    const std::array<std::size_t, 3> shape{path.qfrac().size(), 6, 6};
    ASSERT_EQ(D.shape(), shape);
    ASSERT_EQ(V.shape(), shape);

    for (std::size_t q = 0; q < path.qfrac().size(); ++q)
    {
        const auto& w = modes.frequencies_cm.at(q);
        ASSERT_EQ(w.size(), 6u);
        EXPECT_TRUE(std::ranges::is_sorted(w));
        for (int i = 0; i < 6; ++i)
        {
            EXPECT_NEAR(w[i], plain.frequencies_cm.at(q).at(i), 1e-10 * std::min(1., std::abs(w[i])));
            double residual_squared = 0;
            const double lambda = chain_scale * w[i] * std::abs(w[i]) / (chain_cm * chain_cm);
            for (int j = 0; j < 6; ++j)
            {
                EXPECT_LE(std::abs(D(q, i, j) - std::conj(D(q, j, i))), 1e-16);
                EXPECT_LE(std::abs(D(q, i, j) - std::conj(D(q ^ 1, i, j))), 1e-16);
                if (i % 3 != j % 3)
                {
                    EXPECT_LE(std::abs(D(q, i, j)), 1e-18);
                }
                Complex dot{};
                Complex product{};
                for (int k = 0; k < 6; ++k)
                {
                    dot += std::conj(V(q, k, i)) * V(q, k, j);
                    product += D(q, j, k) * V(q, k, i);
                }
                EXPECT_LE(std::abs(dot - (i == j ? 1. : 0.)), 1e-10);
                residual_squared += std::norm(product - lambda * V(q, j, i));
            }
            EXPECT_LT(std::sqrt(residual_squared), 1e-10 * std::abs(lambda));
        }
        for (double sign : {-1., 1.})
        {
            check_chain_block(modes, q, false, sign, longitudinal);
            check_chain_block(modes, q, true, sign, transverse);
        }
    }
}
} // namespace

TEST(PhononDispersion, ComputeResolvesComplexModesAndDegenerateSubspaces)
{
    cpu::Frame unit(2);
    unit.span(kAtom_atomic_number)[0] = 6;
    unit.span(kAtom_atomic_number)[1] = 14;
    unit.box = cpu::Box::cubic(4);
    unit.span(kAtom_x)[1] = 2;
    xt::xtensor<double, 2> h = xt::zeros<double>({24, 24});
    for (int i = 0; i < 24; ++i)
    {
        const bool intra = (i / 3) % 2 == 0;
        const double spring = i % 3 == 0 ? (intra ? 3 : -1) : (intra ? 1 : 2);
        const int j = (i + 3) % 24;
        h(i, i) += spring;
        h(j, j) += spring;
        h(i, j) = h(j, i) = -spring;
    }
    PhononDispersion path;
    // Revisit the first pair in reverse order after an interpolated pair.
    path.set_qfrac({{0.25, 0, 0}, {-0.25, 0, 0}, {-0.375, 0, 0}, {0.375, 0, 0}, {-0.25, 0, 0}, {0.25, 0, 0}});
    check_chain_modes(path, unit, h, {3., -1.}, {1., 2.});
}

#if defined(ATV_HAS_POTENTIALS) && defined(ATV_HAS_NEIGHBOR)
TEST(PhononDispersion, ComputeResolvesFiniteDisplacementLJModes)
{
    cpu::Frame unit(2);
    unit.box = cpu::Box::orthorhombic(132., 256., 256.);
    for (int i = 0; i < 2; ++i)
    {
        unit.span(kAtom_tag)[i] = i + 1;
        unit.span(kAtom_atomic_number)[i] = i == 0 ? 6 : 14;
        unit.span(kAtom_mass)[i] = i == 0 ? 12.011 : 28.085;
        unit.span(kAtom_x)[i] = 64. * i;
        unit.span(kAtom_y)[i] = unit.span(kAtom_z)[i] = 0.;
    }
    Phonon phonon(4, 1, 1);
    phonon.set_evaluator(cpu::PairLJCut{1., 50., 96.});
    phonon.set_neighbor(cpu::NeighborList<>{96., 0.3, 1, 0, true});
    phonon.build();
    const auto result = phonon.run(unit);
    PhononDispersion path;
    path.set_qfrac({{0.25, 0, 0}, {-0.25, 0, 0}, {0.375, 0, 0}, {-0.375, 0, 0}});

    // Exact finite-step LJ curvatures at r = 64, 68 Å, evaluated with 50 decimal digits.
    // g(r) = 24 x(1-2x)/r, x = (50/r)^6, h = 0.001 Å, t = sqrt(r²+h²).
    // Longitudinal [g(r+h)-g(r-h)]/(2h), transverse g(t)/t, both in eV/Å².
    check_chain_modes(path, unit, result.hessian, {-0.0014498860891469316, -0.0023713885392686643},
                      {0.0007264224540747881, 0.0005610033927055566});
}
#endif
