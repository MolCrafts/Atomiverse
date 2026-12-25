/// @file tests/cpu/scf/basis_data/test_def2_tzvppd.cpp
/// @brief Unit tests of the def2-TZVPPD basis table
///        (cpu/scf/basis_data/def2_tzvppd.h): raw rows, basis setup and
///        one-electron overlap / overlap-derivative pins; no SCF solve.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iterator>
#include <limits>
#include <map>
#include <omp.h>
#include <span>
#include <sstream>
#include <string_view>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include "../pins/def2_tzvppd_overlap.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/internal/basis_lookup.h"
#include "atomiverse/cpu/scf/internal/cartesian_shell_pack.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include <xtensor-blas/xlinalg.hpp>

namespace {

using namespace ATV;
using namespace ATV::cpu::scf;
using namespace def2_tzvppd_pins;
constexpr auto kCart = BasisSet::Def2TZVPPDCartesian;
constexpr auto kBasis = BasisSet::Def2TZVPPD;

template <std::size_t N>
cpu::Frame frame_at(const Atom (&atoms)[N]) {
    cpu::Frame frame(N);
    using units::convert;
    using units::Length;
    for (std::size_t a = 0; a < N; ++a) {
        frame.span(kAtom_atomic_number)[a] = atoms[a].z;
        frame.span(kAtom_x)[a] =
            convert(atoms[a].bohr[0], Length::Bohr, Length::Angstrom);
        frame.span(kAtom_y)[a] =
            convert(atoms[a].bohr[1], Length::Bohr, Length::Angstrom);
        frame.span(kAtom_z)[a] =
            convert(atoms[a].bohr[2], Length::Bohr, Length::Angstrom);
    }
    return frame;
}

TEST(Def2TZVPPD, RawTable) {
    EXPECT_STREQ(basis_set_name(kBasis), "def2-TZVPPD");
    EXPECT_EQ(angular_convention(kBasis),
              basis_data::AngularConvention::Spherical);
    const auto& table = internal::basis_table(kBasis);
    EXPECT_STREQ(basis_set_name(kCart), "def2-TZVPPD-Cartesian");
    EXPECT_EQ(angular_convention(kCart),
              basis_data::AngularConvention::Cartesian);
    EXPECT_EQ(&table, &internal::basis_table(kCart));
    ASSERT_EQ(table.size(), 87);
    int elements = 0;
    int g_shells = 0;
    for (const auto& element : table) {
        elements += !element.shells.empty();
        for (const auto& shell : element.shells)
            g_shells += shell.l == 4;
    }
    EXPECT_EQ(elements, 72);
    EXPECT_EQ(g_shells, 30);
    ASSERT_EQ(table[1].shells.size(), 7);
    const auto& h = table[1].shells.front();
    EXPECT_EQ(h.l, 0);
    EXPECT_EQ(h.alpha, (std::vector<double>{34.061341, 5.1235746, 1.1646626}));
    EXPECT_EQ(h.coeff,
              (std::vector<double>{0.0060251978, 0.045021094, 0.20189726}));
    ASSERT_FALSE(table[21].shells.empty());
    const auto& sc = table[21].shells.back();
    EXPECT_EQ(sc.l, 4);
    EXPECT_EQ(sc.alpha, (std::vector<double>{0.247}));
    EXPECT_EQ(sc.coeff, (std::vector<double>{1.0}));
}

TEST(Def2TZVPPD, OrbitalAngularLimit) {
    constexpr Atom sc[] = {{21, {0, 0, 0}, 0}};
    const AtomList atoms{frame_at(sc)};
    const ShellList shells{atoms, kBasis};
    ASSERT_FALSE(shells.shells.empty());
    EXPECT_EQ(shells.shells.back().l, 4);
    EXPECT_EQ(shells.shells.back().cart, 14);

    constexpr Atom zinc[] = {{30, {0, 0, 0}, 0},
                             {1, {2.50, 1.13, -0.91}, 0},
                             {1, {-2.39, -0.86, 1.26}, 0}};
    const auto frame = frame_at(zinc);
    for (auto basis : {kBasis, kCart}) {
        const internal::IntegralWorkspace ints{frame, basis};
        EXPECT_EQ(ints.n_basis_cart, 119);
        EXPECT_EQ(ints.n_basis, basis == kCart ? 119 : 101);
        ASSERT_EQ(ints.spherical(), basis == kBasis);
        int g = 0;
        for (int j = 0; j < ints.n_basis; ++j) {
            for (int i = 0; i < ints.n_basis_cart; ++i) {
                if (ints.shells[i].l == 4
                    && (ints.spherical() ? ints.c2s(i, j) != 0 : i == j)) {
                    ++g;
                    break;
                }
            }
        }
        EXPECT_EQ(g, basis == kCart ? 15 : 9);
    }
}

TEST(Def2TZVPPD, CudaHostSetup) {
    const int h[] = {1};
    const auto pack = internal::pack_cartesian_shells(kBasis, h, 1);
    EXPECT_EQ(pack.n_shells, 7);
    EXPECT_EQ(pack.n_ao, 18);
    EXPECT_EQ(pack.max_l, 2);
    EXPECT_DOUBLE_EQ(pack.coeff.front(), 0.0060251978);
    using Route = internal::CudaRhfRouteKind;
    const int br[] = {35};
    EXPECT_EQ(internal::classify_cuda_rhf(kBasis, br, 1).kind,
              Route::CartesianLgt1);
    const int sc[] = {21};
    const auto route = internal::classify_cuda_rhf(kBasis, sc, 1);
    EXPECT_EQ(route.kind, Route::CartesianLgt1);
    EXPECT_EQ(route.missing_kernel, nullptr);
    const int iodine[] = {53};
    for (auto basis : {kBasis, kCart})
        EXPECT_THROW(internal::classify_cuda_rhf(basis, iodine, 1),
                     std::invalid_argument);
}

TEST(Def2TZVPPD, ValenceAssignments) {
    constexpr Atom br_atom[] = {kMethylBromideAtoms[4]};
    const internal::IntegralWorkspace br{frame_at(br_atom), kBasis};
    EXPECT_EQ(br.atoms.back().Z, 35);
    EXPECT_EQ(br.n_electrons, 35);
    EXPECT_FALSE(br.has_ecp);
    EXPECT_TRUE(br.ecp_centers.empty());

    constexpr Atom i_atom[] = {kMethylIodideAtoms[4]};
    const auto frame = frame_at(i_atom);
    for (auto basis : {kBasis, kCart}) {
        const internal::IntegralWorkspace iodine{frame, basis};
        EXPECT_EQ(iodine.atoms.back().Z, 25);
        EXPECT_EQ(iodine.n_electrons, 25);
        EXPECT_TRUE(iodine.has_ecp);
        ASSERT_EQ(iodine.ecp_centers.size(), 1);
        EXPECT_EQ(iodine.ecp_centers.front().ecp->n_core, i_atom[0].core);
        EXPECT_THROW((ShellList{AtomList{frame}, basis}),
                     std::invalid_argument);
    }
}

TEST(Def2TZVPPD, RejectsX2cOnRequiredEcp) {
    const auto frame = frame_at(kMethylIodideAtoms);
    EXPECT_THROW(
        (internal::IntegralWorkspace{frame, kBasis, 0, false, {}, {}, true}),
        std::runtime_error);
}

// Match the labels by center, shell occurrence per angular momentum
// and component. The native transform orders p as x/y/z and
// d/f by increasing real-harmonic m.
using AOKey = std::tuple<int, int, int, std::string_view>;
constexpr const char* kComponents[][7] = {
    {""},
    {"x", "y", "z"},
    {"xy", "yz", "z^2", "xz", "x2-y2"},
    {"-3", "-2", "-1", "+0", "+1", "+2", "+3"},
};

template <std::size_t N, std::size_t NAO>
void expect_overlap(const Atom (&atoms)[N], const AO (&order)[NAO],
                    const double (&pin)[NAO * (NAO + 1) / 2],
                    std::span<const CoreEntry> core = {}) {
    AtomList atom_list{frame_at(atoms)};
    atom_list.apply_ecp(internal::default_orbital_ecp(kBasis));
    const ShellList shells{atom_list, kBasis};
    const auto blocks = blocks_from_shells(shells.shells);
    xt::xtensor<double, 2> transform;
    const auto overlap =
        internal::IntegralWorkspace::overlap(shells, &transform);
    ASSERT_EQ(overlap.shape(0), NAO);
    ASSERT_EQ(overlap.shape(1), NAO);

    std::map<AOKey, int> indices;
    std::array<std::array<int, 4>, N> occurrences{};
    int ao = 0;
    for (const auto& block : blocks) {
        const auto& shell = shells.shells[block.ao_start];
        int a = 0;
        for (; a < static_cast<int>(N); ++a) {
            if (std::equal(std::begin(shell.center), std::end(shell.center),
                           atom_list.atoms[a].pos))
                break;
        }
        ASSERT_LT(a, N);
        const int l = block.l;
        ASSERT_GE(l, 0);
        ASSERT_LT(l, 4);
        const int occurrence = occurrences[a][l]++;
        for (int component = 0; component < 2 * l + 1; ++component) {
            const AOKey key{a, l, occurrence, kComponents[l][component]};
            ASSERT_TRUE(indices.emplace(key, ao++).second);
        }
    }
    ASSERT_EQ(ao, NAO);

    for (std::size_t i = 0; i < NAO; ++i) {
        const auto& p = order[i];
        const auto it = indices.find({p.atom, p.l, p.occurrence, p.harmonic});
        ASSERT_NE(it, indices.end()) << "unmapped PySCF AO " << i;
        ASSERT_EQ(it->second, i) << "native AO order differs from PySCF";
    }

    int spherical_start = 0;
    double outside_block = 0;
    for (const auto& block : blocks) {
        const int next = spherical_start + 2 * block.l + 1;
        for (int i = 0; i < block.n_cart; ++i)
            for (std::size_t j = 0; j < NAO; ++j)
                if (j < std::size_t(spherical_start)
                    || j >= std::size_t(next)) {
                    const double value = transform(block.ao_start + i, j);
                    ASSERT_TRUE(std::isfinite(value));
                    outside_block = std::max(outside_block, std::abs(value));
                }
        spherical_start = next;
    }
    EXPECT_EQ(outside_block, 0.0);

    double max_error = 0.0;
    std::size_t worst_i = 0, worst_j = 0;
    for (std::size_t i = 0; i < NAO; ++i) {
        for (std::size_t j = 0; j < NAO; ++j) {
            const auto hi = std::max(i, j);
            const auto lo = std::min(i, j);
            const double error =
                std::abs(overlap(i, j) - pin[hi * (hi + 1) / 2 + lo]);
            ASSERT_TRUE(std::isfinite(error)) << "PySCF AOs " << i << ", " << j;
            if (error > max_error) {
                max_error = error;
                worst_i = i;
                worst_j = j;
            }
        }
    }
    std::ostringstream measured;
    measured << std::scientific << std::setprecision(16) << max_error;
    ::testing::Test::RecordProperty("max_abs_overlap_error", measured.str());
    EXPECT_LE(max_error, 1e-10) << "PySCF AOs " << worst_i << ", " << worst_j;
    if constexpr (N <= 5) {
        const auto cart = internal::IntegralWorkspace::overlap(shells);
        const auto dense = xt::linalg::dot(xt::transpose(transform),
                                           xt::linalg::dot(cart, transform));
        EXPECT_LE(xt::amax(xt::abs(dense - overlap))(), 1e-12);
        // Positive shell rescaling must be absorbed by the diagonal
        // normalization in both explicit s/p/d/f transforms and stored c2s.
        // This rejects substituting libcint's raw coefficients for local c2s.
        ShellList scaled{shells};
        for (const auto& block : blocks)
            for (int i = 0; i < block.n_cart; ++i) {
                const int ao = block.ao_start + i;
                const int np = scaled.shells[ao].n_prim;
                for (int p = 0; p < np; ++p)
                    scaled.shell_storage[ao][np + p] *= 0.4 * (block.l + 1);
            }
        xt::xtensor<double, 2> scaled_c2s;
        const auto normalized =
            internal::IntegralWorkspace::overlap(scaled, &scaled_c2s);
        EXPECT_LE(xt::amax(xt::abs(normalized - overlap))(), 1e-12);
        const auto scaled_cart = internal::IntegralWorkspace::overlap(scaled);
        const auto scaled_dense =
            xt::linalg::dot(xt::transpose(scaled_c2s),
                            xt::linalg::dot(scaled_cart, scaled_c2s));
        EXPECT_LE(xt::amax(xt::abs(scaled_dense - normalized))(), 1e-12);
    }
    if (!core.empty()) {
        const internal::IntegralWorkspace ints{frame_at(atoms), kBasis};
        ASSERT_TRUE(ints.has_ecp);
        for (const auto& [i, j, hartree] : core)
            EXPECT_NEAR(ints.Hcore(i, j), hartree, 1e-10)
                << "PySCF Hcore AOs " << i << ", " << j;
    }
}

TEST(Def2TZVPPD, WaterOverlap) {
    expect_overlap(kWaterAtoms, kWaterOrder, kWaterOverlap);
}

TEST(Def2TZVPPD, MethylBromideOverlap) {
    expect_overlap(kMethylBromideAtoms, kMethylBromideOrder,
                   kMethylBromideOverlap);
}

TEST(Def2TZVPPD, MethylIodideOverlap) {
    expect_overlap(kMethylIodideAtoms, kMethylIodideOrder, kMethylIodideOverlap,
                   kMethylIodideCore);
}

TEST(Def2TZVPPD, SpiceOverlap) {
    expect_overlap(kSpice103147721Atoms, kSpice103147721Order,
                   kSpice103147721Overlap);
}

// Check every first-atom bra derivative row against -PySCF int1e_ipovlp.
// This uses the unchanged scalar derivative identity and the stored c2s,
// independently of the changed overlap recurrence/assembly. No SCF solve.
template <std::size_t N, std::size_t NP>
void expect_bra_derivative(const Atom (&atoms)[N], int rows, int nao,
                           const double (&pin)[NP]) {
    ASSERT_EQ(NP, 3 * rows * nao);
    AtomList atom_list{frame_at(atoms)};
    atom_list.apply_ecp(internal::default_orbital_ecp(kBasis));
    const ShellList shells{atom_list, kBasis};
    const auto blocks = blocks_from_shells(shells.shells);
    xt::xtensor<double, 2> transform;
    const auto overlap =
        internal::IntegralWorkspace::overlap(shells, &transform);
    ASSERT_EQ(overlap.shape(0), nao);
    int a_start = 0;
    double max_error = 0;
    for (const auto& A : blocks) {
        if (!std::equal(std::begin(A.center), std::end(A.center),
                        atom_list.atoms[0].pos))
            break;
        const int na = 2 * A.l + 1;
        int b_start = 0;
        int aang[kMaxNCart][3];
        fill_cart_comps(A.l, aang);
        for (const auto& B : blocks) {
            const int nb = 2 * B.l + 1;
            int bang[kMaxNCart][3];
            fill_cart_comps(B.l, bang);
            double cart[3][kMaxNCart * kMaxNCart]{};
            for (int i = 0; i < A.n_cart; ++i)
                for (int j = 0; j < B.n_cart; ++j)
                    for (int p = 0; p < A.n_prim; ++p)
                        for (int q = 0; q < B.n_prim; ++q)
                            for (int d = 0; d < 3; ++d) {
                                int raised[3] = {aang[i][0], aang[i][1],
                                                 aang[i][2]};
                                ++raised[d];
                                double v = 2 * A.alpha[p]
                                           * native::overlap_prim_3d(
                                               raised, bang[j], A.alpha[p],
                                               A.center, B.alpha[q], B.center);
                                if (aang[i][d]) {
                                    raised[d] -= 2;
                                    v -= aang[i][d]
                                         * native::overlap_prim_3d(
                                             raised, bang[j], A.alpha[p],
                                             A.center, B.alpha[q], B.center);
                                }
                                cart[d][i * B.n_cart + j] +=
                                    A.coeff[p] * B.coeff[q] * v;
                            }
            for (int d = 0; d < 3; ++d)
                for (int i = 0; i < na; ++i)
                    for (int j = 0; j < nb; ++j) {
                        double value = 0;
                        for (int k = 0; k < A.n_cart; ++k)
                            for (int l = 0; l < B.n_cart; ++l)
                                value +=
                                    transform(A.ao_start + k, a_start + i)
                                    * cart[d][k * B.n_cart + l]
                                    * transform(B.ao_start + l, b_start + j);
                        const double error =
                            std::abs(value
                                     - pin[(d * rows + a_start + i) * nao
                                           + b_start + j]);
                        ASSERT_TRUE(std::isfinite(error));
                        max_error = std::max(max_error, error);
                    }
            b_start += nb;
        }
        a_start += na;
    }
    EXPECT_EQ(a_start, rows);
    EXPECT_LE(max_error, 1e-10);
    std::ostringstream measured;
    measured << std::scientific << std::setprecision(16) << max_error;
    ::testing::Test::RecordProperty("max_abs_derivative_error", measured.str());
}

TEST(Def2TZVPPD, WaterOverlapDerivative) {
    expect_bra_derivative(kWaterAtoms, kWaterDerivativeRows,
                          std::size(kWaterOrder), kWaterBraDerivative);
}
TEST(Def2TZVPPD, MethylBromideOverlapDerivative) {
    expect_bra_derivative(kMethylBromideAtoms, kMethylBromideDerivativeRows,
                          std::size(kMethylBromideOrder),
                          kMethylBromideBraDerivative);
}
TEST(Def2TZVPPD, MethylIodideOverlapDerivative) {
    expect_bra_derivative(kMethylIodideAtoms, kMethylIodideDerivativeRows,
                          std::size(kMethylIodideOrder),
                          kMethylIodideBraDerivative);
}
TEST(Def2TZVPPD, SpiceOverlapDerivative) {
    expect_bra_derivative(kSpice103147721Atoms, kSpice103147721DerivativeRows,
                          std::size(kSpice103147721Order),
                          kSpice103147721BraDerivative);
}

TEST(Def2TZVPPD, DiffuseCoefficientScreening) {
    // Unsorted, signed, diffuse f pairs: independent unscreened scalar
    // reference, including distances across the expcutoff boundary.
    const double alpha[] = {0.002, 0.001};
    const double coeff[] = {native::phys_norm_f(alpha[0]),
                            -0.4 * native::phys_norm_f(alpha[1])};
    native::ShellBlock A{2, alpha, coeff, {0, 0, 0}, 3, 10, 0};
    native::ShellBlock B = A;
    int angular[kMaxNCart][3];
    fill_cart_comps(3, angular);
    for (double r : {0., 30., 120., 400.}) {
        B.center[0] = r;
        B.center[1] = 0.2 * r;
        double block[100];
        std::fill_n(block, 100, 0.125);
        native::overlap_block(A, B, block);
        for (int i = 0; i < 10; ++i)
            for (int j = 0; j < 10; ++j) {
                double ref = 0;
                for (int p = 0; p < 2; ++p)
                    for (int q = 0; q < 2; ++q)
                        ref += coeff[p] * coeff[q]
                               * native::overlap_prim_3d(angular[i], angular[j],
                                                         alpha[p], A.center,
                                                         alpha[q], B.center);
                EXPECT_NEAR(block[i * 10 + j], 0.125 + ref, 1e-12);
            }
    }
}

} // namespace
