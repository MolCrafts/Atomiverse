/// @file tests/cpu/scf/internal/test_cartesian_shell_pack.cpp
/// @brief Unit tests of cpu/scf/internal/cartesian_shell_pack.h: the CUDA RHF
///        route (`classify_cuda_rhf`), the Cartesian shell pack
///        (`pack_cartesian_shells`) and `contraction_norm`.
///
/// No SCF and no integrals. The device kernels (`launch_eri_lgt1`) consume
/// this pack; these tests pin the host side of that contract against
/// `ShellList` and the basis tables.

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/gto.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/internal/basis_workspace.h"
#include "atomiverse/cpu/scf/internal/cartesian_shell_pack.h"

using ATV::cpu::Frame;
using ATV::cpu::scf::AtomList;
using ATV::cpu::scf::BasisSet;
using ATV::cpu::scf::ShellList;
using ATV::cpu::scf::internal::CartesianShellPack;
using ATV::cpu::scf::internal::classify_cuda_rhf;
using ATV::cpu::scf::internal::contraction_norm;
using ATV::cpu::scf::internal::CudaRhfRouteKind;
using ATV::cpu::scf::internal::pack_cartesian_shells;

namespace {

Frame water() {
    Frame frame(3);
    frame.span(ATV::kAtom_atomic_number)[0] = 8;
    frame.span(ATV::kAtom_x)[0] = 0.0;
    frame.span(ATV::kAtom_y)[0] = 0.0;
    frame.span(ATV::kAtom_z)[0] = 0.1173;
    frame.span(ATV::kAtom_atomic_number)[1] = 1;
    frame.span(ATV::kAtom_x)[1] = 0.0;
    frame.span(ATV::kAtom_y)[1] = 0.7572;
    frame.span(ATV::kAtom_z)[1] = -0.4692;
    frame.span(ATV::kAtom_atomic_number)[2] = 1;
    frame.span(ATV::kAtom_x)[2] = 0.0;
    frame.span(ATV::kAtom_y)[2] = -0.7572;
    frame.span(ATV::kAtom_z)[2] = -0.4692;
    frame.box = ATV::cpu::Box::cubic(20.0);
    return frame;
}

/// Index of the first shell of angular momentum `l` in `pack`, or -1.
int first_shell_of(const CartesianShellPack& pack, int l) {
    for (int s = 0; s < pack.n_shells; ++s) {
        if (pack.L[static_cast<std::size_t>(s)] == l)
            return s;
    }
    return -1;
}

/// The `ncart` AOs of `shell` are contiguous from `ao_start` and carry the
/// shell index and the Cartesian component index 0..ncart-1.
void expect_shell_aos_contiguous(const CartesianShellPack& pack, int shell,
                                 int ncart) {
    const int ao0 = pack.ao_start[static_cast<std::size_t>(shell)];
    for (int c = 0; c < ncart; ++c) {
        EXPECT_EQ(pack.ao_shell[static_cast<std::size_t>(ao0 + c)], shell);
        EXPECT_EQ(pack.ao_cart[static_cast<std::size_t>(ao0 + c)], c);
    }
}

/// First primitive exponent of `shell`.
double first_alpha_of(const CartesianShellPack& pack, int shell) {
    const int off = pack.prim_off[static_cast<std::size_t>(shell)];
    return pack.alpha[static_cast<std::size_t>(off)];
}

const int kWaterZ[] = {8, 1, 1};

} // namespace

// ── classify_cuda_rhf ────────────────────────────────────────────────

TEST(CartesianShellPack, ClassifyCudaRhfRoutesSto3gHydrogenToSp) {
    const int Z[] = {1, 1};
    const auto route = classify_cuda_rhf(BasisSet::STO3G, Z, 2);
    EXPECT_EQ(route.kind, CudaRhfRouteKind::Sto3gSp);
    EXPECT_EQ(route.missing_kernel, nullptr);
}

/// Ragged sp (6-31G), Cartesian d (6-31G*), spherical d (def2-SVP) and f
/// (def2-TZVP) water all stay on the Cartesian l ≤ 3 route.
TEST(CartesianShellPack, ClassifyCudaRhfRoutesWaterUpToFToCartesianLgt1) {
    for (const BasisSet basis : {BasisSet::Pople631G, BasisSet::Pople631Gs,
                                 BasisSet::Def2SVP, BasisSet::Def2TZVP}) {
        const auto route = classify_cuda_rhf(basis, kWaterZ, 3);
        EXPECT_EQ(route.kind, CudaRhfRouteKind::CartesianLgt1)
            << ATV::cpu::scf::basis_set_name(basis);
        EXPECT_EQ(route.missing_kernel, nullptr)
            << ATV::cpu::scf::basis_set_name(basis);
    }
}

// ── pack_cartesian_shells ────────────────────────────────────────────

TEST(CartesianShellPack, PackCartesianShellsReportsHighestAngularMomentum) {
    EXPECT_EQ(pack_cartesian_shells(BasisSet::Pople631G, kWaterZ, 3).max_l, 1);
    EXPECT_EQ(pack_cartesian_shells(BasisSet::Pople631Gs, kWaterZ, 3).max_l, 2);
    EXPECT_EQ(pack_cartesian_shells(BasisSet::Def2TZVP, kWaterZ, 3).max_l, 3);
    const CartesianShellPack svp =
        pack_cartesian_shells(BasisSet::Def2SVP, kWaterZ, 3);
    EXPECT_GE(svp.max_l, 2);
    EXPECT_LE(svp.max_l, 3);
}

TEST(CartesianShellPack, PackCartesianShellsCountsAosLikeShellList) {
    const CartesianShellPack pack =
        pack_cartesian_shells(BasisSet::Pople631Gs, kWaterZ, 3);
    EXPECT_EQ(pack.n_ao, 19);
    EXPECT_EQ(static_cast<int>(pack.ao_shell.size()), pack.n_ao);

    const Frame frame = water();
    const ShellList shells(AtomList(frame, 0), BasisSet::Pople631Gs);
    EXPECT_EQ(pack.n_ao, shells.n_basis);
}

TEST(CartesianShellPack, PackCartesianShellsLaysOutSixAosOfDShell) {
    const CartesianShellPack pack =
        pack_cartesian_shells(BasisSet::Pople631Gs, kWaterZ, 3);
    const int d_shell = first_shell_of(pack, 2);
    ASSERT_GE(d_shell, 0);
    expect_shell_aos_contiguous(pack, d_shell, 6);
}

TEST(CartesianShellPack, PackCartesianShellsLaysOutTenAosOfFShell) {
    const CartesianShellPack pack =
        pack_cartesian_shells(BasisSet::Def2TZVP, kWaterZ, 3);
    const int f_shell = first_shell_of(pack, 3);
    ASSERT_GE(f_shell, 0);
    expect_shell_aos_contiguous(pack, f_shell, 10);
}

TEST(CartesianShellPack, PackCartesianShellsKeepsRaggedContractions) {
    const CartesianShellPack pack =
        pack_cartesian_shells(BasisSet::Pople631G, kWaterZ, 3);
    EXPECT_GT(pack.n_shells, 1);
    // 6-31G contractions are not a uniform primitive count.
    EXPECT_NE(pack.nprim.front(), pack.nprim.back());
}

TEST(CartesianShellPack, PackCartesianShellsRejectsElementWithoutData) {
    const int Z[] = {2};
    EXPECT_THROW(pack_cartesian_shells(BasisSet::Pople631Gs, Z, 1),
                 std::runtime_error);
}

// ── contraction_norm ─────────────────────────────────────────────────

/// On the first d exponent of 6-31G* water and the first f exponent of
/// def2-TZVP water.
TEST(CartesianShellPack, ContractionNormMatchesPhysNormThroughG) {
    const CartesianShellPack d_pack =
        pack_cartesian_shells(BasisSet::Pople631Gs, kWaterZ, 3);
    const int d_shell = first_shell_of(d_pack, 2);
    ASSERT_GE(d_shell, 0);
    const double alpha_d = first_alpha_of(d_pack, d_shell);
    EXPECT_DOUBLE_EQ(contraction_norm(2, alpha_d), ATV::phys_norm_d(alpha_d));

    const CartesianShellPack f_pack =
        pack_cartesian_shells(BasisSet::Def2TZVP, kWaterZ, 3);
    const int f_shell = first_shell_of(f_pack, 3);
    ASSERT_GE(f_shell, 0);
    const double alpha_f = first_alpha_of(f_pack, f_shell);
    EXPECT_DOUBLE_EQ(contraction_norm(3, alpha_f), ATV::phys_norm_f(alpha_f));
    const int zn[] = {30};
    const auto pack = pack_cartesian_shells(BasisSet::Def2TZVPPD, zn, 1);
    ASSERT_EQ(pack.max_l, 4);
    ASSERT_EQ(pack.ao_cart.back(), 14);
    EXPECT_DOUBLE_EQ(pack.alpha.back(), 3.617);
    EXPECT_DOUBLE_EQ(contraction_norm(4, pack.alpha.back()),
                     ATV::phys_norm_g(3.617));
}

TEST(CartesianShellPack, ContractionNormRejectsH) {
    EXPECT_THROW(contraction_norm(5, 1.0), std::invalid_argument);
}
