/// @file tests/cpu/gpw/test_gaussian_basis.cpp
/// @brief Unit tests of `cpu::gpw::GaussianBasis` (cpu/gpw/gaussian_basis.h):
///        the table constructor resolves the in-tree MOLOPT entries with the
///        angular momenta and contractions of the tables, and refuses
///        anything that is not tabulated.
///
/// The in-tree tables (cpu/gpw/basis_data/gpw_tables.h) replace a runtime
/// read of a CP2K installation's data directory. The reference numbers were
/// read by hand from the CP2K data file BASIS_MOLOPT (VandeVondele & Hutter,
/// JCP 127, 114105 (2007)): <El> DZVP-MOLOPT-SR-GTH (the SR variant the ZnO
/// electric-double-layer input uses) and Si DZVP-MOLOPT-GTH.
///
/// Unit-scale: table lookups only, no SCF, no parsing anywhere.

#include <algorithm>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/gpw/gaussian_basis.h"

using ATV::cpu::gpw::GaussianBasis;
using ATV::cpu::gpw::GaussianBasisSet;

namespace {

constexpr double kTol = 1e-12; // the tables are exact decimal transcriptions

/// @brief Highest angular momentum across all sets of a basis.
int basis_lmax(const GaussianBasis& b) {
    int lmax = -1;
    for (const auto& s : b.sets)
        lmax = std::max(lmax, s.lmax);
    return lmax;
}

/// @brief Total contracted shells for angular momentum `l` across all sets.
int basis_nshell_l(const GaussianBasis& b, int l) {
    int n = 0;
    for (const auto& s : b.sets)
        if (l >= s.lmin && l <= s.lmax)
            n += s.nshell_l(l);
    return n;
}
} // namespace

// MOLOPT-SR basis for every element of the ZnO electric double layer.
TEST(GaussianBasis, ConstructorLoadsMoloptSrForEveryEdlElement) {
    for (molrs::Element el :
         {molrs::Element::H, molrs::Element::O, molrs::Element::Na,
          molrs::Element::Cl, molrs::Element::Zn}) {
        const GaussianBasis b = GaussianBasis(el, "DZVP-MOLOPT-SR-GTH");
        EXPECT_EQ(b.element, el);
        ASSERT_FALSE(b.sets.empty()) << static_cast<int>(el);
        EXPECT_GT(b.sets[0].nexp(), 0) << static_cast<int>(el);
    }
}

// A pinned H contraction, digit for digit.
TEST(GaussianBasis, ConstructorLoadsHydrogenMoloptSrContraction) {
    const GaussianBasis h =
        GaussianBasis(molrs::Element::H, "DZVP-MOLOPT-SR-GTH");
    ASSERT_EQ(h.sets.size(), 1u);
    const GaussianBasisSet& s = h.sets[0];
    EXPECT_EQ(s.nexp(), 5);
    EXPECT_EQ(s.lmin, 0);
    EXPECT_EQ(s.lmax, 1);
    EXPECT_EQ(s.ncoef, 3); // 2 s-shells + 1 p-shell
    EXPECT_NEAR(s.exps[0], 10.068468228533, kTol);
    EXPECT_NEAR(s.exps[4], 0.082193184441, kTol);
    EXPECT_NEAR(s.coef_at(0, 0), -0.033917444900, kTol);
    EXPECT_NEAR(s.coef_at(4, 2), 0.869031854000, kTol);
}

TEST(GaussianBasis, ConstructorLoadsAluminiumMoloptSr) {
    const GaussianBasis b(molrs::Element::Al, "DZVP-MOLOPT-SR-GTH");
    ASSERT_EQ(b.sets.size(), 1u);
    ASSERT_EQ(b.sets[0].nexp(), 4);
    ASSERT_EQ(b.sets[0].ncoef, 5);
    EXPECT_EQ(basis_nshell_l(b, 2), 1);
    EXPECT_DOUBLE_EQ(b.sets[0].coef_at(3, 4), 0.735529744423);
}

// Si DZVP-MOLOPT-GTH (gpw-pbesol-si table row).
TEST(GaussianBasis, ConstructorLoadsSiliconMoloptDzvp) {
    const GaussianBasis b =
        GaussianBasis(molrs::Element::Si, "DZVP-MOLOPT-GTH");
    EXPECT_EQ(b.element, molrs::Element::Si);
    ASSERT_EQ(b.sets.size(), 1u);
    EXPECT_EQ(b.sets[0].nexp(), 6);
    EXPECT_EQ(b.sets[0].lmin, 0);
    EXPECT_EQ(b.sets[0].lmax, 2);
    EXPECT_EQ(b.sets[0].ncoef, 5);
    EXPECT_NEAR(b.sets[0].exps[0], 2.693604434572, kTol);
    EXPECT_NEAR(b.sets[0].coef_at(0, 0), 0.015333179500, kTol);
}

// Zn DZVP-MOLOPT-SR-GTH: set descriptor "2 0 3 6 2 2 2 1" -> lmax 3 with a d
// shell (nshell_l(2)=2) and an f shell (nshell_l(3)=1). The d shell is the
// transition-metal basis path; the f shell is the one that broke harmonics().
TEST(GaussianBasis, ConstructorLoadsZincMoloptSrWithDAndFShells) {
    GaussianBasis b = GaussianBasis(molrs::Element::Zn, "DZVP-MOLOPT-SR-GTH");
    ASSERT_FALSE(b.sets.empty());
    EXPECT_EQ(basis_lmax(b), 3);
    EXPECT_EQ(basis_nshell_l(b, 2), 2); // d
    EXPECT_EQ(basis_nshell_l(b, 3), 1); // f
}

// The remaining four elements carry their file-stated max angular momenta.
TEST(GaussianBasis, ConstructorLoadsMoloptSrAngularMomenta) {
    EXPECT_EQ(
        basis_lmax(GaussianBasis(molrs::Element::H, "DZVP-MOLOPT-SR-GTH")), 1);
    EXPECT_EQ(
        basis_lmax(GaussianBasis(molrs::Element::O, "DZVP-MOLOPT-SR-GTH")), 2);
    EXPECT_EQ(
        basis_lmax(GaussianBasis(molrs::Element::Cl, "DZVP-MOLOPT-SR-GTH")), 2);
    // Na-q9 SR-MOLOPT is s,p only (no d).
    EXPECT_EQ(
        basis_lmax(GaussianBasis(molrs::Element::Na, "DZVP-MOLOPT-SR-GTH")), 1);

    // O carries a single d polarization shell.
    EXPECT_EQ(basis_nshell_l(
                  GaussianBasis(molrs::Element::O, "DZVP-MOLOPT-SR-GTH"), 2),
              1);
}

// No fallback: an unknown basis name throws.
TEST(GaussianBasis, ConstructorRejectsUnknownName) {
    EXPECT_THROW(GaussianBasis(molrs::Element::Zn, "DZVP-NOPE-GTH"),
                 std::runtime_error);
}

TEST(GaussianBasis, ConstructorRejectsUnsupportedElement) {
    EXPECT_THROW(GaussianBasis(molrs::Element::Pu, "DZVP-MOLOPT-SR-GTH"),
                 std::runtime_error);
}
