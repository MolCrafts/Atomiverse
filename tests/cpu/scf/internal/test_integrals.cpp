/// @file tests/cpu/scf/internal/test_integrals.cpp
/// @brief Unit tests of `cpu::scf::internal::IntegralWorkspace`
///        (cpu/scf/internal/integrals.h): what the constructor builds —
///        basis and electron counts, overlap normalization / symmetry /
///        same-center orthogonality, core-Hamiltonian symmetry, nuclear
///        repulsion, ghost atoms, the
///        Cartesian→spherical sandwich (pinned vs PySCF) and the def2-ECP
///        valence wiring. No SCF.

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/internal/integrals.h"

using namespace ATV;
using namespace ATV::cpu::scf;

namespace {

/// @brief Build an H2 frame at a given bond length along x.
cpu::Frame make_h2(double bond_length) {
    cpu::Frame frame(2);
    frame.span(ATV::kAtom_x)[0] = double(0);
    frame.span(ATV::kAtom_y)[0] = double(0);
    frame.span(ATV::kAtom_z)[0] = double(0);
    frame.span(ATV::kAtom_x)[1] = bond_length;
    frame.span(ATV::kAtom_y)[1] = double(0);
    frame.span(ATV::kAtom_z)[1] = double(0);
    frame.span(ATV::kAtom_mass)[0] = double(1.008);
    frame.span(ATV::kAtom_mass)[1] = double(1.008);
    frame.span(ATV::kAtom_atomic_number)[0] = 1;
    frame.span(ATV::kAtom_atomic_number)[1] = 1;
    frame.box = ATV::cpu::Box::cubic(100.0);
    return frame;
}

/// @brief Build a water (H2O) frame.
cpu::Frame make_h2o() {
    cpu::Frame f(3);
    // Standard geometry: O at origin, H at ~0.96 A, angle 104.5 deg
    f.span(ATV::kAtom_x)[0] = double(0.0);
    f.span(ATV::kAtom_y)[0] = double(0.0);
    f.span(ATV::kAtom_z)[0] = double(0.0);
    f.span(ATV::kAtom_x)[1] = double(0.757);
    f.span(ATV::kAtom_y)[1] = double(0.587);
    f.span(ATV::kAtom_z)[1] = double(0.0);
    f.span(ATV::kAtom_x)[2] = double(-0.757);
    f.span(ATV::kAtom_y)[2] = double(0.587);
    f.span(ATV::kAtom_z)[2] = double(0.0);
    f.span(ATV::kAtom_mass)[0] = double(15.999);
    f.span(ATV::kAtom_mass)[1] = double(1.008);
    f.span(ATV::kAtom_mass)[2] = double(1.008);
    f.span(ATV::kAtom_atomic_number)[0] = 8;
    f.span(ATV::kAtom_atomic_number)[1] = 1;
    f.span(ATV::kAtom_atomic_number)[2] = 1;
    f.box = ATV::cpu::Box::cubic(100.0);
    return f;
}

/// @brief Build a methane (CH4) frame.
cpu::Frame make_ch4() {
    cpu::Frame f(5);
    // Tetrahedral geometry, C at origin, H at ~1.089 A
    f.span(ATV::kAtom_x)[0] = double(0.0);
    f.span(ATV::kAtom_y)[0] = double(0.0);
    f.span(ATV::kAtom_z)[0] = double(0.0);
    f.span(ATV::kAtom_x)[1] = double(0.6276);
    f.span(ATV::kAtom_y)[1] = double(0.6276);
    f.span(ATV::kAtom_z)[1] = double(0.6276);
    f.span(ATV::kAtom_x)[2] = double(-0.6276);
    f.span(ATV::kAtom_y)[2] = double(-0.6276);
    f.span(ATV::kAtom_z)[2] = double(0.6276);
    f.span(ATV::kAtom_x)[3] = double(-0.6276);
    f.span(ATV::kAtom_y)[3] = double(0.6276);
    f.span(ATV::kAtom_z)[3] = double(-0.6276);
    f.span(ATV::kAtom_x)[4] = double(0.6276);
    f.span(ATV::kAtom_y)[4] = double(-0.6276);
    f.span(ATV::kAtom_z)[4] = double(-0.6276);
    for (int i = 0; i < 5; ++i)
        f.span(ATV::kAtom_mass)[i] = (i == 0) ? double(12.011) : double(1.008);
    f.span(ATV::kAtom_atomic_number)[0] = 6;
    f.span(ATV::kAtom_atomic_number)[1] = 1;
    f.span(ATV::kAtom_atomic_number)[2] = 1;
    f.span(ATV::kAtom_atomic_number)[3] = 1;
    f.span(ATV::kAtom_atomic_number)[4] = 1;
    f.box = ATV::cpu::Box::cubic(100.0);
    return f;
}

/// He–He dimer at `r_ang` Å along x (two closed-shell He atoms).
cpu::Frame make_he2(double r_ang = 2.5) {
    cpu::Frame f(2);
    f.span(kAtom_atomic_number)[0] = 2;
    f.span(kAtom_atomic_number)[1] = 2;
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_x)[1] = r_ang;
    f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_z)[1] = 0.0;
    f.box = cpu::Box::cubic(20.0);
    return f;
}

/// Water at the geometry of the PySCF spherical-overlap pins
/// (O 0 0 0.1173; H 0 ±0.7572 −0.4692 Å).
cpu::Frame make_water_pinned() {
    cpu::Frame f(3);
    auto x = f.span(kAtom_x);
    auto y = f.span(kAtom_y);
    auto z = f.span(kAtom_z);
    auto t = f.span(kAtom_atomic_number);
    t[0] = 8;
    x[0] = 0.0;
    y[0] = 0.0;
    z[0] = 0.1173;
    t[1] = 1;
    x[1] = 0.0;
    y[1] = 0.7572;
    z[1] = -0.4692;
    t[2] = 1;
    x[2] = 0.0;
    y[2] = -0.7572;
    z[2] = -0.4692;
    f.box = cpu::Box::cubic(50.0);
    return f;
}

/// I2 at 2.666 Å along z.
cpu::Frame make_i2() {
    cpu::Frame f(2);
    f.span(kAtom_atomic_number)[0] = 53;
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_atomic_number)[1] = 53;
    f.span(kAtom_x)[1] = 0.0;
    f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_z)[1] = 2.666;
    f.box = cpu::Box::cubic(20.0);
    return f;
}

// Nuclear repulsion of H2/STO-3G at 0.74 Å, captured from the native
// implementation.
constexpr double kRefVnuc = 0.7151044;

} // anonymous namespace

// ── Basis and electron bookkeeping ──────────────────────────────────

/// H2: 2 s functions, 2 electrons. H2O: O 1s + 2s + 2p (5) + 2 × H 1s = 7,
/// 10 electrons. CH4: C 5 + 4 × H 1s = 9, 10 electrons.
TEST(IntegralWorkspace, ConstructorCountsBasisFunctionsAndElectrons) {
    const auto h2 = internal::IntegralWorkspace{make_h2(0.74), BasisSet::STO3G};
    EXPECT_EQ(h2.n_basis, 2);
    EXPECT_EQ(h2.n_electrons, 2);

    const auto h2o = internal::IntegralWorkspace{make_h2o(), BasisSet::STO3G};
    EXPECT_EQ(h2o.n_basis, 7);
    EXPECT_EQ(h2o.n_electrons, 10);

    const auto ch4 = internal::IntegralWorkspace{make_ch4(), BasisSet::STO3G};
    EXPECT_EQ(ch4.n_basis, 9);
    EXPECT_EQ(ch4.n_electrons, 10);
}

TEST(IntegralWorkspace, NOccIsHalfOfElectronCount) {
    const auto pack =
        internal::IntegralWorkspace{make_h2(0.74), BasisSet::STO3G};
    EXPECT_EQ(pack.n_occ(), 1);
}

// ── Overlap ─────────────────────────────────────────────────────────

/// S diagonal ~1 for the normalized STO-3G basis: H2 at five bond lengths,
/// every AO of H2O (including the O 2p) and of CH4.
TEST(IntegralWorkspace, ConstructorNormalizesOverlapDiagonal) {
    double bond_lengths[] = {0.5, 0.74, 1.0, 1.5, 2.0};
    for (double bl : bond_lengths) {
        auto frame = make_h2(double(bl));
        auto pack = cpu::scf::internal::IntegralWorkspace{
            frame, cpu::scf::BasisSet::STO3G};
        EXPECT_NEAR(static_cast<double>(pack.S(0, 0)), 1.0, 0.01)
            << "S(0,0) != 1.0 at bond_length=" << bl;
    }

    const auto h2o = internal::IntegralWorkspace{make_h2o(), BasisSet::STO3G};
    for (int i = 0; i < h2o.n_basis; ++i)
        EXPECT_NEAR(static_cast<double>(h2o.S(i, i)), 1.0, 0.01)
            << "S(" << i << "," << i << ") != 1.0";

    const auto ch4 = internal::IntegralWorkspace{make_ch4(), BasisSet::STO3G};
    for (int i = 0; i < ch4.n_basis; ++i)
        EXPECT_NEAR(static_cast<double>(ch4.S(i, i)), 1.0, 0.01)
            << "S(" << i << "," << i << ") != 1.0 for CH4";
}

TEST(IntegralWorkspace, ConstructorBuildsSymmetricOverlap) {
    const auto pack = internal::IntegralWorkspace{make_h2o(), BasisSet::STO3G};
    for (int i = 0; i < pack.n_basis; ++i)
        for (int j = 0; j < i; ++j)
            EXPECT_NEAR(static_cast<double>(pack.S(i, j)),
                        static_cast<double>(pack.S(j, i)), 1e-12)
                << "S not symmetric at (" << i << "," << j << ")";
}

/// px, py, pz on the SAME center (O of H2O; AOs 2, 3, 4) are orthogonal.
TEST(IntegralWorkspace, ConstructorKeepsSameCenterPOrbitalsOrthogonal) {
    auto frame = make_h2o();
    auto pack =
        cpu::scf::internal::IntegralWorkspace{frame, cpu::scf::BasisSet::STO3G};
    EXPECT_NEAR(static_cast<double>(pack.S(2, 3)), 0.0, 1e-10)
        << "<px|py> != 0";
    EXPECT_NEAR(static_cast<double>(pack.S(2, 4)), 0.0, 1e-10)
        << "<px|pz> != 0";
    EXPECT_NEAR(static_cast<double>(pack.S(3, 4)), 0.0, 1e-10)
        << "<py|pz> != 0";
}

// ── Core Hamiltonian ────────────────────────────────────────────────

TEST(IntegralWorkspace, ConstructorBuildsSymmetricCoreHamiltonian) {
    const auto pack =
        internal::IntegralWorkspace{make_h2(0.74), BasisSet::STO3G};
    const int n = pack.n_basis;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            EXPECT_NEAR(pack.Hcore(i, j), pack.Hcore(j, i), 1e-12);
}

// ── Nuclear repulsion ───────────────────────────────────────────────

/// V_nuc = Z1 Z2 / R (Hartree, Bohr distance) for H2 at five bond lengths,
/// and the captured value at 0.74 Å.
TEST(IntegralWorkspace, ConstructorComputesNuclearRepulsion) {
    const auto pack =
        internal::IntegralWorkspace{make_h2(0.74), BasisSet::STO3G};
    EXPECT_NEAR(static_cast<double>(pack.V_nuc), kRefVnuc, 0.01);

    double bond_lengths[] = {0.5, 0.74, 1.0, 1.5, 2.0};
    for (double bl : bond_lengths) {
        auto frame = make_h2(double(bl));
        auto p = cpu::scf::internal::IntegralWorkspace{
            frame, cpu::scf::BasisSet::STO3G};
        double R_bohr = bl * units::kAngstromInBohr;
        double expected_vnuc = 1.0 / R_bohr; // Z=1 for both H atoms
        EXPECT_NEAR(static_cast<double>(p.V_nuc), expected_vnuc, 1e-5)
            << "V_nuc mismatch at bond_length=" << bl;
    }
}

// ── Ghost atoms ─────────────────────────────────────────────────────

/// He2/STO-3G with atom 1 ghosted: electrons, V_nuc and the ghost's
/// nuclear-attraction term go, its basis functions stay.
TEST(IntegralWorkspace, ConstructorDropsGhostChargeAndElectronsButKeepsBasis) {
    auto frame = make_he2(2.5);
    cpu::scf::internal::IntegralWorkspace pack_real{
        frame, BasisSet::STO3G, 0, false, {}, {}};
    cpu::scf::internal::IntegralWorkspace pack_ghost{
        frame, BasisSet::STO3G, 0, false, {}, {1}};

    EXPECT_EQ(pack_real.n_electrons, 4);
    EXPECT_EQ(pack_ghost.n_electrons, 2);
    EXPECT_EQ(pack_real.n_basis, 2);
    EXPECT_EQ(pack_ghost.n_basis, 2); // basis still present

    // V_nuc: real He2 has Z1*Z2/R; ghosted has one Z=0 → V_nuc = 0.
    const double r_bohr = 2.5 * units::kAngstromInBohr;
    EXPECT_NEAR(pack_real.V_nuc, 4.0 / r_bohr, 1e-10);
    EXPECT_NEAR(pack_ghost.V_nuc, 0.0, 1e-12);

    // Nuclear attraction V: ghost removes the Z_ghost term. For a one-center
    // diagonal V_00 (shell on atom 0), ghosting atom 1 must make |V_00|
    // smaller in magnitude than the real-dimer value (atom 1 no longer
    // attracts density on atom 0).
    EXPECT_LT(std::abs(pack_ghost.V(0, 0)), std::abs(pack_real.V(0, 0)));

    // Ghost atom has Z=0 in the published atom list.
    EXPECT_EQ(pack_ghost.atoms[1].Z, 0);
    EXPECT_EQ(pack_ghost.atoms[0].Z, 2);
}

TEST(IntegralWorkspace, ConstructorRejectsOutOfRangeGhostIndex) {
    auto frame = make_he2();
    EXPECT_THROW((cpu::scf::internal::IntegralWorkspace{
                     frame, BasisSet::STO3G, 0, false, {}, {99}}),
                 std::out_of_range);
}

TEST(IntegralWorkspace, ConstructorTreatsEmptyGhostListAsDefault) {
    auto frame = make_he2();
    cpu::scf::internal::IntegralWorkspace a{frame, BasisSet::STO3G};
    cpu::scf::internal::IntegralWorkspace b{
        frame, BasisSet::STO3G, 0, false, {}, {}};
    EXPECT_EQ(a.n_electrons, b.n_electrons);
    EXPECT_EQ(a.n_basis, b.n_basis);
    EXPECT_NEAR(a.V_nuc, b.V_nuc, 1e-14);
}

// ── Cartesian → spherical ───────────────────────────────────────────

/// H2O/def2-SVP: 25 Cartesian AOs collapse to 24 spherical AOs.
TEST(IntegralWorkspace,
     ConstructorSandwichesSphericalBasisToSphericalDimension) {
    const auto f = make_water_pinned();
    const cpu::scf::internal::IntegralWorkspace p{f, BasisSet::Def2SVP};
    EXPECT_TRUE(p.spherical());
    EXPECT_EQ(p.n_basis, 24);
    EXPECT_EQ(p.n_basis_cart, 25);
    EXPECT_EQ(p.n_ao_cart(), 25);
    EXPECT_EQ(static_cast<int>(p.S.shape(0)), 24);
    EXPECT_EQ(static_cast<int>(p.Hcore.shape(1)), 24);
}

/// 6-31G* stays Cartesian by definition: dimension unchanged (19 for H2O).
TEST(IntegralWorkspace, ConstructorKeepsCartesianDimensionOfCartesianBasis) {
    const auto f = make_water_pinned();
    const cpu::scf::internal::IntegralWorkspace p{f, BasisSet::Pople631Gs};
    EXPECT_FALSE(p.spherical());
    EXPECT_EQ(p.n_basis, 19);
    EXPECT_EQ(p.n_ao_cart(), 19);
}

/// The spherical overlap has an exactly unit diagonal — the sandwich with the
/// double-factorial-absorbed c2s blocks lands on normalized spherical AOs.
/// (The explicit 5x5 sandwich identity at 1e-12 lives in test_cart2sph.cpp.)
TEST(IntegralWorkspace, ConstructorGivesUnitSphericalOverlapDiagonal) {
    const auto f = make_water_pinned();
    const cpu::scf::internal::IntegralWorkspace p{f, BasisSet::Def2SVP};
    for (int i = 0; i < p.n_basis; ++i)
        EXPECT_NEAR(p.S(i, i), 1.0, 1e-12) << "S diag " << i;
}

/// Spot-check off-diagonal spherical overlap vs pinned PySCF values
/// (PySCF 2.14.0, cart=False; tolerance loosened to 1e-8 for the Å→Bohr
/// constant difference between codes).
TEST(IntegralWorkspace, ConstructorMatchesPinnedPyscfSphericalOverlap) {
    const auto f = make_water_pinned();
    const cpu::scf::internal::IntegralWorkspace p{f, BasisSet::Def2SVP};
    EXPECT_NEAR(p.S(0, 1), -0.3440165538027238, 1e-8);
    EXPECT_NEAR(p.S(0, 14), -0.04787596383062501, 1e-8);
    EXPECT_NEAR(p.S(5, 20), -0.06485770181065395, 1e-8);
    EXPECT_NEAR(p.S(9, 10), 0.0, 1e-12); // dxy ⊥ dyz on the same center
}

// ── Effective core potentials ───────────────────────────────────────

/// I2/def2-SVP with def2-ECP: valence electron count, Z_val in V_nuc,
/// S and T byte-untouched, V changed.
TEST(IntegralWorkspace, ConstructorWiresEcpIntoValenceCountAndPotential) {
    const auto frame = make_i2();
    const cpu::scf::internal::IntegralWorkspace ae{frame, BasisSet::Def2SVP};
    const cpu::scf::internal::IntegralWorkspace ve{frame, BasisSet::Def2SVP, 0,
                                                   false, "def2-ECP"};

    // Electron and AO bookkeeping: 2 * (53 - 28) = 50 valence electrons.
    EXPECT_EQ(ae.n_electrons, 106);
    EXPECT_EQ(ve.n_electrons, 50);
    EXPECT_EQ(ve.n_occ(), 25);
    EXPECT_TRUE(ve.has_ecp);
    EXPECT_FALSE(ae.has_ecp);
    EXPECT_EQ(ve.n_basis, ae.n_basis); // same valence basis, 52 spherical
    EXPECT_EQ(ve.n_basis, 52);

    // V_nuc uses Z_val = 25: 625 / R. PySCF 2.14.0: mol.energy_nuc() =
    // 124.05692304013505 for I2 at 2.666 A (identical Bohr constant).
    const double r_bohr =
        units::convert(2.666, units::Length::Angstrom, units::Length::Bohr);
    EXPECT_NEAR(ve.V_nuc, 625.0 / r_bohr, 1e-12);
    EXPECT_NEAR(ve.V_nuc, 124.05692304013505, 1e-8);
    EXPECT_NEAR(ae.V_nuc, 53.0 * 53.0 / r_bohr, 1e-12);

    // S and T are byte-untouched by the ECP; V (and hence Hcore) differs.
    ASSERT_EQ(ae.S.shape(), ve.S.shape());
    double max_dS = 0.0, max_dT = 0.0, max_dV = 0.0;
    for (std::size_t i = 0; i < ae.S.shape()[0]; ++i) {
        for (std::size_t j = 0; j < ae.S.shape()[1]; ++j) {
            max_dS = std::max(max_dS, std::abs(ae.S(i, j) - ve.S(i, j)));
            max_dT = std::max(max_dT, std::abs(ae.T(i, j) - ve.T(i, j)));
            max_dV = std::max(max_dV, std::abs(ae.V(i, j) - ve.V(i, j)));
        }
    }
    EXPECT_EQ(max_dS, 0.0);
    EXPECT_EQ(max_dT, 0.0);
    EXPECT_GT(max_dV, 1.0); // core removal changes V by O(Z_core)
}

/// The pack retains the ECP centers so the gradient can rebuild dU/dR
/// (one iodine atom, def2-SVP + def2-ECP).
TEST(IntegralWorkspace, ConstructorRetainsEcpCenters) {
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = 53; // I
    f.box = cpu::Box::cubic(50.0);
    const cpu::scf::internal::IntegralWorkspace p{f, BasisSet::Def2SVP, 0,
                                                  false, "def2-ECP"};
    EXPECT_TRUE(p.has_ecp);
    EXPECT_EQ(p.ecp_centers.size(), 1u);
}

/// H2O: every atom is all-electron in def2-ECP — the pack must be identical
/// to the empty-ecp path (per-element table, no global switch).
TEST(IntegralWorkspace, ConstructorLeavesAllElectronMoleculeUnchangedByEcp) {
    const auto h2o = make_water_pinned();
    const cpu::scf::internal::IntegralWorkspace plain{h2o, BasisSet::Def2SVP};
    const cpu::scf::internal::IntegralWorkspace named{h2o, BasisSet::Def2SVP, 0,
                                                      false, "def2-ECP"};
    EXPECT_FALSE(named.has_ecp);
    EXPECT_EQ(named.n_electrons, plain.n_electrons);
    EXPECT_EQ(named.V_nuc, plain.V_nuc);
    double max_dH = 0.0;
    for (std::size_t i = 0; i < plain.Hcore.shape()[0]; ++i)
        for (std::size_t j = 0; j < plain.Hcore.shape()[1]; ++j)
            max_dH = std::max(max_dH,
                              std::abs(plain.Hcore(i, j) - named.Hcore(i, j)));
    EXPECT_EQ(max_dH, 0.0);
}

TEST(IntegralWorkspace, ConstructorRejectsUnknownEcpFamily) {
    const auto h2o = make_water_pinned();
    EXPECT_THROW(cpu::scf::internal::IntegralWorkspace(h2o, BasisSet::Def2SVP,
                                                       0, false, "no-such"),
                 std::runtime_error);
}
