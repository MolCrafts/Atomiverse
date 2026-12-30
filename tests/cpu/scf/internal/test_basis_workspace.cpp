/// @file tests/cpu/scf/internal/test_basis_workspace.cpp
/// @brief Unit tests of `cpu::scf::AtomList` and `cpu::scf::ShellList`
///        (cpu/scf/internal/basis_workspace.h): electron count, ghost atoms,
///        Cartesian AO count per orbital basis, and the throws for elements a
///        basis or auxiliary table does not ship and for bad ghost indices.
///        No SCF.

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/internal/basis_workspace.h"

using namespace ATV;
using cpu::scf::AtomList;
using cpu::scf::AuxBasis;
using cpu::scf::BasisSet;
using cpu::scf::ShellList;

namespace
{

cpu::Frame one_atom(int Z)
{
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = Z;
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.box = cpu::Box::cubic(20.0);
    return f;
}

/// He–He dimer at `r_ang` Å along x (two closed-shell He atoms).
cpu::Frame make_he2(double r_ang = 2.5)
{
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

} // namespace

// ── AtomList ──────────────────────────────────────────────────────────

TEST(AtomList, ConstructorSubtractsChargeFromElectronCount)
{
    const auto f = one_atom(17);
    const AtomList atoms{f, -1};
    EXPECT_EQ(atoms.n_electrons, 18);
}

/// He2 with atom 1 ghosted: only atom 0 contributes electrons and nuclear
/// charge; the true Z stays in basis_z for the basis lookup.
TEST(AtomList, ConstructorZeroesGhostChargeAndElectronsButKeepsBasisZ)
{
    auto frame = make_he2();
    AtomList real{frame, 0, {}};
    EXPECT_EQ(real.n_electrons, 4); // 2 He × Z=2
    EXPECT_EQ(real.atoms[0].Z, 2);
    EXPECT_EQ(real.atoms[1].Z, 2);
    EXPECT_EQ(real.basis_z[0], 2);
    EXPECT_EQ(real.basis_z[1], 2);

    AtomList ghosted{frame, 0, {1}};
    EXPECT_EQ(ghosted.n_electrons, 2);
    EXPECT_EQ(ghosted.atoms[0].Z, 2);
    EXPECT_EQ(ghosted.atoms[1].Z, 0);
    EXPECT_EQ(ghosted.basis_z[0], 2);
    EXPECT_EQ(ghosted.basis_z[1], 2); // true Z preserved for basis lookup
}

TEST(AtomList, ConstructorRejectsOutOfRangeGhostIndex)
{
    auto frame = make_he2();
    EXPECT_THROW((AtomList{frame, 0, {2}}), std::out_of_range);
    EXPECT_THROW((AtomList{frame, 0, {-1}}), std::out_of_range);
}

// ── ShellList ─────────────────────────────────────────────────────────

TEST(ShellList, ConstructorNormalizesSto3gContractions)
{
    for (int z = 1; z <= 18; ++z)
    {
        const ShellList basis{AtomList{one_atom(z), 0}, BasisSet::STO3G, true};
        for (const auto& shell : basis.shells)
            EXPECT_NEAR(cpu::scf::native::overlap(shell, shell), 1., 1e-14);
    }
}

TEST(ShellList, ConstructorCountsSto3gCartesianAos)
{
    // Minimal basis: 1s, 2s, 2p for F and Ne, plus 3s and 3p for Na through Ar.
    for (int z = 9; z <= 18; ++z)
    {
        const ShellList basis{AtomList{one_atom(z), 0}, BasisSet::STO3G};
        EXPECT_EQ(basis.n_basis, z <= 10 ? 5 : 9);
    }
}

TEST(ShellList, ConstructorRejectsPotassiumInSto3g)
{
    const AtomList atoms{one_atom(19), 0};
    EXPECT_THROW((ShellList{atoms, BasisSet::STO3G}), std::runtime_error);
}

TEST(ShellList, ConstructorCountsCartesianAosOfOrbitalBasis)
{
    // Cl: 6-31+G* → 23 Cartesian AOs; aug-cc-pVDZ → 29 Cartesian shells
    // (spherical collapse to 27 happens downstream in internal::IntegralWorkspace).
    const auto f = one_atom(17);
    const AtomList atoms{f, -1};
    const ShellList pgs{atoms, BasisSet::Pople631pGs};
    EXPECT_EQ(pgs.n_basis, 23);
    const ShellList aug{atoms, BasisSet::AugCcPVDZ};
    EXPECT_EQ(aug.n_basis, 29);
}

/// Shells are looked up through basis_z: a ghost atom keeps its AOs
/// (STO-3G He = 1 s shell per atom → 2 AOs for the dimer, ghost or not).
TEST(ShellList, ConstructorLooksUpShellsOfGhostAtomByBasisZ)
{
    auto frame = make_he2();
    AtomList both{frame, 0, {}};
    ShellList shells_both{both, BasisSet::STO3G};

    AtomList one_ghost{frame, 0, {1}};
    ShellList shells_ghost{one_ghost, BasisSet::STO3G};

    EXPECT_EQ(shells_both.n_basis, 2);
    EXPECT_EQ(shells_ghost.n_basis, 2);
}

/// The message names the basis.
TEST(ShellList, ConstructorRejectsElementMissingFromOrbitalBasis)
{
    const auto he = one_atom(2); // He: absent from 6-31+G* table
    const AtomList he_atoms{he, 0};
    try
    {
        const ShellList shells{he_atoms, BasisSet::Pople631pGs};
        FAIL() << "expected std::runtime_error";
    }
    catch (const std::runtime_error& e)
    {
        EXPECT_NE(std::string(e.what()).find("6-31+G*"), std::string::npos) << e.what();
    }

    const auto k = one_atom(19); // K: absent from aug-cc-pVDZ
    const AtomList k_atoms{k, 0};
    try
    {
        const ShellList shells{k_atoms, BasisSet::AugCcPVDZ};
        FAIL() << "expected std::runtime_error";
    }
    catch (const std::runtime_error& e)
    {
        EXPECT_NE(std::string(e.what()).find("aug-cc-pVDZ"), std::string::npos) << e.what();
    }
}

// ── Missing JKFIT row throws, naming the element and the aux basis. ──
TEST(ShellList, ConstructorRejectsElementMissingFromAuxBasis)
{
    AtomList atoms;
    atoms.atoms.resize(1);
    atoms.atoms[0].Z = 2; // He: no def2-universal-jkfit row shipped
    atoms.atoms[0].pos[0] = 0.0;
    atoms.atoms[0].pos[1] = 0.0;
    atoms.atoms[0].pos[2] = 0.0;
    try
    {
        ShellList aux(atoms, AuxBasis::Def2JKFIT);
        FAIL() << "expected std::runtime_error for missing JKFIT element";
    }
    catch (const std::runtime_error& e)
    {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("def2-universal-jkfit"), std::string::npos) << msg;
        EXPECT_NE(msg.find("Z=2"), std::string::npos) << msg;
    }
}
