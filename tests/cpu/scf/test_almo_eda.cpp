#include "atomiverse/cpu/scf/almo_eda.h"
#include "atomiverse/cpu/scf/internal/almo_orbitals.h"
#include "atomiverse/cpu/scf/internal/dimer_fragments.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/mean_field_energy.h"
#include "support/reference.h"

#include <gtest/gtest.h>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

namespace
{
namespace cpu = ATV::cpu;
namespace scf = ATV::cpu::scf;
namespace internal = scf::internal;
using ATV::cpu::scf::BasisSet;
using ATV::cpu::scf::RealMatrix;
using ATV::cpu::scf::internal::AlmoBlock;
using ATV::cpu::scf::internal::AlmoProjector;
using scf::EDA;
using scf::EDAResult;

TEST(EDA, ConstructorRejectsInvalidControls)
{
    EXPECT_THROW(EDA(BasisSet::STO3G, 0), std::invalid_argument);
    EXPECT_THROW(EDA(BasisSet::STO3G, 1e-11, 0), std::invalid_argument);
}

// PySCF 2.15.1 RHF/STO-3G singlets, coordinates below in Å times 1.8897261245650618 Bohr/Å.
// conv_tol=1e-11, conv_tol_grad=1e-12, conv_check=False. almo_occupied.npy holds the occupied
// columns of A, B, the constrained minimum and the relaxed dimer, in column-major order.
// SciPy 1.18.1 least_squares (three-point Jacobian) zeroed the projected gradient in
// C_X = O_X + V_X t_X to < 1e-11. Evaluate each fixed determinant once, without SCF.
struct Orbitals
{
    RealMatrix a, b, block, relaxed;
    void read(atv_test::Reference& in) { in(a, b, block, relaxed); }
};

double determinant_energy(const internal::IntegralWorkspace& ints, const internal::ExactJK& jk, const RealMatrix& c)
{
    AlmoProjector projector(c.shape(0), c.shape(1));
    const auto& p = projector.density(c, ints.S);
    RealMatrix j;
    RealMatrix k;
    jk.compute(p, j, k);
    const RealMatrix f = ints.Hcore + j - .5 * k;
    return internal::mean_field_energy_at_density(true, true, ints.Hcore, f, f, j, p, p, 0, 0, ints.V_nuc, 0, 0).total;
}

struct Atom
{
    int number, group;
    double x, y, z;
};

EDAResult fixed_levels(std::initializer_list<Atom> atoms, const Orbitals& orbitals)
{
    using namespace ATV;
    cpu::Frame frame(static_cast<int>(atoms.size()));
    frame.box = cpu::Box::cubic(30);
    frame.block("atoms").insert(cpu::kAtomGroupMask.key,
                                cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    int i = 0;
    for (const auto& atom : atoms)
    {
        frame.span(kAtom_atomic_number)[i] = atom.number;
        frame.span(cpu::kAtomGroupMask)[i] = atom.group;
        frame.span(kAtom_x)[i] = atom.x;
        frame.span(kAtom_y)[i] = atom.y;
        frame.span(kAtom_z)[i] = atom.z;
        ++i;
    }

    const internal::DimerFragments pair(frame, {0, 0}, "EDA");
    auto isolate = [&](int index, const RealMatrix& c) {
        const internal::IntegralWorkspace ints(pair.monomer(index), BasisSet::STO3G, 0, false, {}, {}, false, true);
        internal::ExactJK jk;
        jk.prepare(ints.view());
        return internal::AlmoMonomer{c, xt::eye<double>(ints.n_basis), ints.Hcore, determinant_energy(ints, jk, c),
                                     ints.V_nuc};
    };
    const std::array fragments{isolate(0, orbitals.a), isolate(1, orbitals.b)};
    const internal::IntegralWorkspace ints(frame, BasisSet::STO3G, 0, false, {}, {}, false, true);
    internal::ExactJK jk;
    jk.prepare(ints.view());
    const auto product = internal::almo_product(frame, ints.view(), fragments);
    RealMatrix jb;
    jk.compute(std::array{internal::JKRequest{&product.density[1], &jb}});
    const double e0 = fragments[0].energy + fragments[1].energy;
    return {e0,
            e0 + internal::almo_electrostatic(ints.view(), fragments, product, jb),
            determinant_energy(ints, jk, product.occupied),
            determinant_energy(ints, jk, orbitals.block),
            determinant_energy(ints, jk, orbitals.relaxed),
            0,
            0};
}

// levels_Eh: monomer kernel sum, energy_tot(PA+PB) + Tr[PA K(PB)]/2, S-QR frozen,
// constrained minimum, dimer kernel. terms_Eh are adjacent changes, interaction_Eh is
// the independent dimer-minus-monomers total.
void check_levels(const EDAResult& r, std::array<double, 5> levels, std::array<double, 4> terms, double interaction)
{
    EXPECT_NEAR(r.e0, levels[0], 1e-8);
    EXPECT_NEAR(r.e_product, levels[1], 1e-8);
    EXPECT_NEAR(r.e_frozen, levels[2], 1e-8);
    EXPECT_NEAR(r.e_block, levels[3], 1e-8);
    EXPECT_NEAR(r.e_relaxed, levels[4], 1e-8);
    EXPECT_NEAR(r.electrostatic(), terms[0], 1e-8);
    EXPECT_NEAR(r.pauli(), terms[1], 1e-8);
    EXPECT_NEAR(r.polarization(), terms[2], 1e-8);
    EXPECT_NEAR(r.charge_transfer(), terms[3], 1e-8);
    EXPECT_LT(std::abs(r.interaction() - interaction), 1e-8);
    EXPECT_LT(std::abs(r.frozen_interaction() - (levels[2] - levels[0])), 1e-8);
    EXPECT_NEAR(r.electrostatic() + r.pauli() + r.polarization() + r.charge_transfer(), r.interaction(), 1e-10);
}

constexpr Atom h1{1, 2, .25, .31, 2.11}, h2{1, 2, .25, 1.05, 2.11};

TEST(EDAResult, InteractionAtFixedHydrogenDimerOrbitals)
{
    const auto orbitals = atv_test::Reference::load<std::array<Orbitals, 2>>("almo_occupied");
    const auto r = fixed_levels({{1, 1, 0, 0, 0}, {1, 1, .74, 0, 0}, h1, h2}, orbitals[0]);
    check_levels(r,
                 {-2.23351861479285, -2.23477969623834, -2.2269949110587826, -2.2269961196431938, -2.2270687931410746},
                 {-0.0012610814454898644, 0.007784785179557385, -1.2085844112164068e-06, -7.267349788087074e-05},
                 0.006449821651775434);
}

TEST(EDAResult, InteractionAtFixedWaterHydrogenOrbitals)
{
    const auto orbitals = atv_test::Reference::load<std::array<Orbitals, 2>>("almo_occupied");
    const auto& water = orbitals[1];
    const auto r = fixed_levels({{8, 1, 0, 0, 0}, {1, 1, .9572, 0, 0}, {1, 1, -.239987, .927297, 0}, h1, h2}, water);
    check_levels(r,
                 {-76.07973700118106, -76.08264613481755, -76.06996123037163, -76.07014292570652, -76.07139154614609},
                 {-0.002909133636492811, 0.012684904445919187, -0.00018169533488787692, -0.0012486204395685263},
                 0.008345455034969973);

    // Atom order B1, A2, A1, B2, A3 with fragment labels swapped. Oxygen has five AOs.
    const auto rows = xt::keep(7, 5, 0, 1, 2, 3, 4, 8, 6);
    const Orbitals swapped{water.b, xt::view(water.a, xt::keep(5, 0, 1, 2, 3, 4, 6), xt::all()),
                           xt::view(water.block, rows, xt::all()), xt::view(water.relaxed, rows, xt::all())};
    const auto other = fixed_levels({{1, 1, .25, .31, 2.11},
                                     {1, 2, .9572, 0, 0},
                                     {8, 2, 0, 0, 0},
                                     {1, 1, .25, 1.05, 2.11},
                                     {1, 2, -.239987, .927297, 0}},
                                    swapped);
    EXPECT_LT(std::abs(r.electrostatic() - other.electrostatic()), 1e-10);
    EXPECT_LT(std::abs(r.pauli() - other.pauli()), 1e-10);
    EXPECT_LT(std::abs(r.polarization() - other.polarization()), 1e-10);
    EXPECT_LT(std::abs(r.charge_transfer() - other.charge_transfer()), 1e-10);
    EXPECT_LT(std::abs(r.interaction() - other.interaction()), 1e-10);
}

TEST(EDAResult, InteractionHasNoRelaxationWhenAllOrbitalsAreOccupied)
{
    // He2/STO-3G: either basis of the full occupied space gives P = 2 S^-1.
    const RealMatrix he = {{1.}};
    const RealMatrix frozen = xt::eye<double>(2);
    RealMatrix next = xt::zeros<double>({2, 2});
    // The full blocks must be copied even when the Fock matrix couples the sites.
    const RealMatrix s = {{1, .1}, {.1, 1}};
    const RealMatrix f = {{-1, .2}, {.2, -1}};
    AlmoBlock(RealMatrix{{1.}, {0.}}, 0, 1).update(frozen, s, f, next);
    AlmoBlock(RealMatrix{{0.}, {1.}}, 1, 1).update(frozen, s, f, next);
    const RealMatrix rotated = {{.8, -.6}, {.6, .8}};
    const auto r = fixed_levels({{2, 1, 0, 0, 0}, {2, 2, 1.5, 0, 0}}, {he, he, next, rotated});
    EXPECT_LT(std::abs(r.polarization()), 1e-12);
    EXPECT_LT(std::abs(r.charge_transfer()), 1e-12);
}

TEST(AlmoProjector, DensityNormalizesOverlappingOccupiedOrbitals)
{
    // Analytic inverse of the occupied 2x2 overlap with off-diagonal 1/2.
    const RealMatrix s = {{1, .5, 0}, {.5, 1, 0}, {0, 0, 1}};
    const RealMatrix c = {{1, 0}, {0, 1}, {0, 0}};
    AlmoProjector projector(3, 2);
    const RealMatrix p = projector.density(c, s);
    EXPECT_NEAR(p(0, 0), 8. / 3, 1e-14);
    EXPECT_NEAR(p(0, 1), -4. / 3, 1e-14);
    const RealMatrix ps = xt::linalg::dot(p, s);
    EXPECT_NEAR(ps(0, 0) + ps(1, 1) + ps(2, 2), 4, 1e-14);
    const RealMatrix psp = xt::linalg::dot(ps, p);
    for (std::size_t i = 0; i < p.size(); ++i)
        EXPECT_NEAR(psp.data()[i], 2 * p.data()[i], 1e-14);
}

TEST(AlmoProjector, DensityIsInvariantUnderFragmentRotation)
{
    const RealMatrix s = {{1, 0, .3, 0}, {0, 1, .1, 0}, {.3, .1, 1, .2}, {0, 0, .2, 1}};
    const RealMatrix c = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 0}};
    const RealMatrix rotated = {{.8, -.6, 0}, {.6, .8, 0}, {0, 0, 1}, {0, 0, 0}};
    AlmoProjector projector(4, 3);
    const RealMatrix p = projector.density(c, s);
    const auto& q = projector.density(rotated, s);
    for (std::size_t i = 0; i < p.size(); ++i)
        EXPECT_NEAR(q.data()[i], p.data()[i], 1e-10);
}

TEST(AlmoProjector, GradientRemovesOccupiedResponse)
{
    // For c=e1 and S12=1/2, dE/dc2 = 4(F21 - F11/2).
    const RealMatrix s = {{1, .5}, {.5, 1}};
    const RealMatrix f = {{2, .25}, {.25, 3}};
    const RealMatrix c = {{1.}, {0.}};
    AlmoProjector projector(2, 1);
    projector.density(c, s);
    const auto& gradient = projector.gradient(f);
    EXPECT_NEAR(gradient(0, 0), 0, 1e-14);
    EXPECT_NEAR(gradient(1, 0), -3, 1e-14);
}

TEST(AlmoProjector, DensityRejectsDependentColumns)
{
    AlmoProjector projector(2, 2);
    const RealMatrix s = {{1, 0}, {0, 1}};
    const RealMatrix c = {{1, 1}, {0, 0}};
    EXPECT_THROW(projector.density(c, s), std::runtime_error);
}

TEST(AlmoBlock, UpdateProjectsOffPartnerBeforeChoosingLowestRoot)
{
    // Projection changes the first root from 1 to 1/(1-0.5^2) > 1.2.
    const RealMatrix s = {{1, 0, .5}, {0, 1, 0}, {.5, 0, 1}};
    const RealMatrix f = {{1, 0, 0}, {0, 1.2, 0}, {0, 0, 0}};
    const RealMatrix c = {{1, 0}, {0, 0}, {0, 1}};
    AlmoBlock a(RealMatrix{{1, 0}, {0, 1}, {0, 0}}, 0, 1);
    RealMatrix next = c;
    a.update(c, s, f, next);
    EXPECT_NEAR(next(0, 0), 0, 1e-14);
    EXPECT_NEAR(std::abs(next(1, 0)), 1, 1e-14);
    EXPECT_EQ(next(2, 0), 0);
    EXPECT_EQ(next(2, 1), 1);
}
} // namespace
