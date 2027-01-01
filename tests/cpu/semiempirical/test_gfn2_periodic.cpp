/// @file tests/cpu/semiempirical/test_gfn2_periodic.cpp
/// @brief GFN2 periodic boundary requirements and crystal reference values.

#include <cstddef>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"

#include "cpu/semiempirical/gfn2_helpers.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "support/reference.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;
using atv_test::semiempirical::gfn2::Molecule;

namespace qm = atv_test::semiempirical;

TEST(GFN2, ConstructorRejectsOpenShellLattice)
{
    EXPECT_THROW((GFN2{0, 3, DftbBoundary::lattice}), std::invalid_argument);
}

TEST(GFN2, ConstructorRejectsChargedLattice)
{
    EXPECT_THROW((GFN2{1, 1, DftbBoundary::lattice}), std::invalid_argument);
}

TEST(GFN2, BuildRejectsSlabForLattice)
{
    GFN2 method(0, 1, DftbBoundary::lattice);
    auto frame = qm::make_water();
    frame.box = cpu::Box(Mat3::diagonal(6., 6., 6.), {true, true, false});
    cpu::Context context;
    cpu::PairList full;
    full.cutoff = 27.;
    context.md.full_pair_list = &full;
    EXPECT_THROW(method.build({context, frame}), std::invalid_argument);
}

TEST(GFN2, BuildRequiresNeighborProviderForLattice)
{
    GFN2 method(0, 1, DftbBoundary::lattice);
    auto frame = qm::make_water();
    frame.box = cpu::Box::cubic(6.);
    cpu::Context context;
    EXPECT_THROW(method.build({context, frame}), std::invalid_argument);
}

namespace
{
// tblite 0.8.0 Calculator("GFN2-xTB"), neutral singlet, all axes periodic,
// 0 K, accuracy 5e-5, max-iter 250, mixer-damping 0.4. Each cell has its
// own Gamma calculation. Rows store Z, Cartesian xyz [Å], charge [e] and
// -gradient [eV/Å]. Energy [eV], 27.211386245988 eV/Eh, 1.8897261245650618 Bohr/Å.
struct Crystal
{
    Mat3 cell;
    Molecule motif;

    void read(atv_test::Reference& in)
    {
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
                in(cell(i, j));
        }
        in(motif);
    }
};

class GFN2Periodic : public testing::TestWithParam<int>
{
};

TEST_P(GFN2Periodic, CalcForcesMatchesIceAndUreaAcrossCellFaces)
{
    const auto crystal = atv_test::Reference::load<std::vector<Crystal>>("gfn2_periodic").at(GetParam());
    const auto& [name, energy, atoms] = crystal.motif;
    SCOPED_TRACE(name);
    cpu::Frame frame(static_cast<LocalInt>(atoms.size()));
    frame.box = cpu::Box(crystal.cell);
    for (std::size_t i = 0; i < atoms.size(); ++i)
    {
        frame.span(kAtom_tag)[i] = static_cast<TagInt>(i + 1);
        frame.span(kAtom_atomic_number)[i] = static_cast<int>(atoms[i][0]);
        frame.span(kAtom_x)[i] = static_cast<StorageReal>(atoms[i][1]);
        frame.span(kAtom_y)[i] = static_cast<StorageReal>(atoms[i][2]);
        frame.span(kAtom_z)[i] = static_cast<StorageReal>(atoms[i][3]);
    }
    GFN2 method{0, 1, DftbBoundary::lattice};
    method.set_max_iter(250);
    method.set_convergence(1e-9);
    const auto check = [&](cpu::Frame& cell) {
        method.calc_forces(cell);
        EXPECT_NEAR(cell.meta.get(kEnergy), energy, 1e-4);
        for (std::size_t i = 0; i < atoms.size(); ++i)
        {
            SCOPED_TRACE(i);
            EXPECT_NEAR(cell.span(kAtom_charge)[i], atoms[i][4], 1e-4);
            EXPECT_NEAR(cell.span(kAtom_fx)[i], atoms[i][5], 1e-3);
            EXPECT_NEAR(cell.span(kAtom_fy)[i], atoms[i][6], 1e-3);
            EXPECT_NEAR(cell.span(kAtom_fz)[i], atoms[i][7], 1e-3);
        }
    };
    check(frame);
    cpu::Frame shifted = frame;
    const auto move = [&](std::size_t i, const Vec3& image) {
        const auto shift = crystal.cell * image;
        shifted.span(kAtom_x)[i] += static_cast<StorageReal>(shift[0]);
        shifted.span(kAtom_y)[i] += static_cast<StorageReal>(shift[1]);
        shifted.span(kAtom_z)[i] += static_cast<StorageReal>(shift[2]);
    };
    move(1, {2, -1, 1});
    move(atoms.size() - 1, {-1, 0, 0});
    check(shifted);
    // Identical Gamma problem, so compare at SCC precision (1e-9 e).
    EXPECT_NEAR(shifted.meta.get(kEnergy), frame.meta.get(kEnergy), 1e-8);
    for (std::size_t i = 0; i < atoms.size(); ++i)
    {
        EXPECT_NEAR(shifted.span(kAtom_charge)[i], frame.span(kAtom_charge)[i], 1e-8);
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            EXPECT_NEAR(shifted.span(key)[i], frame.span(key)[i], 1e-7);
    }
}

INSTANTIATE_TEST_SUITE_P(Gamma, GFN2Periodic, testing::Range(0, 4));

TEST(GFN2, CalcForcesMatchesPolarIceLayerAcrossFace)
{
    // tblite 0.8.0 Calculator("GFN2-xTB"), same settings and units as Crystal.
    // Repeat distorted ice Ic 1 x 2 x 2 and extend x to 22 Å, keeping all
    // three axes periodic. The finite charge sum depends on the layer's
    // position in the cell, even though it spans less than half the x period.
    const auto ice = atv_test::Reference::load<std::vector<Crystal>>("gfn2_periodic").front();
    const auto& atoms = ice.motif.atoms;
    ASSERT_EQ(atoms.size(), 24U);
    const double y = ice.cell(1, 1);
    const double z = ice.cell(2, 2);
    GFN2 method{0, 1, DftbBoundary::lattice};
    method.set_max_iter(250);
    method.set_convergence(1e-9);
    const auto check = [&](double dx, bool wrap, double energy) {
        SCOPED_TRACE(dx);
        SCOPED_TRACE(wrap);
        cpu::Frame frame(96);
        frame.box = cpu::Box(Mat3::diagonal(22., 2 * y, 2 * z));
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            const auto& atom = atoms[i % 24];
            const double x = atom[1] + dx;
            const int layer = i / 48;
            frame.span(kAtom_tag)[i] = i + 1;
            frame.span(kAtom_atomic_number)[i] = static_cast<int>(atom[0]);
            frame.span(kAtom_x)[i] = static_cast<StorageReal>(wrap && x < 0 ? x + 22. : x);
            frame.span(kAtom_y)[i] = static_cast<StorageReal>(atom[2] + layer * y);
            frame.span(kAtom_z)[i] = static_cast<StorageReal>(atom[3] + (i / 24 % 2) * z);
        }
        method.calc_forces(frame);
        EXPECT_NEAR(frame.meta.get(kEnergy), energy, 1e-4);
    };
    check(6., false, -4412.997576625679);
    check(-1.32, false, -4412.9973204652015);
    check(-1.32, true, -4412.9973204652015);
}
} // namespace
