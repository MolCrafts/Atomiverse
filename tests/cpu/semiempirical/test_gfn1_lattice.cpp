#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV;
using namespace ATV::cpu::semiempirical;

TEST(Gfn1Lattice, BuildRequiresARegisteredList)
{
    auto frame = atv_test::semiempirical::make_water();
    cpu::Context ctx;
    GFN1 method(0, 1, 0., DftbBoundary::lattice);
    EXPECT_THROW(method.build({ctx, frame}), std::invalid_argument);
}

TEST(Gfn1Lattice, CalcEnergyIncludesSitesBeyondDispersionRange)
{
    // Two H2 molecules separated by more than 50 Bohr from every
    // image of the other. The Ewald blocks still require both sites.
    cpu::Frame f(4);
    f.box = cpu::Box::cubic(36.);
    for (int a = 0; a < 4; ++a)
    {
        const double start = a < 2 ? 1. : 18.;
        f.span(kAtom_tag)[a] = a + 1;
        f.span(kAtom_atomic_number)[a] = 1;
        f.span(kAtom_x)[a] = start + (a % 2) * .75;
        f.span(kAtom_y)[a] = start;
        f.span(kAtom_z)[a] = start;
    }
    GFN1 method(0, 1, 0., DftbBoundary::lattice);
    method.calc_energy(f);
    EXPECT_TRUE(std::isfinite(method.last_energy()));
}

// tblite 0.8.0 Calculator("GFN1-xTB"), all axes periodic, neutral singlet,
// 0 K, accuracy 5e-5 (charge threshold 1e-9 e), mixer 0.4, max-iter 250.
// Cell columns and xyz below in Angstrom, multiplied by 1.8897261245650618.
// energy in Eh times 27.211386245988, charges in e and negative gradient
// in Eh/Bohr converted to eV/Angstrom. Each Gamma cell is independent.
// The wrapped input translates H1 by the second lattice vector.
// Absolute acceptance limits: 1e-4 eV/cell, 1e-4 e, 1e-3 eV/Angstrom.
cpu::Frame crystal(int copies, bool wrap)
{
    Mat3 h;
    h(0, 0) = copies * 5.31;
    h(0, 1) = .83;
    h(0, 2) = -.47;
    h(1, 0) = h(2, 0) = h(2, 1) = 0;
    h(1, 1) = 5.68;
    h(1, 2) = .64;
    h(2, 2) = 6.11;
    cpu::Frame f(6 * copies);
    f.box = cpu::Box(h);
    constexpr double xyz[][3] = {{1.31, 1.57, 1.84}, {2.234, 1.729, 2.068}, {.958, 2.412, 1.531},
                                 {3.72, 3.91, 4.24}, {4.518, 3.492, 4.589}, {3.859, 4.841, 4.041}};
    for (int a = 0; a < f.nlocal(); ++a)
    {
        f.span(kAtom_tag)[a] = a + 1;
        f.span(kAtom_atomic_number)[a] = a % 3 == 0 ? 8 : 1;
        f.span(kAtom_x)[a] = xyz[a % 6][0] + (a >= 6 ? 5.31 : 0.) + (wrap && a == 1 ? .83 : 0.);
        f.span(kAtom_y)[a] = xyz[a % 6][1] + (wrap && a == 1 ? 5.68 : 0.);
        f.span(kAtom_z)[a] = xyz[a % 6][2];
    }
    return f;
}

void check_crystal(int copies, bool wrap)
{
    auto f = crystal(copies, wrap);
    GFN1 method(0, 1, 0., DftbBoundary::lattice);
    method.set_convergence(1e-9);
    method.calc_forces(f);
    EXPECT_NEAR(method.last_energy(), copies == 1 ? -314.020754665546 : -628.0563455810114, 1.e-4);
    // q, Fx, Fy, Fz, first the primitive cell then both halves of the doubled cell.
    constexpr double reference[][4] = {
        {-.675203029, .149431146, .198556627, -.023047833}, {.339801153, -.254038359, .002306718, -.035390982},
        {.335035344, .111325376, -.170738756, .092448650},  {-.681113373, -.065554913, -.231381044, .025991633},
        {.339280431, -.196078925, .464263614, -.197332877}, {.342199475, .254915675, -.263007158, .137331410},
        {-.674927803, .142450666, .195432667, -.020897893}, {.339609836, -.239976281, .004015049, -.037545373},
        {.334847179, .104592291, -.168848507, .092431603},  {-.681019634, -.069854615, -.235027216, .025889657},
        {.339310071, -.190610304, .465646214, -.197547440}, {.342180351, .253398089, -.261218193, .137669440},
        {-.674927781, .142450391, .195432577, -.020897875}, {.339609846, -.239976060, .004015055, -.037545362},
        {.334847147, .104592496, -.168848432, .092431582},  {-.681019656, -.069854812, -.235027195, .025889665},
        {.339310094, -.190610146, .465646205, -.197547453}, {.342180350, .253398284, -.261218224, .137669449}};
    for (int a = 0; a < f.nlocal(); ++a)
    {
        SCOPED_TRACE(a);
        const auto& row = reference[a + 6 * (copies - 1)];
        EXPECT_NEAR(f.span(kAtom_charge)[a], row[0], 1.e-4);
        EXPECT_NEAR(f.span(kAtom_fx)[a], row[1], 1.e-3);
        EXPECT_NEAR(f.span(kAtom_fy)[a], row[2], 1.e-3);
        EXPECT_NEAR(f.span(kAtom_fz)[a], row[3], 1.e-3);
    }
}
TEST(Gfn1Lattice, CalcForcesSkewWaterCell) { check_crystal(1, false); }
TEST(Gfn1Lattice, CalcForcesWrappedHydrogen) { check_crystal(1, true); }
TEST(Gfn1Lattice, CalcForcesDoubledCell) { check_crystal(2, false); }

TEST(Gfn1Lattice, CalcStressSkewWaterAndReplica)
{
    // Same tblite 0.8.0 inputs above with GFN1 D3(BJ). Convert singlepoint
    // virial to compression-positive eV/Angstrom^3 by -27.211386245988 / det(h).
    // Absolute limit 1e-5 eV/Angstrom^3 for each Cartesian entry.
    constexpr double sigma[][3][3] = {{{-.002565236844, .001977080394, -.001299447819},
                                       {.001977080394, -.003685163742, .001175237054},
                                       {-.001299447819, .001175237054, -.001311658583}},
                                      {{-.002970902125, .001940510726, -.001273331614},
                                       {.001940510726, -.003681732939, .001178521153},
                                       {-.001273331614, .001178521153, -.001330722530}}};
    constexpr int index[][3] = {{0, 3, 4}, {3, 1, 5}, {4, 5, 2}};
    GFN1 method(0, 1, 0., DftbBoundary::lattice);
    method.set_convergence(1e-9);
    for (int copies : {1, 2})
    {
        SCOPED_TRACE(copies);
        auto frame = crystal(copies, false);
        frame.span(kAtom_fx)[0] = 1.;
        const auto stress = method.calc_stress(frame);
        EXPECT_EQ(frame.span(kAtom_fx)[0], 1.);
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
                EXPECT_NEAR(stress[index[i][j]], sigma[copies - 1][i][j], 1.e-5);
        }
    }
}

TEST(Gfn1Lattice, CalcForcesCountsImagesOnceAtEwaldSplit)
{
    // tblite 0.8.0 Calculator("GFN1-xTB"), periodic xyz, neutral singlet,
    // 0 K, accuracy 5e-5, mixing 0.4, max-iter 250. Energy in Eh times
    // 27.211386245988, absolute limit 1e-4 eV/cell. Positions in Angstrom.
    // Seven water spacings put equivalent sites exactly at 40 Bohr.
    // Each row gives the cell energies just below, at and above the split.
    constexpr double reference[][3] = {{-3144.899363673143, -3144.899363673206, -3144.899363673269},
                                       {-3773.879077265952, -3773.879077266029, -3773.879077266106}};
    constexpr double xyz[][3] = {{1.31, 1.57, 1.84}, {2.234, 1.729, 2.068}, {.958, 2.412, 1.531}};
    for (int skew : {0, 1})
    {
        const int layers = 5 + skew;
        for (int side : {-1, 0, 1})
        {
            SCOPED_TRACE(skew);
            SCOPED_TRACE(side);
            const double a = 40. / 7. / 1.8897261245650618 * (1. + side * 1.e-10);
            Mat3 cell = Mat3::diagonal(2 * a, 2 * a, layers * a);
            cell(0, 2) = skew * a;
            cpu::Frame frame(12 * layers);
            frame.box = cpu::Box(cell);
            for (int i = 0; i < frame.nlocal(); ++i)
            {
                const int water = i / 3;
                const int column = water / layers;
                const int ix = column / 2;
                const int iy = column % 2;
                const int iz = water % layers;
                const auto& r = xyz[i % 3];
                frame.span(kAtom_tag)[i] = i + 1;
                frame.span(kAtom_atomic_number)[i] = i % 3 == 0 ? 8 : 1;
                frame.span(kAtom_x)[i] = (r[0] - 1.2) + a * ix;
                frame.span(kAtom_y)[i] = (r[1] - 1.2) + a * iy;
                frame.span(kAtom_z)[i] = (r[2] - 1.2) + a * iz;
            }
            GFN1 method(0, 1, 0., DftbBoundary::lattice);
            method.set_convergence(1.e-9);
            method.calc_forces(frame);
            EXPECT_NEAR(method.last_energy(), reference[skew][side + 1], 1.e-4);
        }
    }
}
} // namespace
