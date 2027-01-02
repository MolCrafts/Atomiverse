/// @brief Molecular SCC energies, gross charges and signed force components.
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/semiempirical/dftb2.cuh"
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include <array>
#include <cmath>

namespace
{
using namespace ATV;
using ATV::cuda::semiempirical::DFTB2;
using cpu::semiempirical::DftbSkSet;

void place_formamide(cpu::Frame& frame, int offset, int charge)
{
    constexpr int species[] = {6, 8, 7, 1, 1, 1, 1};
    constexpr double xyz[][3] = {{0, 0, 0},          {1.22, .02, .01},   {-.63, 1.19, .04}, {-.56, -.95, -.02},
                                 {-1.64, 1.17, .03}, {-.15, 2.07, -.04}, {1.61, .91, -.08}};
    for (int i = 0; i < 6 + charge; ++i)
    {
        frame.span(kAtom_atomic_number)[i + offset] = species[i];
        frame.span(kAtom_tag)[i + offset] = i + offset + 1;
        frame.span(kAtom_mass)[i + offset] = species[i] == 1 ? 1 : 2 * species[i];
        frame.span(kAtom_x)[i + offset] = xyz[i][0];
        frame.span(kAtom_y)[i + offset] = xyz[i][1];
        frame.span(kAtom_z)[i + offset] = xyz[i][2] + 3.6 * (offset / 6.0);
    }
}

// DFTB+ 26.1, mio-1-1 and 3ob-3-1, SCC 1e-12 e, 0 K, H=s and C/N/O=p.
// GenFormat formamide and O-protonated formamide in angstrom, last H only
// for charge +1. results.tag mermin_energy [eV], gross_atomic_charges [e]
// and forces [eV/angstrom], converted using 27.211386245988 eV/Ha and
// 0.529177210903 angstrom/Bohr. Deck and values from c35582f86.
void check_formamide(DftbSkSet parameters, int charge, double energy, const std::vector<double>& charges,
                     const std::vector<double>& forces)
{
    cpu::Frame frame(6 + charge);
    frame.box = cpu::Box::cubic(20);
    place_formamide(frame, 0, charge);
    auto reference = frame;
    cpu::semiempirical::DFTB2 host(parameters, cpu::semiempirical::DftbBoundary::cluster, charge);
    host.set_convergence(1e-12);
    host.calc_forces(reference);
    DFTB2 method(parameters, charge);
    method.set_convergence(host.tol());
    method.calc_forces(frame);
    EXPECT_GT(method.last_scc_iterations(), 1);
    EXPECT_LE(method.last_scc_residual(), method.tol());
    constexpr double relative = 1e-9;
    EXPECT_NEAR(method.last_energy(), energy, 1e-6);
    EXPECT_NEAR(method.last_energy(), host.last_energy(), relative * std::abs(host.last_energy()));
    ASSERT_EQ(method.last_charges().size(), charges.size());
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        SCOPED_TRACE(i);
        EXPECT_NEAR(method.last_charges()[i], charges[i], 1e-7);
        EXPECT_NEAR(method.last_charges()[i], host.last_charges()[i], relative * std::abs(host.last_charges()[i]));
        int k = 0;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            double f = frame.span(key)[i];
            double cpu_force = reference.span(key)[i];
            EXPECT_NEAR(f, forces[3 * i + k], 1e-5);
            EXPECT_NEAR(f, cpu_force, relative * std::abs(cpu_force));
            ++k;
        }
    }
}

TEST(DFTB2, CalcForcesMatchesMioSketchFormamide)
{
    check_formamide(DftbSkSet::MioSketch, 0, -232.07443471714956,
                    {0.414877705274158, -0.495739692075168, -0.336114368712488, 0.0130533342859654, 0.184283447949982,
                     0.219639573277552},
                    {2.4537456341205597, 0.3272333619200927, 0.08577938017082862, 0.7767754860390693,
                     -0.7341270563619698, -0.10270629964504531, -2.236230900150194, -0.06533318547328419,
                     0.07442778406126269, -0.9154372707885693, -0.47405269948416917, 0.004139742853538218,
                     -0.6372833023301752, 0.42593082609363625, -0.040560341687175275, 0.558430353109309,
                     0.5203487533056947, -0.021080265753408954});
}

TEST(DFTB2, CalcForcesMatchesMioSketchProtonatedFormamide)
{
    check_formamide(DftbSkSet::MioSketch, 1, -234.82514934343004,
                    {0.450922626734362, -0.203354373967413, -0.272042711316347, 0.138655621288233, 0.257764845349439,
                     0.250965484913428, 0.377088506998297},
                    {-4.149337050059629,   2.1962829114191935,   0.20210968928418246,   4.405148512622935,
                     -0.9988123474563118,  -0.3216334969135525,  -0.2932952736450173,   -2.676816529861154,
                     -0.18818177911059103, 0.06034436192733781,  -0.022309680361047596, 0.12371073582623075,
                     -0.9097020401577164,  0.3946523294843675,   -0.012527515921177228, 0.5209464307644496,
                     0.901508868366155,    0.022794041803888807, 0.36589505854763976,   0.20549444840879558,
                     0.1737283250310189});
}

TEST(DFTB2, CalcForcesMatchesThreeObFormamide)
{
    check_formamide(DftbSkSet::ThreeOb, 0, -232.3890785385643,
                    {0.452346937290188, -0.521379083132112, -0.368656173484168, 0.00789544558688349, 0.195139198711923,
                     0.234653675027279},
                    {2.23976226144611, 0.061671510960998516, 0.06696029224558625, 1.1419045768447262,
                     -0.8591211799114657, -0.10374319314768234, -2.7423427180259545, 0.6282974324416912,
                     0.05384228522411432, -0.8119120992080057, -0.2770399022001371, 0.010313940007156174,
                     -0.0765731350613639, 0.46128764220134744, -0.045541669129081745, 0.2491611140044884,
                     -0.015095503492436293, 0.018168344799907386});
}

TEST(DFTB2, CalcForcesMatchesThreeObProtonatedFormamide)
{
    check_formamide(DftbSkSet::ThreeOb, 1, -235.13287859322236,
                    {0.484066728289308, -0.235739742365297, -0.307769870560292, 0.137671958615945, 0.271286847107841,
                     0.266537709996382, 0.383946368916112},
                    {-4.0942454940414175,  1.7276843116303302,  0.18244782240144314,   4.629369846689484,
                     -0.5975162793114661,  -0.3735946584881562, -0.8082251755568411,   -1.8699265503880955,
                     -0.212317777091712,   0.23341660817040583, 0.23518118265405225,   0.1316087400908161,
                     -0.32630328627068295, 0.41715566414951516, -0.016631306793297402, 0.2108118003757107,
                     0.38018572495882835,  0.06667772160451979, 0.15517570063333402,   -0.2927640536931622,
                     0.22180945827638635});
}

TEST(DFTB2, CalcForcesMatchesCpuWithPurifiedDensity)
{
    // Three formamides have 45 orbitals, above the small-matrix limit.
    cpu::Frame frame(18);
    frame.box = cpu::Box::cubic(30);
    for (int i = 0; i < 18; i += 6)
        place_formamide(frame, i, 0);
    auto reference = frame;
    cpu::semiempirical::DFTB2 host(DftbSkSet::MioSketch, cpu::semiempirical::DftbBoundary::cluster);
    DFTB2 method(DftbSkSet::MioSketch);
    host.set_convergence(1e-12);
    method.set_convergence(host.tol());
    host.calc_forces(reference);
    method.calc_forces(frame);
    EXPECT_LE(method.last_scc_residual(), method.tol());
    EXPECT_NEAR(method.last_energy(), host.last_energy(), 1e-9 * std::abs(host.last_energy()));
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            const double expected = reference.span(key)[i];
            EXPECT_NEAR(frame.span(key)[i], expected, 1e-9 * std::abs(expected));
        }
    }
}

TEST(DFTB2, CalcForcesMatchesCpuForAlternatingFormamides)
{
    // First 12 molecules of the 3 x 3 x 3 formamide cluster in the molecular
    // benchmark. Alternating layers give small, nonzero force components.
    cpu::Frame molecule(6);
    place_formamide(molecule, 0, 0);
    cpu::Frame cluster(72);
    cluster.box = cpu::Box::cubic(40.);
    for (int m = 0; m < 12; ++m)
    {
        const int x = m / 9, y = m / 3 % 3, z = m % 3;
        const double sign = z % 2 ? -1. : 1.;
        const double origin[] = {5.6 * x + 4. + .08 * std::sin(y), 5.6 * y + 4. + .08 * std::sin(z),
                                 3.6 * z + 4. + .08 * std::sin(x)};
        place_formamide(cluster, 6 * m, 0);
        int axis = 0;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            for (int i = 0; i < 6; ++i)
                cluster.span(key)[6 * m + i] = origin[axis] + sign * molecule.span(key)[i];
            ++axis;
        }
    }
    for (auto sk : {DftbSkSet::MioSketch, DftbSkSet::ThreeOb})
    {
        SCOPED_TRACE(sk == DftbSkSet::ThreeOb ? "3ob" : "mio");
        auto reference = cluster;
        auto frame = cluster;
        cpu::semiempirical::DFTB2 host(sk, cpu::semiempirical::DftbBoundary::cluster);
        DFTB2 method(sk);
        host.set_convergence(1e-12);
        method.set_convergence(host.tol());
        host.calc_forces(reference);
        method.calc_forces(frame);
        EXPECT_LE(method.last_scc_residual(), method.tol());
        EXPECT_NEAR(method.last_energy(), host.last_energy(), 1e-9 * std::abs(host.last_energy()));
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            for (int i = 0; i < frame.nlocal(); ++i)
            {
                const double expected = reference.span(key)[i];
                EXPECT_NEAR(frame.span(key)[i], expected, 1e-9 * std::abs(expected)) << "atom " << i;
            }
        }
    }
}

TEST(DFTB2, CalcEnergyClearsFailedTrialAndRetries)
{
    auto f = atv_test::semiempirical::make_water();
    DFTB2 method(DftbSkSet::MioSketch);
    method.set_max_iter(1);
    EXPECT_THROW(method.calc_energy(f), std::runtime_error);
    EXPECT_TRUE(std::isnan(method.last_energy()));
    EXPECT_TRUE(method.last_charges().empty());
    EXPECT_EQ(method.last_scc_iterations(), 0);
    EXPECT_EQ(f.meta.get(kEnergy), 0.);
    method.set_max_iter(50);
    auto result = method.calc_energy(f);
    EXPECT_TRUE(result.converged);
    EXPECT_EQ(result.iterations, method.last_scc_iterations());
    EXPECT_LE(method.last_scc_residual(), method.tol());
}

TEST(DFTB2, BuildRejectsMissingNeighborList)
{
    DFTB2 method(DftbSkSet::MioSketch);
    ATV::cuda::Evaluate eval;
    eval.set_evaluator_ref(method);
    EXPECT_THROW(eval.build(), std::runtime_error);
}

TEST(DFTB2, CalcEnergyRejectsOddElectronCount)
{
    auto f = atv_test::semiempirical::make_water();
    DFTB2 method(DftbSkSet::MioSketch, 1);
    EXPECT_THROW(method.calc_energy(f), std::invalid_argument);
}
} // namespace
