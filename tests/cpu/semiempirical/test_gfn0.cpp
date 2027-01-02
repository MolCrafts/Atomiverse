/// @file tests/cpu/semiempirical/test_gfn0.cpp
/// @brief GFN0 EEQ charges, energies and analytic force response.
/// See test_gfn0_elements.cpp for species including Br and I, test_gfn0_neighbors.cpp for list coverage
/// and test_gfn0_orbitals.cpp for spectra, spin and fractional occupations.

#include <algorithm>
#include <cmath>
#include <numeric>
#include <span>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(GFN0, LaunchGivesFiniteNegativeWaterEnergy)
{
    auto f = qm::make_water();
    f.box = {};
    cpu::FramePairs pairs(f, 22., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
    GFN0 gfn0;
    gfn0.build({ctx, f});
    gfn0.launch({ctx, f, 0, 0});
    EXPECT_TRUE(std::isfinite(gfn0.last_energy()));
    EXPECT_LT(gfn0.last_energy(), 0.0);
    // xtb 6.8.0, h2o_gfn0_offeq_grad, make_water() in Å, --gfn 0 --grad --json --acc 1.
    // TOTAL ENERGY [Eh], xtbout.json partial charges [e] and gradient [Eh/Bohr].
    constexpr double q[] = {-0.70179664, 0.35099242, 0.35080422};
    constexpr double gradient[][3] = {{-3.4755571770244E-04, -9.4450117553080E-04, 1.8714314384957E-17},
                                      {-3.8500912998118E-03, 3.4420766736799E-03, -5.7956566084642E-17},
                                      {4.1976470175142E-03, -2.4975754981491E-03, 3.9242251699685E-17}};
    EXPECT_NEAR(gfn0.last_energy(), -4.366816418333 * units::kHartreeInEv, 1.e-4);
    const auto charges = gfn0.last_charges();
    ASSERT_EQ(charges.size(), 3u);
    EXPECT_NEAR(std::accumulate(charges.begin(), charges.end(), 0.), 0., 1.e-10);
    for (int i = 0; i < 3; ++i)
    {
        EXPECT_NEAR(f.span(kAtom_charge)[i], q[i], 1.e-7);
        int axis = 0;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            EXPECT_NEAR(f.span(key)[i], -gradient[i][axis++] * units::kHartreePerBohrInEvPerAngstrom, 1.e-3);
    }
}

TEST(GFN0, LaunchReplacesChargesWithConstrainedEEQ)
{
    auto f = qm::make_water();
    f.box = {};
    cpu::FramePairs pairs(f, 22., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
    GFN0 gfn0{2};
    gfn0.build({ctx, f});
    for (bool forces : {false, true})
    {
        auto q = f.span(kAtom_charge);
        std::fill_n(q.data(), 3, 99);
        gfn0.launch({ctx, f, 0, 0, forces});
        EXPECT_NEAR(q[0] + q[1] + q[2], 2.0, 1e-6);
    }
}

TEST(GFN0, LaunchClearsResponseAfterGeometryAndForceChanges)
{
    GFN0 method;
    auto water = qm::make_water();
    water.box = {};
    cpu::FramePairs pairs(water, 22., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
    method.build({ctx, water});
    method.launch({ctx, water, 0, 0});

    auto stretched = qm::make_stretched_water();
    stretched.box = {};
    cpu::FramePairs moved(stretched, 22., cpu::NeighborListMode::Full);
    method.launch({moved.context().runtime, stretched, 0, 1, false});
    EXPECT_EQ(stretched.span(kAtom_fx)[1], 0);
    const double energy = method.last_energy();
    method.launch({moved.context().runtime, stretched, 0, 2});
    EXPECT_DOUBLE_EQ(method.last_energy(), energy);

    auto reference = qm::make_stretched_water();
    reference.box = stretched.box;
    GFN0 fresh;
    fresh.calc_forces(reference);
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        for (int i = 0; i < 3; ++i)
            EXPECT_EQ(stretched.span(key)[i], reference.span(key)[i]);
    }
}

TEST(GFN0, BuildResizesResponseForLargerFrame)
{
    GFN0 method;
    auto hydrogen = qm::make_h2();
    auto water = qm::make_water();
    hydrogen.box = {};
    cpu::FramePairs initial(hydrogen, 22., cpu::NeighborListMode::Full);
    method.build({initial.context().runtime, hydrogen});
    water.box = {};
    cpu::FramePairs pairs(water, 22., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
    EXPECT_THROW(method.launch({ctx, water, 0, 0}), std::logic_error);
    method.build({ctx, water});
    method.launch({ctx, water, 0, 0});
    EXPECT_NEAR(water.span(kAtom_charge)[0], -0.70179664, 1e-7);
}

TEST(GFN0, CalcForcesIncludesTheShortRangeBondResponse)
{
    // xTB 6.8.0, formamide_gfn0_offeq_grad, positions [Å] below.
    // --gfn 0 --chrg 0 --uhf 0 --acc 1.0 --grad --json at 300 K.
    // TOTAL ENERGY includes -0.024625101177 Eh of short-range correction.
    // xtbout.json partial charges [e] and signed gradient [Eh/Bohr].
    constexpr int species[] = {6, 8, 7, 1, 1, 1};
    constexpr double xyz[][3] = {{.01, .02, -.03},  {1.23, .03, .02},   {-.65, 1.19, .04},
                                 {-.52, -.93, .05}, {-.10, 2.02, -.12}, {-1.64, 1.17, .11}};
    constexpr double q[] = {.72139041, -.47056149, -1.23218023, .03062679, .49682307, .45390145};
    constexpr double gradient[][3] = {{-2.8876981519702E-02, -1.0560476738410E-02, -1.8461066498439E-02},
                                      {2.7231898984196E-03, 4.1967239337382E-03, 8.9341325611376E-03},
                                      {-2.2995788537880E-03, 2.1118113793939E-02, 8.0284140599141E-03},
                                      {1.1757944082767E-02, -6.4409386235659E-03, 3.9827315582854E-03},
                                      {1.0072485771231E-02, 3.6461938630276E-03, -4.3197905995576E-03},
                                      {6.6229406210723E-03, -1.1959616228729E-02, 1.8355789186598E-03}};
    cpu::Frame f(6);
    for (int i = 0; i < 6; ++i)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_atomic_number)[i] = species[i];
        int axis = 0;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            f.span(key)[i] = xyz[i][axis++];
    }
    GFN0 method(0, 1, 300.);
    method.calc_forces(f);
    EXPECT_NEAR(method.last_energy(), -9.981047570876 * units::kHartreeInEv, 1.e-4);
    const auto charges = method.last_charges();
    ASSERT_EQ(charges.size(), 6u);
    EXPECT_NEAR(std::accumulate(charges.begin(), charges.end(), 0.), 0., 1.e-10);
    for (int i = 0; i < 6; ++i)
        EXPECT_NEAR(charges[i], q[i], 1.e-7);
    int axis = 0;
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        const auto force = f.span(key);
        EXPECT_NEAR(std::accumulate(force.data(), force.data() + 6, 0.), 0., 1.e-9);
        for (int i = 0; i < 6; ++i)
            EXPECT_NEAR(force[i], -gradient[i][axis] * units::kHartreePerBohrInEvPerAngstrom, 1.e-3);
        ++axis;
    }
    // Displace the carbon along C=O. A central difference cancels the first-order step error.
    const double force = f.span(kAtom_fx)[0];
    constexpr double h = 1.e-5; // Å
    f.span(kAtom_x)[0] += h;
    const double plus = method.calc_energy(f).energy_ha;
    f.span(kAtom_x)[0] -= 2 * h;
    const double minus = method.calc_energy(f).energy_ha;
    EXPECT_NEAR(force, (minus - plus) * units::kHartreeInEv / (2 * h), 1.e-6);
}

TEST(GFN0, CalcForcesMatchesBoronAndSiliconInEitherAtomOrder)
{
    // xTB 6.8.0 (103e542), distorted neutral singlets, XYZ [Å] below.
    // --gfn 0 --grad --json --etemp 0 --norestart. TOTAL ENERGY [Eh],
    // xtbout.json occupations and partial charges [e] and gradient file derivatives [Eh/Bohr].
    struct Atom
    {
        int z;
        double xyz[3];
        double charge;
        double gradient[3];
    };
    GFN0 method;
    auto check = [&](std::span<const Atom> atoms, double energy, int orbitals, int electrons) {
        SCOPED_TRACE(energy);
        const int n = static_cast<int>(atoms.size());
        cpu::Frame frame(n);
        for (bool reverse : {false, true})
        {
            SCOPED_TRACE(reverse);
            for (int i = 0; i < n; ++i)
            {
                const int row = reverse ? n - 1 - i : i;
                frame.span(kAtom_tag)[i] = row + 1;
                frame.span(kAtom_atomic_number)[i] = atoms[row].z;
                int axis = 0;
                for (auto key : {kAtom_x, kAtom_y, kAtom_z})
                    frame.span(key)[i] = static_cast<StorageReal>(atoms[row].xyz[axis++]);
            }
            for (bool forces : {false, true})
            {
                SCOPED_TRACE(forces);
                if (forces)
                {
                    method.calc_forces(frame);
                }
                else
                {
                    method.calc_energy(frame);
                }
                EXPECT_NEAR(method.last_energy(), energy * units::kHartreeInEv, 1.e-4);
                const auto occ = method.last_occupations();
                ASSERT_EQ(occ.size(), static_cast<std::size_t>(orbitals));
                for (int j = 0; j < orbitals; ++j)
                    EXPECT_EQ(occ[j], j < electrons / 2 ? 2. : 0.);
                double total = 0;
                for (int i = 0; i < n; ++i)
                {
                    SCOPED_TRACE(i);
                    const auto& atom = atoms[reverse ? n - 1 - i : i];
                    const double charge = frame.span(kAtom_charge)[i];
                    EXPECT_NEAR(charge, atom.charge, 1.e-4);
                    total += charge;
                    if (forces)
                    {
                        int axis = 0;
                        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                        {
                            const double force = -atom.gradient[axis++] * units::kHartreePerBohrInEvPerAngstrom;
                            EXPECT_NEAR(frame.span(key)[i], force, 1.e-3);
                        }
                    }
                }
                EXPECT_NEAR(total, 0., 1.e-6);
            }
        }
    };

    constexpr Atom bh3[] = {{5, {.03, -.04, .07}, -.17708642, {.004140659929, -.010595560227, .011802313205}},
                            {1, {1.23, .06, -.03}, .05973402, {.013947698750, .005562833532, -.003961834651}},
                            {1, {-.61, 1.01, .02}, .05711788, {-.008224514276, .015958403878, -.003784829324}},
                            {1, {-.57, -1.08, -.04}, .06023452, {-.009863844404, -.010925677182, -.004055649229}}};
    constexpr Atom sih4[] = {{14, {.04, -.03, .02}, .46900641, {.012036921963, -.012505196631, .005668937567}},
                             {1, {.91, .81, .86}, -.11937604, {.004193725000, .001175015778, .001300990729}},
                             {1, {-.83, -.92, .79}, -.11936790, {.000256829055, -.001978803352, -.001942887855}},
                             {1, {-.86, .84, -.89}, -.10825225, {-.011082661181, .009047426188, -.011353742520}},
                             {1, {.87, -.86, -.81}, -.12201023, {-.005404814837, .004261558018, .006326702079}}};
    // B-F also probes the short-range bond correction absent in the hydrides.
    constexpr Atom bf3[] = {{5, {.03, -.04, .07}, .44333759, {.010239359131, -.019757201694, -.015406508024}},
                            {9, {1.23, .06, -.03}, -.14863305, {-.158978199958, -.004272104200, .007344768858}},
                            {9, {-.61, 1.01, .02}, -.14516349, {.074498151508, -.116475769298, -.000743936622}},
                            {9, {-.57, -1.08, -.04}, -.14954105, {.074240689319, .140505075191, .008805675787}}};
    check(bh3, -2.990739368386, 10, 6);
    check(sih4, -4.096116976304, 17, 8);
    check(bf3, -13.040827224465, 16, 24);
}
