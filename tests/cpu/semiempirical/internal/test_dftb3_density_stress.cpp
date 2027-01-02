/// @file tests/cpu/semiempirical/internal/test_dftb3_density_stress.cpp
/// @brief Periodic 3ob stress in sheared and replicated cells.

#include <array>

#include <gtest/gtest.h>

#include "cpu/semiempirical/internal/dftb3_density_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;
using namespace atv_test::semiempirical::dftb3;

namespace
{
void expect_stress(const cpu::Frame& frame, const std::array<double, 6>& stress, const std::array<double, 9>& tensor)
{
    constexpr int voigt[]{0, 3, 4, 3, 1, 5, 4, 5, 2};
    for (int i = 0; i < 9; ++i)
    {
        EXPECT_NEAR(stress[voigt[i]], tensor[i], 1e-5) << i;
        EXPECT_NEAR(frame.meta.get(kStress)[voigt[i]], stress[voigt[i]] * frame.box.volume(), 1e-12);
    }
}
} // namespace

// DFTB+ 26.1, same settings as kmesh_pins. results.tag stress
// [Ha/Bohr^3] times 27.211386245988 * 1.8897261245650618^3. The second
// crystal compresses every lattice vector at fixed Cartesian coordinates.
TEST(Dftb3Density, PublishMatchesAllStressEntriesInShearedPolarCells)
{
    const DensityResult compressed{-109.9574445944139,
                                   {-.81026701825885, .41363933145921, .39662768679963},
                                   {{2.1471912149916, 2.92687228562578, .19119137316295},
                                    {-2.22478842341809, -.41268436911824, -.07916076245549},
                                    {.07759720842649, -2.51418791650754, -.11203061070746}}};
    const auto check = [](double scale, const DensityResult& pins, const std::array<double, 9>& tensor,
                          const electronic::MonkhorstPack& mesh = {}) {
        auto frame = periodic_water();
        frame.box = cpu::Box(frame.box.cell() * scale);
        std::array<double, 6> stress{};
        frame.meta.get(kStress).fill(42.);
        update_density(frame, mesh, pins, true, nullptr, &stress);
        pins.expect_energy_and_charges(frame);
        pins.expect_forces(frame);
        expect_stress(frame, stress, tensor);
    };
    check(1., kmesh_pins()[0].gamma,
          {-.00680607346059, .00174966956444, .00043476845888, .00174966933508, -.01473264318149, -.00165337034597,
           .00043476848981, -.00165337044524, -.00003690838463});
    check(.71, compressed,
          {.04076704276108, .01490464160047, .00145531414458, .01490464074911, -.00281102016791, -.00631119782671,
           .00145531422060, -.00631119809365, .00790953601047});

    // DFTB+ 26.1 KPointsAndWeights: all eight triples (±1/4, ±1/4, ±1/4)
    // with equal weights, or just the four with negative first component.
    // The compressed cell brings oxygen self-images inside the orbital cutoff.
    const DensityResult shifted{-110.95162476087377,
                                {-.759060900393974, .382357080716533, .376703819677440},
                                {{.280684920167553, 1.787209039701422, .214864731542478},
                                 {-.602907993848327, -.288334776339789, -.017932610956340},
                                 {.322223073680792, -1.498874263361632, -.196932120586136}}};
    for (bool folded : {false, true})
    {
        SCOPED_TRACE(folded);
        check(.71, shifted,
              {-.027837477094923, .004685645535242, .001079841240449, .004685644929396, -.046826132719619,
               -.003622684772476, .001079841324419, -.003622685041144, -.000418858138010},
              electronic::MonkhorstPack{{2, 2, 2}, false, folded});
    }
}

// DFTB+ 26.1, periodic_water and kmesh_pins settings except ThirdOrder=Yes,
// ThirdOrderFull=No. Use results.tag gross_atomic_charges and mermin_energy
// at zero strain. For each ij, apply I +/- h e_i e_j^T to both the cell and
// the positions at fixed fractional k points. The nine entries below are
// -(E+ - E-)/(2 h V) in eV/Å^3 at h=1e-5. Doubling h changes them by less
// than 4e-9 eV/Å^3, within the 1e-5 eV/Å^3 stress tolerance above.
TEST(Dftb3Density, PublishMatchesStrainedEnergiesWithDiagonalThirdOrder)
{
    const auto check = [](double scale, const DensityResult& pins, const std::array<double, 9>& tensor,
                          const electronic::MonkhorstPack& mesh = {}) {
        auto frame = periodic_water();
        frame.box = cpu::Box(frame.box.cell() * scale);
        std::array<double, 6> stress{};
        update_density(frame, mesh, pins, false, nullptr, &stress, DftbBoundary::lattice, 0, DftbThirdOrder::diagonal);
        pins.expect_energy_and_charges(frame);
        expect_stress(frame, stress, tensor);
    };
    check(1., {-110.847119313223, {-.756022337104970, .379916601839284, .376105735265683}, {}},
          {-.00776095393248, .00201390720678, .00049096178637, .00201390708831, -.01558880683306, -.00174019063354,
           .00049096189891, -.00174019062761, -.00002878597276});
    check(.71, {-110.083106156771, {-.862480816260234, .438702012522643, .423778803737585}, {}},
          {.03459550264108, .01503163328605, .00145445689705, .01503163328605, -.00757401411833, -.00633381736318,
           .00145445689705, -.00633381736318, .00856022810974});
    // Equal weights on all eight (±1/4, ±1/4, ±1/4) points.
    for (bool folded : {false, true})
    {
        SCOPED_TRACE(folded);
        check(.71, {-111.054302325680, {-.804071561247854, .404312736375611, .399758824872240}, {}},
              {-.03189972839653, .00510955235671, .00114578915096, .00510955270427, -.05010517014654, -.00376286631122,
               .00114578880340, -.00376286632777, -.00015558173772},
              electronic::MonkhorstPack{{2, 2, 2}, false, folded});
    }
}

TEST(Dftb3Density, PublishPreservesIntensiveStressWhenReplicatingBeyondOrbitalRange)
{
    // DFTB+ 26.1, same Gamma deck, lattice below [Å]. Repeating along
    // a beyond the SK cutoff avoids changing the effective band sampling.
    const auto water = periodic_water();
    std::array<double, 6> reference{};
    for (int copies : {1, 2})
    {
        cpu::Frame frame(3 * copies);
        units::annotate(frame, "electronic");
        auto cell = water.box.cell() * 2.5;
        cell(0, 0) = 16. * copies;
        frame.box = cpu::Box(cell);
        DensityResult pins{};
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            frame.span(kAtom_atomic_number)[i] = water.span(kAtom_atomic_number)[i % 3];
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
                frame.span(key)[i] = water.span(key)[i % 3];
            const int copy = i / 3;
            frame.span(kAtom_x)[i] += 16. * copy;
            frame.span(kAtom_fx)[i] = 42.;
        }
        for (int i = 0; i < copies; ++i)
            pins.charges.insert(pins.charges.end(), {-.70422149237589, .35373295437370, .35048853800219});
        std::array<double, 6> stress{};
        update_density(frame, electronic::MonkhorstPack{}, pins, false, nullptr, &stress);
        for (int i = 0; i < frame.nlocal(); ++i)
            EXPECT_EQ(frame.span(kAtom_fx)[i], 42.);
        if (copies == 1)
        {
            reference = stress;
            EXPECT_NEAR(stress[0], -.000379331655245, 1e-5);
        }
        else
        {
            for (int i = 0; i < 6; ++i)
                EXPECT_NEAR(stress[i], reference[i], 1e-9);
        }
    }
}
