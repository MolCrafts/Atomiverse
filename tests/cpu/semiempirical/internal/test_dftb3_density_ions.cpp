/// @file tests/cpu/semiempirical/internal/test_dftb3_density_ions.cpp
/// @brief 3ob density and forces for charged molecules.

#include <array>
#include <numeric>
#include <optional>
#include <span>
#include <vector>

#include <gtest/gtest.h>

#include "cpu/semiempirical/internal/dftb3_density_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;
using namespace atv_test::semiempirical::dftb3;

namespace
{
struct Site
{
    int z;
    std::array<double, 3> xyz;
};

constexpr Site ammonium[]{
    {7, {0, 0, 0}}, {1, {.62, .60, .56}}, {1, {-.59, -.61, .63}}, {1, {-.62, .54, -.59}}, {1, {.55, -.58, -.61}}};
constexpr Site acetate[]{{6, {0, 0, 0}},        {6, {1.52, .02, .01}},  {8, {2.16, 1.08, -.04}}, {8, {2.13, -1.1, .07}},
                         {1, {-.36, .98, .14}}, {1, {-.39, -.62, .83}}, {1, {-.33, -.39, -.96}}};

cpu::Frame ion_frame(std::span<const Site> sites)
{
    cpu::Frame frame(static_cast<int>(sites.size()));
    units::annotate(frame, "electronic");
    for (std::size_t a = 0; a < sites.size(); ++a)
    {
        frame.span(kAtom_atomic_number)[a] = sites[a].z;
        frame.span(kAtom_x)[a] = sites[a].xyz[0];
        frame.span(kAtom_y)[a] = sites[a].xyz[1];
        frame.span(kAtom_z)[a] = sites[a].xyz[2];
    }
    return frame;
}
} // namespace

// DFTB+ 26.1 results.tag, molecular 3ob-3-1 GenFormat coordinates [Å] above.
// Charge +/-1 e, 0 K, SCC tolerance 1e-10 e, ThirdOrderFull, DampXH exponent 4,
// H(s), C/N/O(sp), HubbardDerivs H -0.1857 C -0.1492 N -0.1535 O -0.1575 Ha.
// mermin_energy, gross_atomic_charges and forces converted with 27.211386245988 eV/Ha
// and 1.8897261245650618 Bohr/Å. Absolute limits include coordinate conversion
// and tabulation errors. The total charge should close to roundoff.
TEST(Dftb3Density, PopulationsAndForcesMatchMolecularIons)
{
    auto check = [](int charge, std::span<const Site> sites, const DensityResult& expected) {
        SCOPED_TRACE(charge);
        auto frame = ion_frame(sites);
        update_density(frame, electronic::MonkhorstPack{{1, 1, 1}}, expected, true, nullptr, nullptr,
                       DftbBoundary::cluster, charge);
        expected.expect_energy_and_charges(frame, charge);
        expected.expect_forces(frame);

        const DFTB3 method(DftbSkSet::ThreeOb, charge, 0.);
        cpu::semiempirical::internal::Dftb3Density density(frame, method, true);
        apply_density_map(frame, method, density, expected, true, false, nullptr, nullptr, std::nullopt,
                          expected.energy, 0.);
        expected.expect_energy_and_charges(frame, charge);
        expected.expect_forces(frame);
    };
    // Ammonium, eight electrons.
    check(1, ammonium,
          {-98.2152302811509,
           {-.1183860234216, .2830114230474, .2824763342694, .2772955249748, .2756027411299},
           {{-.748217173648, -.592139244897, 1.156508872993},
            {-.165131363948, -.006904259998, -.083680850121},
            {.689431560346, .633615660421, -.588338624089},
            {-.282300313318, .485941626671, -.146038010454},
            {.506217290569, -.520513782197, -.338451388329}}});
    // Acetate, 24 electrons.
    check(-1, acetate,
          {-305.7620436830228,
           {-.4077447602082, .8779371043624, -.8171269274599, -.8706737645624, .0749994910112, .0685997465081,
            .0740091103487},
           {{-.514279068201, -.778169405237, .421679414586},
            {1.611709105424, -2.045467124561, .220322960585},
            {.217152948654, 3.391284821514, -.190004680180},
            {-.523947191030, -1.661434269061, .058427677415},
            {-.619259186250, .977598640189, -.010298569277},
            {.114077454957, .168441743275, -.584958223598},
            {-.285454063554, -.052254406118, .084831420470}}});
}

// DFTB+ 26.1 results.tag, same 3ob-3-1 settings as above, coordinates in Å
// multiplied by 1.8897261245650618 for Bohr input. Filling = Fermi with
// k_B T in Ha. F = mermin_energy, E = 2 extrapolated0_energy - F and S = (E-F)/T.
// One SCC update at the reference gross charges checks the fractional density
// and its force, including the energy-weighted density. Occupations are spin sums.
TEST(Dftb3Density, PopulationsConserveIonicChargeWithFermiFilling)
{
    auto check = [](int charge, std::span<const Site> sites, double kelvin, int electrons,
                    const DensityResult& expected, double internal_ev, double entropy_kb,
                    const std::vector<double>& filling) {
        SCOPED_TRACE(charge);
        SCOPED_TRACE(kelvin);
        auto frame = ion_frame(sites);
        const DFTB3 method(DftbSkSet::ThreeOb, DftbBoundary::cluster, charge, kelvin);
        cpu::semiempirical::internal::Dftb3Density density(frame, method, true);
        apply_density_map(frame, method, density, expected, true, false, nullptr, nullptr, std::nullopt, internal_ev,
                          entropy_kb);
        expected.expect_energy_and_charges(frame, charge);
        expected.expect_forces(frame);
        const auto occ = density.occupations();
        ASSERT_EQ(occ.size(), filling.size());
        EXPECT_NEAR(std::accumulate(occ.begin(), occ.end(), 0.), electrons, 1e-9);
        for (std::size_t i = 0; i < filling.size(); ++i)
        {
            EXPECT_NEAR(occ[i], filling[i], 1e-5) << "orbital " << i;
        }
    };

    check(1, ammonium, 10000., 8,
          {-98.215273213183,
           {-.118382042085, .283011539965, .282470753397, .277296066752, .275603681970},
           {{-.747746330021, -.591715240915, 1.155962201470},
            {-.165020464100, -.006819622571, -.083504547249},
            {.688953226996, .633156974811, -.587828102839},
            {-.282461209298, .485990794508, -.146114591523},
            {.506274776422, -.520612905832, -.338514959861}}},
          -98.214708040910, .000655855189,
          {1.999999999799, 1.999992433743, 1.999992027091, 1.999990628941, .000019812810, .000002830606, .000002266990,
           .000000000020});
    check(-1, acetate, 10000., 24,
          {-305.885753645241,
           {-.399854727156, .844833528193, -.803900622161, -.850994755735, .073674355841, .065458530761, .070783690256},
           {{-.364910382234, -.735659147454, .432281188819},
            {.865043964506, -2.008739816872, .222027530036},
            {.588061059638, 3.879429873894, -.208933919625},
            {-.194873991765, -2.158068570254, .084642223464},
            {-.616361781562, .981606649305, -.013170181301},
            {.069135040250, .128345620966, -.550919347678},
            {-.346093908832, -.086914609584, .034072506285}}},
          -305.286865545270, .694980780889,
          {1.999999999977, 1.999999999827, 1.999999948132, 1.999980905909, 1.999921431085, 1.999905304401,
           1.999777997757, 1.999292498673, 1.999170638723, 1.983488804926, 1.977902385556, 1.970190455922,
           .070353164177, .000012962667, .000003072897, .000000428917, .000000000450, 0., 0.});
    constexpr Site hydrogen[]{{1, {-2.8, 0, 0}}, {1, {0, 0, 0}}, {1, {2.8, 0, 0}}};
    check(1, hydrogen, 3000., 2,
          {-10.688342871309,
           {.371532802393, .256934395217, .371532802390},
           {{.004558554965, 0, 0}, {0, 0, 0}, {-.004558554966, 0, 0}}},
          -9.803481835868, 3.422795306946, {1.112647698164, .595310868827, .292041433008});
}
