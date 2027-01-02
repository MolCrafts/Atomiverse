/// @file tests/cpu/semiempirical/test_gfn1_geometry.cpp
/// @brief Molecular GFN1 energy, Mulliken charges and force signs for boron and silicon.

#include <array>
#include <cstddef>
#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"

namespace
{
using namespace ATV;
using cpu::semiempirical::GFN1;
using Point = std::array<double, 3>;

// xtb 6.8.0 (103e542) molecule.xyz --gfn 1 --grad --json --etemp 300 --acc 0.0001
// Neutral singlets, XYZ below in Angstrom. TOTAL ENERGY [Eh], charges [e],
// gradient [Eh/Bohr]. Compare each signed force to the negative gradient.
// Absolute acceptance limits: 1e-4 eV, 1e-4 e and 1e-3 eV/Angstrom.
template <std::size_t N>
void set_atoms(cpu::Frame& frame, const std::array<int, N>& elements, const std::array<Point, N>& xyz)
{
    for (std::size_t i = 0; i < N; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = elements[i];
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
}

template <std::size_t N>
void check_hydride(int center, const std::array<Point, N>& xyz, double energy, const std::array<double, N>& charge,
                   const std::array<Point, N>& gradient)
{
    cpu::Frame frame(N);
    std::array<int, N> elements{};
    elements.fill(1);
    elements[0] = center;
    set_atoms(frame, elements, xyz);
    GFN1 method(0, 1, 300);
    method.set_convergence(2e-9);
    method.calc_forces(frame);
    EXPECT_NEAR(method.last_energy(), energy * units::kHartreeInEv, 1e-4);
    ASSERT_EQ(method.last_charges().size(), N);
    constexpr double force = -units::kHartreeInEv * units::kAngstromInBohr;
    for (std::size_t i = 0; i < N; ++i)
    {
        SCOPED_TRACE(i);
        EXPECT_NEAR(method.last_charges()[i], charge[i], 1e-4);
        EXPECT_NEAR(frame.span(kAtom_fx)[i], gradient[i][0] * force, 1e-3);
        EXPECT_NEAR(frame.span(kAtom_fy)[i], gradient[i][1] * force, 1e-3);
        EXPECT_NEAR(frame.span(kAtom_fz)[i], gradient[i][2] * force, 1e-3);
    }
}

TEST(GFN1, CalcForcesMatchesDistortedBorane)
{
    check_hydride<4>(5, {{{.01, -.02, .03}, {1.21, .03, -.04}, {-.61, 1.05, .02}, {-.56, -1.02, -.05}}},
                     -2.940910823470, {.23475828, -.07904149, -.08423778, -.07147901},
                     {{{-4.8302580123670e-3, -3.0451860430288e-2, 8.1372139616140e-3},
                       {9.7610495158132e-3, 1.6113608311823e-3, -3.2616238610744e-3},
                       {-1.0081342107796e-2, 1.8881648196602e-2, -2.8071636520942e-3},
                       {5.1505506043501e-3, 9.9588514025036e-3, -2.0684264484454e-3}}});
}

TEST(GFN1, CalcForcesMatchesDistortedSilane)
{
    check_hydride<5>(14, {{{.02, -.01, .04}, {.83, .89, .86}, {-.87, -.84, .82}, {-.81, .85, -.84}, {.89, -.87, -.85}}},
                     -4.008165492088, {.27347683, -.06479810, -.06255093, -.07395995, -.07216784},
                     {{{-5.2743099918960e-3, -1.5220705928145e-3, 1.7818251975223e-2},
                       {1.3730143808767e-3, 4.8123473405749e-3, 1.0026919284542e-3},
                       {-7.5191299535179e-4, 1.1018842351978e-3, -2.1329897131944e-3},
                       {-4.9273017986890e-3, 5.7135659339171e-3, -4.7980763630682e-3},
                       {9.5805104050601e-3, -1.0105726916875e-2, -1.1889877827414e-2}}});
}

// The other non-unit valence pair factors involving B or Si are B-P and Si-N.
TEST(GFN1, CalcEnergyMatchesPhosphineBorane)
{
    cpu::Frame frame(8);
    set_atoms<8>(frame, {5, 15, 1, 1, 1, 1, 1, 1},
                 {{{0, 0, 0},
                   {0, 0, 1.94},
                   {1.15, 0, -.38},
                   {-.58, 1, -.39},
                   {-.58, -1, -.39},
                   {-1.32, 0, 2.4},
                   {.66, 1.14, 2.4},
                   {.66, -1.14, 2.4}}});
    GFN1 method(0, 1, 300);
    method.calc_energy(frame);
    EXPECT_NEAR(method.last_energy(), -7.213753627774 * units::kHartreeInEv, 1e-4);
}

TEST(GFN1, CalcEnergyMatchesSilylamine)
{
    cpu::Frame frame(7);
    set_atoms<7>(frame, {14, 7, 1, 1, 1, 1, 1},
                 {{{0, 0, 0},
                   {0, 0, 1.72},
                   {1.39, 0, -.49},
                   {-.70, 1.20, -.49},
                   {-.70, -1.20, -.49},
                   {-.1, .87, 2.23},
                   {-.1, -.87, 2.23}}});
    GFN1 method(0, 1, 300);
    method.calc_energy(frame);
    EXPECT_NEAR(method.last_energy(), -7.798468635000 * units::kHartreeInEv, 1e-4);
}
} // namespace
