/// @file tests/cpu/gpw/test_bands_dos.cpp
/// @brief Parameter guards of `Bands` and `Dos` (cpu/gpw/bands_dos.h).
///        No full SCF.

#include <array>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/gpw/bands_dos.h"
#include "atomiverse/cpu/gpw/gaussian_basis.h"
#include "atomiverse/cpu/gpw/gpw.h"
#include "atomiverse/cpu/gpw/gth_potential.h"
#include "atomiverse/molpy.hpp"

using namespace ATV::cpu::gpw;
using ATV::electronic::KPointList;
using ATV::electronic::MonkhorstPack;

// ── Bands ─────────────────────────────────────────────────────────────────

TEST(Bands, ComputeRejectsDensityDependentDispersion)
{
    const double L = 8.0;
    // H2 in an L-Bohr cube; Frame speaks Å.
    const double b2a = ATV::units::kBohrInAngstrom;
    ATV::cpu::Frame h2(2);
    const double xs[2] = {0.5 * L - 0.7, 0.5 * L + 0.7};
    for (int i = 0; i < 2; ++i)
    {
        h2.span(ATV::kAtom_atomic_number)[i] = 1;
        h2.span(ATV::kAtom_x)[i] = xs[i] * b2a;
        h2.span(ATV::kAtom_y)[i] = 0.5 * L * b2a;
        h2.span(ATV::kAtom_z)[i] = 0.5 * L * b2a;
    }
    h2.box = ATV::cpu::Box::cubic(L * b2a);

    GpwDft method{{Kind{molrs::Element::H, GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
                        GthPotential(molrs::Element::H, "GTH-PBE-q1")}},
                  80.0,
                  ATV::cpu::xc::XCType::PBE};
    Bands bands;
    bands.set_n_bands(4);
    const auto rejects = [&](const ATV::gpw::Dispersion& model, const char* cause) {
        method.set_dispersion(model);
        method.build(h2);
        try
        {
            (void)bands.compute(method, h2);
            FAIL() << "Expected rejection of " << cause;
        }
        catch (const std::invalid_argument& error)
        {
            EXPECT_NE(std::string(error.what()).find(cause), std::string::npos) << error.what();
        }
    };
    rejects(ATV::gpw::TS{.hirshfeld = true}, "Hirshfeld");
    rejects(ATV::gpw::MBD{.hirshfeld = true}, "Hirshfeld");
    using NL = ATV::gpw::NonlocalCorrelation;
    for (const auto model : {NL::vdw_df, NL::vdw_df2, NL::rvv10, NL::vv10})
        rejects(model, "nonlocal correlation");
}

namespace
{
struct UnbuiltHydrogen
{
    GpwDft method{{Kind{molrs::Element::H, GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
                        GthPotential(molrs::Element::H, "GTH-PADE-q1")}},
                  50.0,
                  ATV::cpu::xc::XCType::PADE};
    ATV::cpu::Frame frame{2};
    UnbuiltHydrogen()
    {
        frame.box = ATV::cpu::Box::cubic(8.0);
        for (int i = 0; i < 2; ++i)
        {
            frame.span(ATV::kAtom_atomic_number)[i] = 1;
            frame.span(ATV::kAtom_x)[i] = i * 0.74;
            frame.span(ATV::kAtom_y)[i] = frame.span(ATV::kAtom_z)[i] = 0;
        }
    }
};
} // namespace

TEST(Bands, SetPathNamesTheNonfinitePoint)
{
    Bands bands;
    for (double bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
    {
        try
        {
            bands.set_path({{0, 0, 0}, {0.25, 0, bad}});
            FAIL() << "expected invalid path";
        }
        catch (const std::invalid_argument& error)
        {
            EXPECT_NE(std::string(error.what()).find("kfrac[1]"), std::string::npos);
        }
    }
    EXPECT_THROW(bands.set_path({}), std::invalid_argument);
}

TEST(Bands, SetNBandsRejectsSingleBand)
{
    Bands bands;
    EXPECT_EQ(bands.n_bands(), 12);
    EXPECT_THROW(bands.set_n_bands(1), std::invalid_argument);
    EXPECT_EQ(bands.n_bands(), 12);
}

TEST(Bands, ComputeRejectsUnbuiltMethod)
{
    auto [method, frame] = UnbuiltHydrogen{};
    try
    {
        (void)Bands{}.compute(method, frame);
        FAIL() << "expected unbuilt method";
    }
    catch (const std::logic_error& error)
    {
        EXPECT_NE(std::string(error.what()).find("before build"), std::string::npos);
    }
}

TEST(Bands, ComputeRestoresGammaAfterFailedRun)
{
    auto [method, frame] = UnbuiltHydrogen{};
    method.build(frame);
    // No kind for helium: the run fails after the explicit Γ selection.
    frame.span(ATV::kAtom_atomic_number)[1] = 2;
    EXPECT_THROW((void)Bands{}.compute(method, frame), std::invalid_argument);
    EXPECT_TRUE(std::holds_alternative<MonkhorstPack>(method.k_points()));
    EXPECT_FALSE(method.uses_kpath());
}

TEST(Bands, ComputeKeepsNativeGammaForNetMulliken)
{
    auto [method, frame] = UnbuiltHydrogen{};
    method.set_spin(1, 1);
    method.set_max_iter(1);
    method.set_local_pp_on_grid(false);
    method.set_plus_u({PlusU{molrs::Element::H, 0, 1., PlusUProjector::NetMulliken}});
    method.build(frame);
    // One SCF step suffices to check that reading a path never changes Q.
    const auto occupations = method.calc_energy(frame).plus_u_occupations;
    ASSERT_EQ(occupations.size(), 2U);
    Bands bands;
    bands.set_path({{0, 0, 0}, {0.25, 0, 0}});
    const auto result = bands.compute(method, frame);
    EXPECT_FALSE(method.uses_kpath());
    EXPECT_EQ(result.scf_converged, method.last_result().converged);
    const auto& after = method.last_result().plus_u_occupations;
    ASSERT_EQ(after.size(), occupations.size());
    for (std::size_t k = 0; k < after.size(); ++k)
    {
        EXPECT_EQ(after[k].alpha, occupations[k].alpha);
        EXPECT_EQ(after[k].beta, occupations[k].beta);
    }
}

// ── Dos ───────────────────────────────────────────────────────────────────

TEST(Dos, ComputeRejectsGammaOnlyMesh)
{
    auto [method, frame] = UnbuiltHydrogen{};
    method.set_k_points(KPointList{{{0.25, 0.25, 0.25}}, {3.0}});
    Dos dos;
    dos.set_k_points(MonkhorstPack{});
    EXPECT_THROW((void)dos.compute(method, frame), std::invalid_argument);
    ASSERT_TRUE(std::holds_alternative<KPointList>(method.k_points()));
    EXPECT_EQ(std::get<KPointList>(method.k_points()).weights, std::vector<double>{3.0});
}

TEST(Dos, ComputeUsesExplicitPointsOfTheMethod)
{
    auto [method, frame] = UnbuiltHydrogen{};
    method.set_k_points(KPointList{{{0.25, 0.25, 0.25}}, {3.0}});
    Dos dos;
    dos.set_k_points(std::nullopt);
    try
    {
        (void)dos.compute(method, frame);
        FAIL() << "expected unbuilt method";
    }
    catch (const std::logic_error& error)
    {
        EXPECT_NE(std::string(error.what()).find("before build"), std::string::npos);
    }
    EXPECT_TRUE(std::holds_alternative<KPointList>(method.k_points()));
}

TEST(Dos, SettersRejectValuesOutsideTheirRange)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Dos dos;
    EXPECT_THROW(dos.set_broadening(0.0), std::invalid_argument);
    EXPECT_THROW(dos.set_broadening(nan), std::invalid_argument);
    EXPECT_THROW(dos.set_energy_axis(1), std::invalid_argument);
    EXPECT_THROW(dos.set_energy_axis(100, std::array{1.0, 1.0}), std::invalid_argument);
    EXPECT_THROW(dos.set_energy_axis(100, std::array{0.0, nan}), std::invalid_argument);
    EXPECT_THROW(dos.set_n_bands(0), std::invalid_argument);
    EXPECT_THROW(dos.set_k_points(MonkhorstPack{{2, 0, 2}}), std::invalid_argument);
    EXPECT_DOUBLE_EQ(dos.sigma_ha(), 0.025);
    EXPECT_EQ(dos.n_bins(), 200);
}
