#include "atomiverse/cpu/gpw/internal/xdm_moments.h"
#include "atomiverse/cpu/scf/basis_data/xdm_neutral.h"
#include "support/reference.h"
#include <gtest/gtest.h>
#include <numbers>

namespace
{
using namespace ATV::cpu::gpw;

TEST(XdmMoments, XdmPanelDifferentiatesOnNodalPlanes)
{
    // x^2 y exp(-r^2/2) has dxx = 2 y exp(-r^2/2) at x=0.
    const double e = std::exp(-2.);
    const auto panel = internal::xdm_panel({2, 1, 0}, {0, 2, 0}, .5, e, 1);
    EXPECT_EQ(panel, (std::array<double, 5>{0, 0, 0, 0, 4 * e}));
    // xy exp(-r^2/2) at (1,2,0), Laplacian = (r²-7) times the function.
    const double g = std::exp(-2.5);
    const auto mixed = internal::xdm_panel({1, 1, 0}, {1, 2, 0}, .5, g, 1);
    const std::array<double, 5> expected{2 * g, 0, -3 * g, 0, -4 * g};
    for (std::size_t k = 0; k < expected.size(); ++k)
        EXPECT_NEAR(mixed[k], expected[k], 1e-15);
}

TEST(XdmMoments, XdmPanelScreensBeforeTracing)
{
    // Three subthreshold equal diagonal second derivatives sum above threshold.
    const auto panel = internal::xdm_panel({0, 0, 0}, {0, 0, 0}, .25, 1., 1.5e-15);
    EXPECT_EQ(panel[0], 1);
    EXPECT_EQ(panel[4], 0);
}

struct Dimer
{
    std::array<std::array<double, 3>, 6> positions;
    ATV::cpu::linalg::RealMatrix occupied;
    std::array<std::array<double, 5>, 6> atoms;
    std::array<std::array<double, 3>, 21> coefficients;
    double energy;
    void read(atv_test::Reference& in) { in(positions, occupied, atoms, coefficients, energy); }
};

// The first two fields are WFX inputs in Bohr and the matching AO coefficients,
// occupied columns in GPW order. Two isolated water dimers (second monomer translated
// by 0.45, 0.17, -0.11 Å), PBE, 14 Å cube, one 400 Ry grid (180^3),
// Martyna–Tuckerman without wrapping, thresholds 1e-10/1e-9 Ha.
// postg 1c227da0fa5490e44e3b2a5b0c9156d5aaf22cc5 BJ 0.4283 2.4690 A.wfx pbe
// and B.wfx: "moments and volumes", "atomic polarizabilities", upper triangle
// of "coefficients and distances" (C6, C8, C10) and "dispersion energy".
TEST(XdmMoments, XdmEnergyMatchesValenceDeterminants)
{
    const auto data = atv_test::Reference::load<std::array<Dimer, 2>>("gpw_xdm");
    const auto refs = ATV::cpu::scf::internal::xdm_neutral();
    constexpr double edge = 14 * ATV::units::kAngstromInBohr;
    for (const auto& deck : data)
    {
        std::vector<internal::GpwAtom> atoms;
        for (std::size_t i = 0; i < deck.positions.size(); ++i)
        {
            const auto element = i % 3 == 0 ? molrs::Element::O : molrs::Element::H;
            atoms.emplace_back(deck.positions[i].data(), GaussianBasis(element, "DZVP-MOLOPT-GTH"),
                               GthPotential(element, i % 3 == 0 ? "GTH-PBE-q6" : "GTH-PBE-q1"),
                               static_cast<int>(element));
        }
        const internal::GpwGeometry geometry(std::move(atoms), {edge, edge, edge}, 400, 1e-8, false,
                                             internal::GpwGridTables::none);
        GpwResult r;
        const double energy = internal::xdm_energy(geometry, deck.occupied, 8, *refs, r);
        EXPECT_NEAR(energy, deck.energy, 1e-6);
        ASSERT_EQ(r.xdm_atoms.size(), deck.atoms.size());
        std::size_t pair = 0;
        for (std::size_t i = 0; i < deck.atoms.size(); ++i)
        {
            const auto& a = r.xdm_atoms[i];
            const std::array measured{a.m1, a.m2, a.m3, a.volume, a.alpha};
            for (std::size_t k = 0; k < measured.size(); ++k)
                EXPECT_NEAR(measured[k], deck.atoms[i][k], 1e-5 * deck.atoms[i][k]);
            for (std::size_t j = i; j < deck.atoms.size(); ++j)
            {
                const auto p = r.xdm_pair(i, j);
                const std::array values{p.c6, p.c8, p.c10};
                const auto& expected = deck.coefficients[pair++];
                for (std::size_t k = 0; k < values.size(); ++k)
                    EXPECT_NEAR(values[k], expected[k], 1e-5 * expected[k]);
            }
        }
        // Counting a doubly occupied orbital twice in one spin breaks the pin.
        const ATV::cpu::linalg::RealMatrix doubled = deck.occupied * std::numbers::sqrt2;
        EXPECT_GT(std::abs(internal::xdm_energy(geometry, doubled, 8, *refs, r) - deck.energy), 1e-6);
        auto wrong = *refs;
        std::swap(wrong[0].spline, wrong[1].spline);
        EXPECT_GT(std::abs(internal::xdm_energy(geometry, deck.occupied, 8, wrong, r) - deck.energy), 1e-6);
        EXPECT_THROW(internal::xdm_energy(geometry, deck.occupied, 7, *refs, r), std::invalid_argument);
    }
}
} // namespace
