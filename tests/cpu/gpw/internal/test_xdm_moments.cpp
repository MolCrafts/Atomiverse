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

template <std::size_t N>
struct Determinant
{
    std::array<std::array<double, 3>, N> positions;
    ATV::cpu::linalg::RealMatrix occupied;
    std::array<std::array<double, 5>, N> atoms;
    std::array<std::array<double, 3>, N*(N + 1) / 2> coefficients;
    double energy{};
    void read(atv_test::Reference& in) { in(positions, occupied, atoms, coefficients, energy); }

    void expect_result(const GpwResult& r, double actual_energy) const
    {
        EXPECT_NEAR(actual_energy, energy, 1e-6);
        ASSERT_EQ(r.xdm_atoms.size(), atoms.size());
        std::size_t pair = 0;
        for (std::size_t i = 0; i < atoms.size(); ++i)
        {
            const auto& a = r.xdm_atoms[i];
            const std::array measured{a.m1, a.m2, a.m3, a.volume, a.alpha};
            for (std::size_t k = 0; k < measured.size(); ++k)
                EXPECT_NEAR(measured[k], atoms[i][k], 1e-5 * atoms[i][k]);
            for (std::size_t j = i; j < atoms.size(); ++j)
            {
                const auto p = r.xdm_pair(i, j);
                const std::array values{p.c6, p.c8, p.c10};
                const auto& expected = coefficients[pair++];
                for (std::size_t k = 0; k < values.size(); ++k)
                    EXPECT_NEAR(values[k], expected[k], 1e-5 * expected[k]);
            }
        }
    }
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
    const auto data = atv_test::Reference::load<std::array<Determinant<6>, 2>>("gpw_xdm");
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
        deck.expect_result(r, energy);
        // Counting a doubly occupied orbital twice in one spin breaks the pin.
        const ATV::cpu::linalg::RealMatrix doubled = deck.occupied * std::numbers::sqrt2;
        EXPECT_GT(std::abs(internal::xdm_energy(geometry, doubled, 8, *refs, r) - deck.energy), 1e-6);
        auto wrong = *refs;
        std::swap(wrong[0].spline, wrong[1].spline);
        EXPECT_GT(std::abs(internal::xdm_energy(geometry, deck.occupied, 8, wrong, r) - deck.energy), 1e-6);
        EXPECT_THROW(internal::xdm_energy(geometry, deck.occupied, 7, *refs, r), std::invalid_argument);
    }
}

// postg 1c227da0fa5490e44e3b2a5b0c9156d5aaf22cc5 BJ 0.4283 2.4690 {H,OT}.wfx pbe,
// same output columns as the water dimers. H2 in a 6 Å cube, one 90 Ry grid,
// isolated PBE without wrapping. H uses the converged column (1e-10/1e-9 Ha).
// OT uses P[:,0]/sqrt(2 P[0,0]) at 1e-3/1e-3 Ha, before rediagonalization.
TEST(XdmMoments, XdmEnergyDistinguishesOptimizedAndDiagonalizedOrbitals)
{
    constexpr double bohr = ATV::units::kAngstromInBohr;
    constexpr double edge = 6 * bohr;
    constexpr std::array<std::array<double, 3>, 2> positions{
        {{2.8 * bohr, 2.7 * bohr, 2.3 * bohr}, {3.5 * bohr, 3 * bohr, 2.6 * bohr}}};
    const Determinant<2> diagonalized{
        positions,
        {{-0.88316299970731182}, {-0.35231223089288599}, {-0.88546045760339642}, {-0.35353078226929779}},
        {{{2.0043951873, 11.956109273, 112.24741285, 4.9695745432, 2.56983862},
          {2.0065835716, 11.960765174, 112.24931224, 4.9712945191, 2.57072804}}},
        {{{2.575486079, 46.08790700, 961.7921067},
          {2.577337359, 46.10485585, 961.9032836},
          {2.579190328, 46.12181166, 962.0144466}}},
        -5.29054559123e-05};
    const Determinant<2> optimized{
        positions,
        {{0.88284531617832662}, {0.35226191003092755}, {0.8857168570493924}, {0.35351769703723257}},
        {{{2.0039184199, 11.955059904, 112.25045341, 4.9691342475, 2.5696109348},
          {2.0071756145, 11.962966314, 112.25989346, 4.9721127496, 2.5711511612}}},
        {{{2.574645342, 46.07977899, 961.7465134},
          {2.577508718, 46.10882567, 962.0009173},
          {2.580375956, 46.13789209, 962.2553075}}},
        -5.290854125295e-05};
    std::vector<internal::GpwAtom> atoms;
    atoms.reserve(positions.size());
    for (const auto& pos : positions)
    {
        atoms.emplace_back(pos.data(), GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
                           GthPotential(molrs::Element::H, "GTH-PBE-q1"), 1);
    }
    const internal::GpwGeometry geometry(std::move(atoms), {edge, edge, edge}, 90, 1e-8, false,
                                         internal::GpwGridTables::none);
    const auto refs = ATV::cpu::scf::internal::xdm_neutral();
    for (const auto* deck : {&diagonalized, &optimized})
    {
        GpwResult r;
        const double energy = internal::xdm_energy(geometry, deck->occupied, 1, *refs, r);
        deck->expect_result(r, energy);
    }
}
} // namespace
