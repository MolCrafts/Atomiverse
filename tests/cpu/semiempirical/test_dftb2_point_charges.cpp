/// @file tests/cpu/semiempirical/test_dftb2_point_charges.cpp
/// @brief Electrostatic embedding of molecular SCC-DFTB2.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "atomiverse/cpu/units/frame.h"
#include "cpu/semiempirical/dftb2_predictor_probe.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "support/reference.h"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace
{
using namespace ATV;
using namespace ATV::cpu::semiempirical;

// DFTB+ 26.1 nompi 101, parser 12. Neutral singlet H2O, 0 K, atomic SCC
// to 1e-11 e, H=s O=p, mio-1-1 then 3ob-3-1. TypesAndCoordinates and
// ElectricField/PointCharges/CoordsAndCharges below in Å (input in Bohr,
// 1.8897261245650618 Bohr/Å). results.tag: mermin_energy [Ha],
// gross_atomic_charges [e], forces and forces_ext_charges [Ha/Bohr].
struct EmbeddedWater
{
    double energy;
    std::array<double, 3> charges;
    std::array<std::array<double, 3>, 3> atoms;
    std::array<std::array<double, 3>, 2> sites;

    void read(atv_test::Reference& in) { in(energy, charges, atoms, sites); }
};

TEST(DFTB2, SetPointChargesMatchesBothForceDirectionsAfterSiteMotion)
{
    const auto pins = atv_test::Reference::load<std::array<EmbeddedWater, 4>>("dftb2_point_charges");
    auto frame = atv_test::semiempirical::make_water();
    frame.span(kAtom_x)[1] = .757;
    frame.span(kAtom_z)[1] = .586;
    frame.span(kAtom_x)[2] = -.742;
    frame.span(kAtom_y)[2] = .062;
    frame.span(kAtom_z)[2] = .612;
    std::size_t index = 0;
    for (const auto set : {DftbSkSet::MioSketch, DftbSkSet::ThreeOb})
    {
        DFTB2 method{set, DftbBoundary::cluster};
        method.set_predictor(0);
        method.set_max_iter(1);
        method.set_convergence(1e-11);
        for (StorageReal x : {2.7, 3.4})
        {
            SCOPED_TRACE(index);
            const auto& pin = pins.at(index++);
            method.set_point_charges({{x, -.55, 1.2}, {-1.4, 2.1, -.85}}, {.4, -.3});
            EXPECT_TRUE(method.last_point_charge_forces().empty());
            internal::Dftb2PredictorProbe::seed(method, frame, pin.charges);
            method.calc_forces(frame);
            ASSERT_EQ(method.last_scc_iterations(), 1);
            EXPECT_NEAR(method.last_energy(), pin.energy * units::kHartreeInEv, 1e-5);
            const auto& sites = method.last_point_charge_forces();
            ASSERT_EQ(sites.size(), pin.sites.size());
            const std::array force{frame.span(kAtom_fx), frame.span(kAtom_fy), frame.span(kAtom_fz)};
            std::array<double, 3> net{};
            for (std::size_t a = 0; a < pin.atoms.size(); ++a)
            {
                EXPECT_NEAR(method.last_charges()[a], pin.charges[a], 1e-5);
                for (int k = 0; k < 3; ++k)
                {
                    EXPECT_NEAR(force[k][a], pin.atoms[a][k] * units::kHartreePerBohrInEvPerAngstrom, 1e-4);
                    net[k] += force[k][a];
                }
            }
            for (std::size_t i = 0; i < sites.size(); ++i)
            {
                for (int k = 0; k < 3; ++k)
                {
                    EXPECT_NEAR(sites[i][k], pin.sites[i][k] * units::kHartreePerBohrInEvPerAngstrom, 1e-4);
                    net[k] += sites[i][k];
                }
            }
            for (double component : net)
                EXPECT_NEAR(component, 0., 1e-12);
        }
    }
}

TEST(DFTB2, SetPointChargesRejectsInvalidGeometryWithoutReplacingSites)
{
    DFTB2 original{DftbSkSet::MioSketch, DftbBoundary::cluster};
    original.set_point_charges({{1., 2., 3.}}, {-.4});
    DFTB2 method(std::move(original));
    EXPECT_THROW(method.set_point_charges({{1., 2., 3.}}, {}), std::invalid_argument);
    EXPECT_THROW(method.set_point_charges({{0., 0., 0.}, {0., 0., 0.}}, {.1, -.2}), std::invalid_argument);
    const auto nan = std::numeric_limits<StorageReal>::quiet_NaN();
    EXPECT_THROW(method.set_point_charges({{nan, 0., 1.}}, {0.}), std::invalid_argument);
    EXPECT_THROW(method.set_point_charges({{2., 0., 1.}}, {nan}), std::invalid_argument);
    EXPECT_THROW(method.set_range_separation(.3), std::invalid_argument);
    ASSERT_EQ(method.point_charges().size(), 1U);
    EXPECT_EQ(method.point_charges()[0], static_cast<StorageReal>(-.4));
    EXPECT_EQ(method.point_charge_positions()[0][2], 3.);
    method.set_point_charges({{0., 0., 0.}}, {.4});
    auto frame = atv_test::semiempirical::make_water();
    EXPECT_THROW(method.calc_forces(frame), std::invalid_argument);
    EXPECT_TRUE(method.last_point_charge_forces().empty());
    method.set_point_charges({}, {});
    EXPECT_TRUE(method.point_charges().empty());
    EXPECT_TRUE(method.point_charge_positions().empty());
}

TEST(DFTB2, SetPointChargesRejectsAtomOverlapAcrossFrameUnits)
{
    // A 0.7 Å bond can gain one rounding unit on the trip through metres.
    // The external position stays in Å and still denotes the second H.
    auto h2 = atv_test::semiempirical::make_h2(.7);
    units::annotate(h2, "electronic");
    for (const char* style : {"electronic", "si"})
    {
        SCOPED_TRACE(style);
        auto frame = units::convert(h2, style);
        DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster};
        method.set_max_iter(1);
        for (StorageReal q : {-.4, 0., .4})
        {
            SCOPED_TRACE(q);
            method.set_point_charges({{.7, 0., 0.}}, {q});
            EXPECT_THROW(method.calc_energy(frame), std::invalid_argument);
            EXPECT_THROW(method.calc_forces(frame), std::invalid_argument);
            EXPECT_TRUE(method.last_point_charge_forces().empty());

            // A distinct site on the perpendicular bisector leaves H2 symmetric.
            method.set_point_charges({{.35, 1., 0.}}, {q});
            EXPECT_NO_THROW(method.calc_forces(frame));
            EXPECT_EQ(method.last_point_charge_forces().size(), 1U);
        }
    }
}

TEST(DFTB2, BuildNeedsFullMolecularListWithPointCharges)
{
    auto frame = atv_test::semiempirical::make_h2();
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster};
    method.set_point_charges({{1., 2., 3.}}, {-.4});
    cpu::Context context;
    EXPECT_THROW(method.build({context, frame}), std::invalid_argument);
}

TEST(DFTB2, SetPointChargesAddsToSampledPotential)
{
    auto frame = atv_test::semiempirical::make_h2();
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster};
    // Cancel the electron potential of one site at (0,0,2) Å, q = +0.5 e.
    constexpr double z = 2.;
    constexpr double charge = .5;
    method.set_point_charges({{0., 0., z}}, {charge});
    std::vector<StorageReal> samples;
    for (int a = 0; a < frame.nlocal(); ++a)
    {
        const double r = std::hypot(frame.span(kAtom_x)[a], frame.span(kAtom_y)[a], z);
        samples.push_back(units::kHartreeInEv * units::kBohrInAngstrom * charge / r);
    }
    method.set_max_iter(1);
    method.set_external_potential(samples);
    method.calc_energy(frame);
    // The net external shift vanishes on both atoms. Neutral H2 stays symmetric.
    ASSERT_EQ(method.last_charges().size(), 2U);
    EXPECT_NEAR(method.last_charges()[0], 0., 1e-12);
    EXPECT_NEAR(method.last_charges()[1], 0., 1e-12);
    EXPECT_THROW(method.calc_forces(frame), std::invalid_argument);
    method.set_point_charges({}, {});
    EXPECT_EQ(method.external_potential(), samples);
}
} // namespace
