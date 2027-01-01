/// @file tests/cpu/semiempirical/test_dftb2_gbsa.cpp
#include "../../../src/cpu/semiempirical/dftb2_gbsa.h"
#include "../../../src/cpu/semiempirical/dftb_molecular_rows.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include <gtest/gtest.h>
#include <numbers>

namespace
{
using namespace ATV;
using namespace ATV::cpu::semiempirical;

// Check the public expressions without making a missing form break the whole test executable.
template <class Solvent>
void check_explicit_cavities(DFTB2& method)
{
    // A zero surface term leaves just the electrostatic reaction field.
    EXPECT_TRUE((requires { method.set_solvation(Solvent{78.4, {{1, 1.2}}}); }));
    // Request smoothing while keeping the default probe radius.
    EXPECT_TRUE((requires {
        method.set_solvation(
            Solvent{.dielectric = 78.4, .radii = {{1, 1.2}}, .surface_tension = .002, .smoothing = .3});
    }));
}

TEST(DFTB2, SetSolvationAcceptsExplicitCavityWithDefaults)
{
    DFTB2 method(DftbSkSet::MioSketch, DftbBoundary::cluster);
    check_explicit_cavities<GBSA>(method);
    EXPECT_NO_THROW(method.set_solvation(GBSA{78.4, {{1, 1.2}}, .002}));
    EXPECT_NO_THROW(method.set_solvation(GBSA{78.4, {{1, 1.2}}, .002, 1.4}));
    EXPECT_NO_THROW(method.set_solvation(GBSA{78.4, {{1, 1.2}}, .002, 1.4, .3}));
    EXPECT_THROW(method.set_solvation(GBSA{78.4, {}, .002}), std::invalid_argument);
    EXPECT_THROW(method.set_solvation(GBSA{78.4, {{1, 1.2}}, -.002}), std::invalid_argument);
}

template <class Solvent>
void check_dielectric_scaling(Solvent cavity)
{
    if constexpr (requires { cavity.dielectric *= .5; })
    {
        const double original = cavity.dielectric;
        cavity.dielectric *= .5;
        EXPECT_DOUBLE_EQ(cavity.dielectric, original * .5);
    }
    else
    {
        ADD_FAILURE() << "An explicit cavity must allow scaling the dielectric";
    }
}

TEST(DFTB2, SetSolvationUsesOnlyPermittivityFromCopiedDielectric)
{
    DFTB2 method(DftbSkSet::MioSketch, DftbBoundary::cluster);
    const GBSA water{"water"};
    EXPECT_THROW(method.set_solvation(water), std::invalid_argument);

    const double epsilon = water.dielectric;
    const GBSA numeric{epsilon, {{1, 1.2}}, .002};
    EXPECT_NO_THROW(method.set_solvation(numeric));
    check_dielectric_scaling(numeric);

    const GBSA copied{water.dielectric, {{1, 1.2}}, .002};
    EXPECT_FALSE(copied.solvent);
    EXPECT_DOUBLE_EQ(copied.dielectric, epsilon);
    EXPECT_DOUBLE_EQ(copied.probe_radius, numeric.probe_radius);
    EXPECT_DOUBLE_EQ(copied.smoothing, numeric.smoothing);
    EXPECT_NO_THROW(method.set_solvation(copied));
}

TEST(DFTB2, LaunchGbsaRequiresCompleteMolecularList)
{
    auto frame = atv_test::semiempirical::make_h2();
    DFTB2 method(DftbSkSet::MioSketch, DftbBoundary::cluster);
    method.set_solvation(GBSA{78.4, {{1, 1.2}}, .002});
    ASSERT_NE(method.as_neighbor_consumer(), nullptr);
    cpu::Context ctx;
    method.build({ctx, frame});
    EXPECT_THROW(method.launch({ctx, frame, 0, 0}), std::runtime_error);
    cpu::FramePairs short_list(frame, .5, cpu::NeighborListMode::Full);
    ctx.md.full_pair_list = short_list.context().runtime.md.full_pair_list;
    EXPECT_THROW(method.launch({ctx, frame, 0, 0}), std::runtime_error);
    cpu::FramePairs complete(frame, 1., cpu::NeighborListMode::Full);
    ctx.md.full_pair_list = complete.context().runtime.md.full_pair_list;
    EXPECT_NO_THROW(method.launch({ctx, frame, 0, 0}));
}

TEST(DFTB2, CalcForcesIsolatedIonBornLimit)
{
    // Still et al. JACS 112 (1990) 6127. H- has q=-1 e. An isolated
    // sphere has Born radius R and accessible area 4 pi (R + probe)^2.
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 1;
    DFTB2 method(DftbSkSet::MioSketch, DftbBoundary::cluster, -1);
    method.set_convergence(1e-10);
    method.set_solvation(GBSA{78.4, {{1, 1.2}}, .002});
    method.calc_forces(frame);
    EXPECT_NEAR(method.last_e_gb(), .5 * (1 / 78.4 - 1) * units::coulomb / 1.2, 1e-5);
    EXPECT_NEAR(method.last_e_surface(), .002 * 4 * std::numbers::pi * 2.6 * 2.6, 1e-5);
    EXPECT_NEAR(method.last_charges()[0], -1., 1e-5);
    for (const auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        EXPECT_NEAR(frame.span(key)[0], 0., 1e-4);
}

TEST(DFTB2, CalcForcesTwoIntersectingSpheres)
{
    // Two equal probe-inflated spheres (R = 2.6 Å, d = 0.74 Å).
    // Removing two spherical caps gives A = 4 pi R^2 + 2 pi R d.
    auto frame = atv_test::semiempirical::make_h2(.74);
    frame.box = cpu::Box::cubic(10.);
    DFTB2 method(DftbSkSet::ThreeOb, DftbBoundary::cluster);
    method.set_convergence(1e-10);
    method.calc_forces(frame);
    const double vacuum = method.last_energy();
    const double fx = frame.span(kAtom_fx)[0];
    const double xx = method.calc_stress(frame)[0];
    method.set_solvation(GBSA{1., {{1, 1.2}}, .002});
    method.calc_forces(frame);
    constexpr double slope = .002 * 2 * std::numbers::pi * 2.6;
    EXPECT_NEAR(method.last_energy() - vacuum, slope * (5.2 + .74), 1e-5);
    EXPECT_NEAR(frame.span(kAtom_fx)[0] - fx, slope, 1e-4);
    EXPECT_NEAR(frame.span(kAtom_fx)[1] + fx, -slope, 1e-4);
    EXPECT_NEAR(method.calc_stress(frame)[0] - xx, -slope * .74 / 1000., 1e-5);
}

// DFTB+ 26.1, mio-1-1 (H=s, N/O=p), 0 K, SCC 1e-10 e. Positions below
// in Å times 1.8897261245650618. GeneralisedBorn Still, epsilon 78.4, unity
// descreening, BornScale 1, BornOffset and FreeEnergyShift 0, cutoff 1200 Bohr.
// SASA uses the same radii, 1.4 Å probe, 0.3 Å smoothing, 302 points,
// tolerance 0, SurfaceTension 2.05817166406476, HBondCorr No.
// detailed.out Solvation energy without SASA, results.tag extrapolated0_energy
// with and without SASA [Ha], gross_atomic_charges [e], forces [Ha/Bohr].
// Absolute acceptance limits include the printed precision and SCC residual.
struct Site
{
    int z;
    Vec3 position;
    double charge;
    Vec3 force;
};

TEST(ReactionField, PrepareMatchesBornScreeningAcrossInternalTangency)
{
    // DFTB+ 26.1 as above, with O = 1.8 Å and H = 0.8 Å. OH- crosses
    // internal tangency at 1 Å. In water both H spheres are inside O.
    // For containment, GeneralisedBorn extends the spherical cap integral
    // to the inner atom's radius, unlike the full-shell OBC-II integral.
    // Pin detailed.out Solvation energy [eV] without and with SASA.
    // At results.tag gross_atomic_charges [e], subtract results.tag forces
    // for the same geometry with AtomSitePotential/Gross Vext [Ha] in
    // place of GBSA. The charges agree to 6e-12 e, so this isolates the
    // explicit solvent forces [eV/Å] without running a charge loop here.
    using ATV::cpu::semiempirical::internal::dftb2::ReactionField;
    auto check = [](const std::vector<Site>& sites, double gb, double gbsa) {
        SCOPED_TRACE(sites[1].position.norm());
        const auto n = sites.size();
        cpu::Frame frame(static_cast<int>(n));
        frame.box = cpu::Box::cubic(10.);
        const std::array xyz{frame.span(kAtom_x), frame.span(kAtom_y), frame.span(kAtom_z)};
        std::vector<double> dq(n);
        double xx = 0.;
        for (std::size_t i = 0; i < n; ++i)
        {
            frame.span(kAtom_atomic_number)[i] = sites[i].z;
            dq[i] = -sites[i].charge;
            for (int k = 0; k < 3; ++k)
                xyz[k][i] = sites[i].position[k];
            xx += sites[i].position[0] * sites[i].force[0] / frame.box.volume();
        }
        const ATV::cpu::semiempirical::internal::MolecularRows molecule(true, frame, nullptr);
        ReactionField field;
        field.reserve(n);
        field.prepare(frame, GBSA{78.4, {{1, .8}, {8, 1.8}}, .002, 1.4, .3}, molecule.list());
        EXPECT_NEAR(field.energy(dq), gb, 1e-5);
        EXPECT_NEAR(field.surface(), gbsa - gb, 1e-5);
        ReactionField::Forces force;
        for (auto& axis : force)
            axis.resize(n);
        std::array<double, 6> stress{};
        field.add_gradient(frame, dq, &force, &stress);
        EXPECT_NEAR(stress[0], xx, 1e-5);
        for (std::size_t i = 0; i < n; ++i)
        {
            for (int k = 0; k < 3; ++k)
                EXPECT_NEAR(force[k][i], sites[i].force[k], 1e-4);
        }
    };

    // Vext (O,H) = (-.300358263486466, -.248220940892500) Ha.
    check({{8, {0, 0, 0}, -1.24959302129637, {.928000791998, 0, 0}},
           {1, {.96, 0, 0}, .249593021296369, {-.928000791998, 0, 0}}},
          -4.263634767223, -4.006100893407);
    // Vext (O,H) = (-.298160879459760, -.251054747525850) Ha.
    check({{8, {0, 0, 0}, -1.22753643335442, {.653380426288, 0, 0}},
           {1, {1., 0, 0}, .227536433354422, {-.653380426288, 0, 0}}},
          -4.202516162388, -3.944977785088);
    // Vext (O,H) = (-.296375407024386, -.253378965551811) Ha.
    check({{8, {0, 0, 0}, -1.2042372995999, {.462921879912, 0, 0}},
           {1, {1.04, 0, 0}, .204237299599901, {-.462921879912, 0, 0}}},
          -4.151870920794, -3.894312725441);
    // Vext (O,H,H) = (-.038724734354709, -.020531809315923, -.020377154972399) Ha.
    check({{8, {0, 0, 0}, -.626844326391102, {.009617302878, -.002951183156, -.048803933273}},
           {1, {.757, 0, .586}, .313880966032554, {-.102790409304, .005319043149, .021933488453}},
           {1, {-.742, .062, .612}, .312963360358546, {.093173106427, -.002367859993, .026870444820}}},
          -.155819649479, .101413269126);
}

void check_solvent(int charge, const std::vector<Site>& sites, double vacuum, double reaction, double gb, double gbsa)
{
    cpu::Frame frame(static_cast<int>(sites.size()));
    frame.box = cpu::Box::cubic(20.);
    const std::array xyz{frame.span(kAtom_x), frame.span(kAtom_y), frame.span(kAtom_z)};
    for (std::size_t i = 0; i < sites.size(); ++i)
    {
        frame.span(kAtom_atomic_number)[i] = sites[i].z;
        for (int axis = 0; axis < 3; ++axis)
            xyz[axis][i] = sites[i].position[axis];
    }
    DFTB2 method(DftbSkSet::MioSketch, DftbBoundary::cluster, charge);
    method.set_convergence(1e-10);
    method.set_max_iter(300);
    GBSA solvent{78.4, {{1, 1.2}, {7, 1.55}, {8, 1.52}}, .002, 1.4, .3};
    method.set_solvation(solvent);
    method.calc_forces(frame);
    const double total = method.last_energy();
    EXPECT_NEAR(total, gbsa * units::kHartreeInEv, 1e-5);
    EXPECT_NEAR(method.last_e_gb(), reaction * units::kHartreeInEv, 1e-5);
    EXPECT_NEAR(method.last_e_surface(), (gbsa - gb) * units::kHartreeInEv, 1e-5);
    const std::array forces{frame.span(kAtom_fx), frame.span(kAtom_fy), frame.span(kAtom_fz)};
    for (std::size_t i = 0; i < sites.size(); ++i)
    {
        EXPECT_NEAR(method.last_charges()[i], sites[i].charge, 1e-5);
        for (int axis = 0; axis < 3; ++axis)
            EXPECT_NEAR(forces[axis][i], sites[i].force[axis] * units::kHartreePerBohrInEvPerAngstrom, 1e-4);
    }
    solvent.surface_tension = 0.;
    method.set_solvation(solvent);
    method.calc_energy(frame);
    const double polar = method.last_energy();
    EXPECT_NEAR(total - polar, (gbsa - gb) * units::kHartreeInEv, 1e-5);
    method.set_solvation(std::nullopt);
    method.calc_energy(frame);
    EXPECT_NEAR(polar - method.last_energy(), (gb - vacuum) * units::kHartreeInEv, 1e-5);
}

TEST(DFTB2, CalcForcesGbsaWater)
{
    check_solvent(
        0,
        {{8, {0, 0, 0}, -.637433114705438, {-.00575257722394015, -.0000222770392092845, -.00484304629972540}},
         {1, {.757, 0, .586}, .319106916052733, {.0138578950585773, -.000328027430635986, .00449940652314706}},
         {1, {-.742, .062, .612}, .318326198652704, {-.00810531783463714, .000350304469845275, .000343639776578294}}},
        -4.07736262032106, -.0073978028, -4.08418148175470, -4.07530688267137);
}

TEST(DFTB2, CalcForcesGbsaAmmonium)
{
    check_solvent(
        1,
        {{7, {0, 0, 0}, .104898067638383, {.00193457440269689, .00566906099213626, -.0112565201884668}},
         {1, {.62, .59, .58}, .223687298707456, {-.00138870351351715, -.00146999060620338, .00126043927867817}},
         {1, {.58, -.64, -.57}, .221832155448564, {-.000173138677740464, .00255215861617135, -.000707536098631403}},
         {1, {-.56, .62, -.63}, .225513708726938, {.00401564856318408, -.00803131244537121, .00707941650046787}},
         {1, {-.61, -.58, .59}, .224068769478656, {-.00438838077462336, .00128008344326698, .00362420050795217}}},
        -3.58511951141530, -.1121737233, -3.69479016691784, -3.68477519883028);
}
} // namespace
