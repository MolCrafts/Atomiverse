/// @file tests/cpu/multiscale/internal/test_projected_slab.cpp
/// @brief Analytic plane modes of a periodic slab on the atomic Verlet clock.
#include "atomiverse/cpu/multiscale/internal/projected_slab.h"

#include <array>
#include <limits>
#include <span>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/multiscale/continuum_tie.h"
#include "atomiverse/cpu/multiscale/elastic_solid.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"

using namespace ATV;
using cpu::multiscale::internal::MidpointRule;
using cpu::multiscale::internal::ProjectedSlab;

namespace
{

constexpr int ny = 4, nz = 6, plane = ny * nz, face = plane / 4, count = 18 * plane;
constexpr double dt = 1. / 16;
constexpr auto alpha = [] {
    std::array<double, 16> a{};
    for (int i = 0; i < 16; ++i)
        a[i] = (16 - i) / 17.;
    return a;
}();

// Physical site, tag and storage row are three different orders.
int row(int site) { return (5 * site + 13) % count; }
TagInt tag(int site) { return count - 1 - site; }

struct SlabCase
{
    cpu::Frame frame{count};
    ProjectedSlab slab;
    cpu::md::MD driver;

    explicit SlabCase(std::span<const double> midpoint = {}, int layers = 9, MidpointRule rule = MidpointRule::Product)
        : slab(alpha, ny, nz, 0, 0, 0, midpoint, rule)
    {
        frame.box = cpu::Box(Mat3::diagonal(32., ny, nz), {false, true, true});
        frame.blocks.emplace("ties", cpu::Block(17 * plane));
        frame.block("ties").insert(cpu::kTieAtom.key, {.dtype = ColDType::Tag});
        for (int i = 0; i < count; ++i)
        {
            const int a = row(i);
            const int x = i / plane;
            frame.span(kAtom_tag)[a] = tag(i);
            frame.span(kAtom_x)[a] = 1. + x;
            frame.span(kAtom_y)[a] = .5 + i / nz % ny;
            frame.span(kAtom_z)[a] = .5 + i % nz;
            frame.span(kAtom_mass)[a] = x == 0 ? .5 : .5 * ((18 - x) / 17. + (17 - x) / 17.);
            if (x > 0)
                frame.span(cpu::kTieAtom)[i - plane] = tag(i);
        }
        frame.clear_tag_index();
        frame.rebuild_tag_index(0, count);
        frame.blocks.emplace("nodes", cpu::Block((layers + 1) * face));
        auto& nodes = frame.block("nodes");
        for (int d = 0; d < 3; ++d)
        {
            const auto& u = cpu::fem::Elasticity::kUnknowns[d];
            for (const auto& field :
                 {cpu::fem::kNodePosition[d], u.value, u.load, cpu::kNodeVelocity[d], cpu::kNodeTieForce[d]})
                nodes.insert(field.key, {.dtype = ColDType::Acc});
            nodes.insert(u.held.key, {.dtype = ColDType::Int});
        }
        for (int n = 0; n < nodes.rows(); ++n)
        {
            const int layer = n / face;
            frame.span(cpu::fem::kNodePosition[0])[n] = 2 + 2 * layer;
            frame.span(cpu::fem::kNodePosition[1])[n] = .5 + 2 * (n / (nz / 2) % (ny / 2));
            frame.span(cpu::fem::kNodePosition[2])[n] = .5 + 2 * (n % (nz / 2));
        }
        driver.set_units("lj");
        driver.set_integrator(cpu::md::VelocityVerlet{dt});
        driver.set_observer_ref(slab);
    }
};

} // namespace

TEST(ProjectedSlab, ConstructorRejectsUnknownRuleOrCrossWithoutWeights)
{
    constexpr auto unknown = static_cast<MidpointRule>(42);
    EXPECT_THROW(ProjectedSlab(alpha, ny, nz, 0, 0, 0, std::array{1.}, unknown), std::invalid_argument);
    EXPECT_THROW(ProjectedSlab(alpha, ny, nz, 0, 0, 0, {}, unknown), std::invalid_argument);
    EXPECT_THROW(ProjectedSlab(alpha, ny, nz, 0, 0, 0, {}, MidpointRule::Cross), std::invalid_argument);
}

TEST(ProjectedSlab, InitializeForcesRemovesOnlyTheMassNormalVelocityInTagOrder)
{
    SlabCase c;
    auto& f = c.frame;
    // M⁻¹ Cᵀ λ with λ = 1 on coarse plane four, D = 1/17. Add a common
    // translation and a (-1)^y mode annihilated by every transverse hat.
    constexpr std::array atomic{1. / 19, 2. / 17, 1. / 15};
    constexpr std::array nodal{-1. / 52, -3. / 34, -1. / 84};
    const auto expected = [](int i) { return .125 + (i / nz % 2 ? -.0625 : .0625); };
    for (int i = plane; i < count; ++i)
    {
        const int x = i / plane - 1;
        f.span(kAtom_vy)[row(i)] = expected(i) + (x >= 7 && x <= 9 ? atomic[x - 7] : 0);
        f.span(kAtom_x)[row(i)] += i / nz % 2 ? -.015625 : .015625;
    }
    for (int n = 0; n < 9 * face; ++n)
    {
        const int x = n / face;
        f.span(cpu::kNodeVelocity[1])[n] = .125 + (x >= 3 && x <= 5 ? nodal[x - 3] : 0);
    }
    ASSERT_EQ(c.driver.run(f, 0), 0);
    for (int i = plane; i < count; ++i)
        EXPECT_NEAR(f.span(kAtom_vy)[row(i)], expected(i), 1e-12);
    for (int n = 0; n < 9 * face; ++n)
        EXPECT_NEAR(f.span(cpu::kNodeVelocity[1])[n], .125, 1e-12);
    // Atomic mass 24 * 17/2, equally split between the two velocities.
    EXPECT_NEAR(f.meta.get(kKinetic), .5 * 204 * (.125 * .125 + .0625 * .0625), 1e-12);
}

TEST(ProjectedSlab, LaunchReusesEachProjectedForceForBothAdjacentHalfKicks)
{
    SlabCase c;
    auto& f = c.frame;
    const auto ux = cpu::fem::Elasticity::kUnknowns[0].value;
    f.reserve_topology(1, 0, 0, 0);
    for (int i = 0; i < plane; ++i)
    {
        f.add_bond(tag(i), tag(i + plane), 0);
        f.span(kAtom_x)[row(i)] += 1. / 32;
    }
    for (int i = 9 * face; i < 10 * face; ++i)
        f.span(ux)[i] = 1. / 32;
    c.driver.set_evaluator(cpu::BondHarmonic{{.5}, {1.}});
    ASSERT_EQ(c.driver.run(f, 0), 0);
    ASSERT_EQ(c.slab.force_evaluations(), 1);
    ASSERT_EQ(c.slab.masses().size(), 10 * face);
    ASSERT_EQ(c.slab.accelerations().size(), 10 * face);
    ASSERT_EQ(c.slab.atom_reactions().size(), 17 * plane);
    constexpr std::size_t last_tied = std::size_t{8} * face;
    EXPECT_NEAR(c.slab.masses()[last_tied], 130. / 17, 1e-14);
    EXPECT_EQ(c.slab.masses().back(), 4.);
    EXPECT_NEAR(c.slab.last_energy(), 18. / 1024, 1e-14);
    EXPECT_NEAR(f.meta.get(kEnergy), 30. / 1024, 1e-14);
    // Exact rational elimination for an area-four column. The left spring
    // has unit stiffness, each solid layer has stiffness 6β. With the axial
    // hats H, C = [Hᵀ, -HᵀH], M = diag(4m_atom, m_node), solve
    // M a + Cᵀ λ = F, C a = 0 at each drift, then kick by a/32.
    EXPECT_NEAR(f.span(kAtom_fx)[row(plane)], .029303975937740475, 1e-13);
    EXPECT_NEAR(c.slab.atom_reactions()[0].x(), -.0019460240622595265, 1e-13);
    EXPECT_NEAR(c.slab.accelerations()[last_tied].x(), .02396462821836429, 1e-13);
    EXPECT_NEAR(f.span(cpu::kNodeTieForce[0])[last_tied], -.004241078330155436, 1e-13);
    EXPECT_EQ(f.span(cpu::kNodeTieForce[0])[std::size_t{9} * face], 0);
    const auto step = [&](int evaluations, double x, double v, double u, double w) {
        ASSERT_EQ(c.driver.run(f, 1), 1);
        EXPECT_EQ(c.slab.force_evaluations(), evaluations);
        EXPECT_NEAR(f.span(kAtom_x)[row(plane)], x, 1e-13);
        EXPECT_NEAR(f.span(kAtom_vx)[row(plane)], v, 1e-13);
        EXPECT_NEAR(f.span(ux)[last_tied], u, 1e-13);
        EXPECT_NEAR(f.span(cpu::kNodeVelocity[0])[last_tied], w, 1e-13);
    };
    step(2, 2.0000589687015791, .001881321286862565, .000046805914488992754, .0014934186136372038);
    step(3, 2.0002351651608579, .003740000749225251, .00018667732670465048, .0029694024934811001);
}

TEST(ProjectedSlab, InitializeForcesIncludesMidpointEnergyAndFreeEndTractionOnce)
{
    SlabCase c(std::array{1.25, -.25});
    constexpr double u = 1. / 32;
    for (int n = 9 * face; n < 10 * face; ++n)
        c.frame.span(cpu::fem::Elasticity::kUnknowns[0].value)[n] = u;
    ASSERT_EQ(c.driver.run(c.frame, 0), 0);
    // Only the penultimate layer (β = 31/34) sees the nonlocal pair.
    // Its defect −u/4 adds 3β(u/4)² per site to the local energy 3u².
    constexpr double scale = 1 + (31. / 34) / 16;
    EXPECT_NEAR(c.slab.last_energy(), 3 * face * u * u * scale, 1e-14);
    EXPECT_NEAR(c.frame.meta.get(kEnergy), c.slab.last_energy(), 1e-14);
    EXPECT_NEAR(c.slab.accelerations().back().x(), -6 * u * scale / 4, 1e-14);
}

TEST(ProjectedSlab, InitializeForcesUsesSelectedMidpointRuleOnTheFreeEndMode)
{
    const auto check = [](MidpointRule rule, double m) {
        SlabCase c(std::array{1.25, -.25}, 9, rule);
        constexpr double u = 1. / 32;
        for (int n = 9 * face; n < 10 * face; ++n)
            c.frame.span(cpu::fem::Elasticity::kUnknowns[0].value)[n] = n % 3 == 0 ? u : -.5 * u;
        ASSERT_EQ(c.driver.run(c.frame, 0), 0);
        // u_x = u cos(2 pi z/3) on plane 9 only. Per squared amplitude the
        // trilinear strain energy is 3/2 + 1 and the last xz pair adds
        // (7/8 − 1/2)² + 3/4. On layer 7 the x, xy, xz defects scale as
        // (1, 1, m)/4 with m = H_z for product and L_z for cross.
        constexpr double base = 2.5 + 57. / 64;
        const double scale = base + (31. / 34) * (2 + m * m) / 16;
        EXPECT_NEAR(c.slab.last_energy(), 3 * u * u * scale, 1e-14);
        EXPECT_NEAR(c.slab.accelerations()[std::size_t{9} * face].x(), -2 * u * scale / 4, 1e-14);
    };
    check(MidpointRule::Product, 7. / 8);
    check(MidpointRule::Cross, .5);
}

TEST(ProjectedSlab, InvalidateInputsRefreshesForcesAndReprojectsEditedVelocities)
{
    SlabCase c;
    auto& f = c.frame;
    ASSERT_EQ(c.driver.run(f, 0), 0);
    f.span(kAtom_fx)[row(plane)] = 7;
    f.span(cpu::kNodeTieForce[0])[0] = 8;
    ASSERT_EQ(c.driver.run(f, 0), 0);
    EXPECT_EQ(c.slab.force_evaluations(), 2);
    EXPECT_EQ(f.span(kAtom_fx)[row(plane)], 0);
    EXPECT_EQ(f.span(cpu::kNodeTieForce[0])[0], 0);
    f.span(kAtom_vz)[row(plane)] = 1;
    ASSERT_EQ(c.driver.run(f, 0), 0);
    EXPECT_EQ(c.slab.force_evaluations(), 3);
    EXPECT_GT(f.span(cpu::kNodeVelocity[2])[0], 0);
    EXPECT_LT(f.span(kAtom_vz)[row(plane)], 1);
    double momentum = 0;
    for (int i = 0; i < count; ++i)
        momentum += f.span(kAtom_mass)[i] * f.span(kAtom_vz)[i];
    for (int n = 0; n < 10 * face; ++n)
        momentum += c.slab.masses()[n] * f.span(cpu::kNodeVelocity[2])[n];
    EXPECT_NEAR(momentum, 33. / 34, 1e-12);
}

TEST(ProjectedSlab, BuildRejectsInvalidSiteDataBeforeProjectingEitherSide)
{
    const auto rejects = [](auto edit) {
        SlabCase c;
        auto& f = c.frame;
        f.span(kAtom_vx)[row(plane)] = 1;
        edit(f);
        EXPECT_THROW(c.driver.run(f, 0), std::invalid_argument);
        EXPECT_EQ(f.span(kAtom_vx)[row(plane)], 1);
        EXPECT_EQ(f.span(cpu::kNodeVelocity[0])[0], 0);
    };
    rejects([](cpu::Frame& f) { f.span(cpu::kTieAtom)[0] = f.span(cpu::kTieAtom)[1]; });
    rejects([](cpu::Frame& f) { f.span(cpu::kTieAtom)[0] = count; });
    rejects([](cpu::Frame& f) { f.box = cpu::Box(Mat3::diagonal(32., ny, nz), {true, true, true}); });
    rejects([](cpu::Frame& f) { f.span(kAtom_mass)[row(count - 1)] *= 2; });
    rejects([](cpu::Frame& f) { f.span(kAtom_z)[row(count - 1)] += 1e-5; });
    rejects([](cpu::Frame& f) { f.span(cpu::fem::kNodePosition[1])[10 * face - 1] += .01; });
    rejects([](cpu::Frame& f) { f.span(cpu::fem::Elasticity::kUnknowns[0].held)[0] = 1; });
    rejects(
        [](cpu::Frame& f) { f.span(cpu::kNodeVelocity[2])[10 * face - 1] = std::numeric_limits<double>::infinity(); });
}

TEST(ProjectedSlab, BuildRequiresACompleteSolidLayerBeyondTheOverlap)
{
    SlabCase c({}, 8);
    EXPECT_THROW(c.driver.run(c.frame, 0), std::invalid_argument);
}

TEST(ProjectedSlab, SupportsInputChangesRejectsCellAndTopologyEditsOnContinuation)
{
    SlabCase c;
    ASSERT_EQ(c.driver.run(c.frame, 0), 0);
    c.frame.span(cpu::kTieAtom)[0] = tag(0);
    EXPECT_THROW(c.driver.run(c.frame, 1), std::runtime_error);
    c.frame.span(cpu::kTieAtom)[0] = tag(plane);
    c.frame.box.set_cell(Mat3::diagonal(33., ny, nz));
    EXPECT_THROW(c.driver.run(c.frame, 1), std::runtime_error);
    EXPECT_EQ(c.slab.force_evaluations(), 1);
}

TEST(ProjectedSlab, BuildRejectsAnotherNodalUpdate)
{
    ProjectedSlab other(alpha, ny, nz, 0, 0, 0);
    SlabCase c;
    c.driver.set_observer_ref(other);
    EXPECT_THROW(c.driver.build(), std::invalid_argument);
}

TEST(ProjectedSlab, BuildResolvesSitesAcrossLargeTranslations)
{
    // At 2^60 the distance to the next double is 256. Neither a plane
    // index nor a half-unit offset survives subtraction in that scale.
    constexpr double shift = 0x1p60;
    const auto collapse = [](int d) {
        SlabCase c;
        auto& f = c.frame;
        for (int i = plane; i < count; ++i)
            f.span(d == 0 ? kAtom_x : kAtom_y)[row(i)] = d == 0 ? shift : .5;
        for (int n = 0; n < 10 * face; ++n)
            f.span(cpu::fem::Elasticity::kUnknowns[d].value)[n] = shift;
        f.span(kAtom_vx)[row(plane)] = 1;
        EXPECT_THROW(c.driver.run(f, 0), std::invalid_argument);
        EXPECT_EQ(f.span(kAtom_vx)[row(plane)], 1);
        EXPECT_EQ(c.slab.force_evaluations(), 0);
    };
    collapse(0);
    collapse(1);

    // The identical shift of the y displacement is an integral number of
    // periods when the atoms still occupy their separate lattice sites.
    SlabCase c;
    for (int n = 0; n < 10 * face; ++n)
        c.frame.span(cpu::fem::Elasticity::kUnknowns[1].value)[n] = shift;
    ASSERT_EQ(c.driver.run(c.frame, 0), 0);
    EXPECT_EQ(c.slab.force_evaluations(), 1);
    EXPECT_EQ(c.slab.last_energy(), 0);

    // A small, exactly representable mismatch must not disappear when
    // subtracting the very same periodic displacement.
    for (int i = plane; i < count; ++i)
        c.frame.span(kAtom_y)[row(i)] += 0x1p-30;
    EXPECT_THROW(c.driver.run(c.frame, 0), std::invalid_argument);
    EXPECT_EQ(c.slab.force_evaluations(), 1);
}

TEST(ProjectedSlab, InitializeForcesRestoresVelocitiesAfterRejectedForce)
{
    class InvalidForce final : public cpu::Bias
    {
      public:
        explicit InvalidForce(int site) : site_(site) {}
        [[nodiscard]] std::string name() const override { return "invalid_force"; }
        void launch(const cpu::LaunchContext& ctx) override
        {
            ctx.frame.span(kAtom_fz)[row(site_)] = std::numeric_limits<double>::quiet_NaN();
        }

      private:
        int site_;
    };
    for (const int site : {0, count - 1})
    {
        InvalidForce invalid(site);
        SlabCase c;
        c.driver.on(ATV::md::Phase::force).add_ref(invalid);
        c.frame.span(kAtom_vx)[row(plane)] = 1;
        EXPECT_THROW(c.driver.run(c.frame, 0), std::invalid_argument);
        EXPECT_EQ(c.frame.span(kAtom_vx)[row(plane)], 1);
        EXPECT_EQ(c.frame.span(cpu::kNodeVelocity[0])[0], 0);
        EXPECT_EQ(c.slab.force_evaluations(), 0);
    }
}

TEST(ProjectedSlab, BuildKeepsTheLastMassesOnInvalidReplacement)
{
    SlabCase replacement({}, 10);
    SlabCase c;
    ASSERT_EQ(c.driver.run(c.frame, 0), 0);
    replacement.frame.span(kAtom_mass)[row(count - 1)] = 3;
    EXPECT_THROW(c.driver.run(replacement.frame, 0), std::invalid_argument);
    EXPECT_EQ(c.slab.masses().size(), 10 * face);
    EXPECT_EQ(c.slab.accelerations().size(), c.slab.masses().size());
    EXPECT_EQ(c.slab.force_evaluations(), 1);
}
