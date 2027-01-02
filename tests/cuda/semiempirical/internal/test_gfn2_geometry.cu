/// @file tests/cuda/semiempirical/internal/test_gfn2_geometry.cu
/// @brief Molecular geometry before GFN2 charge iteration, in atomic units.
#include "../../../../src/cpu/semiempirical/gfn2_pairs.h"
#include "../../../../src/cpu/semiempirical/xtb_multipoles.h"
#include "atomiverse/core/plan.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/semiempirical/basis_data/xtb_units.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/driver/backend.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn2_geometry.cuh"
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "cuda/open_space_helpers.h"
#include <gtest/gtest.h>
#include <limits>
#include <numeric>

namespace
{
using namespace ATV;
using namespace ATV::cpu::semiempirical::basis_data;
namespace ref = ATV::cpu::semiempirical::internal;
namespace gpu = ATV::cuda;
using gpu::semiempirical::internal::Gfn2Geometry;
using Point = std::array<double, 3>;

template <class T>
std::vector<T> read_device(const T* data, int count)
{
    std::vector<T> result(count);
    ATV_CUDA_CHECK(cudaMemcpy(result.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost));
    return result;
}

// Contract the CPU reference about the row atom, including onsite terms.
std::array<double, 10> moments(const ref::Gfn2Shell& u, int i, const ref::Gfn2Shell& v, int j, Point ab)
{
    const Point origin{};
    ref::MultipoleBlock<false> block;
    block.contract(u, origin.data(), v, ab.data(), ref::gfn2::dot3(ab.data(), ab.data()));
    auto result = block.ao[i][j];
    auto* quad = result.data() + ref::MultipoleBlock<false>::kQuadrupole;
    ref::gfn2::traceless_quad(quad, quad);
    return result;
}

// 1e-9 relative. Allow roundoff from 16 primitive products at a zero,
// and the molecular 1e-9 eV absolute energy floor.
void compare(double actual, double expected, double floor = 64 * std::numeric_limits<double>::epsilon())
{
    EXPECT_NEAR(actual, expected, std::max(floor, 1e-9 * std::abs(expected)));
}

constexpr double energy_floor = 1e-9 * units::kEvInHartree;

struct Reference
{
    std::vector<const Gfn2ElementRow*> elements;
    std::vector<Point> xyz;
    std::vector<double> cn, onsite, rep;
    std::vector<ref::Gfn2Shell> basis;
    std::vector<int> partners, ao_shell, ao_atom;
    explicit Reference(const cpu::Frame& frame)
    {
        const int n = frame.nlocal();
        std::vector<ref::Gfn2Position> positions(n);
        for (int i = 0; i < n; ++i)
        {
            const int z = frame.span(kAtom_atomic_number)[i];
            elements.push_back(std::ranges::find(kGfn2Elements, z, &Gfn2ElementRow::z));
            Point r{};
            int k = 0;
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            {
                const auto column = frame.span(key);
                positions[i].point[k] = column[i];
                r[k++] = (static_cast<double>(column[i]) - column[0]) * units::kAngstromInBohr;
            }
            xyz.push_back(r);
        }
        cpu::FramePairs pairs(frame, 6., cpu::NeighborListMode::Full);
        partners.resize(n * (n - 1));
        std::vector<int> seen(n);
        cn.resize(n);
        rep.resize(n);
        const ref::Gfn2Pairs molecule{xyz, elements, partners};
        molecule.coordination(pairs.context(), seen, positions, frame.box, 1., 1., cn);
        for (int a = 0; a < n; ++a)
        {
            const auto& e = *elements[a];
            for (const int b : molecule.lower(a))
            {
                const auto& f = *elements[b];
                Point d;
                const double r = ref::distance(xyz[a], xyz[b], d.data());
                const double power = e.z == 1 && f.z == 1 ? kGfn2KexpLight : kGfn2Kexp;
                const double half =
                    0.5 * e.zeff * f.zeff * std::exp(-std::sqrt(e.alpha_rep * f.alpha_rep) * std::pow(r, power)) / r;
                rep[a] += half;
                rep[b] += half;
            }
            for (int j = 0; j < e.n_shell; ++j)
            {
                ref::Gfn2Shell s;
                s.atom = a;
                s.ao0 = static_cast<int>(ao_atom.size());
                s.n_prim = e.n_prim[j];
                s.l = e.l[j];
                s.zeta = e.zeta[j];
                ref::basis::sto_ng(s.n_prim, e.pqn[j], s.l, s.zeta, s.alpha, s.coeff);
                ao_shell.insert(ao_shell.end(), 2 * s.l + 1, static_cast<int>(basis.size()));
                ao_atom.insert(ao_atom.end(), 2 * s.l + 1, a);
                basis.push_back(s);
                onsite.push_back((e.level[j] - e.kcn[j] * cn[a]) * kXtbEvInHartree);
            }
        }
    }

    [[nodiscard]] double hscale(const ref::Gfn2Shell& u, const ref::Gfn2Shell& v, double r) const
    {
        if (u.atom == v.atom)
            return 1.;
        const auto& a = *elements[u.atom];
        const auto& b = *elements[v.atom];
        const double t = std::sqrt(r / (ref::gfn2::rpoly_of(a) + ref::gfn2::rpoly_of(b)));
        return (1. + a.shpoly[u.l] * t) * (1. + b.shpoly[v.l] * t) * kGfn2Coupling[u.l][v.l] *
               std::pow(2. * std::sqrt(u.zeta * v.zeta) / (u.zeta + v.zeta), kGfn2Wexp) *
               (1. + kGfn2Enscale * std::pow(a.en - b.en, 2));
    }

    void check(const gpu::semiempirical::internal::Gfn2Data& g) const
    {
        ASSERT_EQ(read_device(g.error, 1)[0], 0);
        ASSERT_EQ(g.atoms, xyz.size());
        ASSERT_EQ(g.shells, basis.size());
        ASSERT_EQ(g.orbitals, ao_atom.size());
        ASSERT_EQ(read_device(g.ao_atom, g.orbitals), ao_atom);
        ASSERT_EQ(read_device(g.ao_shell, g.orbitals), ao_shell);
        const auto offsets = read_device(g.offset, g.shells + 1);
        ASSERT_EQ(offsets.back(), g.orbitals);
        const auto neutral = read_device(g.neutral, g.shells);
        EXPECT_EQ(std::accumulate(neutral.begin(), neutral.end(), 0.), g.electrons);
        const auto levels = read_device(g.onsite, g.shells);
        for (int i = 0; i < g.shells; ++i)
        {
            EXPECT_EQ(offsets[i], basis[i].ao0);
            EXPECT_EQ(neutral[i], elements[basis[i].atom]->refocc[basis[i].l]);
            compare(levels[i], onsite[i], energy_floor);
        }
        const auto coords = read_device(g.xyz, g.atoms);
        const auto count = read_device(g.cn, g.atoms);
        const auto repulsion = read_device(g.repulsion, g.atoms);
        for (int a = 0; a < g.atoms; ++a)
        {
            for (int d = 0; d < 3; ++d)
                compare(coords[a].x[d], xyz[a][d]);
            compare(count[a], cn[a]);
            compare(repulsion[a], rep[a], energy_floor);
        }
        const int size = g.orbitals * g.orbitals;
        const auto overlap = read_device(g.overlap, size);
        const auto core = read_device(g.h0, size);
        const auto dip = read_device(g.dipole, size);
        const auto quad = read_device(g.quadrupole, size);
        for (int ij = 0; ij < size; ++ij)
        {
            SCOPED_TRACE(ij);
            const int mu = ij / g.orbitals;
            const int nu = ij % g.orbitals;
            const int i = ao_shell[mu];
            const int j = ao_shell[nu];
            const auto& u = basis[i];
            const auto& v = basis[j];
            Point delta;
            const double r = ref::distance(xyz[v.atom], xyz[u.atom], delta.data());
            const auto m = moments(u, mu - u.ao0, v, nu - v.ao0, delta);
            compare(overlap[ij], m[0]);
            compare(core[ij], m[0] * 0.5 * (onsite[i] + onsite[j]) * hscale(u, v, r), energy_floor);
            for (int k = 0; k < 3; ++k)
                compare(dip[ij].x[k], m[1 + k]);
            for (int k = 0; k < 6; ++k)
                compare(quad[ij].x[k], m[4 + k]);
        }
    }
};

template <class Visit>
void with_list(cpu::Frame& frame, double cutoff, double skin, Visit visit)
{
    gpu::Backend backend;
    backend.init();
    backend.materialize(frame);
    gpu::NeighborList list(cutoff, skin);
    PlanBuilder<gpu::Component> builder;
    builder.add({0, 0, &list});
    auto plan = builder.build(slot_count<md::Phase>());
    backend.load(plan);
    auto& runtime = backend.context();
    auto& device = backend.frame();
    list.build({runtime, device});
    backend.step(0);
    {
        Gfn2Geometry geometry({runtime, device});
        geometry.update({runtime, device});
        backend.sync();
        visit(geometry);
    }
    list.destroy({runtime, device});
    backend.shutdown();
}

TEST(Gfn2Geometry, UpdateMatchesWaterAcrossCellFace)
{
    const Reference cpu(atv_test::water_across_face(false));
    auto frame = atv_test::water_across_face(true);
    with_list(frame, 6., 0.2, [&](const auto& geometry) { cpu.check(geometry.data()); });
}

TEST(Gfn2Geometry, UpdateMatchesNonplanarFormamide)
{
    constexpr int z[] = {6, 8, 1, 7, 1, 1};
    // Binary fractions keep the same input with any coordinate storage.
    constexpr Point r[] = {{0., 0., 0.},
                           {1.21875, .03125, -.03125},
                           {-.5, -.96875, .078125},
                           {-.734375, 1.125, .015625},
                           {-.203125, 1.984375, -.125},
                           {-1.734375, 1.046875, .0625}};
    cpu::Frame frame(6);
    frame.box = cpu::Box::cubic(32.);
    for (int i = 0; i < 6; ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_atomic_number)[i] = z[i];
        frame.span(kAtom_mass)[i] = z[i] == 1 ? 1. : 2. * z[i];
        frame.span(kAtom_x)[i] = 12. + r[i][0];
        frame.span(kAtom_y)[i] = 12. + r[i][1];
        frame.span(kAtom_z)[i] = 12. + r[i][2];
    }
    const Reference cpu(frame);
    with_list(frame, 6., 0.2, [&](const auto& geometry) { cpu.check(geometry.data()); });
}

TEST(Gfn2Geometry, UpdateContractsMultipleNeighborTiles)
{
    cpu::Frame frame(34);
    frame.box = cpu::Box::cubic(32.);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_mass)[i] = 1.;
        frame.span(kAtom_x)[i] = 12. + i % 4;
        frame.span(kAtom_y)[i] = 12. + i / 4 % 3;
        const int layer = i / 12;
        frame.span(kAtom_z)[i] = 12. + layer;
    }
    const Reference cpu(frame);
    with_list(frame, 6., 0.2, [&](const auto& geometry) { cpu.check(geometry.data()); });
}

TEST(Gfn2Geometry, ConstructorRequiresRegisteredList)
{
    gpu::Context runtime;
    gpu::Frame frame;
    EXPECT_THROW((Gfn2Geometry{gpu::BuildContext{runtime, frame}}), std::invalid_argument);
}

TEST(Gfn2Geometry, UpdateDistinguishesExactCoverageFromRoundedDistance)
{
    auto frame = atv_test::semiempirical::make_h2(1.);
    with_list(frame, 1., .1, [](const auto& geometry) { EXPECT_EQ(read_device(geometry.data().error, 1)[0], 0); });
    frame.span(kAtom_y)[1] = 0x1p-30;
    with_list(frame, 1., .1, [](const auto& geometry) { EXPECT_EQ(read_device(geometry.data().error, 1)[0], 3); });
}

TEST(Gfn2Geometry, UpdateChecksCoverageBeforeRoundingRelativePositions)
{
    // The end pair spans the cutoff. A skin keeps both directed entries
    // present even when the unwrapped separation is slightly too long.
    for (int n : {2, gpu::kNeighborClusterSize + 1})
    {
        SCOPED_TRACE(n);
        cpu::Frame frame(n);
        frame.box = cpu::Box::cubic(64.);
        constexpr double spacing = .75;
        const double cutoff = (n - 1) * spacing;
        for (int i = 0; i < n; ++i)
        {
            frame.span(kAtom_tag)[i] = i + 1;
            frame.span(kAtom_atomic_number)[i] = 1;
            frame.span(kAtom_mass)[i] = 1.;
            frame.span(kAtom_x)[i] = (n - 1 - i) * spacing;
            frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 0.;
        }
        auto check = [&](int expected) {
            SCOPED_TRACE(expected);
            with_list(frame, cutoff, .1,
                      [&](const auto& geometry) { EXPECT_EQ(read_device(geometry.data().error, 1)[0], expected); });
        };
        check(0);
        // With t = 2^-27 the end displacement is R (1 - t^2/2, t, 0).
        // Its squared length exceeds R^2 by R^2 t^4/4. Dropping the
        // square of the subtraction residual would accept this skin pair.
        frame.span(kAtom_x)[n - 1] = cutoff * 0x1p-55;
        frame.span(kAtom_y)[n - 1] = cutoff * 0x1p-28;
        check(0);
        frame.span(kAtom_y)[n - 1] = cutoff * 0x1p-27;
        {
            SCOPED_TRACE("squared displacement residual");
            check(3);
        }
        frame.span(kAtom_y)[n - 1] = cutoff * 0x1p-26;
        check(3);
        // (cutoff - 2^-56)^2 + 2^-60 < cutoff^2, even though the
        // longitudinal separation rounds to the cutoff in binary64.
        frame.span(kAtom_x)[n - 1] = 0x1p-56;
        frame.span(kAtom_y)[n - 1] = 0x1p-30;
        check(0);
        // Both representations below have separation cutoff + 2^-56.
        frame.span(kAtom_y)[n - 1] = 0.;
        frame.span(kAtom_x)[n - 1] = -0x1p-56;
        check(3);
        for (int i = 0; i < n - 1; ++i)
            frame.span(kAtom_x)[i] = 64. - (n - 1 - i) * spacing;
        frame.span(kAtom_image)(n - 1, 0) = 1;
        frame.span(kAtom_x)[n - 1] = 0x1p-56;
        check(3);
        frame.span(kAtom_x)[n - 1] = 0.;
        check(0);
    }
}

TEST(Gfn2Geometry, UpdateRejectsIncompleteMasksAndSkinOnlyCoverage)
{
    auto frame = atv_test::water_across_face(true);
    with_list(frame, 1., .1, [](const auto& geometry) { EXPECT_EQ(read_device(geometry.data().error, 1)[0], 2); });
    with_list(frame, 1., 1., [](const auto& geometry) { EXPECT_EQ(read_device(geometry.data().error, 1)[0], 3); });
}
} // namespace
