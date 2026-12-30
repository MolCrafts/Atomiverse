#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/internal/dftb3_kmesh.h"

namespace
{
using ATV::cpu::electronic::sample_kpoints;
using ATV::cpu::linalg::RealMatrix;
using ATV::cpu::semiempirical::internal::Dftb3KMesh;
using ATV::electronic::KPointList;

TEST(Dftb3KMesh, ProjectRecoversSignedDensityAtConjugatePoints)
{
    // H_AB = 2 exp(2πik), S = I. The bonding eigenvalue is -2,
    // P_AB = -exp(2πik), W_AB = -2 P_AB. Reversing n at k=±1/4
    // changes the sign. Either single point and their average agree.
    for (const auto& points : {KPointList{{{.25, 0, 0}}, {1}}, KPointList{{{-.25, 0, 0}}, {1}},
                               KPointList{{{.25, 0, 0}, {-.25, 0, 0}}, {1, 1}}})
    {
        Dftb3KMesh mesh(2, 1, sample_kpoints(points), ATV::cpu::Box(ATV::Mat3::diagonal(4., 4., 4.)), 5.);
        RealMatrix h;
        h.resize({8, 8});
        h.fill(0.);
        RealMatrix s = h;
        mesh.reset(h);
        h(0, 4) = 2.;
        mesh.add_block({1, 0, 0}, 0, 1, 1, 1, h, s);
        mesh.factor();
        mesh.solve({0., 0.});
        EXPECT_NEAR(mesh.band_energy(), -4., 1e-12);
        mesh.weight_density();
        Dftb3KMesh::Block p;
        Dftb3KMesh::Block w;
        mesh.project({1, 0, 0}, 0, 1, 1, 1, p, w);
        EXPECT_NEAR(p[0], -1., 1e-12);
        EXPECT_NEAR(w[0], 2., 1e-12);
        mesh.project({-1, 0, 0}, 0, 1, 1, 1, p, w);
        EXPECT_NEAR(p[0], 1., 1e-12);
        EXPECT_NEAR(w[0], -2., 1e-12);
    }
}

TEST(Dftb3KMesh, PopulationsShareOneFermiGroupAcrossUnequalWeights)
{
    // Self hopping -1 on each orbital gives two degenerate bands at
    // -2 (Gamma) and +2 (zone edge). Weight 1/4 fills both Gamma bands.
    // The remaining half pair fills both edge states by 1/3 each.
    const KPointList list{{{0, 0, 0}, {.5, 0, 0}}, {1, 3}};
    Dftb3KMesh mesh(2, 1, sample_kpoints(list), ATV::cpu::Box(ATV::Mat3::diagonal(4., 4., 4.)), 5.);
    RealMatrix h;
    h.resize({8, 8});
    h.fill(0.);
    RealMatrix s = h;
    mesh.reset(h);
    h(0, 4) = -1.;
    for (int a = 0; a < 2; ++a)
    {
        for (int t : {-1, 1})
        {
            mesh.add_block({t, 0, 0}, a, a, 1, 1, h, s);
        }
    }
    mesh.factor();
    mesh.solve({0., 0.});
    std::vector<double> diag(2);
    mesh.populations(diag);
    EXPECT_NEAR(diag[0], 1., 1e-12);
    EXPECT_NEAR(diag[1], 1., 1e-12);
    EXPECT_NEAR(mesh.band_energy(), 0., 1e-12);
}

TEST(Dftb3KMesh, SolveUpdatesShiftWithComplexOverlap)
{
    // H0 = 2 S, |S01| = 3/5. For D = diag(v,-v), the occupied pair has
    // energy 4 - 4 |v| / sqrt(1 - |S01|²). Differentiating in v gives
    // 2 (q0 - q1), while q0 + q1 = 2 and Tr(P H0) = 4.
    const KPointList list{{{.25, 0, 0}}, {1}};
    Dftb3KMesh mesh(2, 1, sample_kpoints(list), ATV::cpu::Box(ATV::Mat3::diagonal(4., 4., 4.)), 5.);
    RealMatrix h;
    h.resize({8, 8});
    h.fill(0.);
    RealMatrix s = h;
    h(0, 0) = h(1, 1) = 2.;
    mesh.reset(h);
    h(0, 4) = 1.2;
    s(0, 4) = .6;
    mesh.add_block({1, 0, 0}, 0, 1, 1, 1, h, s);
    mesh.factor();
    std::vector<double> diag(2);
    for (double v : {.5, -.5})
    {
        mesh.solve({v, -v});
        mesh.populations(diag);
        EXPECT_NEAR(diag[0], 1. - 2.5 * v, 1e-12);
        EXPECT_NEAR(diag[1], 1. + 2.5 * v, 1e-12);
        EXPECT_NEAR(mesh.band_energy(), 4., 1e-12);
    }
}

TEST(Dftb3KMesh, SolveRedistributesOccupiedColumnsAcrossComplexPoints)
{
    // Self hopping -1 gives -2 cos(2πk) = -1 and +1. With equal weights
    // the first point fills both orbitals and the second stays empty.
    const KPointList list{{{1. / 6, 0, 0}, {1. / 3, 0, 0}}, {1, 1}};
    Dftb3KMesh mesh(2, 1, sample_kpoints(list), ATV::cpu::Box(ATV::Mat3::diagonal(4., 4., 4.)), 5.);
    RealMatrix h;
    h.resize({8, 8});
    h.fill(0.);
    RealMatrix s = h;
    mesh.reset(h);
    h(0, 4) = -1.;
    for (int a = 0; a < 2; ++a)
    {
        for (int t : {-1, 1})
        {
            mesh.add_block({t, 0, 0}, a, a, 1, 1, h, s);
        }
    }
    mesh.factor();
    mesh.solve({0., 0.});
    EXPECT_NEAR(mesh.band_energy(), -2., 1e-12);

    // Raising orbital 1 by 2 ties it at +1 with orbital 0 of the other
    // point. Each gets half a pair locally, even after an empty solve.
    mesh.solve({0., 1.});
    std::vector<double> diag(2);
    mesh.populations(diag);
    EXPECT_NEAR(diag[0], 1.5, 1e-12);
    EXPECT_NEAR(diag[1], .5, 1e-12);
    EXPECT_NEAR(mesh.band_energy(), -1., 1e-12);
}
} // namespace
