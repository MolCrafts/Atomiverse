#include "atomiverse/cuda/scf/xdm.cuh"
#include <gtest/gtest.h>
#include <limits>

namespace
{
using namespace ATV;
using namespace ATV::cpu::scf;
TEST(XDM, RunMatchesCpuForLocalizedRestrictedOrbital)
{
    // Nine occupied orbitals cross the eight reduction rows. Eighteen
    // centers cross the 16-wide pair tile and leave a short final batch.
    for (int n : {2, 18})
    {
        cpu::Frame frame(n);
        for (int i = 0; i < n; ++i)
        {
            frame.span(kAtom_atomic_number)[i] = 1;
            const int pair = i / 2;
            frame.span(kAtom_x)[i] = 12 * pair + i % 2;
            frame.span(kAtom_y)[i] = 0.3 * i;
            frame.span(kAtom_z)[i] = -0.2 * i;
        }
        RealMatrix c = xt::zeros<double>({n, n});
        RealVector occ = xt::zeros<double>({n});
        for (int i = 0; i < n; i += 2)
        {
            occ(i) = 1;
            c(i, i) = 0.15432897070298 / 0.15432897;
        }
        SlaterDeterminant det(c, xt::zeros<double>({n}), occ, n / 2);
        std::vector<XDM::Reference> refs{{1, 1, 1, {{0, 0, 1, 0}}}};
        XDM host(BasisSet::STO3G, 0.754, 1.102, refs);
        ATV::cuda::scf::XDM device(BasisSet::STO3G, 0.754, 1.102, refs);
        auto match = [](double actual, double expected) { EXPECT_NEAR(actual, expected, 1e-9 * std::abs(expected)); };
        match(device.calc_energy(frame, det), host.calc_energy(frame, det));
        for (int i = 0; i < n; ++i)
        {
            const auto a = device.atoms()[i];
            const auto b = host.atoms()[i];
            match(a.m1, b.m1);
            match(a.m2, b.m2);
            match(a.m3, b.m3);
            match(a.volume, b.volume);
            match(a.alpha, b.alpha);
            match(a.population, b.population);
            for (int k = 0; k < 3; ++k)
                match(device.forces()[i][k], host.forces()[i][k]);
            for (int j = 0; j <= i; ++j)
            {
                const auto p = device.pair(i, j);
                const auto q = host.pair(i, j);
                match(p.c6, q.c6);
                match(p.c8, q.c8);
                match(p.c10, q.c10);
                match(p.radius, q.radius);
            }
        }
    }
}
TEST(XDM, RunKeepsAMoleculeAcrossTheCellFaceWhole)
{
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(32);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = 0.25 - i;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 0;
    }
    SlaterDeterminant det(RealMatrix{{0.15432897070298 / 0.15432897, 0.}, {0., 0.}}, RealVector{0., 0.},
                          RealVector{1., 0.}, 1);
    ATV::cuda::scf::XDM model(BasisSet::STO3G, 0.754, 1.102, {{1, 1, 1, {{0, 0, 1, 0}}}});
    const double energy = model.calc_energy(frame, det);
    frame.span(kAtom_x)[1] += 32;
    for (int k = 0; k < 6; ++k)
        frame.span(kAtom_image)[k] = k == 3 ? -1 : 0;
    EXPECT_NEAR(model.calc_energy(frame, det), energy, 1e-12 * std::abs(energy));
}
TEST(XDM, RunRejectsInvalidMetricAndCoincidentCenters)
{
    cpu::Frame frame(2);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = i;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 0;
    }
    ATV::cuda::scf::XDM model(BasisSet::STO3G, 0.754, 1.102, {{1, 1, 1, {{0, 0, 1, 0}}}});
    SlaterDeterminant bad(RealMatrix{{2., 0.}, {0., 1.}}, RealVector{0., 1.}, RealVector{1., 0.}, 1);
    EXPECT_THROW(model.calc_energy(frame, bad), std::runtime_error);
    SlaterDeterminant nonfinite(RealMatrix{{std::numeric_limits<double>::quiet_NaN(), 0.}, {0., 1.}},
                                RealVector{0., 1.}, RealVector{1., 0.}, 1);
    EXPECT_THROW(model.calc_energy(frame, nonfinite), std::invalid_argument);
    frame.span(kAtom_x)[1] = 0;
    EXPECT_THROW(model.calc_energy(frame, bad), std::invalid_argument);
    EXPECT_TRUE(model.atoms().empty());
}
} // namespace
