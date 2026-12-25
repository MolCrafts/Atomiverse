#include "atomiverse/cuda/scf/xdm.cuh"
#include <gtest/gtest.h>

namespace {
using namespace ATV;
using namespace ATV::cpu::scf;
TEST(XDM, RunMatchesCpuForLocalizedRestrictedOrbital) {
    cpu::Frame frame(2);
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = i;
        frame.span(kAtom_y)[i] = 0.3 * i;
        frame.span(kAtom_z)[i] = -0.2 * i;
    }
    RealMatrix c = xt::zeros<double>({2, 1});
    c(0, 0) = 0.15432897070298 / 0.15432897;
    SlaterDeterminant det(c, RealVector{0.}, RealVector{1.}, 1);
    std::vector<XDM::Reference> refs{{1, 1, 1, {{0, 0, 1, 0}}}};
    XDM host(BasisSet::STO3G, 0.754, 1.102, refs);
    ATV::cuda::scf::XDM device(BasisSet::STO3G, 0.754, 1.102, refs);
    auto match = [](double actual, double expected) {
        EXPECT_NEAR(actual, expected, 1e-9 * std::abs(expected));
    };
    match(device.run(frame, det), host.run(frame, det));
    for (int i = 0; i < 2; ++i) {
        const auto a = device.atoms()[i], b = host.atoms()[i];
        match(a.m1, b.m1);
        match(a.m2, b.m2);
        match(a.m3, b.m3);
        match(a.volume, b.volume);
        match(a.alpha, b.alpha);
        match(a.population, b.population);
        for (int k = 0; k < 3; ++k)
            match(device.forces()[i][k], host.forces()[i][k]);
        for (int j = 0; j <= i; ++j) {
            const auto p = device.pair(i, j), q = host.pair(i, j);
            match(p.c6, q.c6);
            match(p.c8, q.c8);
            match(p.c10, q.c10);
            match(p.radius, q.radius);
        }
    }
}
} // namespace
