#include "atomiverse/cpu/path/internal/hremd_exchange.h"
#include <gtest/gtest.h>

using namespace ATV;
namespace exchange = cpu::path::internal;

TEST(HRemdExchange, HremdExchangeRoundUsesReceivingEnergiesOnlyOnAcceptance) {
    cpu::Frame f(2);
    f.span(kAtom_tag)[0] = 73;
    f.span(kAtom_tag)[1] = 11;
    cpu::IdentityReplication ladder({1, 4});
    cpu::ReplicaSet band(f, ladder);
    auto& a = band.frame(0);
    auto& b = band.frame(1);
    std::swap(b.span(kAtom_tag)[0], b.span(kAtom_tag)[1]);
    a.span(kAtom_x)[0] = 2;
    b.span(kAtom_x)[1] = 1;
    a.span(kAtom_vx)[0] = 5;
    b.span(kAtom_vx)[1] = 7;
    auto energy = [](const cpu::Frame& frame, double k, void*) {
        double x = frame.span(kAtom_x)[frame.span(kAtom_tag)[0] == 73 ? 0 : 1];
        return 0.5 * k * x * x;
    };
    a.meta.get(kEnergy) = b.meta.get(kEnergy) = 2;
    a.meta.set(kThermostatEnergy, 3.);
    b.meta.set(kThermostatEnergy, -2.);
    auto refresh = [](int, cpu::Frame& frame) {
        double v = frame.span(kAtom_vx)[frame.span(kAtom_tag)[0] == 73 ? 0 : 1];
        frame.meta.get(kKinetic) = 0.5 * v * v;
    };
    int attempts = 0, accepts = 0;
    // Delta U = 4.5. The first draw rejects, the second accepts.
    for (double draw : {0.5, 0.001}) {
        exchange::hremd_exchange_round(
            band, 1., true, energy, nullptr, [draw] { return draw; }, refresh,
            attempts, accepts);
        EXPECT_NEAR(a.meta.get(kEnergy), energy(a, 1, nullptr), 1e-12);
        EXPECT_NEAR(b.meta.get(kEnergy), energy(b, 4, nullptr), 1e-12);
        EXPECT_DOUBLE_EQ(a.span(kAtom_x)[0], draw == 0.5 ? 2 : 1);
        EXPECT_DOUBLE_EQ(b.span(kAtom_x)[1], draw == 0.5 ? 1 : 2);
        EXPECT_DOUBLE_EQ(a.span(kAtom_vx)[0], draw == 0.5 ? 5 : 7);
    }
    EXPECT_EQ(attempts, 2);
    EXPECT_EQ(accepts, 1);
    EXPECT_EQ(a.nlocal(), 2);
    EXPECT_DOUBLE_EQ(a.meta.get(kConserved), 0.5 + 24.5 + 3.);
    EXPECT_DOUBLE_EQ(b.meta.get(kConserved), 8. + 12.5 - 2.);
}

TEST(HRemdExchange, OrderedOutputPreservesLiveReplicaOrder) {
    cpu::Frame f(2);
    f.span(kAtom_tag)[0] = 73;
    f.span(kAtom_tag)[1] = 11;
    cpu::IdentityReplication ladder({1, 4});
    cpu::ReplicaSet band(f, ladder);
    auto& first = band.frame(0);
    first.span(kAtom_x)[0] = 29;
    first.span(kAtom_y)[0] = 5;
    first.span(kAtom_z)[0] = 7;
    EXPECT_TRUE(exchange::ordered_output(band, f).empty());
    std::swap(f.span(kAtom_tag)[0], f.span(kAtom_tag)[1]);
    auto ordered = exchange::ordered_output(band, f);
    ASSERT_EQ(ordered.size(), 1);
    ladder.collapse(ordered, f);
    EXPECT_EQ(first.span(kAtom_tag)[0], 73);
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        EXPECT_DOUBLE_EQ(f.span(key)[1], first.span(key)[0]);
}

TEST(HRemdExchange, OrderedOutputRejectsIncompatibleIdentity) {
    cpu::Frame f(2);
    f.span(kAtom_tag)[0] = 73;
    f.span(kAtom_tag)[1] = 11;
    cpu::IdentityReplication ladder({1, 4});
    cpu::ReplicaSet band(f, ladder);
    EXPECT_THROW(exchange::ordered_output(band, cpu::Frame(3)),
                 std::invalid_argument);
    for (int tag : {31, 73}) {
        f.span(kAtom_tag)[1] = tag;
        EXPECT_THROW(exchange::ordered_output(band, f), std::invalid_argument);
    }
}

TEST(HRemdExchange, ExchangeProbabilityUsesFourEnergiesAndCapsDownhillMoves) {
    EXPECT_DOUBLE_EQ(exchange::exchange_probability(2, 1, 3, 2, 4),
                     std::exp(-4.));
    EXPECT_EQ(exchange::exchange_probability(2, 2, 4, 1, 3), 1.);
}
