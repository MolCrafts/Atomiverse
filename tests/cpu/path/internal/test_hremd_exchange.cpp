#include "atomiverse/cpu/path/internal/hremd_exchange.h"
#include <gtest/gtest.h>

using namespace ATV;
namespace exchange = cpu::path::internal;

TEST(HRemdExchange, HremdExchangeRoundUsesReceivingEnergiesOnlyOnAcceptance)
{
    cpu::Frame f(2);
    f.span(kAtom_tag)[0] = 73;
    f.span(kAtom_tag)[1] = 11;
    const std::vector<double> lambdas{1, 4};
    cpu::IdentityReplication ladder(lambdas);
    cpu::ReplicaSet band(f, ladder);
    auto& a = band.frame(0);
    auto& b = band.frame(1);
    std::swap(b.span(kAtom_tag)[0], b.span(kAtom_tag)[1]);
    a.span(kAtom_x)[0] = 2;
    b.span(kAtom_x)[1] = 1;
    a.span(kAtom_vx)[0] = 5;
    b.span(kAtom_vx)[1] = 7;
    a.span(kAtom_image)(0, 2) = -4;
    b.span(kAtom_image)(1, 2) = 7;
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
    std::vector<cpu::path::HRemd::Decision> trace;
    // U_k(x) = k x²/2 gives local energies 2 and 2, cross energies 0.5 and 8.
    for (double draw : {0.5, 0.001})
    {
        exchange::hremd_exchange_round(
            band, 1., true,
            [&](int i, const cpu::Frame& x, const cpu::Frame& y) {
                const auto trial = exchange::Proposal::from_callback(i, x, y, lambdas, energy, nullptr);
                EXPECT_DOUBLE_EQ(trial.delta, 4.5);
                return trial;
            },
            [draw] { return draw; }, refresh, [&](const auto& d) { trace.push_back(d); });
        ASSERT_EQ(trace.size(), draw == 0.5 ? 1u : 2u);
        const auto& decision = trace.back();
        EXPECT_DOUBLE_EQ(decision.ui_x, 2.);
        EXPECT_DOUBLE_EQ(decision.uj_y, 2.);
        EXPECT_DOUBLE_EQ(decision.ui_y, 0.5);
        EXPECT_DOUBLE_EQ(decision.uj_x, 8.);
        EXPECT_DOUBLE_EQ(decision.log_ratio, -4.5);
        EXPECT_DOUBLE_EQ(decision.probability, std::exp(-4.5));
        EXPECT_DOUBLE_EQ(decision.draw, draw);
        EXPECT_EQ(decision.accepted, draw == 0.001);
        EXPECT_EQ(a.span(kAtom_image)(0, 2), draw == 0.5 ? -4 : 7);
        EXPECT_EQ(b.span(kAtom_image)(1, 2), draw == 0.5 ? 7 : -4);
        EXPECT_NEAR(a.meta.get(kEnergy), energy(a, 1, nullptr), 1e-12);
        EXPECT_NEAR(b.meta.get(kEnergy), energy(b, 4, nullptr), 1e-12);
        EXPECT_DOUBLE_EQ(a.span(kAtom_x)[0], draw == 0.5 ? 2 : 1);
        EXPECT_DOUBLE_EQ(b.span(kAtom_x)[1], draw == 0.5 ? 1 : 2);
        EXPECT_DOUBLE_EQ(a.span(kAtom_vx)[0], draw == 0.5 ? 5 : 7);
    }
    EXPECT_EQ(a.nlocal(), 2);
    EXPECT_DOUBLE_EQ(a.meta.get(kConserved), 0.5 + 24.5 + 3.);
    EXPECT_DOUBLE_EQ(b.meta.get(kConserved), 8. + 12.5 - 2.);
}

TEST(HRemdExchange, OrderedOutputPreservesLiveReplicaOrder)
{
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

TEST(HRemdExchange, OrderedOutputRejectsIncompatibleIdentity)
{
    cpu::Frame f(2);
    f.span(kAtom_tag)[0] = 73;
    f.span(kAtom_tag)[1] = 11;
    cpu::IdentityReplication ladder({1, 4});
    cpu::ReplicaSet band(f, ladder);
    EXPECT_THROW(exchange::ordered_output(band, cpu::Frame(3)), std::invalid_argument);
    for (int tag : {31, 73})
    {
        f.span(kAtom_tag)[1] = tag;
        EXPECT_THROW(exchange::ordered_output(band, f), std::invalid_argument);
    }
}

TEST(HRemdExchange, ExchangeProbabilityUsesFourEnergiesAndCapsDownhillMoves)
{
    EXPECT_DOUBLE_EQ(exchange::exchange_probability(2, 2), std::exp(-4.));
    EXPECT_EQ(exchange::exchange_probability(2, -2), 1.);
}

TEST(HRemdExchange, DecideRejectsEqualityAndNonfiniteTrials)
{
    exchange::Proposal trial{1, 2, 3, 4, 4};
    EXPECT_FALSE(trial.decide(0, 1, std::exp(-4.)).accepted);
    trial.ui_x = std::numeric_limits<double>::infinity();
    EXPECT_THROW((void)trial.decide(0, 1, 0.), std::invalid_argument);
}
