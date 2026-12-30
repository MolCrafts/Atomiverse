#include "atomiverse/core/units.h"
#include "atomiverse/cpu/path/internal/remd_exchange.h"
#include <gtest/gtest.h>
#include <limits>

using namespace ATV;
namespace exchange = cpu::path::internal;

TEST(RemdExchange, ExchangeRoundUsesStrictDrawsAndAlternatesEdges)
{
    cpu::Frame frame(2);
    const double kb = units::from_style("metal").boltzmann_constant();
    cpu::IdentityReplication ladder({200, 600, 1800, 5400, 16200});
    cpu::ReplicaSet band(frame, ladder);
    ATV::BigInt attempts = 0;
    ATV::BigInt accepts = 0;
    std::vector<int> assignment{0, 1, 2, 3, 4};
    std::vector<int> edges;
    const double boundary = exchange::exchange_probability(kb, 200, 600, 0, 0.03);
    for (double draw : {0.2, 0.5, boundary, 0.0})
    {
        band.frame(0).meta.get(kEnergy) = 0;
        band.frame(1).meta.get(kEnergy) = draw == 0 ? 100 : 0.03;
        exchange::exchange_round(
            band, kb, true,
            [&](int i) {
                edges.push_back(i);
                return i == 0 ? draw : 0.4;
            },
            attempts, accepts, assignment);
    }
    EXPECT_EQ(assignment, (std::vector<int>{1, 0, 2, 3, 4}));
    EXPECT_EQ(attempts, 8);
    EXPECT_EQ(accepts, 5);
    exchange::exchange_round(
        band, kb, false,
        [&](int i) {
            edges.push_back(i);
            return 0.99;
        },
        attempts, accepts, assignment);
    EXPECT_EQ(edges, (std::vector<int>{0, 2, 0, 2, 0, 2, 0, 2, 1, 3}));
    EXPECT_EQ(attempts, 10);
    EXPECT_EQ(accepts, 7);
    EXPECT_EQ(assignment, (std::vector<int>{1, 2, 0, 4, 3}));
    assignment = {1, 0};
    cpu::IdentityReplication pair({200, 600});
    cpu::ReplicaSet two(frame, pair);
    exchange::exchange_round(
        two, kb, false,
        [](int) {
            ADD_FAILURE();
            return 0.;
        },
        attempts, accepts, assignment);
    EXPECT_EQ(attempts, 10);
    EXPECT_EQ(assignment, (std::vector<int>{1, 0}));
}

TEST(RemdExchange, ExchangeRoundRejectsNonfiniteUnpairedEnergyBeforeDraws)
{
    cpu::Frame frame(2);
    cpu::IdentityReplication ladder({200, 600, 1800});
    cpu::ReplicaSet band(frame, ladder);
    band.frame(2).meta.get(kEnergy) = std::numeric_limits<double>::quiet_NaN();
    ATV::BigInt attempts = 0;
    ATV::BigInt accepts = 0;
    std::vector<int> assignment{0, 1, 2};
    EXPECT_THROW(exchange::exchange_round(
                     band, 1, true, [](int) { return 0.; }, attempts, accepts, assignment),
                 std::runtime_error);
    EXPECT_EQ(assignment, (std::vector<int>{0, 1, 2}));
    EXPECT_EQ(attempts, 0);
    EXPECT_EQ(accepts, 0);
}
