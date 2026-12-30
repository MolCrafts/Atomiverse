#include "atomiverse/cpu/scf/counterpoise.h"
#include <gtest/gtest.h>

namespace ATV::cpu
{
namespace
{
struct Probe
{
    int net_charge = 0;
    std::vector<int> ghost_rows{7};
    std::vector<std::vector<int>> ghosts;
    std::vector<int> charges;
    int fail = 0;
    bool nonfinite = false;
    bool history = true;
    [[nodiscard]] int charge() const { return net_charge; }
    [[nodiscard]] const std::vector<int>& ghost_atoms() const { return ghost_rows; }
    void set_counterpoise_leg(int charge_value, std::vector<int> rows)
    {
        net_charge = charge_value;
        ghost_rows = std::move(rows);
        history = false;
    }
    void calc_energy(const Frame& f)
    {
        EXPECT_FALSE(history);
        history = true;
        charges.push_back(net_charge);
        ghosts.push_back(ghost_rows);
        EXPECT_EQ(f.nlocal(), iterations() == 2 || iterations() == 3 ? 2 : 4);
        if (iterations() == -fail)
            throw std::runtime_error("probe");
    }
    [[nodiscard]] int iterations() const { return static_cast<int>(ghosts.size()); }
    [[nodiscard]] bool converged() const { return iterations() != fail; }
    [[nodiscard]] double energy() const
    {
        constexpr double e[]{-12, -5, -4, -6, -4.5};
        return nonfinite ? std::numeric_limits<double>::quiet_NaN() : e[iterations() - 1];
    }
};

struct Counterpoise : testing::Test
{
    Frame frame{4};
    Probe method;
    scf::Counterpoise cp;
    void SetUp() override
    {
        frame.block("atoms").insert(kAtomGroupMask.key,
                                    ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
        for (int i = 0; i < 4; ++i)
        {
            frame.span(kAtomGroupMask)[i] = 1 + i % 2;
            frame.span(kAtom_atomic_number)[i] = 1;
        }
    }
};
TEST_F(Counterpoise, RunUsesComplementaryGhostsAndRestoresCaller)
{
    const auto r = cp.run(frame, method);
    EXPECT_EQ(method.ghosts, (std::vector<std::vector<int>>{{}, {}, {}, {1, 3}, {0, 2}}));
    EXPECT_FALSE(method.history);
    EXPECT_EQ(method.ghost_atoms(), std::vector<int>{7});
    EXPECT_DOUBLE_EQ(r.e_int_raw, -3);
    EXPECT_DOUBLE_EQ(r.e_int_cp, -1.5);
    EXPECT_DOUBLE_EQ(r.bsse, -1.5);
    EXPECT_EQ(r.iterations, (std::array<int, 5>{1, 2, 3, 4, 5}));
}
TEST_F(Counterpoise, RunUsesFragmentChargeWithAndWithoutGhosts)
{
    frame.span(kAtom_atomic_number)[0] = 2;
    method.net_charge = -1;
    cp.run(frame, method, {1, -2});
    EXPECT_EQ(method.charges, (std::vector<int>{-1, 1, -2, 1, -2}));
    EXPECT_EQ(method.ghosts, (std::vector<std::vector<int>>{{}, {}, {}, {1, 3}, {0, 2}}));
    EXPECT_EQ(method.charge(), -1);
    EXPECT_EQ(method.ghost_atoms(), std::vector<int>{7});
    EXPECT_FALSE(method.history);
}
TEST_F(Counterpoise, RunRestoresOnThrowOrNonconvergence)
{
    frame.span(kAtom_atomic_number)[0] = 2;
    method.net_charge = -1;
    for (int fail : {-1, -2, -3, -4, -5, 1, 2, 3, 4, 5})
    {
        method.fail = fail;
        method.ghosts.clear();
        EXPECT_THROW(cp.run(frame, method, {1, -2}), std::runtime_error);
        EXPECT_EQ(method.charge(), -1);
        EXPECT_EQ(method.iterations(), std::abs(fail));
        EXPECT_FALSE(method.history);
        EXPECT_EQ(method.ghost_atoms(), std::vector<int>{7});
    }
}
TEST_F(Counterpoise, RunRejectsNonfiniteEnergy)
{
    method.nonfinite = true;
    EXPECT_THROW(cp.run(frame, method), std::runtime_error);
    EXPECT_EQ(method.iterations(), 1);
    EXPECT_EQ(method.ghost_atoms(), std::vector<int>{7});
}
TEST_F(Counterpoise, RunRejectsInvalidFragmentStateBeforeScf)
{
    EXPECT_THROW(cp.run(frame, method, {0, 1}), std::invalid_argument);
    EXPECT_THROW(cp.run(frame, method, {}, {1, 3}), std::invalid_argument);
    EXPECT_THROW(cp.run(frame, method, {1, -1}), std::invalid_argument);
    EXPECT_THROW(cp.run(frame, method, {2, -2}), std::invalid_argument);
    constexpr int low = std::numeric_limits<int>::min();
    EXPECT_THROW(cp.run(frame, method, {low, low}), std::invalid_argument);
    method.net_charge = low;
    EXPECT_THROW(cp.run(frame, method, {low, 0}), std::invalid_argument);
    EXPECT_THROW(cp.run(frame, method, {low / 2, low / 2}), std::invalid_argument);
    EXPECT_TRUE(method.charges.empty());
    EXPECT_EQ(method.charge(), low);
    EXPECT_EQ(method.ghost_atoms(), std::vector<int>{7});
    EXPECT_TRUE(method.history);
}
TEST_F(Counterpoise, RunRejectsInvalidPartitionBeforeScf)
{
    EXPECT_THROW(cp.run(Frame(4), method), std::invalid_argument);
    auto mask = frame.span(kAtomGroupMask);
    for (int bad : {0, 3, 4, 5, 6, -2})
    {
        mask[0] = bad;
        EXPECT_THROW(cp.run(frame, method), std::invalid_argument);
    }
    mask[0] = 1;
    for (int bad : {0, 119, 2})
    {
        frame.span(kAtom_atomic_number)[0] = bad;
        EXPECT_THROW(cp.run(frame, method), std::invalid_argument);
    }
    frame.span(kAtom_atomic_number)[0] = 1;
    for (int i = 0; i < 4; ++i)
        mask[i] = 1;
    EXPECT_THROW(cp.run(frame, method), std::invalid_argument);
    EXPECT_TRUE(method.ghosts.empty());
}
} // namespace
} // namespace ATV::cpu
