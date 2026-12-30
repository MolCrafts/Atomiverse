/// @file tests/cpu/semiempirical/test_gfn2.cpp
/// @brief GFN2 basis and launch validation before SCC.

#include <gtest/gtest.h>

#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(GFN2, BuildAcceptsHydrogenFluoride)
{
    GFN2 method;
    cpu::Context ctx;
    auto hf = qm::make_h2();
    hf.span(kAtom_atomic_number)[1] = 9;
    EXPECT_NO_THROW(method.build({ctx, hf}));
}

TEST(GFN2, BuildRejectsUnsupportedElement)
{
    GFN2 method;
    cpu::Context ctx;
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = 10;
    try
    {
        method.build({ctx, f});
        FAIL() << "expected throw for unsupported Z";
    }
    catch (const std::runtime_error& e)
    {
        const std::string msg(e.what());
        EXPECT_NE(msg.find("unsupported element Z=10"), std::string::npos);
        EXPECT_NE(msg.find("H/C/N/O/F"), std::string::npos);
    }
}

TEST(GFN2, LaunchRejectsChangedBasisBeforeScc)
{
    GFN2 method;
    cpu::Context ctx;
    auto water = qm::make_water();
    auto h2 = qm::make_h2();
    method.build({ctx, water});
    EXPECT_THROW(method.launch({ctx, h2, 0, 0}), std::logic_error);
}

TEST(GFN2, ConstructorRejectsChargedLattice) { EXPECT_THROW((GFN2{1, DftbBoundary::lattice}), std::invalid_argument); }

TEST(GFN2, BuildRejectsSlabForLattice)
{
    GFN2 method(0, DftbBoundary::lattice);
    auto frame = qm::make_water();
    frame.box = cpu::Box(Mat3::diagonal(6., 6., 6.), {true, true, false});
    cpu::Context context;
    cpu::PairList full;
    full.cutoff = 27.;
    context.md.full_pair_list = &full;
    EXPECT_THROW(method.build({context, frame}), std::invalid_argument);
}

TEST(GFN2, BuildRequiresNeighborProviderForLattice)
{
    GFN2 method(0, DftbBoundary::lattice);
    auto frame = qm::make_water();
    frame.box = cpu::Box::cubic(6.);
    cpu::Context context;
    EXPECT_THROW(method.build({context, frame}), std::invalid_argument);
}
