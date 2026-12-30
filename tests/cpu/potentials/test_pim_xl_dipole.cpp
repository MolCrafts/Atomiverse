/// @file tests/cpu/potentials/test_pim_xl_dipole.cpp
/// @brief Unit tests of `cpu::PimXlDipole` (cpu/potentials/pim_xl_dipole.h):
///        iEL/SCF extended-Lagrangian dipoles. The `PimInducedDipole` initial-dipole
///        primitive is tested in test_pim_induced_dipole.cpp.
#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/induced_dipole.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/pim_induced_dipole.h"
#include "atomiverse/cpu/potentials/pim_xl_dipole.h"

using namespace ATV;

namespace
{

/// Two-site ± toy of the pim-induced-dipole-bulk regression: q=+1 α=1.0 at
/// the origin, q=−1 α=1.5 at (r,0,0), L=50 (min-image ≡ free space).
cpu::Frame ion_pair(double r)
{
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_y)[0] = 0;
    f.span(kAtom_z)[0] = 0;
    f.span(kAtom_x)[1] = r;
    f.span(kAtom_y)[1] = 0;
    f.span(kAtom_z)[1] = 0;
    f.span(kAtom_charge)[0] = 1.0;
    f.span(kAtom_charge)[1] = -1.0;
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_type)[1] = 2;
    f.span(kAtom_mass)[0] = f.span(kAtom_mass)[1] = 1.0;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.span(kAtom_fx)[0] = f.span(kAtom_fy)[0] = f.span(kAtom_fz)[0] = 0;
    f.span(kAtom_fx)[1] = f.span(kAtom_fy)[1] = f.span(kAtom_fz)[1] = 0;
    f.box = cpu::Box::cubic(50.0);
    f.meta.get(kEnergy) = 0;
    return f;
}

void zero_forces(cpu::Frame& f)
{
    for (int i = 0; i < f.nlocal(); ++i)
    {
        f.span(kAtom_fx)[i] = 0;
        f.span(kAtom_fy)[i] = 0;
        f.span(kAtom_fz)[i] = 0;
    }
    f.meta.get(kEnergy) = 0;
}

/// Full list of `n` atoms that are all within the cutoff.
cpu::PairList complete_list(int n)
{
    cpu::PairList list;
    list.inum = list.n_rows = n;
    list.total_pairs = n * (n - 1);
    list.cutoff = 20;
    for (int i = 0; i < n; ++i)
    {
        list.ilist.push_back(i);
        list.numneigh.push_back(n - 1);
        list.firstneigh.push_back(i * (n - 1));
        for (int j = 0; j < n; ++j)
        {
            if (j != i)
                list.neighbors.push_back(j);
        }
    }
    return list;
}

const std::vector<double> kAlpha{0.0, 1.0, 1.5};

cpu::PimXlDipole tight_xl()
{
    cpu::PimXlDipole xl(20.0, kAlpha);
    xl.solver().set_convergence(1e-12);
    xl.solver().set_max_iter(200);
    return xl;
}

} // namespace

TEST(PimXlDipole, ConstructorRejectsBadXlOrder)
{
    EXPECT_THROW(cpu::PimXlDipole(20.0, kAlpha, /*xl_order=*/2), std::invalid_argument);
    EXPECT_THROW(cpu::PimXlDipole(20.0, kAlpha, /*xl_order=*/10), std::invalid_argument);
}

TEST(PimXlDipole, ConstructorRejectsBadPimParameters)
{
    EXPECT_THROW(cpu::PimXlDipole(-1.0, kAlpha), std::invalid_argument);
    EXPECT_THROW(cpu::PimXlDipole(20.0, {0.0, -1.0}), std::invalid_argument);
}

TEST(PimXlDipole, AsNeighborConsumerIsTheOwnedSolver)
{
    const cpu::PimXlDipole xl(20.0, kAlpha);
    EXPECT_EQ(xl.as_neighbor_consumer(), xl.solver().as_neighbor_consumer());
}

TEST(PimXlDipole, NameIsPimXlDipole)
{
    cpu::PimXlDipole xl(20.0, kAlpha, /*xl_order=*/7);
    EXPECT_EQ(xl.name(), "pim_xl_dipole");
}

TEST(PimXlDipole, PropagatorHasConstructedOrder)
{
    cpu::PimXlDipole xl(20.0, kAlpha, /*xl_order=*/7);
    EXPECT_EQ(xl.propagator().order(), 7);
    EXPECT_DOUBLE_EQ(xl.propagator().kappa(), cpu::electronic::XlBomd(7).kappa());
}

TEST(PimXlDipole, LaunchColdMatchesPimInducedDipole)
{
    auto fa = ion_pair(3.0);
    auto fb = ion_pair(3.0);
    cpu::Context ctx;
    const auto pairs = complete_list(2);
    ctx.md.full_pair_list = &pairs;

    cpu::PimInducedDipole pim(20.0, kAlpha);
    pim.set_convergence(1e-12);
    pim.set_max_iter(200);
    pim.build({ctx, fa});
    pim.launch({ctx, fa, 0, 0});

    cpu::PimXlDipole xl = tight_xl();
    xl.build({ctx, fb});
    xl.launch({ctx, fb, 0, 0});

    EXPECT_FALSE(xl.last_warm());
    EXPECT_TRUE(xl.last_pol_converged());
    EXPECT_DOUBLE_EQ(xl.last_pol_energy(), pim.last_pol_energy());
    EXPECT_EQ(xl.last_pol_iters(), pim.last_pol_iters());
    ASSERT_EQ(xl.last_mu().size(), pim.last_mu().size());
    for (std::size_t k = 0; k < pim.last_mu().size(); ++k)
        EXPECT_DOUBLE_EQ(xl.last_mu()[k], pim.last_mu()[k]);
    for (int i = 0; i < 2; ++i)
    {
        EXPECT_DOUBLE_EQ(fb.span(kAtom_fx)[i], fa.span(kAtom_fx)[i]);
        EXPECT_DOUBLE_EQ(fb.span(kAtom_fy)[i], fa.span(kAtom_fy)[i]);
        EXPECT_DOUBLE_EQ(fb.span(kAtom_fz)[i], fa.span(kAtom_fz)[i]);
    }
}

TEST(PimXlDipole, LaunchWarmStartConvergesFasterAtFixedGeometry)
{
    auto f = ion_pair(3.0);
    cpu::Context ctx;
    const auto pairs = complete_list(2);
    ctx.md.full_pair_list = &pairs;
    cpu::PimXlDipole xl = tight_xl();
    xl.build({ctx, f});

    xl.launch({ctx, f, 0, 0});
    const int cold_iters = xl.last_pol_iters();
    const double e_cold = xl.last_pol_energy();
    EXPECT_FALSE(xl.last_warm());

    zero_forces(f);
    xl.launch({ctx, f, 0, 1});
    EXPECT_TRUE(xl.last_warm());
    EXPECT_LT(xl.last_pol_iters(), cold_iters);
    EXPECT_LE(xl.last_pol_iters(), 2);
    // Stationary geometry: the auxiliary fixed point IS the SCC solution.
    EXPECT_NEAR(xl.last_pol_energy(), e_cold, 1e-12);
    EXPECT_LT(xl.last_aux_error(), 1e-10);
}

TEST(PimXlDipole, LaunchColdRestartsOnAtomCountChange)
{
    auto f2 = ion_pair(3.0);
    cpu::Context ctx;
    const auto pairs = complete_list(2);
    ctx.md.full_pair_list = &pairs;
    cpu::PimXlDipole xl = tight_xl();
    xl.build({ctx, f2});
    xl.launch({ctx, f2, 0, 0});
    zero_forces(f2);
    xl.launch({ctx, f2, 0, 1});
    EXPECT_TRUE(xl.last_warm());

    // Change the population without rebuilding the solver or losing its output columns.
    auto g = f2.clone_structure(3); // the 2-site pair plus one more cation
    const double gx[3] = {0.0, 3.0, 6.0};
    const double gq[3] = {1.0, -1.0, 1.0};
    const int gt[3] = {1, 2, 1};
    for (int i = 0; i < 3; ++i)
    {
        g.span(kAtom_x)[i] = gx[i];
        g.span(kAtom_y)[i] = 0;
        g.span(kAtom_z)[i] = 0;
        g.span(kAtom_charge)[i] = gq[i];
        g.span(kAtom_type)[i] = gt[i];
        g.span(kAtom_mass)[i] = 1.0;
        g.span(kAtom_tag)[i] = i + 1;
        g.span(kAtom_fx)[i] = g.span(kAtom_fy)[i] = g.span(kAtom_fz)[i] = 0;
    }
    g.box = cpu::Box::cubic(50.0);
    g.meta.get(kEnergy) = 0;

    const auto more = complete_list(3);
    ctx.md.full_pair_list = &more;
    xl.launch({ctx, g, 0, 2}); // must not throw; cold restart
    EXPECT_FALSE(xl.last_warm());
    ASSERT_EQ(xl.last_mu().size(), 9u);
    // The central anion sees equal and opposite cation fields.
    for (const auto& key : cpu::kAtomInducedDipole)
        EXPECT_NEAR(g.span(key)[1], 0., 1e-12);
}

/// The neighbor list sorts the rows of a run in space; the dipoles stay with their atoms.
TEST(PimXlDipole, LaunchKeepsAuxHistoryAcrossRowSort)
{
    auto f = ion_pair(3.0);
    cpu::Context ctx;
    const auto pairs = complete_list(2);
    ctx.md.full_pair_list = &pairs;
    cpu::PimXlDipole xl = tight_xl();
    xl.build({ctx, f});
    xl.launch({ctx, f, 0, 0});

    auto sorted = f;
    zero_forces(sorted);
    const auto source = f;
    for (const auto key : {kAtom_x, kAtom_charge})
    {
        sorted.span(key)[0] = source.span(key)[1];
        sorted.span(key)[1] = source.span(key)[0];
    }
    sorted.span(kAtom_type)[0] = 2;
    sorted.span(kAtom_type)[1] = 1;
    sorted.span(kAtom_tag)[0] = 2;
    sorted.span(kAtom_tag)[1] = 1;
    xl.launch({ctx, sorted, 0, 1});
    EXPECT_TRUE(xl.last_warm());
    EXPECT_LT(xl.last_aux_error(), 1e-10);
}

TEST(PimXlDipole, ResetDropsAuxHistory)
{
    auto f = ion_pair(3.0);
    cpu::Context ctx;
    const auto pairs = complete_list(2);
    ctx.md.full_pair_list = &pairs;
    cpu::PimXlDipole xl = tight_xl();
    xl.build({ctx, f});
    xl.launch({ctx, f, 0, 0});
    zero_forces(f);
    xl.launch({ctx, f, 0, 1});
    EXPECT_TRUE(xl.last_warm());

    xl.reset();
    EXPECT_FALSE(xl.propagator().ready());
    zero_forces(f);
    xl.launch({ctx, f, 0, 2});
    EXPECT_FALSE(xl.last_warm());
    EXPECT_TRUE(xl.last_pol_converged());
}

TEST(PimXlDipole, LaunchDuringForceInitializationPreservesAuxHistory)
{
    auto frame = ion_pair(3.0);
    cpu::Context context;
    const auto pairs = complete_list(2);
    context.md.full_pair_list = &pairs;
    cpu::PimXlDipole xl = tight_xl();
    xl.build({context, frame});
    context.exec.initializing_forces = true;
    xl.launch({context, frame, 0, 0});
    EXPECT_TRUE(xl.last_pol_converged());
    EXPECT_FALSE(xl.propagator().ready());
    context.exec.initializing_forces = false;
    zero_forces(frame);
    xl.launch({context, frame, 0, 0});
    ASSERT_TRUE(xl.propagator().ready());
    const auto before = xl.propagator().aux();
    context.exec.initializing_forces = true;
    frame.span(kAtom_x)[1] = 3.2;
    zero_forces(frame);
    xl.launch({context, frame, 0, 0});
    EXPECT_FALSE(xl.last_warm());
    for (std::size_t i = 0; i < before.size(); ++i)
        EXPECT_DOUBLE_EQ(xl.propagator().aux().data()[i], before.data()[i]);
    context.exec.initializing_forces = false;
    zero_forces(frame);
    xl.launch({context, frame, 0, 1});
    EXPECT_TRUE(xl.last_warm());
    EXPECT_NE(xl.propagator().aux()(0, 0), before(0, 0));
}

TEST(PimXlDipole, LaunchDuringTrialEvaluationPreservesAuxHistory)
{
    auto frame = ion_pair(3.0);
    cpu::Context context;
    const auto pairs = complete_list(2);
    context.md.full_pair_list = &pairs;
    cpu::PimXlDipole xl = tight_xl();
    xl.build({context, frame});
    context.exec.trial_evaluation = true;
    xl.launch({context, frame, 0, 0});
    EXPECT_TRUE(xl.last_pol_converged());
    EXPECT_FALSE(xl.propagator().ready());
    context.exec.trial_evaluation = false;
    zero_forces(frame);
    xl.launch({context, frame, 0, 0});
    ASSERT_TRUE(xl.propagator().ready());
    const auto before = xl.propagator().aux();
    context.exec.trial_evaluation = true;
    frame.span(kAtom_x)[1] = 3.2;
    zero_forces(frame);
    xl.launch({context, frame, 0, 0});
    EXPECT_FALSE(xl.last_warm());
    for (std::size_t i = 0; i < before.size(); ++i)
        EXPECT_DOUBLE_EQ(xl.propagator().aux().data()[i], before.data()[i]);
    context.exec.trial_evaluation = false;
    zero_forces(frame);
    xl.launch({context, frame, 0, 1});
    EXPECT_TRUE(xl.last_warm());
    EXPECT_NE(xl.propagator().aux()(0, 0), before(0, 0));
}
