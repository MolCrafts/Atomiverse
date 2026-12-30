/// @file tests/cpu/multiscale/internal/test_qm_subsystem.cpp
/// @brief Unit tests of `cpu::multiscale::internal::QmSubsystem`
///        (cpu/multiscale/internal/qm_subsystem.h): mask / link / engine
///        validation in build(), the private frame, and the launch contract
///        (context forwarding, failure without scatter).
///
/// The lifecycle tests use a probe engine and need no electronic solve; the
/// validation tests build an RHF engine (ATV_HAS_HF).

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/frame/column.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/multiscale/internal/qm_subsystem.h"
#include "atomiverse/cpu/multiscale/qm_mask.h"
#include "cpu/neighbor/periodic_neighbor_fixture.h"
#ifdef ATV_HAS_HF
#include "atomiverse/cpu/scf/methods.h"
#ifdef ATV_HAS_SEMIEMPIRICAL
#include "atomiverse/cpu/semiempirical/am1.h"
#endif
#endif

using namespace ATV;
using ATV::cpu::multiscale::internal::QmSubsystem;

namespace
{

void insert_qm_mask(cpu::Frame& f)
{
    f.blocks.at("atoms").insert("qm",
                                cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
}

/// One QM oxygen (tag 11) and one MM site (tag 22); no electronic solve.
cpu::Frame make_probe_frame()
{
    cpu::Frame frame(2);
    insert_qm_mask(frame);
    frame.span(cpu::kAtomQm)[0] = 1;
    frame.span(cpu::kAtomQm)[1] = 0;
    frame.span(kAtom_atomic_number)[0] = 8; // the QM atom's species
    frame.span(kAtom_tag)[0] = 11;
    frame.span(kAtom_tag)[1] = 22;
    frame.span(kAtom_x)[0] = 1.25;
    frame.span(kAtom_y)[0] = -0.5;
    frame.span(kAtom_z)[0] = 0.75;
    frame.span(kAtom_x)[1] = 5;
    frame.box = cpu::Box::cubic(20);
    return frame;
}

struct ProbeEngine : cpu::QmEvaluator
{
    cpu::Context* prepared = nullptr;
    cpu::Context* evaluated = nullptr;
    bool fail_prepare = false;
    bool fail_evaluate = false;
    bool force = true, stress = true, initial = false, trial = false;
    int stage = -1;
    BigInt step = -1;
    int resets = 0;

    [[nodiscard]] std::string qm_evaluator_name() const override { return "context_probe"; }
    void prepare(const cpu::BuildContext& ctx) override
    {
        prepared = &ctx.runtime;
        EXPECT_EQ(ctx.frame.nlocal(), 1);
        EXPECT_EQ(ctx.frame.span(kAtom_atomic_number)[0], 8);
        EXPECT_DOUBLE_EQ(ctx.frame.span(kAtom_x)[0], 1.25);
        EXPECT_DOUBLE_EQ(ctx.frame.span(kAtom_y)[0], -0.5);
        EXPECT_DOUBLE_EQ(ctx.frame.span(kAtom_z)[0], 0.75);
        if (fail_prepare)
            throw std::runtime_error("probe prepare failure");
    }
    void evaluate(const cpu::LaunchContext& ctx) override
    {
        evaluated = &ctx.runtime;
        force = ctx.forces_requested;
        stress = ctx.stress_requested;
        initial = ctx.runtime.exec.initializing_forces;
        trial = ctx.runtime.exec.trial_evaluation;
        stage = ctx.stage;
        step = ctx.step;
        if (fail_evaluate)
            throw std::runtime_error("probe evaluation failure");
        ctx.frame.meta.get(kEnergy) = 2.0;
        if (force)
            ctx.frame.span(kAtom_fx)[0] = 3.0;
    }
    void reset_history() override { ++resets; }
};

#ifdef ATV_HAS_HF
cpu::Frame make_h2o_ar()
{
    cpu::Frame f(4);
    f.span(kAtom_atomic_number)[0] = 8;
    f.span(kAtom_z)[0] = 0.1173;
    f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_y)[1] = 0.7572;
    f.span(kAtom_z)[1] = -0.4692;
    f.span(kAtom_atomic_number)[2] = 1;
    f.span(kAtom_y)[2] = -0.7572;
    f.span(kAtom_z)[2] = -0.4692;
    f.span(kAtom_atomic_number)[3] = 2;
    f.span(kAtom_z)[3] = 3.0;
    f.span(kAtom_charge)[3] = 0.5;
    for (int i = 0; i < 4; ++i)
        f.span(kAtom_tag)[i] = i + 1;
    f.box = cpu::Box::cubic(20.0);
    insert_qm_mask(f);
    auto qm = f.span(cpu::kAtomQm);
    qm[0] = 1;
    qm[1] = 1;
    qm[2] = 1;
    qm[3] = 0;
    return f;
}
#endif

} // namespace

// ── launch contract (probe engine) ───────────────────────────────────

// The engine is prepared on the filled private frame with the parent
// context; a failed build leaves nothing that can launch.
TEST(QmSubsystem, BuildPreparesEngineOnPrivateFrameAndFailureBlocksLaunch)
{
    auto frame = make_probe_frame();
    cpu::Runtime runtime;
    auto& context = runtime.context();
    context.exec.runtime = &runtime;
    ProbeEngine engine;
    QmSubsystem sub;
    sub.set_evaluator_ref(engine);
    engine.fail_prepare = true;
    EXPECT_THROW(sub.build({context, frame}, 1, false), std::runtime_error);
    double energy = -1;
    EXPECT_THROW(sub.launch({context, frame, 4, 37}, energy), std::runtime_error);
    EXPECT_EQ(engine.evaluated, nullptr);
    engine.fail_prepare = false;
    EXPECT_NO_THROW(sub.build({context, frame}, 1, false));
    EXPECT_EQ(engine.prepared, &context);
    EXPECT_EQ(engine.prepared->exec.runtime, &runtime);
    EXPECT_NE(sub.private_frame(), &frame);
    EXPECT_NO_THROW(sub.launch({context, frame, 4, 37}, energy));
    EXPECT_DOUBLE_EQ(energy, 2);
}

// The launch context (stage, step, force/stress requests, execution flags,
// loop pointers) reaches the engine unchanged; history is reset only on
// ordinary (non-setup, non-trial) launches.
TEST(QmSubsystem, LaunchForwardsParentRequestsToEngine)
{
    auto frame = make_probe_frame();
    cpu::Context context;
    IterationStatus status;
    ConvergenceMetrics metrics;
    context.loop = {&status, &metrics};
    ProbeEngine engine;
    QmSubsystem sub;
    sub.set_evaluator_ref(engine);
    sub.set_reset_history_each_launch(true);
    sub.build({context, frame}, 1, false);
    double energy = 0;
    for (int mode = 0; mode < 3; ++mode)
    {
        context.exec.initializing_forces = mode == 0;
        context.exec.trial_evaluation = mode == 1;
        context.exec.forces_requested = false;
        context.exec.stress_requested = false;
        frame.span(kAtom_fx)[0] = 7;
        sub.launch({context, frame, 8, 91, true, true}, energy);
        EXPECT_EQ(engine.evaluated, &context);
        EXPECT_FALSE(engine.force);
        EXPECT_FALSE(engine.stress);
        EXPECT_EQ(engine.initial, mode == 0);
        EXPECT_EQ(engine.trial, mode == 1);
        EXPECT_EQ(engine.stage, 8);
        EXPECT_EQ(engine.step, 91);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 7);
        EXPECT_EQ(context.loop.status, &status);
        EXPECT_EQ(context.loop.metrics, &metrics);
        EXPECT_EQ(engine.resets, mode == 2 ? 1 : 0);
    }
    context.exec.forces_requested = true;
    context.exec.stress_requested = true;
    sub.launch({context, frame, 9, 92, false, false}, energy);
    EXPECT_FALSE(engine.force);
    EXPECT_FALSE(engine.stress);
}

// A failed evaluation scatters nothing into the parent frame and the next
// launch succeeds.
TEST(QmSubsystem, LaunchScattersNothingOnEngineFailureAndRetries)
{
    auto frame = make_probe_frame();
    cpu::Context context;
    context.exec.trial_evaluation = true;
    ProbeEngine engine;
    QmSubsystem sub;
    sub.set_evaluator_ref(engine);
    sub.build({context, frame}, 1, false);
    frame.meta.get(kEnergy) = 11;
    frame.span(kAtom_fx)[0] = 7;
    double energy = -1;
    engine.fail_evaluate = true;
    EXPECT_THROW(sub.launch({context, frame, 0, 0}, energy), std::runtime_error);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 11);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 7);
    EXPECT_DOUBLE_EQ(energy, -1);
    EXPECT_TRUE(context.exec.trial_evaluation);
    engine.fail_evaluate = false;
    sub.launch({context, frame, 0, 0}, energy);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 13);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 10);
}

// ── build validation (RHF engine) ────────────────────────────────────

#ifdef ATV_HAS_HF

TEST(QmSubsystem, BuildRejectsMissingMaskNamingColumn)
{
    cpu::Frame f(2);
    f.span(kAtom_atomic_number)[0] = 1;
    f.span(kAtom_atomic_number)[1] = 1;
    cpu::Context ctx;
    QmSubsystem sub;
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    sub.set_evaluator(std::move(rhf));
    EXPECT_THROW(
        {
            try
            {
                sub.build({ctx, f}, 1);
            }
            catch (const std::runtime_error& e)
            {
                EXPECT_NE(std::string(e.what()).find("atoms.qm"), std::string::npos);
                throw;
            }
        },
        std::runtime_error);
}

TEST(QmSubsystem, BuildRejectsAllZeroMask)
{
    auto f = make_h2o_ar();
    auto qm = f.span(cpu::kAtomQm);
    qm[0] = qm[1] = qm[2] = 0;
    cpu::Context ctx;
    QmSubsystem sub;
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    sub.set_evaluator(std::move(rhf));
    EXPECT_THROW(sub.build({ctx, f}, 1), std::runtime_error);
}

TEST(QmSubsystem, BuildRejectsNonzeroQmChargeForEmbedding)
{
    auto f = make_h2o_ar();
    f.span(kAtom_charge)[0] = 0.1;
    cpu::Context ctx;
    QmSubsystem sub;
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    sub.set_evaluator(std::move(rhf));
    EXPECT_THROW(sub.build({ctx, f}, 1), std::runtime_error);
}

#ifdef ATV_HAS_SEMIEMPIRICAL
TEST(QmSubsystem, BuildRejectsNonEmbeddingEvaluatorByName)
{
    auto f = make_h2o_ar();
    cpu::Context ctx;
    QmSubsystem sub;
    cpu::semiempirical::AM1 am1;
    sub.set_evaluator(std::move(am1));
    EXPECT_THROW(
        {
            try
            {
                sub.build({ctx, f}, 1);
            }
            catch (const std::runtime_error& e)
            {
                EXPECT_NE(std::string(e.what()).find("am1"), std::string::npos);
                throw;
            }
        },
        std::runtime_error);
}

#endif

TEST(QmSubsystem, BuildRejectsMoreThanOneRank)
{
    auto f = make_h2o_ar();
    cpu::Context ctx;
    QmSubsystem sub;
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    sub.set_evaluator(std::move(rhf));
    EXPECT_THROW(sub.build({ctx, f}, 2), std::runtime_error);
}

TEST(QmSubsystem, BuildAllocatesPrivateFrame)
{
    auto f = make_h2o_ar();
    cpu::Context ctx;
    QmSubsystem sub;
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    sub.set_evaluator(std::move(rhf));
    sub.set_embed_cutoff(20.0);
    sub.build({ctx, f}, 1);
    ASSERT_NE(sub.private_frame(), nullptr);
    EXPECT_GE(sub.private_frame()->nlocal(), 1);
}

// Covalent QM/MM cuts are derived from mask x bond topology. No bonds:
// zero links (LJ-style QM/MM is still valid).
TEST(QmSubsystem, BuildDerivesNoLinksWithoutBonds)
{
    cpu::Frame f(3);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_x)[1] = 0.74;
    f.span(kAtom_x)[2] = 5.0;
    f.span(kAtom_atomic_number)[0] = f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_type)[0] = f.span(kAtom_type)[1] = 1;
    f.span(kAtom_atomic_number)[2] = 18;
    f.span(kAtom_type)[2] = 18;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.span(kAtom_tag)[2] = 3;
    for (int i = 0; i < 3; ++i)
        f.span(kAtom_charge)[i] = 0;
    f.box = cpu::Box::cubic(20);
    f.meta.get(kEnergy) = 0;
    insert_qm_mask(f);
    f.span(cpu::kAtomQm)[0] = 1;
    f.span(cpu::kAtomQm)[1] = 1;
    f.span(cpu::kAtomQm)[2] = 0;

    cpu::Context ctx;
    QmSubsystem sub;
    sub.set_embed_cutoff(12.0);
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    sub.set_evaluator(std::move(rhf));
    sub.build({ctx, f}, 1);
    EXPECT_EQ(sub.last_n_links(), 0);
}

// A bond between a QM and an MM atom is one link cut.
TEST(QmSubsystem, BuildDerivesLinkFromQmMmBond)
{
    cpu::Frame f(3);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_x)[1] = 1.5;
    f.span(kAtom_x)[2] = 4.0;
    f.span(kAtom_atomic_number)[0] = 1;
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_atomic_number)[1] = 6;
    f.span(kAtom_type)[1] = 6;
    f.span(kAtom_atomic_number)[2] = 1;
    f.span(kAtom_type)[2] = 1;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.span(kAtom_tag)[2] = 3;
    f.span(kAtom_charge)[0] = f.span(kAtom_charge)[1] = f.span(kAtom_charge)[2] = 0;
    f.box = cpu::Box::cubic(20);
    f.meta.get(kEnergy) = 0;
    insert_qm_mask(f);
    auto qmcol = f.span(cpu::kAtomQm);
    qmcol[0] = 1; // H QM
    qmcol[1] = 0; // C MM
    qmcol[2] = 0;

    f.rebuild_tag_index(0, 3);
    f.add_bond(/*ti=*/1, /*tj=*/2, /*type=*/1); // QM H — MM C cross cut

    cpu::Context ctx;
    QmSubsystem sub;
    sub.set_embed_cutoff(12.0);
    sub.set_link_scale(0.709);
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    sub.set_evaluator(std::move(rhf));
    sub.build({ctx, f}, 1);
    EXPECT_EQ(sub.last_n_links(), 1);

    // A stale or released index must not hide the cut or be rewritten.
    auto& index = f.meta.get(cpu::kTagIndex);
    index.at(2) = 0;
    sub.build({ctx, f}, 1);
    EXPECT_EQ(sub.last_n_links(), 1);
    EXPECT_EQ(index.at(2), 0);
    f.release_tag_index();
    sub.build({ctx, f}, 1);
    EXPECT_EQ(sub.last_n_links(), 1);
    EXPECT_TRUE(index.empty());
}

// A bond with both ends QM is not a link.
TEST(QmSubsystem, BuildDerivesNoLinkFromQmQmBond)
{
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_x)[1] = 0.74;
    f.span(kAtom_atomic_number)[0] = f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_type)[0] = f.span(kAtom_type)[1] = 1;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.span(kAtom_charge)[0] = f.span(kAtom_charge)[1] = 0;
    f.box = cpu::Box::cubic(20);
    f.meta.get(kEnergy) = 0;
    insert_qm_mask(f);
    f.span(cpu::kAtomQm)[0] = 1;
    f.span(cpu::kAtomQm)[1] = 1;
    f.rebuild_tag_index(0, 2);
    f.add_bond(1, 2, 1);

    cpu::Context ctx;
    QmSubsystem sub;
    sub.set_embed_cutoff(12.0);
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    sub.set_evaluator(std::move(rhf));
    sub.build({ctx, f}, 1);
    EXPECT_EQ(sub.last_n_links(), 0);
}

#endif // ATV_HAS_HF

TEST(QmSubsystem, LaunchRejectsSameCountMaskSwapUntilRebuild)
{
    auto f = make_probe_frame();
    f.span(kAtom_atomic_number)[1] = 8;
    cpu::Context ctx;
    ProbeEngine probe;
    QmSubsystem sub;
    sub.set_evaluator_ref(probe);
    sub.build({ctx, f}, 1, false);
    std::swap(f.span(cpu::kAtomQm)[0], f.span(cpu::kAtomQm)[1]);
    double energy = 0;
    EXPECT_THROW(sub.launch({ctx, f, 0, 0}, energy), std::runtime_error);
    EXPECT_EQ(probe.evaluated, nullptr);
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        f.span(key)[1] = f.span(key)[0];
    sub.build({ctx, f}, 1, false);
    EXPECT_EQ(sub.qm_rows().front(), 1);
}

TEST(QmSubsystem, LaunchFollowsPreparedTagAfterReorder)
{
    auto f = make_probe_frame();
    cpu::Context ctx;
    ProbeEngine probe;
    QmSubsystem sub;
    sub.set_evaluator_ref(probe);
    sub.build({ctx, f}, 1, false);
    std::swap(f.span(cpu::kAtomQm)[0], f.span(cpu::kAtomQm)[1]);
    std::swap(f.span(kAtom_atomic_number)[0], f.span(kAtom_atomic_number)[1]);
    std::swap(f.span(kAtom_tag)[0], f.span(kAtom_tag)[1]);
    f.rebuild_tag_index(0, 2);
    double energy = 0;
    sub.launch({ctx, f, 0, 0}, energy);
    EXPECT_EQ(sub.qm_rows().front(), 1);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 3);
}

TEST(QmSubsystem, LaunchClearsBorrowedSitesAndIgnoresChargesInVacuum)
{
    struct EmbeddedProbe : ProbeEngine, cpu::EmbeddingEvaluator
    {
        std::vector<cpu::EmbeddingSite> sites{cpu::EmbeddingSite{}};
        cpu::EmbeddingEvaluator* as_embedding() override { return this; }
        std::vector<cpu::EmbeddingSite>& embedding_sites(std::size_t /*capacity*/) override { return sites; }
        void set_site_self_energy(bool /*enabled*/) override { ADD_FAILURE(); }
        [[nodiscard]] const std::vector<cpu::EmbeddingForce>& embedding_site_forces() const override
        {
            ADD_FAILURE();
            static const std::vector<cpu::EmbeddingForce> empty;
            return empty;
        }
    } engine;
    auto frame = make_probe_frame();
    frame.span(kAtom_charge)[1] = .5;
    cpu::Context context;
    QmSubsystem sub;
    sub.set_evaluator_ref(engine);
    sub.build({context, frame}, 1, false);
    double energy = 0;
    sub.launch({context, frame, 0, 0, true, false}, energy);
    EXPECT_TRUE(engine.sites.empty());
    EXPECT_EQ(frame.span(kAtom_fx)[1], 0);
}

TEST(QmSubsystem, LaunchSubtractsIntermediateRowsByTag)
{
    auto f = make_probe_frame();
    f.block("atoms").insert("qm_intermediate",
                            cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    auto mask = f.span(cpu::kAtomQmIntermediate);
    mask[0] = 1;
    mask[1] = 0;
    cpu::Context ctx;
    ProbeEngine probe;
    QmSubsystem sub(cpu::kAtomQmIntermediate, true);
    sub.set_evaluator_ref(probe);
    EXPECT_THROW(sub.build({ctx, f}, 1, true), std::invalid_argument);
    sub.build({ctx, f}, 1, false);
    std::swap(mask[0], mask[1]);
    std::swap(f.span(kAtom_atomic_number)[0], f.span(kAtom_atomic_number)[1]);
    std::swap(f.span(kAtom_tag)[0], f.span(kAtom_tag)[1]);
    f.rebuild_tag_index(0, 2);
    double raw = 0;
    sub.launch({ctx, f, 0, 0, true}, raw);
    EXPECT_DOUBLE_EQ(raw, 2);
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergyElectronic), -2);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], -3);
    std::swap(mask[0], mask[1]);
    EXPECT_THROW(sub.launch({ctx, f, 0, 1, true}, raw), std::runtime_error);
}

namespace
{

/// Records the sites it is given and returns their row number as the force.
struct SiteProbe : cpu::QmEvaluator, cpu::EmbeddingEvaluator
{
    std::vector<cpu::EmbeddingSite> sites;
    std::vector<cpu::EmbeddingForce> forces;
    std::vector<double> x;

    [[nodiscard]] std::string qm_evaluator_name() const override { return "site_probe"; }
    void prepare(const cpu::BuildContext& /*ctx*/) override {}
    void evaluate(const cpu::LaunchContext& ctx) override
    {
        x.assign(ctx.frame.span(kAtom_x).data(), ctx.frame.span(kAtom_x).data() + ctx.frame.nlocal());
        forces.assign(sites.size(), {});
        for (std::size_t s = 0; s < sites.size(); ++s)
            forces[s].fx = 1.0 + static_cast<double>(s);
    }
    cpu::EmbeddingEvaluator* as_embedding() override { return this; }
    std::vector<cpu::EmbeddingSite>& embedding_sites(std::size_t /*capacity*/) override { return sites; }
    void set_site_self_energy(bool /*enabled*/) override {}
    [[nodiscard]] const std::vector<cpu::EmbeddingForce>& embedding_site_forces() const override { return forces; }
};

/// A QM pair across the face x = 0 of a cell of edge 20 and four MM sites.
cpu::Frame make_embedded_frame()
{
    cpu::Frame f(6);
    insert_qm_mask(f);
    const double x[] = {0.5, -0.5, 4.5, 17.0, 5.6, -5.5};
    for (int i = 0; i < 6; ++i)
    {
        f.span(kAtom_x)[i] = x[i];
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_atomic_number)[i] = 8;
        f.span(kAtom_charge)[i] = i < 2 ? 0 : 0.1 * i;
        f.span(cpu::kAtomQm)[i] = i < 2 ? 1 : 0;
    }
    f.box = cpu::Box::cubic(20);
    return f;
}

} // namespace

/// The list wraps atom 2 to the other face. The engine still sees a whole
/// molecule, and each site within the cutoff next to it.
TEST(QmSubsystem, LaunchPlacesSitesNextToTheWholeMolecule)
{
    auto f = make_embedded_frame();
    cpu::Context plain;
    SiteProbe probe;
    QmSubsystem sub;
    sub.set_embed_cutoff(5.0);
    sub.set_evaluator_ref(probe);
    sub.build({plain, f}, 1);
    ATV::test::ListedFrame fixture(f, 5.0);
    ASSERT_NEAR(f.span(kAtom_x)[1], 19.5, 1e-12);
    double energy = 0;
    sub.launch({fixture.context, f, 0, 0}, energy);

    ASSERT_EQ(probe.x.size(), 2u);
    EXPECT_NEAR(probe.x[0], 0.5, 1e-12);
    EXPECT_NEAR(probe.x[1], -0.5, 1e-12);
    // Site 5 lies 5.1 from the closest QM atom, site 6 exactly at the cutoff.
    const double x[] = {4.5, -3.0, -5.5};
    const int row[] = {2, 3, 5};
    ASSERT_EQ(probe.sites.size(), 3u);
    for (int s = 0; s < 3; ++s)
    {
        EXPECT_NEAR(probe.sites[s].x, x[s], 1e-12);
        EXPECT_NEAR(probe.sites[s].q, 0.1 * row[s], 1e-12);
        EXPECT_NEAR(f.span(kAtom_fx)[row[s]], 1.0 + s, 1e-12);
    }
    EXPECT_EQ(f.span(kAtom_fx)[4], 0);
    EXPECT_NEAR(f.span(kAtom_x)[1], 19.5, 1e-12);
}

TEST(QmSubsystem, LaunchPlacesEachSiteOnceBesideItsImagedHost)
{
    auto f = make_embedded_frame();
    // Already wrapped, without any record of earlier crossings.
    const double wrapped[] = {0.5, 19.5, 4.5, 17.0, 10.25, 14.5};
    for (int i = 0; i < 6; ++i)
        f.span(kAtom_x)[i] = wrapped[i];

    cpu::Context plain;
    SiteProbe probe;
    QmSubsystem sub;
    sub.set_image_molecule(true);
    sub.set_embed_cutoff(9.9);
    sub.set_evaluator_ref(probe);
    sub.build({plain, f}, 1);
    ATV::test::ListedFrame fixture(f, 9.9);
    double energy = 0;
    sub.launch({fixture.context, f, 0, 0}, energy);

    ASSERT_EQ(probe.x.size(), 2u);
    EXPECT_NEAR(probe.x[0], 0.5, 1e-12);
    EXPECT_NEAR(probe.x[1], -0.5, 1e-12);
    // Both atoms see all sites. At 10.25 the first would choose +10.25,
    // but the second is closer (9.25 instead of 9.75) and selects -9.75.
    const double expected[] = {4.5, -3.0, -9.75, -5.5};
    ASSERT_EQ(probe.sites.size(), 4u);
    for (int s = 0; s < 4; ++s)
    {
        EXPECT_NEAR(probe.sites[s].x, expected[s], 1e-12);
        EXPECT_NEAR(probe.sites[s].q, 0.1 * (s + 2), 1e-12);
        EXPECT_NEAR(f.span(kAtom_fx)[s + 2], 1.0 + s, 1e-12);
    }
    for (int i = 0; i < 6; ++i)
        EXPECT_NEAR(f.span(kAtom_x)[i], wrapped[i], 1e-12);
}

TEST(QmSubsystem, LaunchRejectsEmbeddingWithoutList)
{
    auto f = make_embedded_frame();
    cpu::Context ctx;
    SiteProbe probe;
    QmSubsystem sub;
    sub.set_evaluator_ref(probe);
    sub.build({ctx, f}, 1);
    double energy = 0;
    EXPECT_THROW(sub.launch({ctx, f, 0, 0}, energy), std::runtime_error);
}

TEST(QmSubsystem, BuildRejectsMaskThatDoesNotFollowItsAtoms)
{
    cpu::Frame f(2);
    f.span(kAtom_atomic_number)[0] = 1;
    f.block("atoms").insert("qm", cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    f.span(cpu::kAtomQm)[0] = 1;
    cpu::Context ctx;
    SiteProbe probe;
    QmSubsystem sub;
    sub.set_evaluator_ref(probe);
    EXPECT_THROW(sub.build({ctx, f}, 1), std::invalid_argument);
}
