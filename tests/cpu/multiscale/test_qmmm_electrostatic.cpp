/// @file tests/cpu/multiscale/test_qmmm_electrostatic.cpp
/// @brief Unit tests of `cpu::QmmmElectrostatic`
///        (cpu/multiscale/qmmm_electrostatic.h): build with its engine slot.
///        Engine / mask validation is QmSubsystem's
///        (internal/test_qm_subsystem.cpp).

#ifdef ATV_HAS_HF

#include <utility>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/column.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/multiscale/nuclear_site_evaluator.h"
#include "atomiverse/cpu/multiscale/qm_mask.h"
#include "atomiverse/cpu/multiscale/qmmm_electrostatic.h"
#include "atomiverse/cpu/scf/methods.h"

using namespace ATV;

namespace
{

void insert_qm_mask(cpu::Frame& f)
{
    f.blocks.at("atoms").insert("qm",
                                cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
}

cpu::Frame make_embed_h2o()
{
    cpu::Frame f(5);
    f.span(kAtom_atomic_number)[0] = 8;
    f.span(kAtom_type)[0] = 8;
    f.span(kAtom_z)[0] = 0.1173;
    f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_type)[1] = 1;
    f.span(kAtom_y)[1] = 0.7572;
    f.span(kAtom_z)[1] = -0.4692;
    f.span(kAtom_atomic_number)[2] = 1;
    f.span(kAtom_type)[2] = 1;
    f.span(kAtom_y)[2] = -0.7572;
    f.span(kAtom_z)[2] = -0.4692;
    f.span(kAtom_type)[3] = 99; // MM site type
    f.span(kAtom_z)[3] = 3.0;
    f.span(kAtom_charge)[3] = 0.5;
    f.span(kAtom_type)[4] = 99; // MM site type
    f.span(kAtom_z)[4] = -3.0;
    f.span(kAtom_charge)[4] = -0.5;
    for (int i = 0; i < 5; ++i)
        f.span(kAtom_tag)[i] = i + 1;
    f.box = cpu::Box::cubic(20.0);
    insert_qm_mask(f);
    auto qm = f.span(cpu::kAtomQm);
    qm[0] = 1;
    qm[1] = 1;
    qm[2] = 1;
    qm[3] = 0;
    qm[4] = 0;
    return f;
}

} // namespace

// Build hands the engine to QmSubsystem with the embed cutoff and rank
// count of the component; both restricted engines are accepted.
TEST(QmmmElectrostatic, BuildAcceptsRhfAndRksEngines)
{
    auto f = make_embed_h2o();
    cpu::Context ctx;
    {
        cpu::QmmmElectrostatic qmmm{{}, 10.0, 20.0};
        cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
        qmmm.set_evaluator(std::move(rhf));
        EXPECT_NO_THROW(qmmm.build({ctx, f}));
    }
    {
        auto f2 = make_embed_h2o();
        cpu::QmmmElectrostatic qmmm{{}, 10.0, 20.0};
        cpu::scf::RKS rks{cpu::scf::BasisSet::STO3G, cpu::xc::XCType::PBE};
        qmmm.set_evaluator(std::move(rks));
        EXPECT_NO_THROW(qmmm.build({ctx, f2}));
    }
}

TEST(QmmmElectrostatic, BuildAcceptsBorrowedUnrestrictedEngines)
{
    cpu::Context ctx;
    cpu::scf::UHF uhf{cpu::scf::BasisSet::STO3G, 5, 4, 1};
    cpu::scf::UKS uks{cpu::scf::BasisSet::STO3G, 5, 4, cpu::xc::XCType::PBE, 1};
    auto check = [&](auto& engine) {
        auto frame = make_embed_h2o();
        cpu::QmmmElectrostatic term{{}, 5.0, 5.0};
        term.set_evaluator_ref(engine);
        EXPECT_NO_THROW(term.build({ctx, frame}));
    };
    check(uhf);
    check(uks);
}

TEST(QmmmElectrostatic, AsNeighborConsumerCoversBothCutoffs)
{
    EXPECT_EQ((cpu::QmmmElectrostatic{{}, 10.0, 20.0}.neighbor_cutoff()), 20.0);
    const cpu::QmmmElectrostatic qmmm{{}, 10.0, 8.0};
    ASSERT_NE(qmmm.as_neighbor_consumer(), nullptr);
    EXPECT_EQ(qmmm.neighbor_cutoff(), 10.0);
    EXPECT_EQ(qmmm.neighbor_list_mode(), cpu::NeighborListMode::Full);
}

TEST(QmmmElectrostatic, TrialInvariantRequiresAnInvariantEngineAndNoHistoryReset)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    cpu::QmmmElectrostatic coupling{{}, 6.0, 6.0};
    EXPECT_FALSE(coupling.trial_invariant());
    coupling.set_evaluator(cpu::NuclearSiteEvaluator{});
    EXPECT_FALSE(coupling.trial_invariant());
    coupling.set_evaluator_ref(rhf);
    EXPECT_TRUE(coupling.trial_invariant());
    coupling.set_reset_history_each_launch(true);
    EXPECT_FALSE(coupling.trial_invariant());
    coupling.set_reset_history_each_launch(false);
    rhf.set_predictor();
    EXPECT_FALSE(coupling.trial_invariant());
}

#endif // ATV_HAS_HF
