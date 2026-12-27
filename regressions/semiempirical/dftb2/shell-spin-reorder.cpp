/// @brief Internal consistency check for a mounted DFTB2 after atom reordering.
/// Replay separately with the unit target's include paths and GoogleTest main.
/// The external molecular spin reference is in shell-spin.json.
#include <gtest/gtest.h>

#include "atomiverse/core/plan.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_spin_constants.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;
namespace qm = atv_test::semiempirical;

TEST(DFTB2, LaunchTracksSpinBasisAfterRowReorder) {
    for (bool resolved : {false, true}) {
        SCOPED_TRACE(resolved);
        auto frame = qm::make_water();
        Plan<cpu::Component> outer;
        cpu::Runtime runtime;
        runtime.init();
        runtime.load(outer);
        runtime.set_frame(frame);
        runtime.build_components();
        DFTB2 mounted{DftbSkSet::MioSketch, 1, 2};
        DFTB2 fresh{DftbSkSet::MioSketch, 1, 2};
        for (auto* method : {&mounted, &fresh}) {
            method->boundary = DftbBoundary::cluster;
            method->spin_w_ha = basis_data::kDftbSpinConstantsPbeHa;
            method->shell_resolved_spin = resolved;
            method->scc_tol = 1e-10;
        }
        mounted.build_on(runtime);
        const auto capacity = mounted.last_mulliken_spin().capacity();
        if (resolved)
            ASSERT_GE(capacity, 3u);
        const TagInt order[] = {2, 3, 1};
        ASSERT_TRUE(frame.restore_import_order(order, 3));
        mounted.launch({runtime.context(), frame, 0, 0, false, false});
        fresh.run(frame);
        EXPECT_NEAR(mounted.last_energy(), fresh.last_energy(), 1e-10);
        EXPECT_EQ(mounted.last_mulliken_spin(), fresh.last_mulliken_spin());
        if (resolved) {
            mounted.launch({runtime.context(), frame, 1, 0, false, false});
            EXPECT_EQ(mounted.last_mulliken_spin().capacity(), capacity);
            EXPECT_EQ(mounted.last_mulliken_spin(), fresh.last_mulliken_spin());
        }
        mounted.destroy_on(runtime);
        runtime.destroy_components();
    }
}
