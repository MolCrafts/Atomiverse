#include <gtest/gtest.h>
#include <memory>

#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/scf/orbital_info_observer.h"

namespace ATV::cpu::scf {

TEST(OrbitalInfoObserver, LaunchPrintsFullStepOnStdout) {
    auto det = std::make_shared<SlaterDeterminant>(
        RealMatrix{{1., 0.}, {0., 1.}}, RealVector{-1., 1.}, RealVector{1., 0.},
        1);
    OrbitalInfoObserver observer{
        {det, {}, std::make_shared<bool>(true), {}}, "", true};
    Context context;
    Frame frame(0);
    testing::internal::CaptureStdout();
    observer.launch({context, frame, 0, 4294967297LL});
    EXPECT_TRUE(
        testing::internal::GetCapturedStdout().starts_with("4294967297  "));
}

} // namespace ATV::cpu::scf
