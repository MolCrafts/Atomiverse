#include <gtest/gtest.h>
#include <memory>

#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/scf/orbital_info_observer.h"

#include "support/log_capture.h"

namespace ATV::cpu::scf
{

TEST(OrbitalInfoObserver, LaunchPrintsTheTableOnTheReportLogger)
{
    auto det =
        std::make_shared<SlaterDeterminant>(RealMatrix{{1., 0.}, {0., 1.}}, RealVector{-1., 1.}, RealVector{1., 0.}, 1);
    OrbitalInfoObserver observer{{det, {}, std::make_shared<bool>(true), {}}, "", true};
    Context context;
    Frame frame(0);
    atv_test::LogCapture log{&report_logger};
    observer.build({context, frame});
    observer.launch({context, frame, 0, 4294967297LL});
    EXPECT_EQ(log.text(), "  step      HOMO[eV]      LUMO[eV]       gap[eV]      IP_K[eV]\n"
                          "4294967297    -27.211386     27.211386     54.422772     27.211386\n");
}

} // namespace ATV::cpu::scf
