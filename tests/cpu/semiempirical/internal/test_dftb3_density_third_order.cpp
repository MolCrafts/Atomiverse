/// @file tests/cpu/semiempirical/internal/test_dftb3_density_third_order.cpp
/// @brief Diagonal and full third-order contributions to the 3ob density.

#include <gtest/gtest.h>

#include "cpu/semiempirical/internal/dftb3_density_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;
using namespace atv_test::semiempirical::dftb3;

// DFTB+ 26.1, results.tag, asymmetric water dimer below in Å, 3ob-3-1,
// 0 K, SCCTolerance 1e-10 e, Damping 4, HubbardDerivs H -0.1857, O -0.1575 Ha.
// ThirdOrder=Yes with ThirdOrderFull=No, then the reverse. Periodic at Gamma.
// The slope of mermin_energy under a common scale on HubbardDerivs is E3 by
// stationarity. Central differences at 1 +/- 0.0001 and half that step agree
// within 1e-8 eV. Allow 1e-5 eV, 1e-5 e and 1e-4 eV/Å for the
// charge update, printed precision, unit conversion and SK derivatives.
TEST(Dftb3Density, PopulationsDistinguishDiagonalAndFullThirdOrder)
{
    cpu::Frame frame(6);
    units::annotate(frame, "electronic");
    constexpr double xyz[][3] = {{0, 0, 0},         {.98, .02, -.03}, {-.26, .96, .12},
                                 {2.85, .08, -.06}, {3.16, .82, .48}, {3.20, -.72, .32}};
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        frame.span(kAtom_atomic_number)[i] = i % 3 == 0 ? 8 : 1;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    const auto check = [&](DftbBoundary boundary, DftbThirdOrder order, double cubic, const DensityResult& pin) {
        SCOPED_TRACE(cubic);
        update_density(frame, electronic::KPointList{{{0, 0, 0}}, {1}}, pin, true, nullptr, nullptr, boundary, 0, order,
                       cubic);
        pin.expect_energy_and_charges(frame);
        pin.expect_forces(frame);
    };
    check(DftbBoundary::cluster, DftbThirdOrder::diagonal, -.45611273649,
          {-221.85274400838,
           {-.785177248467, .397711310380, .365599979313, -.749986157178, .382099996368, .389752119584},
           {{.229469299, 2.280473831, .366630926},
            {-.482632066, -.352503245, -.151370758},
            {.230645124, -1.963345021, -.274485176},
            {.161258870, .681290730, .480812072},
            {-.177500615, -.286179936, -.385623518},
            {.038759387, -.359736359, -.035963546}}});
    check(DftbBoundary::cluster, DftbThirdOrder::full, -.23315870578,
          {-221.68020524215,
           {-.749471581528, .379113069965, .347736005063, -.711686404614, .363003845292, .371305065823},
           {{.216846865, 2.172158216, .344387211},
            {-.456877333, -.356801447, -.149702644},
            {.186137207, -1.846744335, -.256144476},
            {.096141328, .671810645, .382880122},
            {-.132205389, -.206830677, -.326235337},
            {.089957322, -.433592401, .004815124}}});
    frame.box = cpu::Box(Mat3::diagonal(14., 15., 16.) * units::kBohrInAngstrom);
    check(DftbBoundary::lattice, DftbThirdOrder::diagonal, -.46712659426,
          {-221.90105253531,
           {-.792513475725, .402950476405, .367099244083, -.754897741201, .384254841666, .393106654771},
           {{.114162846, 2.252677112, .380407606},
            {-.393286739, -.342006934, -.149969097},
            {.275895763, -1.943725881, -.282436304},
            {.024322164, .684601510, .470439721},
            {-.135194870, -.299566056, -.382652174},
            {.114100835, -.351979752, -.035789752}}});
}
