#include "atomiverse/cpu/scf/internal/rohf_stability.h"

#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/response.h"

namespace
{
using namespace ATV;
using namespace ATV::cpu::scf;
using cpu::scf::internal::ExactJK;
using cpu::scf::internal::IntegralWorkspace;
using cpu::scf::internal::ROHFStabilityResponse;

// PySCF 2.15.1 H2− doublet at 1 Å, STO-3G even/odd MOs.
const RealMatrix c{{0.5780279820198352, 0.9965031197766164}, {0.5780279820198352, -0.9965031197766164}};
const RealVector eps{0., 0.};
const RealVector both{1., 1.};
const RealVector even{1., 0.};
const RealVector odd{0., 1.};

xt::xtensor<double, 2> hydrogen_core(ExactJK& jk)
{
    cpu::Frame frame{2};
    frame.box = cpu::Box::cubic(20.);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = frame.span(kAtom_y)[i] = 0.;
        frame.span(kAtom_z)[i] = i;
    }
    IntegralWorkspace ints(frame, BasisSet::STO3G);
    jk.prepare(ints.view());
    return ints.Hcore;
}

// PySCF 2.15.1, STO-3G, symmetry off. Columns of 2*gen_g_hop_rohf(...)[1]
// with fixed orbitals. Orbital energies are deliberately set to zero.
TEST(ROHFStabilityResponse, ApplyIncludesSharedRotationsAndGradientTransport)
{
    // Neutral doublet H3 (Å), symmetric Lowdin orbitals, ||g|| = 0.3901857534.
    cpu::Frame frame{3};
    frame.box = cpu::Box::cubic(20.);
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = i == 2 ? 0.4 : 0.;
        frame.span(kAtom_y)[i] = 0.;
        frame.span(kAtom_z)[i] = std::array{0., 0.93, 2.1}[i];
    }
    IntegralWorkspace ints(frame, BasisSet::STO3G);
    ExactJK engine;
    engine.prepare(ints.view());
    const RealMatrix lowdin{{1.1442214228760208, -0.3506500075890384, 0.0424644866501194},
                            {-0.3506500075890383, 1.212969780825998, -0.2255912091627449},
                            {0.04246448665011934, -0.22559120916274486, 1.0610057127249388}};
    const RealVector energies{0., 0., 0.};
    const SlaterDeterminant det(lowdin, energies, {1., 1., 0.}, 2, lowdin, energies, {1., 0., 0.}, 1);
    const ROHFStabilityResponse response(det, ints.Hcore, engine);
    const RealMatrix h{{-0.19947967314440074, -0.6380703538827025, -0.006631967283816723},
                       {-0.6380703538827026, -2.5365872771828926, 0.9458489500666596},
                       {-0.006631967283816792, 0.9458489500666598, -0.5594298935397464}};
    for (int j = 0; j < 3; ++j)
    {
        RealVector trial{0., 0., 0.};
        trial(j) = 1.;
        const auto y = response.apply(trial);
        for (int i = 0; i < 3; ++i)
            EXPECT_NEAR(y(i), h(i, j), 1e-6);
    }
}

TEST(ROHFStabilityResponse, LowestMatchesBothParityEigenstates)
{
    ExactJK jk;
    const auto core = hydrogen_core(jk);
    const SlaterDeterminant ground(c, eps, both, 2, c, eps, even, 1);
    const SlaterDeterminant excited(c, eps, both, 2, c, eps, odd, 1);
    EXPECT_NEAR(ROHFStabilityResponse(ground, core, jk).lowest(), 1.0967828471814, 1e-6);
    EXPECT_NEAR(ROHFStabilityResponse(excited, core, jk).lowest(), -1.0967828471813994, 1e-6);
}

TEST(ROHFStabilityResponse, ConstructorRejectsMalformedDeterminants)
{
    ExactJK jk;
    const auto core = hydrogen_core(jk);
    const SlaterDeterminant fractional(c, eps, both, 2, c, eps, {0.5, 0.5}, 1);
    const SlaterDeterminant crossed(c, eps, even, 1, c, eps, odd, 1);
    const SlaterDeterminant separate(c, eps, both, 2, -c, eps, even, 1);
    EXPECT_THROW(ROHFStabilityResponse(fractional, core, jk), std::invalid_argument);
    EXPECT_THROW(ROHFStabilityResponse(crossed, core, jk), std::invalid_argument);
    EXPECT_THROW(ROHFStabilityResponse(separate, core, jk), std::invalid_argument);
}

TEST(ROHFStabilityResponse, ConstructorRejectsEmptySpace)
{
    ExactJK jk;
    const auto core = hydrogen_core(jk);
    const SlaterDeterminant full(c, eps, both, 2, c, eps, both, 2);
    EXPECT_THROW(ROHFStabilityResponse(full, core, jk), std::invalid_argument);
}

TEST(ROHFStabilityResponse, ApplyRejectsInvalidAmplitudes)
{
    ExactJK jk;
    const auto core = hydrogen_core(jk);
    const SlaterDeterminant det(c, eps, both, 2, c, eps, even, 1);
    const ROHFStabilityResponse response(det, core, jk);
    EXPECT_THROW((void)response.apply(even), std::invalid_argument);
    EXPECT_THROW((void)response.apply({std::numeric_limits<double>::quiet_NaN()}), std::invalid_argument);
}

TEST(ROHFStabilityResult, InternalStableIncludesThreshold)
{
    EXPECT_TRUE(ROHFStabilityResult{-1e-5}.internal_stable());
    EXPECT_FALSE(ROHFStabilityResult{std::nextafter(-1e-5, -1.)}.internal_stable());
}
} // namespace
