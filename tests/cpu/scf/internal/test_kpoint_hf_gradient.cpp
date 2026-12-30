/// @file
/// @brief Periodic one-center derivatives and signed Pulay contractions.
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/basis_workspace.h"
#include "atomiverse/cpu/scf/internal/kpoint_hf_gradient.h"
#include <gtest/gtest.h>
#include <numbers>

using namespace ATV;
using namespace ATV::cpu::scf::internal;

TEST(KpointHfGradient, BlochDerivativesIncludeTheImaginaryBraPhase)
{
    // PySCF 2.15.1, 4 Bohr cubic H2/STO-3G, precision 1e-8, k=(1/4,0,0).
    // -pbc_intor('int1e_ipovlp') and -pbc_intor('int1e_ipkin')[:,0,1].
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(4 * units::kBohrInAngstrom);
    const double r[2][3] = {{.13, .28, .31}, {.42, .51, 1.66}};
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = r[i][0] * units::kBohrInAngstrom;
        frame.span(kAtom_y)[i] = r[i][1] * units::kBohrInAngstrom;
        frame.span(kAtom_z)[i] = r[i][2] * units::kBohrInAngstrom;
    }
    const cpu::scf::ShellList shells(cpu::scf::AtomList(frame), cpu::scf::BasisSet::STO3G, true);
    std::vector<std::array<double, 3>> images;
    for (int i = -6; i <= 6; ++i)
    {
        for (int j = -6; j <= 6; ++j)
        {
            for (int k = -6; k <= 6; ++k)
                images.push_back({4. * i, 4. * j, 4. * k});
        }
    }
    const auto pair = bloch_derivatives(shells.shells, images, {std::numbers::pi / 8, 0, 0})[1];
    const std::complex<double> overlap[] = {{.11582557763593772, .31305063652260584},
                                            {.04008230474591135, -.0007612377589786003},
                                            {.14745828033677327, -.002160886528594043}};
    const std::complex<double> kinetic[] = {{.06930655237872797, -.03277685119958344},
                                            {.052190135796889914, -.00023624722474203694},
                                            {.2446087736174446, -.0006596527806657811}};
    for (int d = 0; d < 3; ++d)
    {
        EXPECT_LT(std::abs(pair.overlap[d] - overlap[d]), 1e-8);
        EXPECT_LT(std::abs(pair.kinetic[d] - kinetic[d]), 1e-8);
    }
}

TEST(KpointHfGradient, ContractBlochKeepsNegativeOrbitalEnergyForBothFillings)
{
    // A normalized occupied orbital with epsilon=-3 gives W=-3f.
    // With dT=2 and dS=1 the two-sided trace over K=2 is 5f.
    BlochDerivative one;
    one.kinetic[0] = 2;
    one.overlap[0] = 1;
    const int owner[] = {0};
    const std::complex<double> fock[] = {-3};
    for (double filling : {1., 2.})
    {
        double gradient[3]{};
        const std::complex<double> density[] = {filling};
        contract_bloch({&one, 1}, owner, density, fock, filling, 2, gradient);
        EXPECT_DOUBLE_EQ(gradient[0], 5 * filling);
    }
}
