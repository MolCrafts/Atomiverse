#include "atomiverse/cpu/scf/internal/uhf_stability.h"

#include <cmath>
#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/integrals.h"

namespace
{
using namespace ATV;
using namespace ATV::cpu::scf;
using cpu::scf::internal::UHFStabilityResponse;
using Mode = UHFStabilityResponse::Mode;

// PySCF 2.15.1, neutral H2 (0,0,0), (0,0,1.50 Å), Cartesian STO-3G,
// UHF one-electron guess without spin breaking, conv_tol=1e-11,
// conv_tol_grad=1e-8. Columns of 2*gen_g_hop_uhf and both products of
// _gen_hop_uhf_external, symmetry off. Ground orbitals are fixed by parity.
struct StationaryOrbitals
{
    RealMatrix c;
    xt::xtensor<double, 2> core;
};

// Deliberately noncanonical ordering and energies to test reconstruction.
const RealVector eps{10., -20.};
const RealVector occ{0., 1.};

StationaryOrbitals stretched_h2(cpu::scf::internal::ExactJK& jk)
{
    cpu::Frame frame{2};
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = frame.span(kAtom_y)[i] = 0;
        frame.span(kAtom_z)[i] = 1.5 * i;
    }
    frame.box = cpu::Box::cubic(20.);
    cpu::scf::internal::IntegralWorkspace ints(frame, BasisSet::STO3G);
    jk.prepare(ints.view());

    const double g = 1 / std::sqrt(2 * (1 + ints.S(0, 1)));
    const double u = 1 / std::sqrt(2 * (1 - ints.S(0, 1)));
    return {RealMatrix{{u, g}, {-u, g}}, ints.Hcore};
}

TEST(UHFStabilityResponse, ApplyMatchesThreeFirstColumns)
{
    cpu::scf::internal::ExactJK jk;
    const auto [c, core] = stretched_h2(jk);
    const SlaterDeterminant det(c, eps, occ, 1, c, eps, occ, 1);
    const UHFStabilityResponse response(det, core, jk);
    const RealVector x{1., 0.};
    const auto real = response.apply(Mode::real, x);
    const auto imaginary = response.apply(Mode::imaginary, x);
    const auto mixing = response.apply(Mode::spin_mixing, x);
    EXPECT_NEAR(real(0), 0.49964941850833133, 1e-6);
    EXPECT_NEAR(real(1), 0.9181437442388072, 1e-6);
    EXPECT_NEAR(imaginary(0), 0.24982470925416567, 1e-6);
    EXPECT_NEAR(imaginary(1), 0., 1e-6);
    EXPECT_NEAR(mixing(0), 0.02028877319446387, 1e-6);
    EXPECT_NEAR(mixing(1), -0.22953593605970182, 1e-6);
}

TEST(UHFStabilityResponse, LowestMatchesFullOperatorEigenvalues)
{
    cpu::scf::internal::ExactJK jk;
    const auto [c, core] = stretched_h2(jk);
    const SlaterDeterminant det(c, eps, occ, 1, c, eps, occ, 1);
    const UHFStabilityResponse response(det, core, jk);
    EXPECT_NEAR(response.lowest(Mode::real), -0.41849432573047585, 1e-6);
    EXPECT_NEAR(response.lowest(Mode::imaginary), 0.24982470925416567, 1e-6);
    EXPECT_NEAR(response.lowest(Mode::spin_mixing), -0.20924716286523795, 1e-6);
}

TEST(UHFStabilityResponse, LowestAllowsEmptyBetaOccupiedSpace)
{
    cpu::scf::internal::ExactJK jk;
    const auto [c, core] = stretched_h2(jk);
    const SlaterDeterminant det(c, eps, occ, 1, c, eps, {0., 0.}, 0);
    const UHFStabilityResponse response(det, core, jk);
    // Rotating the sole electron's spin leaves its spatial energy unchanged.
    EXPECT_NEAR(response.lowest(Mode::spin_mixing), 0., 1e-8);
}

TEST(UHFStabilityResponse, ConstructorRejectsFractionalOccupations)
{
    cpu::scf::internal::ExactJK jk;
    const auto [c, core] = stretched_h2(jk);
    const SlaterDeterminant det(c, eps, {0.5, 0.5}, 1, c, eps, occ, 1);
    EXPECT_THROW(UHFStabilityResponse(det, core, jk), std::invalid_argument);
}
} // namespace
