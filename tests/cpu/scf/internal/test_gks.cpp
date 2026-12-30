#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/gks.h"
#include "support/reference.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV;
using cpu::scf::BasisSet;
using cpu::scf::internal::ComplexMatrix;
using cpu::scf::internal::GksCycle;

TEST(GksCycle, FockMatchesRotatedDoublet)
{
    // PySCF 2.15.1, LibXC 7.2.2. Neutral HeH at 1.6 Bohr, STO-3G.
    // Rotate the UKS doublet by theta=1.1, phi=0.7 rad. GKS ncol,
    // LDA_X,LDA_C_VWN, level 3, small_rho_cutoff=0. First record holds
    // energy_tot, nr_vxc energy, dm, nr_vxc matrix and get_veff in Ha.
    atv_test::Reference in("gks");
    double total = 0.;
    double exc = 0.;
    in(total, exc);
    const auto matrix = [&] {
        ComplexMatrix a = cpu::scf::internal::zeros(4, 4);
        std::array<double, 16> real{};
        std::array<double, 16> imag{};
        in(real, imag);
        for (std::size_t k = 0; k < a.size(); ++k)
        {
            a.data()[k] = {real[k], imag[k]};
        }
        return a;
    };
    const auto p = matrix();
    const auto xc = matrix();
    const auto eff = matrix();
    cpu::Frame frame(2);
    frame.span(kAtom_atomic_number)[0] = 2;
    frame.span(kAtom_atomic_number)[1] = 1;
    for (const auto& key : {kAtom_x, kAtom_y, kAtom_z})
    {
        frame.span(key)[0] = frame.span(key)[1] = 0;
    }
    frame.span(kAtom_z)[1] = 1.6 * units::kBohrInAngstrom;
    GksCycle cycle(frame, BasisSet::STO3G, 0, &p);
    cycle.fock();
    const auto& out = cycle.result();
    EXPECT_NEAR(out.energy, total, 1e-8);
    EXPECT_NEAR(out.exc, exc, 1e-8);
    for (int i = 0; i < 4; ++i)
    {
        for (int j = 0; j < 4; ++j)
        {
            EXPECT_LT(std::abs(out.vxc(i, j) - xc(i, j)), 1e-7);
            EXPECT_LT(std::abs(out.veff(i, j) - eff(i, j)), 1e-7);
            EXPECT_EQ(out.vxc(i, j), std::conj(out.vxc(j, i)));
        }
    }
}

TEST(GksCycle, FockHasNoMagneticTermAtZeroMagnetization)
{
    // Helium singlet: m=0 makes the spin potential a multiple of I.
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 2;
    for (const auto& key : {kAtom_x, kAtom_y, kAtom_z})
    {
        frame.span(key)[0] = 0;
    }
    auto p = cpu::scf::internal::zeros(2, 2);
    p(0, 0) = p(1, 1) = 1.;
    GksCycle cycle(frame, BasisSet::STO3G, 0, &p);
    cycle.fock();
    const auto& v = cycle.result().vxc;
    EXPECT_EQ(v(0, 0), v(1, 1));
    EXPECT_EQ(std::abs(v(0, 1)), 0.);
}

TEST(GksCycle, DensityOccupiesThreeComplexSpinors)
{
    // PySCF 2.15.1, GKS ncol, STO-3G, LDA_X,LDA_C_VWN, level 3, small_rho_cutoff=0.
    // Neutral H3, side 4 Bohr, three Lowdin spins 120 degrees apart in xy.
    // After the two HeH records, read H3's seed and the final make_rdm1
    // from eig(hcore + get_veff(seed), S) and get_occ, without mixing.
    atv_test::Reference in("gks");
    std::array<double, 198> prefix{};
    std::array<double, 36> re{};
    std::array<double, 36> im{};
    std::array<double, 144> potentials{};
    in(prefix, re, im, potentials);
    auto p = cpu::scf::internal::zeros(6, 6);
    for (std::size_t i = 0; i < p.size(); ++i)
        p.data()[i] = {re[i], im[i]};
    in(re, im);
    cpu::Frame frame(3);
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        for (const auto& key : {kAtom_x, kAtom_y, kAtom_z})
            frame.span(key)[i] = 0;
    }
    frame.span(kAtom_x)[1] = 4 * units::kBohrInAngstrom;
    frame.span(kAtom_x)[2] = 2 * units::kBohrInAngstrom;
    frame.span(kAtom_y)[2] = std::sqrt(12.) * units::kBohrInAngstrom;
    GksCycle cycle(frame, BasisSet::STO3G, 0, &p);
    cycle.prepare_scf();
    cycle.fock();
    cycle.mix();
    cycle.diagonalize();
    cycle.density();
    const auto& next = cycle.next_density();
    for (std::size_t i = 0; i < next.size(); ++i)
        EXPECT_LT(std::abs(next.data()[i] - std::complex<double>(re[i], im[i])), 1e-8) << i;
}
} // namespace
