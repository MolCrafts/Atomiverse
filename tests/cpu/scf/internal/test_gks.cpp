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
using cpu::scf::internal::MulticollinearPbe;

template <std::size_t N>
ComplexMatrix read_spinor_matrix(atv_test::Reference& in)
{
    ComplexMatrix a = cpu::scf::internal::zeros(N, N);
    std::array<double, N * N> real{};
    std::array<double, N * N> imag{};
    in(real, imag);
    for (std::size_t k = 0; k < a.size(); ++k)
        a.data()[k] = {real[k], imag[k]};
    return a;
}

void place_heh(cpu::Frame& frame)
{
    frame.span(kAtom_atomic_number)[0] = 2;
    frame.span(kAtom_atomic_number)[1] = 1;
    for (const auto& key : {kAtom_x, kAtom_y, kAtom_z})
    {
        frame.span(key)[0] = frame.span(key)[1] = 0;
    }
    frame.span(kAtom_z)[1] = 1.6 * units::kBohrInAngstrom;
}

void place_hydrogen_triangle(cpu::Frame& frame)
{
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        for (const auto& key : {kAtom_x, kAtom_y, kAtom_z})
            frame.span(key)[i] = 0;
    }
    frame.span(kAtom_x)[1] = 4 * units::kBohrInAngstrom;
    frame.span(kAtom_x)[2] = 2 * units::kBohrInAngstrom;
    frame.span(kAtom_y)[2] = std::sqrt(12.) * units::kBohrInAngstrom;
}

template <std::size_t N>
void check_fock(const cpu::Frame& frame, atv_test::Reference& in, const MulticollinearPbe* pbe, double energy_tol,
                double potential_tol)
{
    double total = 0.;
    double exc = 0.;
    in(total, exc);
    const auto density = read_spinor_matrix<N>(in);
    const auto xc = read_spinor_matrix<N>(in);
    const auto eff = read_spinor_matrix<N>(in);
    GksCycle cycle(frame, BasisSet::STO3G, 0, &density, pbe);
    cycle.fock();
    const auto& out = cycle.result();
    EXPECT_NEAR(out.energy, total, energy_tol);
    EXPECT_NEAR(out.exc, exc, energy_tol);
    for (std::size_t i = 0; i < N; ++i)
    {
        for (std::size_t j = 0; j < N; ++j)
        {
            SCOPED_TRACE(::testing::Message() << i << "," << j);
            EXPECT_LT(std::abs(out.vxc(i, j) - xc(i, j)), potential_tol);
            EXPECT_LT(std::abs(out.veff(i, j) - eff(i, j)), potential_tol);
            EXPECT_EQ(out.vxc(i, j), std::conj(out.vxc(j, i)));
            EXPECT_EQ(out.veff(i, j), std::conj(out.veff(j, i)));
        }
    }
}

TEST(GksCycle, FockMatchesRotatedDoublet)
{
    // PySCF 2.15.1, LibXC 7.2.2. Neutral HeH at 1.6 Bohr, STO-3G.
    // Rotate the UKS doublet by theta=1.1, phi=0.7 rad. GKS ncol,
    // LDA_X,LDA_C_VWN, level 3, small_rho_cutoff=0. First record holds
    // energy_tot, nr_vxc energy, dm, nr_vxc matrix and get_veff in Ha.
    atv_test::Reference in("gks");
    cpu::Frame frame(2);
    place_heh(frame);
    check_fock<4>(frame, in, nullptr, 1e-8, 1e-7);
}

// PySCF 2.15.1, LibXC 7.2.2, mcfun 0.3.0. GKS mcol, GGA_X_PBE,GGA_C_PBE,
// STO-3G, level 3, small_rho_cutoff=0, hermi=1. Rows contain energy_tot,
// get_veff.exc, dm, get_veff - vj and get_veff (Ha), real then imaginary.
class GksCyclePbe : public ::testing::TestWithParam<int>
{
};

TEST_P(GksCyclePbe, FockMatchesHydrogenTriangle)
{
    // H3, side 4 Bohr. Lowdin spins at azimuths 0.23 + 2 pi i/3 or z
    // occupations (2/3,1/3), each before and after rotation (1.1,0.7 rad).
    // Then the original texture with 50 samples, then z against nr_uks.
    constexpr std::array samples{770, 770, 770, 770, 50, 770};
    atv_test::Reference in("gks_multicollinear_pbe");
    std::array<double, 2 + 3 * 2 * 6 * 6> row{};
    for (int i = 0; i < GetParam(); ++i)
        in(row);
    cpu::Frame frame(3);
    place_hydrogen_triangle(frame);
    const MulticollinearPbe pbe(samples[GetParam()]);
    check_fock<6>(frame, in, &pbe, 1e-7, 1e-6);
}

INSTANTIATE_TEST_SUITE_P(Molecular, GksCyclePbe, ::testing::Range(0, 6));

TEST(GksCycle, FockMatchesConvergedPbeDoublet)
{
    // Neutral HeH, 1.6 Bohr. Both spins of the first Lowdin orbital and
    // (1,1,1)/sqrt(3) on the second. Evaluate at GKS.kernel make_rdm1(),
    // six directions, conv_tol=1e-11, conv_tol_grad=1e-8.
    atv_test::Reference in("gks_pbe_heh");
    cpu::Frame frame(2);
    place_heh(frame);
    const MulticollinearPbe pbe(6);
    check_fock<4>(frame, in, &pbe, 1e-7, 1e-6);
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
    place_hydrogen_triangle(frame);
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
