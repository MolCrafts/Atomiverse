/// @file tests/cuda/scf/internal/test_rhf_scf_cycle.cu
/// @brief `cuda::scf::internal::RhfScfCycle` constructor occupation guards
///        (hf-robust-01 CUDA mirror). The host-matrix path throws before
///        device work; the device-integrals path rejects n_occ < 0.

#ifdef ATV_HAS_HF

#include <gtest/gtest.h>

#include <stdexcept>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_data/accessors.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cuda/scf/internal/rhf_scf_cycle.cuh"

using namespace ATV;

namespace {

cpu::Frame make_h2() {
    cpu::Frame frame(2);
    frame.span(kAtom_x)[0] = double(0);
    frame.span(kAtom_y)[0] = double(0);
    frame.span(kAtom_z)[0] = double(0);
    frame.span(kAtom_x)[1] = double(0.74);
    frame.span(kAtom_y)[1] = double(0);
    frame.span(kAtom_z)[1] = double(0);
    frame.span(kAtom_mass)[0] = double(1.008);
    frame.span(kAtom_mass)[1] = double(1.008);
    frame.span(kAtom_atomic_number)[0] = 1;
    frame.span(kAtom_atomic_number)[1] = 1; // H: Z=1
    frame.box = cpu::Box::cubic(100.0);
    return frame;
}

// Lone hydrogen atom — one electron, odd count (open shell).
cpu::Frame make_h_atom() {
    cpu::Frame frame(1);
    frame.span(kAtom_x)[0] = double(0);
    frame.span(kAtom_y)[0] = double(0);
    frame.span(kAtom_z)[0] = double(0);
    frame.span(kAtom_mass)[0] = double(1.008);
    frame.span(kAtom_atomic_number)[0] = 1; // H: Z=1, 1 electron
    frame.box = cpu::Box::cubic(100.0);
    return frame;
}

} // anonymous namespace

TEST(RhfScfCycle, ConstructorRejectsOddElectronCount) {
    // Lone H atom / STO-3G: 1 electron — closed-shell RHF rejects odd count.
    auto frame = make_h_atom();
    xt::xtensor<double, 2> S, Hcore;
    xt::xtensor<double, 4> ERI;
    double V_nuc = 0;
    int n_basis = 0, n_electrons = 0;
    cpu::scf::internal::IntegralWorkspace::fill_rhf_matrices(
        frame, cpu::scf::BasisSet::STO3G, 0, true, S, Hcore, ERI, V_nuc,
        n_basis, n_electrons);
    ASSERT_EQ(n_electrons, 1);

    EXPECT_THROW((cuda::scf::internal::RhfScfCycle{
                     std::move(S), std::move(Hcore), std::move(ERI), V_nuc,
                     n_electrons, 1e-10, 100}),
                 std::invalid_argument);
}

TEST(RhfScfCycle, ConstructorAcceptsEvenElectronCount) {
    // Neutral H2 (2 electrons) constructs without throwing.
    auto frame = make_h2();
    xt::xtensor<double, 2> S, Hcore;
    xt::xtensor<double, 4> ERI;
    double V_nuc = 0;
    int n_basis = 0, n_electrons = 0;
    cpu::scf::internal::IntegralWorkspace::fill_rhf_matrices(
        frame, cpu::scf::BasisSet::STO3G, 0, true, S, Hcore, ERI, V_nuc,
        n_basis, n_electrons);
    ASSERT_EQ(n_electrons, 2);

    EXPECT_NO_THROW((cuda::scf::internal::RhfScfCycle{
        std::move(S), std::move(Hcore), std::move(ERI), V_nuc, n_electrons,
        1e-10, 100}));
}

TEST(RhfScfCycle, ConstructorRejectsNegativeOccupation) {
    // Device-integrals path guards only non-negativity of n_occ.
    const auto& h1s = cpu::scf::basis_data::pure_s_sto3g_shell(/*Z=*/1);
    EXPECT_THROW(
        (cuda::scf::internal::RhfScfCycle{static_cast<int>(h1s.alpha.size()),
                                          h1s.alpha.data(), h1s.coeff.data(),
                                          /*n_occ=*/-1, 1e-10, 100}),
        std::invalid_argument);
}

#endif // ATV_HAS_HF
