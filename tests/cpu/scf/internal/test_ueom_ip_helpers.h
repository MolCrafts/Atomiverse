#pragma once

#include "../../../support/reference.h"
#include "../mean_field_helpers.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/uccsd_cycle.h"
#include <array>
#include <xtensor/containers/xadapt.hpp>

namespace ueom_ip
{
namespace internal = ATV::cpu::scf::internal;
using ATV::cpu::scf::BasisSet;
using ATV::cpu::scf::SlaterDeterminant;

// PySCF 2.15.1, Cartesian STO-3G, symmetry off, Angstrom * 1.8897261245650618.
// MINAO UHF (1e-11 Ha, gradient 1e-8), all-electron UCCSD (1e-12 Ha,
// packed increment 1e-10, DIIS 8). Each record stores mo_coeff, mo_energy,
// mo_occ per spin, then t1a, t2aa, t1b, t2bb, t2ab in independent pair
// order (i > j, a > b for like spins), then normalized right IP vectors.
struct Input
{
    xt::xtensor<double, 2> ca, cb;
    std::vector<double> ea, eb, fa, fb, amplitudes;
    std::vector<std::vector<double>> right;
    void read(atv_test::Reference& in) { in(ca, ea, fa, cb, eb, fb, amplitudes, right); }
};

struct Parent
{
    const char* name;
    ATV::cpu::Frame frame;
    int charge, na, nb;
    double uhf, spin_square, ccsd;
    const Input& input;
    std::vector<double> roots_ev;
    std::size_t beta_root;
};

inline std::array<Parent, 3> parents()
{
    static const auto inputs = atv_test::Reference::load<std::array<Input, 3>>("ueom_ip");
    auto oh = atv_test::scf::make_h2_frame(0.96966);
    oh.span(ATV::kAtom_mass)[0] = 15.999;
    oh.span(ATV::kAtom_atomic_number)[0] = 8;
    // mf.e_tot, mf.spin_square()[0], cc.e_tot. The water cation has
    // O(0,0,.1173), H(0,+/-.7572,-.4692). OH and H2 lie along z.
    // Four lowest real eigenvalues of EOMIP.matvec on unit vectors
    // (two for H2), times 27.211386245988 eV/Ha. All except beta_root
    // remove alpha. Each right vector stores 1h then 2h1p with the
    // second hole alpha then beta, particle fastest within each block.
    return {{{"OH",
              std::move(oh),
              0,
              5,
              4,
              -74.36263327684213,
              0.7532550326868228,
              -74.38712682144448,
              inputs[0],
              {8.927143603882337, 9.510549144754025, 12.10974167589202, 12.533943674395037},
              0},
             {"H2O+",
              atv_test::scf::make_h2o(),
              1,
              5,
              4,
              -74.65589871362084,
              0.7552020403737476,
              -74.69482492959142,
              inputs[1],
              {26.03698883381602, 26.78030323705226, 27.941140127311147, 30.33003670589036},
              0},
             {"H2",
              atv_test::scf::make_h2_frame(0.74),
              0,
              1,
              1,
              -1.1167593073964253,
              0.,
              -1.1372838344932197,
              inputs[2],
              {16.30175337833005, 16.30175337833005},
              1}}};
}

// One fixed determinant and one fixed set of amplitudes, without SCF or CC iterations.
struct ReferenceState
{
    internal::IntegralWorkspace ints;
    SlaterDeterminant det;
    internal::UccsdCycle cycle;

    explicit ReferenceState(const Parent& p)
        : ints(p.frame, BasisSet::STO3G, p.charge, true, "", {}, false, true),
          det(p.input.ca, xt::adapt(p.input.ea), xt::adapt(p.input.fa), p.na, p.input.cb, xt::adapt(p.input.eb),
              xt::adapt(p.input.fb), p.nb),
          cycle(ints.view(), det, p.uhf, 8)
    {
        if (p.input.amplitudes.size() != cycle.excitations.size())
            throw std::runtime_error("Incorrect UCCSD amplitude count");
        cycle.amplitudes[0] = p.input.amplitudes;
        cycle.mix();
    }
};
} // namespace ueom_ip
