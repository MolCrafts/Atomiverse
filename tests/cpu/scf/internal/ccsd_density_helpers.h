#pragma once
#include "atomiverse/cpu/scf/internal/ccsd_lambda.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "support/reference.h"

namespace atv_test
{
// PySCF 2.15.1, cartesian STO-3G without contraction renormalization.
// O(0,0,.1173), H(0,+/-.7572,-.4692) Angstrom, O 1s 2s px py pz H+ H-.
// RHF 1e, 1e-12 Ha / 1e-9, CCSD 1e-12 Ha / 1e-11, DIIS 8.
// Header nAO, N, Enuc, EHF then length-prefixed row-major arrays.
// Each frozen count stores [frozen, E, Ec], AO make_rdm1/2, T, Lambda,
// and ccsd_lambda.update_lambda with the initial left iterate equal to T.
struct DensityPin
{
    std::vector<double> energies, d, g, t1, t2, l1, l2, first1, first2;
    void read(Reference& in) { in(energies, d, g, t1, t2, l1, l2, first1, first2); }
};

struct DensityWater
{
    int n = 0, electrons = 0;
    double nuclear = 0, hf = 0;
    std::vector<double> overlap, core, eri, coeff, eps;
    DensityPin full, frozen;
    void read(Reference& in) { in(n, electrons, nuclear, hf, overlap, core, eri, coeff, eps, full, frozen); }
    [[nodiscard]] ATV::cpu::scf::CcsdSpatialCycle cycle(const DensityPin& pin) const
    {
        using namespace ATV::cpu::scf;
        internal::IntegralWorkspace ints;
        ints.ERI.resize({7, 7, 7, 7});
        std::copy_n(eri.data(), ints.ERI.size(), ints.ERI.data());
        auto c = xt::xtensor<double, 2>::from_shape({7, 7});
        std::copy_n(coeff.data(), c.size(), c.data());
        xt::xtensor<double, 1> e = xt::zeros<double>({7});
        std::copy_n(eps.data(), e.size(), e.data());
        SlaterDeterminant det(c, e, {1, 1, 1, 1, 1, 0, 0}, 5);
        CcsdSpatialCycle right(ints.view(), det, hf, 0, false, static_cast<int>(pin.energies.at(0)));
        std::copy_n(pin.t1.data(), right.t1.size(), right.t1.data());
        std::copy_n(pin.t2.data(), right.t2.size(), right.t2.data());
        return right;
    }
};
} // namespace atv_test
