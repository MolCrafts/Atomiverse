#pragma once
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/unrestricted_gw.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include "support/reference.h"
#include <xtensor/containers/xadapt.hpp>

namespace ATV::cpu::scf::internal
{
inline UnrestrictedGW four_hydrogen_gw()
{
    // PySCF 2.15.1, STO-3G H4+ doublet, MINAO, UHF energy and gradient 1e-11.
    // Coordinates below in Angstrom multiplied by 1.8897261245650618 for Bohr.
    // File contains mo_coeff and mo_energy per spin, in the original order.
    // UGWExactDF, def2-universal-jkfit, vhf_df=False, eta=0.005, nonlinear.
    Frame frame(4);
    for (int i = 0; i < 4; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        const int pair = i / 2;
        frame.span(kAtom_x)[i] = 3. * pair;
        frame.span(kAtom_y)[i] = 0.;
        frame.span(kAtom_z)[i] = (i % 2) * (i < 2 ? 1.10 : 0.74);
    }
    frame.box = Box::cubic(20.);
    const IntegralWorkspace ints(frame, BasisSet::STO3G, 1, false, "", {}, false, true);
    RealMatrix ca;
    RealMatrix cb;
    std::vector<double> ea;
    std::vector<double> eb;
    atv_test::Reference pin("ubse_h4");
    pin(ca, ea, cb, eb);
    const SlaterDeterminant det(ca, xt::adapt(ea), {1., 1., 0., 0.}, 2, cb, xt::adapt(eb), {1., 0., 0., 0.}, 1);
    return unrestricted_gw(det, ints.view());
}
} // namespace ATV::cpu::scf::internal
