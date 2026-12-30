// Stationary molecular orbitals and matched M06-2X observables.
#pragma once

#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <xtensor/containers/xadapt.hpp>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include "support/reference.h"

namespace atv_test::scf
{
// PySCF 2.15.1, Libxc 7.2.2 (450,236), spherical def2-SVP, level 3
// (alignment 1, unsorted, small_rho_cutoff=0), MINAO, DIIS 8, no damping,
// conv_tol=1e-11, conv_tol_grad=1e-8. Each record pairs mo_coeff (column major),
// mo_energy and per-spin mo_occ with
// kernel() [Ha] and -nuc_grad_method().kernel() [Ha/Bohr], grid_response=True.
// Water and its cation: O at the origin, H (1.41,1.09,-.22), H (-1.28,1.13,.62)
// in Bohr. H at the origin. OH: O at the origin, H (0,0,1.83) Bohr.
// The grid resolves several stationary OH pi orientations. Besides MINAO,
// seed beta O 2p with 1e-5 |p><p| at 0, 22, 32 and 45 degrees from x in xy.
// Each density must reproduce its own energy and forces.
struct M062XPin
{
    std::string name;
    int charge{}, alpha{}, beta{};
    xt::xtensor<double, 2> atoms, forces;
    ATV::cpu::scf::RealMatrix ca, cb;
    std::vector<double> ea, eb, fa, fb;
    double energy{};

    void read(Reference& in)
    {
        in(name, charge, alpha, beta, atoms, ca, ea, fa);
        if (alpha != beta)
            in(cb, eb, fb);
        in(energy, forces);
    }
};

template <class Check>
void for_each_m062x_state(Check check)
{
    using namespace ATV;
    using cpu::scf::SlaterDeterminant;
    const auto pins = atv_test::Reference::load<std::vector<M062XPin>>("m06_2x");
    ASSERT_EQ(pins.size(), 8u);
    for (const auto& pin : pins)
    {
        SCOPED_TRACE(pin.name);
        cpu::Frame frame(static_cast<LocalInt>(pin.atoms.shape()[0]));
        frame.box = cpu::Box::cubic(40);
        for (LocalInt i = 0; i < frame.nlocal(); ++i)
        {
            frame.span(kAtom_atomic_number)[i] = static_cast<int>(pin.atoms(i, 0));
            frame.span(kAtom_x)[i] = pin.atoms(i, 1) * units::kBohrInAngstrom;
            frame.span(kAtom_y)[i] = pin.atoms(i, 2) * units::kBohrInAngstrom;
            frame.span(kAtom_z)[i] = pin.atoms(i, 3) * units::kBohrInAngstrom;
        }
        if (pin.alpha == pin.beta)
        {
            check(frame, pin, SlaterDeterminant{pin.ca, xt::adapt(pin.ea), xt::adapt(pin.fa), pin.alpha});
        }
        else
        {
            check(frame, pin,
                  SlaterDeterminant{pin.ca, xt::adapt(pin.ea), xt::adapt(pin.fa), pin.alpha, pin.cb, xt::adapt(pin.eb),
                                    xt::adapt(pin.fb), pin.beta});
        }
    }
}
} // namespace atv_test::scf
