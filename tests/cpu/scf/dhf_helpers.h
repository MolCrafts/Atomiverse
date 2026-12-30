#pragma once
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "support/reference.h"

namespace atv_test::scf
{
// Off-axis HCl, coordinates in Bohr. All reference tables are row-major,
// with the full real plane followed by the full imaginary plane.
inline ATV::cpu::Frame hcl()
{
    using namespace ATV;
    cpu::Frame frame(2);
    frame.span(kAtom_atomic_number)[0] = 17;
    frame.span(kAtom_atomic_number)[1] = 1;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0.;
    frame.span(kAtom_x)[1] = .65 * units::kBohrInAngstrom;
    frame.span(kAtom_y)[1] = .8 * units::kBohrInAngstrom;
    frame.span(kAtom_z)[1] = 2.17 * units::kBohrInAngstrom;
    return frame;
}

// Point He, off-axis HF, or two parallel HF molecules. Coordinates in Bohr.
inline ATV::cpu::Frame point_molecule(int atoms)
{
    using namespace ATV;
    cpu::Frame frame(atoms);
    for (int i = 0; i < atoms; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = atoms == 1 ? 2 : i % 2 ? 1 : 9;
        const int molecule = i / 2;
        frame.span(kAtom_x)[i] = (atoms == 2 ? .4 * i : 7.5 * molecule) * units::kBohrInAngstrom;
        frame.span(kAtom_y)[i] = (atoms == 2 ? .65 * i : 0.) * units::kBohrInAngstrom;
        frame.span(kAtom_z)[i] = (atoms == 2 ? 1.55 : 1.73) * (i % 2) * units::kBohrInAngstrom;
    }
    return frame;
}

inline ATV::cpu::linalg::CplxMatrix spinor_matrix(Reference& in, int n)
{
    ATV::cpu::linalg::CplxMatrix result = xt::zeros<std::complex<double>>({n, n});
    for (auto& z : result)
    {
        double r = 0.;
        in(r);
        z.real(r);
    }
    for (auto& z : result)
    {
        double i = 0.;
        in(i);
        z.imag(i);
    }
    return result;
}
} // namespace atv_test::scf
