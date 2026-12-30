#pragma once
#include "support/reference.h"
#include <array>

namespace atv_test
{
// Two distorted (OHH)3 singlets, positions in Bohr. PySCF 2.15.1 spherical
// RHF/STO-3G (1e-11 Ha, orbital residual 1e-9), signed level-3 grid and
// HORTON fine neutral proatoms. libMBD 0.16.0 rsscs (beta=.83, a=6, 15 nodes)
// supplies the fixed force and dE/dv from the alpha, C6 and radius gradients.
// Central differences at 1e-3 and 5e-4 Bohr hold v fixed or recompute RHF,
// grid and v at each displacement. The bare gradient is PySCF RHF
// nuc_grad_method().kernel() at xyz. Energies in Ha, gradients and forces in Ha/Bohr.
struct MbdTrimer
{
    using Coordinates = std::array<std::array<double, 3>, 9>;
    Coordinates xyz{};
    std::array<double, 9> volume{};
    double rhf{}, energy{};
    Coordinates fixed{};
    std::array<double, 9> adjoint{};
    std::array<Coordinates, 2> fixed_fd{}, relaxed{}, total{};
    std::array<std::array<double, 21>, 21> coefficients{};
    std::array<double, 21> orbital_energies{};
    Coordinates rhf_gradient{};

    void read(atv_test::Reference& in)
    {
        in(xyz, volume, rhf, energy, fixed, adjoint, fixed_fd, relaxed, total, coefficients, orbital_energies,
           rhf_gradient);
    }
};
} // namespace atv_test
