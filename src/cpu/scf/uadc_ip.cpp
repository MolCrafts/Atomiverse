#include "atomiverse/cpu/scf/adc.h"
#include "atomiverse/cpu/scf/internal/spin_orbital_integrals.h"
#include "atomiverse/cpu/scf/internal/uadc3_ip.h"
#include "atomiverse/cpu/scf/uhf.h"
#include <limits>

namespace ATV::cpu::scf
{
UIPADC3Result ADC<UHF>::ip_adc3(int n_states) const
{
    if (mf_.coulomb() != Coulomb::Direct || mf_.density_fitting() != RI::None)
    {
        throw std::invalid_argument("IP-ADC(3) requires direct Coulomb without density fitting");
    }
    if (!mf_.has_result() || mf_.stages_stale_)
    {
        throw std::runtime_error("IP-ADC(3): converge UHF with calc_energy(frame) under the current settings first");
    }

    const auto& det = mf_.determinant();
    using Spin = SlaterDeterminant::Spin;
    const auto& ca = det.coefficients(Spin::alpha);
    const auto& cb = det.coefficients(Spin::beta);
    const auto ints = mf_.integral_view_();
    if (ints.has_ecp || ca.shape() != cb.shape())
    {
        throw std::invalid_argument("IP-ADC(3) requires all-electron UHF with equal orbital counts");
    }
    // Dense four-index tensors must fit size_t and their pair panels must fit BLAS integers.
    const auto n = ca.shape(1);
    if (n > std::sqrt(std::numeric_limits<int>::max()) / 2)
    {
        throw std::length_error("IP-ADC(3) orbital space exceeds BLAS index range");
    }
    const int na = det.n_electrons(Spin::alpha);
    const int nb = det.n_electrons(Spin::beta);
    const int o = na + nb;
    const auto va = n - na;
    const auto vb = n - nb;
    if (!va || !vb || !o)
    {
        throw std::invalid_argument("IP-ADC(3) needs electrons and virtual orbitals in each spin basis");
    }
    const auto virtuals = va + vb;
    if (std::max(virtuals, static_cast<std::size_t>(o)) * virtuals * o > std::numeric_limits<int>::max())
    {
        throw std::length_error("IP-ADC(3) density contraction exceeds BLAS index range");
    }
    const auto total = o + va * na * (na - 1) / 2 + vb * nb * (nb - 1) / 2 + (va + vb) * na * nb;
    if (total > std::numeric_limits<int>::max())
    {
        throw std::length_error("IP-ADC(3) satellite space exceeds BLAS index range");
    }
    if (n_states < 1 || static_cast<std::size_t>(n_states) > total)
    {
        throw std::invalid_argument("IP-ADC(3): n_states outside the removal space");
    }

    std::vector<double> eps(2 * n);
    int i = 0;
    int a = o;
    for (auto spin : {Spin::alpha, Spin::beta})
    {
        const int occ = det.n_electrons(spin);
        for (int p = 0; p < static_cast<int>(n); ++p)
        {
            const double e = det.orbital_energies(spin)(p);
            if (!std::isfinite(e) || det.occupations(spin)(p) != (p < occ ? 1. : 0.))
            {
                throw std::invalid_argument("IP-ADC(3) requires finite energies and integer Aufbau occupations");
            }
            eps[p < occ ? i++ : a++] = e;
        }
    }
    const auto matrix = [&] {
        const auto g = ints.ERI.size() ? internal::SpinOrbitalIntegrals(ints.ERI, ca, cb, na, nb)
                                       : internal::SpinOrbitalIntegrals(ints.eri_working(), ca, cb, na, nb);
        return internal::Uadc3Ip(g, o, eps);
    }();
    return matrix.solve(n_states);
}
} // namespace ATV::cpu::scf
