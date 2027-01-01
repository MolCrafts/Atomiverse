/// @file src/cpu/semiempirical/dftb2_term_spin.h
/// @brief Collinear spin polarization of atoms or shells.
#pragma once

#include "dftb2_scf.h"

#include <vector>

#include "atomiverse/cpu/semiempirical/internal/dftb_spin.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{

/// E = 1/2 m W m, with one constant for each atom or a matrix between the shells of an atom.
///
/// W does not depend on the geometry, but m does through the overlap. The
/// shift +-W m therefore stays in the overlap derivative of each spin.
class SpinTerm final : public ScfTerm
{
  public:
    SpinTerm(const ScfBasis& basis, const std::vector<double>& atomic_w, ShellSpin* shells)
        : basis_(basis), atomic_w_(atomic_w), shells_(shells), shift_(basis.spins)
    {
    }

    void add_potential(const ScfPopulations& in, const ScfPotential& v) override
    {
        update(in.spin);
        for (std::size_t i = 0; i < v.alpha.size(); ++i)
        {
            const double shift = shift_[basis_.spin_site[i]];
            v.alpha[i] += shift;
            v.beta[i] -= shift;
        }
    }

    [[nodiscard]] double energy(const ScfPopulations& in) override
    {
        update(in.spin);
        double sum = 0.;
        for (std::size_t s = 0; s < shift_.size(); ++s)
            sum += in.spin[s] * shift_[s];
        return 0.5 * sum;
    }

  private:
    void update(std::span<const double> spin)
    {
        if (shells_)
        {
            shells_->contract(spin);
            shift_ = shells_->shift;
            return;
        }
        for (std::size_t a = 0; a < shift_.size(); ++a)
            shift_[a] = atomic_w_[a] * spin[a];
    }

    const ScfBasis& basis_;
    const std::vector<double>& atomic_w_;
    ShellSpin* shells_;
    std::vector<double> shift_;
};

} // namespace ATV::cpu::semiempirical::internal::dftb2
