/// @file src/cpu/semiempirical/dftb2_term_charge.h
/// @brief Second-order Coulomb energy of the charge sites.
#pragma once

#include "dftb2_scf.h"

#include <array>
#include <vector>

#include "atomiverse/cpu/semiempirical/internal/dftb_gamma_lattice.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{

/// E = 1/2 sum_ab gamma_ab dq_a dq_b.
class ChargeTerm final : public ScfTerm
{
  public:
    /// @param images Full rows that `gamma` was refreshed with, if any.
    ChargeTerm(const ScfBasis& basis, const GammaLattice& gamma, const DftbImages* images = nullptr)
        : basis_(basis), gamma_(gamma), images_(images), shift_(basis.charges())
    {
    }

    void add_potential(const ScfPopulations& in, const ScfPotential& v) override
    {
        for (int s = 0; s < basis_.charges(); ++s)
            shift_[s] = gamma_.potential(in.charge, s);
        for (std::size_t i = 0; i < v.alpha.size(); ++i)
            v.alpha[i] += shift_[basis_.charge_site[i]];
        for (std::size_t i = 0; i < v.beta.size(); ++i)
            v.beta[i] += shift_[basis_.charge_site[i]];
    }

    [[nodiscard]] double energy(const ScfPopulations& in) override
    {
        double sum = 0.;
        for (int s = 0; s < basis_.charges(); ++s)
            sum += in.charge[s] * gamma_.potential(in.charge, s);
        return 0.5 * sum;
    }

    // The kernel is Ewald summed. Its derivative has a reciprocal part that a walk over bonds cannot see.
    void add_gradient(const ScfPopulations& in, const ScfGradient& out) const override
    {
        std::array<double*, 3> f{};
        if (out.force)
            f = {(*out.force)[0].data(), (*out.force)[1].data(), (*out.force)[2].data()};
        gamma_.add_gradient(in.charge.data(), f[0], f[1], f[2], out.strain, images_);
    }

  private:
    const ScfBasis& basis_;
    const GammaLattice& gamma_;
    const DftbImages* images_;
    std::vector<double> shift_;
};

} // namespace ATV::cpu::semiempirical::internal::dftb2
