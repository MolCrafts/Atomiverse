/// @file src/cpu/semiempirical/dftb2_term_solvent.h
/// @brief Generalized Born reaction field of the atomic charges.
#pragma once

#include "dftb2_gbsa.h"
#include "dftb2_scf.h"

#include <algorithm>
#include <vector>

namespace ATV::cpu::semiempirical::internal::dftb2
{

/// The surface energy and the explicit derivatives are added after the loop, by `add_solvation`.
class SolventTerm final : public ScfTerm
{
  public:
    SolventTerm(const ScfBasis& basis, const ReactionField& field)
        : basis_(basis), field_(field), charge_(basis.atoms())
    {
    }

    void add_potential(const ScfPopulations& in, const ScfPotential& v) override
    {
        sum(in);
        for (int a = 0; a < basis_.atoms(); ++a)
        {
            const double shift = field_.potential(charge_, a);
            for (int i = basis_.first[a]; i < basis_.first[a + 1]; ++i)
            {
                v.alpha[i] += shift;
                if (!v.beta.empty())
                    v.beta[i] += shift;
            }
        }
    }

    [[nodiscard]] double energy(const ScfPopulations& in) override
    {
        sum(in);
        return field_.energy(charge_);
    }

  private:
    void sum(const ScfPopulations& in)
    {
        std::ranges::fill(charge_, 0.);
        for (std::size_t s = 0; s < in.charge.size(); ++s)
            charge_[basis_.site_atom[s]] += in.charge[s];
    }

    const ScfBasis& basis_;
    const ReactionField& field_;
    std::vector<double> charge_;
};

} // namespace ATV::cpu::semiempirical::internal::dftb2
