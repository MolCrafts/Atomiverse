/// @file src/cpu/semiempirical/dftb2_term_onsite.h
/// @brief On-site exchange integrals or the fully localized +U limit, on the density blocks of the atoms.
#pragma once

#include "dftb2_onsite.h"
#include "dftb2_scf.h"

#include <span>

namespace ATV::cpu::semiempirical::internal::dftb2
{

class OnsiteTerm final : public ScfTerm
{
  public:
    OnsiteTerm(const ScfBasis& basis, const OnsiteBlocks& blocks) : first_(basis.first), blocks_(blocks) {}

    void add_hamiltonian(const linalg::RealMatrix& overlap, linalg::RealMatrix& h) const override
    {
        blocks_.add_shift(overlap, first_, 0.5, h);
    }
    void add_overlap_gradient(const linalg::RealMatrix& p, linalg::RealMatrix& m) const override
    {
        blocks_.add_shift(p, first_, 0.5, m);
    }
    void add_beta_shift(const linalg::RealMatrix& x, linalg::RealMatrix& target) const override
    {
        blocks_.add_shift(x, first_, 0.5, target, true);
    }
    void add_spin_overlap_gradient(const linalg::RealMatrix& alpha, const linalg::RealMatrix& beta,
                                   linalg::RealMatrix& m) const override
    {
        add_overlap_gradient(alpha, m);
        add_beta_shift(beta, m);
    }
    [[nodiscard]] double energy(const ScfPopulations& /*in*/) override { return blocks_.energy(); }

  private:
    std::span<const int> first_;
    const OnsiteBlocks& blocks_;
};

} // namespace ATV::cpu::semiempirical::internal::dftb2
