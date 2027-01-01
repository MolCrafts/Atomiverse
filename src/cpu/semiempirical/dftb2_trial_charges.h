/// @file src/cpu/semiempirical/dftb2_trial_charges.h
/// @brief Frozen charge response of a DFTB2 k mesh.
#pragma once

#include "dftb2_hamiltonian.h"

#include <cstddef>
#include <vector>

#include "atomiverse/cpu/semiempirical/internal/dftb2_filling.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_gamma_lattice.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{

/// Storage persists across launches. The first rejected iterate of each
/// geometry supplies the spectrum for its frozen charge response.
class TrialCharges
{
  public:
    void prepare(std::size_t nk, std::size_t bands, std::size_t atoms);
    void reset() { factored_ = false; }
    CplxMatrix* orbitals(std::size_t k) { return basis_.empty() || factored_ ? nullptr : &basis_[k]; }

    void screen(const Dftb2Filling& filling, double mu, const std::vector<std::vector<double>>& eps,
                const std::vector<int>& ao0, const GammaLattice& gam, const std::vector<double>& dq,
                std::vector<double>& dq_out);

  private:
    void factor(const Dftb2Filling& filling, double mu, const std::vector<std::vector<double>>& eps,
                const std::vector<int>& ao0, const GammaLattice& gam);

    std::vector<CplxMatrix> basis_;
    CplxMatrix scaled_, left_, right_;
    linalg::RealMatrix response_, lu_;
    std::vector<double> slope_, factors_;
    std::vector<int> pivots_;
    bool factored_ = false;
};

} // namespace ATV::cpu::semiempirical::internal::dftb2
