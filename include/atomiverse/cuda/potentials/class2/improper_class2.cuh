/// @file cuda/potentials/class2/improper_class2.cuh
/// @brief LAMMPS `improper_style class2` on CUDA (single GPU): the law of
///        `potentials/class2/terms.h`, one thread per tuple.
///        A 4-body style on the Dihedral kind (as `PeriodicTorsion` for
///        impropers); its energy is `energy_improper`.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "atomiverse/cuda/potentials/dihedral.cuh"
#include "atomiverse/potentials/class2/coefficients.h"

namespace ATV::cuda {

/// @brief Evaluate the class2 improper energy, forces and virial.
class ImproperClass2 final : public Dihedral {
  public:
    /// @brief rRESPA: computes on the `improper` level (LAMMPS `level_improper`).
    std::optional<ATV::md::RespaTerm> respa_term() const override {
        return ATV::md::RespaTerm::improper;
    }
    /// @brief Construct the evaluator from topology-type coefficients.
    /// @param rows Coefficients in run units keyed by the original topology
    ///        type ID (the CPU `ImproperClass2` rows).
    explicit ImproperClass2(std::vector<ImproperClass2Coeff> rows);
    ~ImproperClass2() override;
    ImproperClass2(ImproperClass2&&) noexcept;
    ImproperClass2& operator=(ImproperClass2&&) noexcept;

    std::string name() const override { return "improper/class2"; }
    bool graph_capturable() const override { return true; }

    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    std::vector<ImproperClass2Coeff> rows_;
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ATV::cuda
