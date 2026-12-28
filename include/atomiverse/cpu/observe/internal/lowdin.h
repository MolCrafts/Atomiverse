#pragma once

#include "atomiverse/cpu/observe/lowdin.h"
#include "atomiverse/cpu/scf/basis_data/basis_table.h"

namespace ATV::cpu::internal
{

// One fixed determinant. Retain the metric with the solve, never Frame data.
// Rebuild the AO-to-atom map for every observation.
class LowdinAnalysis
{
  public:
    explicit LowdinAnalysis(const scf::MeanFieldOutputs& outputs,
                            const std::vector<scf::basis_data::AtomEcp>* ecp = nullptr);
    [[nodiscard]] std::vector<double> charge(const Frame& frame) const;
    [[nodiscard]] std::vector<double> spin(const Frame& frame) const;

  private:
    scf::MeanFieldOutputs outputs;
    const std::vector<scf::basis_data::AtomEcp>* table;
    scf::RealMatrix transform_;
    [[nodiscard]] std::vector<double> populations(const Frame& frame, const scf::RealMatrix& density) const;
};

} // namespace ATV::cpu::internal
