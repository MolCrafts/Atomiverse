#pragma once

#include "atomiverse/cpu/observe/lowdin.h"

namespace ATV::cpu::internal {

// One fixed determinant. Retain the metric with the solve, never Frame data.
// Rebuild the AO-to-atom map for every observation.
class LowdinAnalysis {
  public:
    explicit LowdinAnalysis(const scf::MeanFieldOutputs& outputs);
    std::vector<double> charge(const Frame& frame) const;
    std::vector<double> spin(const Frame& frame) const;

  private:
    scf::MeanFieldOutputs outputs;
    scf::RealMatrix transform_;
    std::vector<double> populations(const Frame& frame,
                                    const scf::RealMatrix& density) const;
};

} // namespace ATV::cpu::internal
