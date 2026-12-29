#pragma once

#include <array>
#include <vector>

#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/replica/internal/band_rows.h"

namespace ATV::cpu::path::internal
{

/// Options and endpoints of a string, on either backend.
void validate_string(int n_images, double step, BigInt max_iter, double f_tol);
void validate_endpoints(const Frame& start, const Frame& end, bool allow_fixed = false);

using Positions = std::array<const StorageReal*, 3>;
using Forces = std::array<const AccReal*, 3>;

// The unnormalized chord is overwritten with the normal force, in atom-major order.
double string_chord(const cpu::internal::BandRows& rows, Positions prev, Positions next, std::vector<double>& chord);
double project_normal(const cpu::internal::BandRows& rows, Forces force, double chord2, std::vector<double>& chord);

// Project a single evaluated snapshot. Redistribute separately so the caller
// can accept that snapshot without committing the trial step.
class StringBand
{
  public:
    void prepare(const std::vector<Frame>& images, const cpu::internal::BandRows& rows, bool copy_interior);
    void project(const std::vector<Frame>& images, const cpu::internal::BandRows& rows, double step, double f_tol,
                 ConvergenceMetrics& metrics);
    void redistribute(std::vector<Frame>& images, const cpu::internal::BandRows& rows);
    [[nodiscard]] std::vector<double> projected_force(int i) const;

  private:
    std::vector<Positions> positions_;
    std::vector<Forces> forces_;
    std::vector<std::vector<StorageReal>> evolved_;
    std::vector<double> arc_;
    std::vector<std::vector<double>> projections_;
};

} // namespace ATV::cpu::path::internal
