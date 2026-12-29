#pragma once

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/task/task_spec.h"
#include <array>
#include <memory>
#include <span>

namespace ATV::cuda::internal
{

/// One fixed-topology work iterator. The caller compares the complete topology
/// before each run, including atom order and raw bond types.
class HarmonicEndpointWork
{
  public:
    HarmonicEndpointWork();
    ~HarmonicEndpointWork();

    /// Pinned x, y, z columns available after the first bonded run.
    std::span<StorageReal> staging();

    /// Measure both potential energies in run units on one snapshot.
    std::array<double, 2> run(const cpu::Frame& frame, const std::vector<cpu::task::BondHarmonicParams>& a,
                              const std::vector<cpu::task::BondHarmonicParams>& b,
                              std::span<const StorageReal> coordinates = {});

  private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ATV::cuda::internal
