#pragma once
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_data/ts_neutral.h"
#include "atomiverse/cpu/scf/internal/becke_grid.h"
#include "atomiverse/cpu/scf/tkatchenko_scheffler.h"
#include "atomiverse/cuda/scf/internal/ts_pairs.cuh"
#include "atomiverse/cuda/scf/internal/ts_response.cuh"

namespace ATV::cuda::scf::internal
{
class TsGrid
{
  public:
    TsGrid(const cpu::Frame& frame, double sr, double damping);
    TsGrid(const TsGrid&) = delete;
    TsGrid& operator=(const TsGrid&) = delete;
    ~TsGrid();
    void prepare(const SCFWorkspace& /*w*/, cudaStream_t /*s*/);
    void evaluate(const SCFWorkspace& /*w*/);
    [[nodiscard]] cpu::scf::TkatchenkoScheffler::Correction retrieve() const;

  private:
    using Neutral = cpu::scf::internal::NeutralAtom;
    using Atom = dispersion::internal::TsAtom;
    cudaStream_t stream{};
    cudaEvent_t ready{};
    double* output{};
    Atom* params{};
    TsContribution* contributions{};
    double sr_, damping_;
    TsResponse response;
    thrust::device_vector<Neutral::View> neutral;
    thrust::device_vector<Neutral::Sample> samples;
    thrust::device_vector<double> tangent;
    thrust::device_vector<cpu::scf::internal::BeckeGrid::Pair> pairs;
    thrust::device_vector<cpu::scf::GridPoint> points, templates;
    thrust::device_vector<int> starts, offsets;
    thrust::device_vector<Atom> free_atoms, scaled;
    thrust::device_vector<TsContribution> terms;
    thrust::device_vector<int> invalid;
    thrust::device_vector<double> volumes, gradient, phi, product, potential, adjustments;
};
} // namespace ATV::cuda::scf::internal
