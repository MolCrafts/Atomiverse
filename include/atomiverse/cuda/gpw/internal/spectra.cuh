#pragma once

#include "atomiverse/cpu/gpw/bands_dos.h"
#include "atomiverse/cuda/device/compat/thrust/device_vector.h"
#include "atomiverse/cuda/gpw/internal/kpoint_bands.cuh"
#include "atomiverse/cuda/gpw/internal/kpoint_dos.cuh"

namespace ATV::cuda::gpw::internal {

/// Setup owns path geometry and all scratch. Enqueue takes device KS
/// potentials in Ha rebuilt from the final physical density of each spin.
class FrozenPath {
  public:
    FrozenPath(cudaStream_t stream,
               const cpu::gpw::internal::GpwGeometry& geometry,
               const cpu::gpw::Bands& path, double eps, double lindep,
               int alpha, int beta, bool metallic);
    void enqueue(const double* potential, const double* potential_beta);
    cpu::gpw::BandsResult retrieve(const cpu::gpw::GpwResult& scf) const;

  private:
    std::vector<std::array<double, 3>> points_;
    int bands_, alpha_, beta_;
    bool metallic_;
    double weight_;
    std::vector<int> ranks_;
    std::unique_ptr<KpointBasisDevice> basis_;
    std::unique_ptr<KpointBands> projection_;
    thrust::device_vector<int> ranks_device_, info_;
    thrust::device_vector<double> levels_;
    thrust::device_vector<BandEdges> edges_;
};

/// Mesh levels have [spin][k][stride] layout. Device weights are the
/// normalized SCF quadrature. Supply the device chemical potential for
/// smeared occupations, otherwise the device VBM is the integration limit.
class MeshDos {
  public:
    MeshDos(cudaStream_t stream, const cpu::gpw::Dos& dos, int stride,
            std::span<const int> ranks, int alpha, int beta);
    void enqueue(const double* levels, const double* weights,
                 const double* fermi);
    cpu::gpw::DosResult retrieve(const cpu::gpw::GpwResult& scf,
                                 std::array<double, 2>& spin_counts) const;

  private:
    cudaStream_t stream_;
    cpu::gpw::Dos dos_;
    int stride_, alpha_, beta_;
    thrust::device_vector<int> ranks_;
    thrust::device_vector<BandEdges> edges_;
    thrust::device_vector<double> data_;
};
} // namespace ATV::cuda::gpw::internal
