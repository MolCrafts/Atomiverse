#include "atomiverse/cuda/gpw/internal/spectra.cuh"

#include "atomiverse/cpu/gpw/internal/gpw_geometry.h"
#include "atomiverse/cuda/device/compat/thrust/copy.h"
#include "atomiverse/cuda/device/error.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ATV::cuda::gpw::internal {

FrozenPath::FrozenPath(cudaStream_t stream,
                       const cpu::gpw::internal::GpwGeometry& geometry,
                       const cpu::gpw::Bands& path, double eps, double lindep,
                       int alpha, int beta, bool metallic)
    : points_(path.kfrac), bands_(path.n_bands), alpha_(alpha), beta_(beta),
      metallic_(metallic) {
    using namespace cpu::gpw::internal;
    if (alpha < 1 || beta < 0 || bands_ < std::max(alpha, beta))
        throw std::invalid_argument("GPW path must cover occupied bands");
    if (points_.empty()) {
        cpu::gpw::Bands diamond;
        diamond.set_diamond_path();
        points_ = std::move(diamond.kfrac);
    }
    const int mesh[]{1, 1, 1};
    const auto points = sample_kpoints(mesh, false, points_,
                                       std::vector<double>(points_.size(), 1));
    const auto& ao = geometry.ao;
    // Match CPU Bands::compute screening, independent of the SCF mesh.
    constexpr double screen = 1e-12;
    std::vector<CplxMatrix> overlap, h0;
    build_overlap_kinetic_k(ao.basis, ao.radii, geometry.cell.data(), ao.mimg,
                            screen, points, overlap, h0);
    add_nonlocal_kb_k(h0, ao.basis, geometry.atoms, ao.radii,
                      geometry.cell.data(), ao.mimg, screen, points);
    std::vector<KOrth> orth;
    orth.reserve(points.size());
    for (const auto& s : overlap) {
        orth.emplace_back(s, lindep);
        const int rank = orth.back().X.shape()[1];
        if (rank < std::max(alpha, beta))
            throw std::runtime_error(
                "GPW path has insufficient occupied rank at k #"
                + std::to_string(ranks_.size()));
        ranks_.push_back(rank);
    }
    bands_ = std::min(bands_, ao.nb());
    const auto grid =
        build_kpoint_basis_grid(geometry.grid, ao.basis, points, eps);
    weight_ = grid.weight;
    basis_ = std::make_unique<KpointBasisDevice>(stream, grid);
    projection_ = std::make_unique<KpointBands>(*basis_, orth, h0);
    ranks_device_.assign(ranks_.begin(), ranks_.end());
    info_.resize(points.size() * (beta ? 2 : 1));
    levels_.resize(info_.size() * bands_);
    if (!metallic)
        edges_.resize(1);
}

void FrozenPath::enqueue(const double* potential,
                         const double* potential_beta) {
    if (bool(beta_) != bool(potential_beta))
        throw std::invalid_argument("GPW path requires one potential per spin");
    auto* levels = levels_.data().get();
    auto* info = info_.data().get();
    projection_->solve(potential, weight_, bands_, levels, info);
    if (beta_)
        projection_->solve(potential_beta, weight_, bands_,
                           levels + points_.size() * bands_,
                           info + points_.size());
    if (!metallic_)
        band_edges(basis_->stream(), levels, basis_->nk(), bands_, bands_,
                   ranks_device_.data().get(), alpha_, beta_,
                   edges_.data().get());
}

cpu::gpw::BandsResult
FrozenPath::retrieve(const cpu::gpw::GpwResult& scf) const {
    ATV_CUDA_CHECK(cudaStreamSynchronize(basis_->stream()));
    std::vector<int> info(info_.size());
    thrust::copy(info_.begin(), info_.end(), info.begin());
    if (std::any_of(info.begin(), info.end(),
                    [](int code) { return code != 0; }))
        throw std::runtime_error("GPW frozen path eigensolve failed");
    std::vector<double> levels(levels_.size());
    thrust::copy(levels_.begin(), levels_.end(), levels.begin());
    cpu::gpw::BandsResult result;
    result.scf_converged = scf.converged;
    result.energy_ha = scf.e_total;
    result.e_fermi_ha = metallic_ ? scf.e_fermi : 0;
    result.kfrac = points_;
    result.nspin = beta_ ? 2 : 1;
    for (size_t row = 0; row < info.size(); ++row) {
        auto& spin = row < points_.size() ? result.eigenvalues_ha
                                          : result.eigenvalues_beta_ha;
        auto first = levels.begin() + row * bands_;
        spin.emplace_back(
            first, first + std::min(bands_, ranks_[row % points_.size()]));
    }
    if (!metallic_) {
        const BandEdges edges = edges_[0];
        if (edges.cbm_k >= 0) {
            result.e_vbm_ha = edges.vbm;
            result.e_cbm_ha = edges.cbm;
            result.gap_ha = edges.cbm - edges.vbm;
            result.vbm_k = edges.vbm_k;
            result.cbm_k = edges.cbm_k;
            result.vbm_band = edges.vbm_band;
            result.cbm_band = edges.cbm_band;
        }
    }
    return result;
}

MeshDos::MeshDos(cudaStream_t stream, const cpu::gpw::Dos& dos, int stride,
                 std::span<const int> ranks, int alpha, int beta)
    : stream_(stream), dos_(dos), stride_(stride), alpha_(alpha), beta_(beta) {
    if (ranks.empty() || alpha < 1 || beta < 0 || dos.n_bins < 2
        || dos.n_bands < 0 || !(dos.sigma_ha > 0)
        || !std::isfinite(dos.sigma_ha))
        throw std::invalid_argument("Invalid GPW mesh DOS dimensions or width");
    dos_.n_bands =
        dos.n_bands ? std::min(dos.n_bands, ranks.front()) : ranks.front();
    for (int rank : ranks)
        if (rank > stride
            || std::min(rank, dos_.n_bands) < std::max(alpha, beta))
            throw std::invalid_argument("GPW mesh DOS rank must cover occupied "
                                        "bands and fit the level stride");
    ranks_.assign(ranks.begin(), ranks.end());
    edges_.resize(1);
    data_.resize(size_t(dos.n_bins) * (beta ? 4 : 2) + (beta ? 3 : 1));
}

void MeshDos::enqueue(const double* levels, const double* weights,
                      const double* fermi) {
    auto* edge = edges_.data().get();
    const int nk = ranks_.size();
    const auto* ranks = ranks_.data().get();
    band_edges(stream_, levels, nk, stride_, dos_.n_bands, ranks, alpha_, beta_,
               edge);
    auto* grid = data_.data().get();
    auto* total = grid + dos_.n_bins;
    auto* channels = total + dos_.n_bins;
    gaussian_dos(stream_, levels, weights, beta_ ? 2 : 1, nk, stride_,
                 dos_.n_bands, ranks, dos_.sigma_ha, dos_.n_bins, dos_.e_min_ha,
                 dos_.e_max_ha, fermi ? fermi : &edge->vbm, grid,
                 beta_ ? channels : nullptr, total,
                 channels + (beta_ ? 2 * size_t(dos_.n_bins) : 0));
}

cpu::gpw::DosResult
MeshDos::retrieve(const cpu::gpw::GpwResult& scf,
                  std::array<double, 2>& spin_counts) const {
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    const BandEdges edges = edges_[0];
    cpu::gpw::DosResult result;
    result.scf_converged = scf.converged;
    result.scf_energy_ha = scf.e_total;
    result.e_fermi_ha = scf.e_fermi;
    result.n_kpts = ranks_.size();
    result.n_bands = dos_.n_bands;
    result.nspin = beta_ ? 2 : 1;
    result.e_vbm_ha = edges.vbm;
    if (edges.cbm_k >= 0) {
        result.e_cbm_ha = edges.cbm;
        result.gap_ha = edges.cbm - edges.vbm;
    } else if (!beta_) {
        result.e_cbm_ha = edges.vbm;
    }
    std::vector<double> data(data_.size());
    thrust::copy(data_.begin(), data_.end(), data.begin());
    auto first = data.begin();
    auto unpack = [&](auto& curve) {
        curve.assign(first, first + dos_.n_bins);
        first += dos_.n_bins;
    };
    unpack(result.energy_ha);
    unpack(result.dos);
    if (beta_) {
        unpack(result.dos_alpha);
        unpack(result.dos_beta);
    }
    result.n_elec_to_vbm = first[0];
    spin_counts =
        beta_ ? std::array{first[1], first[2]} : std::array<double, 2>{};
    return result;
}
} // namespace ATV::cuda::gpw::internal
