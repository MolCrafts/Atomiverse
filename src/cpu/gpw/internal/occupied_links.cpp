/// @file cpu/gpw/internal/occupied_links.cpp
/// @brief Overlaps between occupied Bloch states at neighbouring k-points.

#include "atomiverse/cpu/gpw/internal/occupied_links.h"

#include "atomiverse/cpu/linalg/orbital_tangent.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include <xtensor/views/xview.hpp>

namespace ATV::cpu::gpw::internal {

linalg::CplxMatrix occupied_columns(const linalg::CplxMatrix& orbitals,
                                    int n_occ) {
    if (n_occ < 1 || orbitals.shape(1) < std::size_t(n_occ))
        throw std::invalid_argument(
            "GPW: fewer Bloch orbitals than occupied bands at a k-point");
    return xt::view(orbitals, xt::all(), xt::range(0, n_occ));
}

OccupiedLinks::OccupiedLinks(const GpwGeometry& geometry,
                             const std::vector<std::array<double, 3>>& k_frac,
                             std::vector<KpointLink> links, double screen)
    : links_(std::move(links)) {
    std::vector<FourierOverlapLink> steps;
    steps.reserve(links_.size());
    for (const auto& link : links_)
        steps.push_back({k_frac.at(link.ket), link.b_bohr});
    const auto& ao = geometry.ao;
    const auto operators = build_fourier_overlap_links(
        ao.basis, ao.radii, geometry.cell.data(), ao.mimg, screen, steps);
    const auto n = static_cast<std::size_t>(ao.nb());
    for (const auto& values : operators) {
        auto& matrix =
            basis_.emplace_back(linalg::CplxMatrix::from_shape({n, n}));
        std::copy(values.begin(), values.end(), matrix.begin());
    }
}

std::vector<linalg::CplxMatrix>
OccupiedLinks::overlaps(const std::vector<linalg::CplxMatrix>& orbitals,
                        int n_occ) const {
    std::vector<linalg::CplxMatrix> occupied;
    occupied.reserve(orbitals.size());
    for (const auto& c : orbitals)
        occupied.push_back(occupied_columns(c, n_occ));
    std::vector<linalg::CplxMatrix> out;
    out.reserve(links_.size());
    for (std::size_t l = 0; l < links_.size(); ++l) {
        const auto& bra = occupied.at(links_[l].bra);
        const auto& ket = occupied.at(links_[l].ket);
        if (bra.shape(0) != basis_[l].shape(0)
            || ket.shape(0) != basis_[l].shape(1))
            throw std::invalid_argument("GPW: orbital and basis size differ");
        out.push_back(linalg::c_dagger_mul(bra, linalg::c_mul(basis_[l], ket)));
    }
    return out;
}

} // namespace ATV::cpu::gpw::internal
