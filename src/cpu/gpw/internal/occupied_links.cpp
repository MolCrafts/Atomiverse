/// @file cpu/gpw/internal/occupied_links.cpp
/// @brief Overlaps between occupied Bloch states at neighbouring k-points.

#include "atomiverse/cpu/gpw/internal/occupied_links.h"

#include "atomiverse/cpu/electronic/spectrum.h"
#include "atomiverse/cpu/gpw/gpw.h"
#include "atomiverse/cpu/linalg/orbital_tangent.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include <xtensor/views/xview.hpp>

namespace ATV::cpu::gpw::internal
{

void require_isolated_manifold(const GpwResult& result, int n_up, std::optional<int> n_down, double resolution)
{
    electronic::BandEdges edges;
    for (int spin = 0; spin < (n_down ? 2 : 1); ++spin)
    {
        const auto& levels = spin == 0 ? result.eps_k : result.eps_k_beta;
        const auto& orbitals = spin == 0 ? result.C_k : result.C_k_beta;
        const int count = spin == 0 ? n_up : *n_down;
        if (result.n_kpts < 1 || std::cmp_not_equal(levels.size(), result.n_kpts) ||
            levels.size() != result.k_frac.size() || orbitals.size() != levels.size())
            throw std::runtime_error("GPW: incomplete k-point spectrum");
        for (std::size_t k = 0; k < levels.size(); ++k)
        {
            if (levels[k].size() != orbitals[k].shape(1))
                throw std::runtime_error("GPW: incomplete Bloch eigensystem");
            if (std::cmp_less_equal(levels[k].size(), count))
                throw std::invalid_argument("GPW: need an empty band at every k-point, enlarge the basis");
        }
        edges.scan(levels, count, spin);
    }
    if (edges.gap() <= resolution)
        throw std::invalid_argument("GPW: localization requires a positive indirect gap above the SCF tolerance");
}

linalg::CplxMatrix occupied_columns(const linalg::CplxMatrix& orbitals, int n_occ)
{
    if (n_occ < 1 || orbitals.shape(1) < static_cast<std::size_t>(n_occ))
        throw std::invalid_argument("GPW: fewer Bloch orbitals than occupied bands at a k-point");
    return xt::view(orbitals, xt::all(), xt::range(0, n_occ));
}

OccupiedLinks::OccupiedLinks(const GpwGeometry& geometry, const std::vector<std::array<double, 3>>& k_frac,
                             std::vector<KpointLink> links, double screen)
    : links_(std::move(links))
{
    std::vector<FourierOverlapLink> steps;
    steps.reserve(links_.size());
    for (const auto& link : links_)
        steps.push_back({k_frac.at(link.ket), link.b_bohr});
    const auto& ao = geometry.ao;
    const auto operators =
        build_fourier_overlap_links(ao.basis, ao.radii, geometry.cell.data(), ao.mimg, screen, steps);
    const auto n = static_cast<std::size_t>(ao.nb());
    for (const auto& values : operators)
    {
        auto& matrix = basis_.emplace_back(linalg::CplxMatrix::from_shape({n, n}));
        std::ranges::copy(values, matrix.begin());
    }
}

std::vector<linalg::CplxMatrix> OccupiedLinks::overlaps(const std::vector<linalg::CplxMatrix>& orbitals,
                                                        int n_occ) const
{
    std::vector<linalg::CplxMatrix> occupied;
    occupied.reserve(orbitals.size());
    for (const auto& c : orbitals)
        occupied.push_back(occupied_columns(c, n_occ));
    std::vector<linalg::CplxMatrix> out;
    out.reserve(links_.size());
    for (std::size_t l = 0; l < links_.size(); ++l)
    {
        const auto& bra = occupied.at(links_[l].bra);
        const auto& ket = occupied.at(links_[l].ket);
        if (bra.shape(0) != basis_[l].shape(0) || ket.shape(0) != basis_[l].shape(1))
            throw std::invalid_argument("GPW: orbital and basis size differ");
        out.push_back(linalg::c_dagger_mul(bra, linalg::c_mul(basis_[l], ket)));
    }
    return out;
}

} // namespace ATV::cpu::gpw::internal
