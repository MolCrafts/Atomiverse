/// @file cpu/planewave/internal/restricted_bands.cpp
/// @brief RestrictedBands: one Fermi level across the restricted k mesh.
#include "atomiverse/cpu/planewave/internal/restricted_bands.h"
#include "atomiverse/cpu/planewave/pw_solver.h"
#include "atomiverse/cpu/planewave/rounded_units.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ATV {
namespace cpu {
namespace pw {
namespace internal {

RestrictedBands::RestrictedBands(std::size_t points)
    : energies_(points), offsets_(points) {}

void RestrictedBands::store(std::size_t point,
                            std::span<const AccReal> eigenvalues, int bands) {
    if (bands < 0)
        throw std::invalid_argument("RestrictedBands: negative band count");
    auto& row = energies_.at(point);
    const auto count = std::min(eigenvalues.size(), std::size_t(bands));
    row.assign(eigenvalues.begin(), eigenvalues.begin() + count);
}

AccReal RestrictedBands::refine_mu(std::span<const AccReal> spectrum,
                                   std::span<const AccReal> weights,
                                   AccReal electrons, AccReal width,
                                   AccReal mu) {
    if (spectrum.size() != weights.size() || !(width > 0))
        throw std::invalid_argument(
            "RestrictedBands: invalid FD weights or width");
    // A 1e-10 error in N can dominate small force components even after
    // the density converges. One Newton correction uses w dN/dmu.
    AccReal residual = -electrons, slope = 0;
    for (std::size_t i = 0; i < spectrum.size(); ++i) {
        const auto f = electronic::smear_f_spinor(
            spectrum[i], mu, width, electronic::Smearing::fermi_dirac);
        const auto charge = 2 * weights[i] * f;
        residual += charge;
        slope += charge * (1 - f);
    }
    // Stay inside the linear regime. A saturated spectrum can have a
    // vanishing derivative and no resolvable chemical potential.
    return std::abs(residual) < slope * 1e-3 ? mu - width * (residual / slope)
                                             : mu;
}

void RestrictedBands::fill(std::span<const AccReal> weights, int electrons,
                           AccReal width_ha, electronic::Smearing kind,
                           int order) {
    if (weights.size() != energies_.size())
        throw std::invalid_argument("RestrictedBands: one weight per k-point");
    std::vector<AccReal> spectrum, band_weights;
    for (std::size_t k = 0; k < energies_.size(); ++k) {
        const auto& row = energies_[k];
        offsets_[k] = spectrum.size();
        spectrum.insert(spectrum.end(), row.begin(), row.end());
        band_weights.insert(band_weights.end(), row.size(), weights[k]);
    }
    mu_ha_ = electronic::find_fermi_level(spectrum, band_weights, electrons,
                                          width_ha, kind, order);
    if (kind == electronic::Smearing::fermi_dirac)
        mu_ha_ = refine_mu(spectrum, band_weights, electrons, width_ha, mu_ha_);
    // Mesh order is shared by the Fermi solve, the density and the CUDA
    // occupation upload.
    auto filled = electronic::fill_occupations(spectrum, band_weights, mu_ha_,
                                               width_ha, kind, order);
    occupations_ = std::move(filled.occ);
    n_occ_ = filled.n_occ;
    entropy_energy_ha_ = -width_ha * filled.entropy;
    band_energy_ha_ = 0;
    for (std::size_t i = 0; i < spectrum.size(); ++i)
        band_energy_ha_ += band_weights[i] * spectrum[i] * occupations_[i];
}

std::span<const AccReal>
RestrictedBands::occupation_row(std::size_t point) const {
    const auto count = energies_.at(point).size();
    if (offsets_[point] + count > occupations_.size())
        throw std::logic_error("RestrictedBands: fill() before reading "
                               "occupations");
    return std::span<const AccReal>(occupations_)
        .subspan(offsets_[point], count);
}

void RestrictedBands::publish(PWResult& result, AccReal ks_energy_ha) const {
    result.energy_ha = ks_energy_ha + entropy_energy_ha_;
    result.energy = result.energy_ha / rounded_units::rydberg_to_hartree;
    result.e_fermi = mu_ha_ / rounded_units::rydberg_to_hartree;
    result.n_elec_occ = n_occ_;
    result.e_entropy = entropy_energy_ha_ / rounded_units::rydberg_to_hartree;
}

} // namespace internal
} // namespace pw
} // namespace cpu
} // namespace ATV
