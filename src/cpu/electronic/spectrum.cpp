/// @file cpu/electronic/spectrum.cpp
/// @brief Band edges, density of states and band path.

#include "atomiverse/cpu/electronic/spectrum.h"

#include "atomiverse/core/units.h"

#include <cmath>
#include <stdexcept>

namespace ATV::cpu::electronic {

void BandEdges::scan(const std::vector<std::vector<double>>& eigenvalues,
                     int n_occ, int spin) {
    if (eigenvalues.empty())
        throw std::invalid_argument("BandEdges: empty spectrum");
    if (n_occ < 0)
        throw std::invalid_argument("BandEdges: n_occ < 0");
    const auto occ = static_cast<std::size_t>(n_occ);
    const auto edge = [&](const std::vector<double>& row, std::size_t ik,
                          std::size_t band) {
        if (!std::isfinite(row[band]))
            throw std::invalid_argument("BandEdges: nonfinite band edge");
        return BandEdge{row[band], static_cast<int>(ik), static_cast<int>(band),
                        spin};
    };
    for (std::size_t ik = 0; ik < eigenvalues.size(); ++ik) {
        const auto& row = eigenvalues[ik];
        if (row.size() < occ)
            throw std::invalid_argument(
                "BandEdges: fewer bands than occupied states at a k-point");
        if (occ > 0) {
            const auto top = edge(row, ik, occ - 1);
            if (valence.k < 0 || top.energy > valence.energy)
                valence = top;
        }
        if (row.size() > occ) {
            const auto bottom = edge(row, ik, occ);
            if (conduction.k < 0 || bottom.energy < conduction.energy)
                conduction = bottom;
        }
    }
}

double BandEdges::gap() const {
    if (valence.k < 0 || conduction.k < 0)
        throw std::invalid_argument(
            "BandEdges: a gap needs occupied and empty states. Raise n_bands "
            "above the number of occupied bands");
    return conduction.energy - valence.energy;
}

void gaussian_dos(const std::vector<double>& eigenvalues,
                  const std::vector<double>& weights, double e_min,
                  double e_max, int n_bins, double sigma,
                  std::vector<double>& energy, std::vector<double>& dos,
                  double spin_degeneracy) {
    if (eigenvalues.size() != weights.size())
        throw std::invalid_argument(
            "gaussian_dos: eigenvalues/weights size mismatch");
    if (n_bins < 2)
        throw std::invalid_argument("gaussian_dos: n_bins < 2");
    if (!(sigma > 0))
        throw std::invalid_argument("gaussian_dos: sigma must be > 0");
    if (!(e_max > e_min))
        throw std::invalid_argument("gaussian_dos: need e_max > e_min");
    if (!(spin_degeneracy > 0))
        throw std::invalid_argument(
            "gaussian_dos: spin_degeneracy must be > 0");

    energy.resize(static_cast<std::size_t>(n_bins));
    dos.resize(static_cast<std::size_t>(n_bins));
    const double de = (e_max - e_min) / (n_bins - 1);
    const double pref = spin_degeneracy / (std::sqrt(2 * units::pi) * sigma);
    const double inv_2s2 = 1 / (2 * sigma * sigma);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (eigenvalues.size() * n_bins      \
                                                  >= 32768)
#endif
    for (int i = 0; i < n_bins; ++i) {
        energy[i] = e_min + de * i;
        double sum = 0;
        for (std::size_t n = 0; n < eigenvalues.size(); ++n) {
            const double x = energy[i] - eigenvalues[n];
            sum += weights[n] * pref * std::exp(-x * x * inv_2s2);
        }
        dos[i] = sum;
    }
}

double integrate_dos_to(const std::vector<double>& energy,
                        const std::vector<double>& dos, double e_cut) {
    if (energy.size() != dos.size())
        throw std::invalid_argument(
            "integrate_dos_to: energy/dos size mismatch");
    if (energy.size() < 2)
        throw std::invalid_argument("integrate_dos_to: need >= 2 bins");
    if (std::isnan(e_cut))
        throw std::invalid_argument("integrate_dos_to: NaN cutoff");
    for (std::size_t i = 0; i < energy.size(); ++i) {
        if (!std::isfinite(energy[i]) || (i && energy[i] <= energy[i - 1]))
            throw std::invalid_argument("integrate_dos_to: expected finite, "
                                        "strictly increasing energies");
        if (!std::isfinite(dos[i]))
            throw std::invalid_argument(
                "integrate_dos_to: expected finite DOS");
    }
    double total = 0;
    for (std::size_t i = 0; i + 1 < energy.size() && energy[i] <= e_cut; ++i) {
        const double width = energy[i + 1] - energy[i];
        if (energy[i + 1] <= e_cut) {
            total += 0.5 * (dos[i] + dos[i + 1]) * width;
            continue;
        }
        const double t = (e_cut - energy[i]) / width;
        const double at_cut = dos[i] + t * (dos[i + 1] - dos[i]);
        total += 0.5 * (dos[i] + at_cut) * (e_cut - energy[i]);
    }
    return total;
}

std::vector<std::array<double, 3>> fcc_band_path(int n_seg) {
    if (n_seg < 2)
        throw std::invalid_argument("fcc_band_path: n_seg must be >= 2");
    constexpr std::array<std::array<double, 3>, 6> corners{{
        {0, 0, 0},            // Γ
        {0.5, 0, 0.5},        // X
        {0.5, 0.25, 0.75},    // W
        {0.5, 0.5, 0.5},      // L
        {0, 0, 0},            // Γ
        {0.375, 0.375, 0.75}, // K
    }};
    std::vector<std::array<double, 3>> path{corners[0]};
    for (std::size_t s = 0; s + 1 < corners.size(); ++s)
        for (int i = 1; i < n_seg; ++i) {
            const double t = double(i) / (n_seg - 1);
            auto& point = path.emplace_back();
            for (int d = 0; d < 3; ++d)
                point[d] =
                    corners[s][d] + t * (corners[s + 1][d] - corners[s][d]);
        }
    return path;
}

} // namespace ATV::cpu::electronic
