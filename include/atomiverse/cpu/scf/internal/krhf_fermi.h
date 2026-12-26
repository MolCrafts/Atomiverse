#pragma once

#include <optional>
#include <vector>

namespace ATV::cpu::scf::internal {

/// Spin-summed occupations of retained bands, grouped by k, and per-cell totals.
struct KrhfFilling {
    std::vector<std::vector<double>> occupations;
    std::optional<double> mu;
    double entropy = 0;
    double electrons = 0;
};

void require_krhf_width(double sigma_ha);

/// Solve for one chemical potential on the full mesh at positive kBT [Ha].
/// Reuse the flattened spectrum and output blocks across SCF iterations.
void krhf_fermi(const std::vector<std::vector<double>>& eps, int pairs,
                double sigma, std::vector<double>& spectrum,
                KrhfFilling& result);

} // namespace ATV::cpu::scf::internal
