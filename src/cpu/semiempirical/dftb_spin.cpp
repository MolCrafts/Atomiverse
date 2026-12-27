/// @file src/cpu/semiempirical/dftb_spin.cpp
/// HOAO collapse of shell-resolved collinear DFTB spin constants (private).
#include "atomiverse/cpu/semiempirical/internal/dftb_spin.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

#include "atomiverse/core/units.h"

namespace ATV {
namespace cpu {
namespace semiempirical {
namespace internal {

void ShellSpin::append(int z, int nao,
                       const std::vector<basis_data::DftbSpinConstant>& table) {
    const auto row = std::find_if(table.begin(), table.end(),
                                  [z](const auto& r) { return r.z == z; });
    if (row == table.end() || (nao != 1 && nao != 4)
        || row->n_shell != (nao == 1 ? 1 : 2))
        throw std::invalid_argument(
            "DFTB2: supply spin_w_ha for all active shells of Z="
            + std::to_string(z));
    std::array<double, 4> block;
    int count = 0;
    for (int i = 0; i < row->n_shell; ++i)
        for (int j = 0; j < row->n_shell; ++j) {
            const double w = row->w_ha[i][j] * units::kHartreeInEv;
            if (!std::isfinite(w) || row->w_ha[i][j] != row->w_ha[j][i])
                throw std::invalid_argument(
                    "DFTB2: spin_w_ha must be finite and symmetric");
            block[count++] = w;
        }
    w_ev.insert(w_ev.end(), block.begin(), block.begin() + count);
    for (int i = 0; i < nao; ++i)
        ao_shell.push_back(offset.back() + (i != 0));
    offset.push_back(offset.back() + row->n_shell);
    shift.resize(offset.back());
}

void ShellSpin::contract(const std::vector<double>& spin) {
    std::size_t k = 0;
    for (std::size_t a = 1; a < offset.size(); ++a)
        for (int i = offset[a - 1]; i < offset[a]; ++i) {
            shift[i] = 0;
            for (int j = offset[a - 1]; j < offset[a]; ++j)
                shift[i] += w_ev[k++] * spin[j];
        }
}

void collapse_spin_w_ev(
    const std::vector<basis_data::DftbSpinConstant>& spin_w_ha,
    std::span<const int> z_per_atom, std::vector<double>& out) {
    if (spin_w_ha.empty())
        throw std::invalid_argument(
            "collapse_spin_w_ev: empty spin constant table");

    out.resize(z_per_atom.size());
    for (std::size_t a = 0; a < z_per_atom.size(); ++a) {
        const int z = z_per_atom[a];
        const basis_data::DftbSpinConstant* row = nullptr;
        for (const auto& r : spin_w_ha) {
            if (r.z == z) {
                row = &r;
                break;
            }
        }
        if (row == nullptr)
            throw std::invalid_argument(
                "collapse_spin_w_ev: no spin constant for Z="
                + std::to_string(z));
        double w_ha = 0.0;
        if (row->n_shell == 1 || z == 1)
            w_ha = row->w_ha[0][0];
        else if (row->n_shell == 2)
            w_ha = row->w_ha[1][1];
        else
            throw std::invalid_argument(
                "collapse_spin_w_ev: unsupported n_shell="
                + std::to_string(row->n_shell) + " for Z=" + std::to_string(z));
        out[a] = w_ha * units::kHartreeInEv;
    }
}

} // namespace internal
} // namespace semiempirical
} // namespace cpu
} // namespace ATV
