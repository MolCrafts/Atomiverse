/// @file cpu/gpw/internal/shell_projection.cpp
/// @brief Symmetric Löwdin populations in normalized spherical Gaussians.
#include "atomiverse/cpu/gpw/internal/shell_projection.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <map>
#include <stdexcept>

#include "atomiverse/cpu/gpw/internal/one_electron.h"
#include "atomiverse/cpu/gpw/internal/plus_u_shells.h"
#include "atomiverse/cpu/linalg/orbital_tangent.h"

namespace ATV::cpu::gpw::internal
{

ShellProjection::ShellProjection(const std::vector<GpwAtom>& atoms)
{
    const auto shells = plus_u_shells(atoms, {});
    std::map<int, std::vector<double>> norms;
    for (const auto& atom : atoms)
    {
        if (atom.z <= 0 || atom.basis.empty() || atom.basis_l.size() != atom.basis.size())
            throw std::invalid_argument("GPW shell projection requires Z and an angular momentum per AO");

        // Each kind has one basis. Its isolated norms exclude periodic images,
        // which would otherwise make the basis normalization depend on k.
        auto& kind = norms[atom.z];
        if (kind.empty())
        {
            for (const auto& ao : atom.basis)
            {
                const double n = std::sqrt(overlap(ao, ao));
                if (!(n > 0) || !std::isfinite(n))
                    throw std::invalid_argument("GPW shell projection requires finite positive AO norms");
                kind.push_back(n);
            }
        }
        if (kind.size() != atom.basis.size())
            throw std::invalid_argument("GPW shell projection requires a consistent basis per kind");
        norm_.insert(norm_.end(), kind.begin(), kind.end());
    }
    if (norm_.empty() || norm_.size() != shells.tags.size())
        throw std::invalid_argument("GPW shell projection requires a tagged basis");
    for (const auto& tag : shells.tags)
    {
        if (tag.l < 0 || tag.l > GaussianBasisSet::kMaxL)
            throw std::invalid_argument("GPW shell projection requires a valid angular momentum");
        const std::array key{shells.z_of_atom[tag.atom], tag.l};
        const auto it = std::ranges::find(channels_, key);
        channel_.push_back(static_cast<std::size_t>(it - channels_.begin()));
        if (it == channels_.end())
            channels_.push_back(key);
    }
}

std::vector<std::vector<double>> ShellProjection::weights(linalg::CplxMatrix metric, linalg::CplxMatrix panel) const
{
    const auto n = norm_.size();
    const auto bands = panel.shape(1);
    if (metric.shape(0) != n || metric.shape(1) != n || panel.shape(0) != n || bands == 0)
        throw std::invalid_argument("GPW shell projection: inconsistent overlap or orbital dimensions");

    // D = diag(1/n). Changing basis to Phi D preserves the physical orbitals
    // and their metric: S' = D S D, C' = D^-1 C.
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
            metric(i, j) /= norm_[i] * norm_[j];
        for (std::size_t b = 0; b < bands; ++b)
            panel(i, b) *= norm_[i];
    }

    // Q = U sqrt(Lambda) (U^H C'). One O(n^3) eigensolve per k,
    // two O(n^2 B) products for both spins. The SCF already chose the rank.
    linalg::CplxMatrix u;
    std::vector<double> eigenvalues;
    linalg::eigh_hermitian(metric, eigenvalues, u);
    if (eigenvalues.front() < -1e-8) // same PSD tolerance as KOrth
        throw std::runtime_error("GPW shell projection: indefinite Bloch overlap");
    auto rotated = linalg::c_dagger_mul(u, panel);
    for (std::size_t i = 0; i < n; ++i)
    {
        const double root = eigenvalues[i] < std::numeric_limits<double>::epsilon() ? 0 : std::sqrt(eigenvalues[i]);
        for (std::size_t b = 0; b < bands; ++b)
            rotated(i, b) *= root;
    }
    const auto q = linalg::c_mul(u, rotated);
    std::vector result(bands, std::vector<double>(channels_.size()));
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t b = 0; b < bands; ++b)
            result[b][channel_[i]] += std::norm(q(i, b));
    }
    return result;
}

} // namespace ATV::cpu::gpw::internal
