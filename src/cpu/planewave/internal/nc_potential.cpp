/// @file cpu/planewave/internal/nc_potential.cpp
#include "atomiverse/cpu/planewave/internal/nc_potential.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/pw_species.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/planewave/internal/projector_harmonics.h"
#include "atomiverse/electronic/norm_conserving_potential.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ATV::cpu::pw::internal
{

namespace
{
void require_finite(std::span<const AccReal> values, const char* message)
{
    for (const auto value : values)
    {
        if (!std::isfinite(value))
            throw std::invalid_argument(message);
    }
}
template <class Potentials, class Identity>
NcComposition assign_species(const cpu::Frame& frame, const Potentials& potentials, Identity identity)
{
    if (frame.nlocal() == 0)
        throw std::invalid_argument("PW requires a nonempty Frame");
    if (potentials.empty())
        throw std::invalid_argument("PW requires at least one NC potential");

    const bool explicit_slots = frame.has("atoms", kAtomPwSpecies.key);
    std::array<int, 119> index{};
    index.fill(-1);
    std::array<int, 119> valence_by_z{};
    for (std::size_t i = 0; i < potentials.size(); ++i)
    {
        if (!potentials[i])
            throw std::invalid_argument("PW: null NC potential");
        const auto [z, valence] = identity(*potentials[i]);
        if (z < 1 || z > 118 || valence < 1 || valence > z)
            throw std::invalid_argument("NC potential: invalid atomic number or valence");
        if (!explicit_slots && index[z] >= 0)
        {
            throw std::invalid_argument("PW: duplicate NC potential for Z=" + std::to_string(z) +
                                        ". Supply atoms.pw_species");
        }
        index[z] = static_cast<int>(i);
        valence_by_z[z] = valence;
    }

    NcComposition out;
    out.atom_species.reserve(frame.nlocal());
    out.ionic_charges.reserve(frame.nlocal());
    const auto types = frame.span(kAtom_atomic_number);
    const auto append = [&](std::size_t slot, int valence) {
        if (out.n_elec > std::numeric_limits<int>::max() - valence)
            throw std::invalid_argument("PW: too many valence electrons");
        out.atom_species.push_back(slot);
        out.ionic_charges.push_back(static_cast<AccReal>(valence));
        out.n_elec += valence;
    };
    if (explicit_slots)
    {
        const auto slots = frame.span(kAtomPwSpecies);
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            const int slot = slots[i];
            if (slot < 0 || static_cast<std::size_t>(slot) >= potentials.size())
                throw std::invalid_argument("PW: atoms.pw_species must index potentials from zero");
            const auto [z, valence] = identity(*potentials[slot]);
            if (z != types[i])
                throw std::invalid_argument("PW: atoms.pw_species must match atomic_number");
            append(slot, valence);
        }
    }
    else
    {
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            const int z = types[i];
            if (z < 1 || z > 118 || index[z] < 0)
                throw std::invalid_argument("PW: missing NC potential for Z=" + std::to_string(z));
            append(index[z], valence_by_z[z]);
        }
    }
    return out;
}
} // namespace

void validate_nc_providers(NcProviders potentials, const char* solver)
{
    if (potentials.empty() || std::find(potentials.begin(), potentials.end(), nullptr) != potentials.end())
        throw std::invalid_argument(std::string(solver) + ": non-null norm-conserving potentials are required");
}

NcComposition assign_nc_species(const cpu::Frame& frame, NcProviders potentials)
{
    return assign_species(frame, potentials, [](const auto& p) { return std::pair{p.atomic_number(), p.valence()}; });
}

NcComposition assign_nc_species(const cpu::Frame& frame,
                                std::span<const std::shared_ptr<const NcPotentialData>> species)
{
    return assign_species(frame, species, [](const auto& p) { return std::pair{p.atomic_number, p.z_val}; });
}

NcPotentialData::NcPotentialData(const ::ATV::electronic::NormConservingPotential& provider)
    : atomic_number(provider.atomic_number()), z_val(provider.valence()), bare_coulomb(provider.is_bare_coulomb())
{
    const auto view = provider.projectors();
    r.assign(view.radius.begin(), view.radius.end());
    rab.assign(view.jacobian.begin(), view.jacobian.end());
    if (!bare_coulomb)
        validate_radial_mesh();
    if (view.projectors.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("NC potential: too many projectors");
    for (const auto& projector : view.projectors)
    {
        kb.push_back({projector.l, {projector.beta.begin(), projector.beta.end()}, projector.beta.size()});
        l_max = std::max(l_max, projector.l);
    }
    d_ij.assign(view.coupling.begin(), view.coupling.end());
    rho_atom.assign(view.atomic_density.begin(), view.atomic_density.end());
    rho_core.assign(view.core_density.begin(), view.core_density.end());
    for (const auto& orbital : view.atomic_orbitals)
    {
        chi.emplace_back(orbital.radial.begin(), orbital.radial.end());
        lchi.push_back(orbital.l);
        oc.push_back(orbital.occupation);
    }
    nwfc = static_cast<int>(chi.size());
    if (bare_coulomb)
    {
        validate();
        return;
    }
    v_loc.resize(r.size());
    std::vector<AccReal> derivative(r.size());
    // Validate metadata and views before invoking a user callback.
    validate();
    provider.local_r(r, v_loc, derivative);
    validate();
}

void NcPotentialData::validate() const
{
    if (atomic_number < 1 || atomic_number > 118 || z_val < 1 || z_val > atomic_number)
    {
        throw std::invalid_argument("NC potential: provide a valid atomic "
                                    "number and integral valence in [1,Z]");
    }
    if (bare_coulomb)
    {
        if (z_val != atomic_number || paw || l_max != 0 || !r.empty() || !rab.empty() || !v_loc.empty() ||
            !rho_atom.empty() || !rho_core.empty() || !kb.empty() || !d_ij.empty() || !chi.empty() || !lchi.empty() ||
            !oc.empty() || nwfc != 0)
            throw std::invalid_argument("NC potential: bare ions require valence Z and no radial or projector data");
        return;
    }
    validate_radial_mesh();
    if (l_max < 0 || l_max > kMaxProjectorAngular)
        throw std::invalid_argument("NC potential: scalar angular momenta l<=3 are supported");
    if (v_loc.size() != r.size())
        throw std::invalid_argument("NC potential: local samples must match the radial mesh");
    require_finite(v_loc, "NC potential: local samples must be finite");
    for (const auto& projector : kb)
    {
        if (projector.l < 0 || projector.l > l_max)
            throw std::invalid_argument("NC potential: unsupported projector angular momentum");
        if (projector.radial_points < 3 || projector.radial_points > projector.beta.size() ||
            projector.beta.size() > r.size())
        {
            throw std::invalid_argument("NC potential: projector support must be an exact radial "
                                        "prefix with at least three samples");
        }
        require_finite(projector.beta, "NC potential: projector samples must be finite");
    }
    if (d_ij.size() != kb.size() * kb.size())
        throw std::invalid_argument("NC potential: coupling matrix shape mismatch");
    for (std::size_t i = 0; i < kb.size(); ++i)
    {
        for (std::size_t j = 0; j < kb.size(); ++j)
        {
            const auto value = d_ij[i * kb.size() + j];
            if (!std::isfinite(value) || value != d_ij[j * kb.size() + i])
            {
                throw std::invalid_argument("NC potential: couplings must be "
                                            "finite and real symmetric");
            }
            if (kb[i].l != kb[j].l && value != 0)
                throw std::invalid_argument("NC potential: different angular momenta cannot couple");
        }
    }
    if (!rho_atom.empty() && rho_atom.size() != r.size())
        throw std::invalid_argument("NC potential: atomic density must match the radial mesh");
    require_finite(rho_atom, "NC potential: atomic density must be finite");
    if (!rho_core.empty() && rho_core.size() != r.size())
        throw std::invalid_argument("NC potential: core density must match the radial mesh");
    require_finite(rho_core, "NC potential: core density must be finite");
    if (nwfc != static_cast<int>(chi.size()) || chi.size() != lchi.size() || chi.size() != oc.size())
        throw std::invalid_argument("NC potential: atomic orbital metadata shape mismatch");
    for (std::size_t i = 0; i < chi.size(); ++i)
    {
        if (lchi[i] < 0 || lchi[i] > 2 || !std::isfinite(oc[i]) || oc[i] < 0 || chi[i].size() != r.size())
            throw std::invalid_argument("NC potential: invalid atomic orbital");
        require_finite(chi[i], "NC potential: atomic orbital samples must be finite");
    }
}

void NcPotentialData::validate_radial_mesh() const
{
    if (r.size() < 3 || rab.size() != r.size())
    {
        throw std::invalid_argument("NC potential: provide matching radius and Jacobian "
                                    "arrays with at least three points");
    }
    for (std::size_t i = 0; i < r.size(); ++i)
    {
        if (!std::isfinite(r[i]) || r[i] < 0 || !std::isfinite(rab[i]) || rab[i] <= 0 || (i && r[i] <= r[i - 1]))
        {
            throw std::invalid_argument("NC potential: radius must be finite, "
                                        "nonnegative and increasing; Jacobian "
                                        "must be finite and positive");
        }
    }
}

std::size_t NcPotentialData::cutoff_points() const
{
    const auto beyond = std::ranges::upper_bound(r, kRadialCutoffRadius);
    auto points = std::min(r.size(), static_cast<std::size_t>(beyond - r.begin()) + 1);
    if (points % 2 == 0)
        --points;
    return points;
}

AccReal NcPotentialData::integrate_radial(std::span<const AccReal> values) const
{
    // Simpson quadrature. Even meshes use an endpoint correction over the full
    // domain.
    validate_radial_mesh();
    const std::size_t n = values.size();
    if (n < 3 || n > r.size())
    {
        throw std::invalid_argument("NC radial integral: provide at least "
                                    "three samples within the radial mesh");
    }
    for (AccReal value : values)
    {
        if (!std::isfinite(value))
            throw std::invalid_argument("NC radial integral: nonfinite sample");
    }
    AccReal sum = 0;
    for (std::size_t i = 1; i + 1 < n; ++i)
        sum += (i % 2 ? static_cast<AccReal>(4) : static_cast<AccReal>(2)) * values[i] * rab[i];
    if (n % 2)
    {
        sum += values[0] * rab[0] + values[n - 1] * rab[n - 1];
    }
    else
    {
        sum += values[0] * rab[0] - static_cast<AccReal>(0.25) * values[n - 3] * rab[n - 3] +
               values[n - 2] * rab[n - 2] + static_cast<AccReal>(1.25) * values[n - 1] * rab[n - 1];
    }
    return sum / static_cast<AccReal>(3);
}

} // namespace ATV::cpu::pw::internal
