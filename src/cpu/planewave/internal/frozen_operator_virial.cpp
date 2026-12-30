#include "atomiverse/cpu/planewave/internal/frozen_operator_virial.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/planewave/internal/pw_radial_derivatives.h"
#include "atomiverse/cpu/planewave/internal/radial_table.h"
#include <array>
#include <cmath>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>
namespace ATV::cpu::pw::internal
{
namespace
{
using C = std::complex<AccReal>;
constexpr AccReal pi = std::numbers::pi;
void orbital_shape(const GVectorList& gv, FrozenBandView o)
{
    if (o.coefficients.size() != o.occupations.size() * gv.count())
        throw std::invalid_argument("band/full-complex G shape mismatch");
}
} // namespace

FrozenOperatorVirial kinetic_frozen_virial(const GVectorList& wave_vectors, FrozenBandView orbitals)
{
    orbital_shape(wave_vectors, orbitals);
    FrozenOperatorVirial out;
    for (int mode = 0; mode < wave_vectors.count(); ++mode)
    {
        const auto momentum = wave_vectors.g[mode] + wave_vectors.kvec;
        AccReal population = 0;
        for (std::size_t band = 0; band < orbitals.occupations.size(); ++band)
        {
            population +=
                orbitals.occupations[band] * std::norm(orbitals.coefficients[band * wave_vectors.count() + mode]);
        }
        const auto weight = orbitals.k_weight * population;
        out.energy_ha += .5 * weight * momentum.norm_squared();
        for (int row = 0; row < 3; ++row)
        {
            for (int col = row; col < 3; ++col)
                out.virial_ha[3 * row + col] += weight * momentum[row] * momentum[col];
        }
    }
    for (int row = 1; row < 3; ++row)
    {
        for (int col = 0; col < row; ++col)
            out.virial_ha[3 * row + col] = out.virial_ha[3 * col + row];
    }
    return out;
}
FrozenOperatorVirial hartree_frozen_virial(const GVectorList& density_vectors, std::span<const C> density,
                                           AccReal omega)
{
    if (density.size() != density_vectors.g.size() || !(omega > 0))
        throw std::invalid_argument("density G/volume mismatch");
    FrozenOperatorVirial out;
    for (int g = 0; g < density_vectors.count(); ++g)
    {
        const auto g2 = density_vectors.g[g].norm_squared();
        if (g2 < static_cast<AccReal>(1e-16))
            continue;
        const auto e = 2 * pi * omega * std::norm(density[g]) / g2;
        out.energy_ha += e;
        for (int a = 0; a < 3; ++a)
        {
            for (int b = 0; b < 3; ++b)
            {
                out.virial_ha[3 * a + b] +=
                    e * ((a == b ? 1. : 0.) - 2 * density_vectors.g[g][a] * density_vectors.g[g][b] / g2);
            }
        }
    }
    return out;
}
FrozenOperatorVirial local_potential_frozen_virial(const NcPotentialData& data, const GVectorList& density_vectors,
                                                   std::span<const Vec3> atoms, std::span<const C> density,
                                                   AccReal omega)
{
    if (density.size() != density_vectors.g.size() || !(omega > 0))
        throw std::invalid_argument("local density G/volume mismatch");
    FrozenOperatorVirial out;
    LocalFourierTable local(data, omega, true);
    for (int g = 0; g < density_vectors.count(); ++g)
    {
        const auto norm = density_vectors.g[g].norm();
        const auto jet = local(norm);
        C structure{};
        for (const auto& r : atoms)
            structure += std::polar(static_cast<AccReal>(1), -density_vectors.g[g].dot(r));
        const auto scalar = omega * std::real(std::conj(density[g]) * structure);
        out.energy_ha += scalar * jet.value;
        if (norm > 0)
        {
            for (int a = 0; a < 3; ++a)
            {
                for (int b = 0; b < 3; ++b)
                {
                    out.virial_ha[3 * a + b] +=
                        scalar * jet.slope * density_vectors.g[g][a] * density_vectors.g[g][b] / norm;
                }
            }
        }
    }
    for (int a = 0; a < 3; ++a)
        out.virial_ha[4 * static_cast<std::size_t>(a)] += out.energy_ha;
    return out;
}
namespace
{
/// Projector channels (p, m) and their geometry-only jets on one k-sphere,
/// shared by all atoms and bands.
struct ProjectorJets
{
    std::vector<int> offset;                 // First channel of each projector, then the channel count.
    std::vector<Vec3> momentum;              // k + G [1/Bohr].
    std::vector<ProjectorCartesianJet> jets; // [projector * modes + mode].
    std::vector<C> angular;                  // (-i)^l of each projector.

    ProjectorJets(const NcPotentialData& data, const GVectorList& wave_vectors)
        : offset(data.n_proj() + 1), momentum(wave_vectors.count()),
          jets(static_cast<std::size_t>(data.n_proj()) * wave_vectors.count()), angular(data.n_proj())
    {
        const int np = data.n_proj();
        const int modes = wave_vectors.count();
        for (int proj = 0; proj < np; ++proj)
            offset[proj + 1] = offset[proj] + 2 * data.kb[proj].l + 1;
        for (int mode = 0; mode < modes; ++mode)
            momentum[mode] = wave_vectors.g[mode] + wave_vectors.kvec;
        for (int proj = 0; proj < np; ++proj)
        {
            RadialTable radial([&](AccReal radius) { return nc_projector_radial_jet(data, proj, radius); });
            for (int mode = 0; mode < modes; ++mode)
            {
                jets[static_cast<std::size_t>(proj) * modes + mode] =
                    radial(momentum[mode].norm()).cartesian(data.kb[proj].l, momentum[mode]);
            }
            const auto phase_l = minus_i_power(data.kb[proj].l);
            angular[proj] = C{phase_l.re, phase_l.im};
        }
    }
};

/// Overlaps times the full D matrix and the occupations.
/// @param energy_ha Accumulates the nonlocal energy [Ha].
void couple(const NcPotentialData& data, FrozenBandView orbitals, std::span<const int> offset,
            std::span<const C> overlaps, std::span<C> coupled, AccReal& energy_ha)
{
    const int np = data.n_proj();
    const int channels = offset.back();
    const int bands = static_cast<int>(orbitals.occupations.size());
    for (int band = 0; band < bands; ++band)
    {
        const auto weight = orbitals.k_weight * orbitals.occupations[band];
        for (int target = 0; target < np; ++target)
        {
            const int ell = data.kb[target].l;
            for (int mag = 0; mag <= 2 * ell; ++mag)
            {
                C product{};
                for (int source = 0; source < np; ++source)
                {
                    if (data.kb[source].l == ell)
                    {
                        product += data.d_ij[source * np + target] *
                                   overlaps[static_cast<std::size_t>(band) * channels + offset[source] + mag];
                    }
                }
                const auto index = static_cast<std::size_t>(band) * channels + offset[target] + mag;
                coupled[index] = weight * product;
                energy_ha += std::real(std::conj(coupled[index]) * overlaps[index]);
            }
        }
    }
}

void add_outer(std::array<AccReal, 9>& virial, AccReal scale, const Vec3& q, const std::array<AccReal, 3>& gradient)
{
    for (int row = 0; row < 3; ++row)
    {
        for (int col = 0; col < 3; ++col)
            virial[3 * row + col] += scale * q[row] * gradient[col];
    }
}
} // namespace

FrozenOperatorVirial nonlocal_frozen_virial(const NcPotentialData& data, const GVectorList& wave_vectors,
                                            std::span<const Vec3> atoms, FrozenBandView orbitals, AccReal omega,
                                            std::span<Vec3> kb_ha_bohr)
{
    orbital_shape(wave_vectors, orbitals);
    data.validate();
    if (!kb_ha_bohr.empty() && kb_ha_bohr.size() != atoms.size())
        throw std::invalid_argument("nonlocal force atom count");
    if (!(omega > 0))
        throw std::invalid_argument("nonlocal volume");
    FrozenOperatorVirial out;
    const int np = data.n_proj();
    const int modes = wave_vectors.count();
    const int bands = static_cast<int>(orbitals.occupations.size());
    if (!np || !modes || !bands || atoms.empty())
        return out;
    // Projector channels (p, m) are stacked so that one ZGEMM forms every
    // band overlap <beta_pm|psi_n> and a second ZGEMM back-projects the
    // D-coupled, occupation-weighted overlaps onto the plane waves. Signed
    // occupations enter linearly; there is no positive-only screening.
    const ProjectorJets table(data, wave_vectors);
    const auto& [offset, momentum, jets, angular] = table;
    const int channels = offset.back();
    // One plane-wave x channel buffer holds the projectors, then the
    // back-projected coupled overlaps of the same atom.
    std::vector<C> phase(modes);
    std::vector<C> projectors(static_cast<std::size_t>(modes) * channels);
    std::vector<C> overlaps(static_cast<std::size_t>(channels) * bands);
    std::vector<C> coupled(overlaps.size());
    const double one[] = {1, 0};
    const double zero[] = {0, 0};
    const auto* psi = reinterpret_cast<const double*>(orbitals.coefficients.data());
    const auto prefactor = 4 * pi / std::sqrt(omega);
    for (std::size_t atom = 0; atom < atoms.size(); ++atom)
    {
        for (int mode = 0; mode < modes; ++mode)
            phase[mode] = std::polar(prefactor, -momentum[mode].dot(atoms[atom]));
        for (int proj = 0; proj < np; ++proj)
        {
            for (int mode = 0; mode < modes; ++mode)
            {
                const auto& jet = jets[static_cast<std::size_t>(proj) * modes + mode];
                for (int mag = 0; mag <= 2 * data.kb[proj].l; ++mag)
                {
                    projectors[static_cast<std::size_t>(offset[proj] + mag) * modes + mode] =
                        phase[mode] * angular[proj] * jet.value[mag];
                }
            }
        }
        zgemm_("C", "N", &channels, &bands, &modes, one, reinterpret_cast<const double*>(projectors.data()), &modes,
               psi, &modes, zero, reinterpret_cast<double*>(overlaps.data()), &channels);
        couple(data, orbitals, offset, overlaps, coupled, out.energy_ha);
        zgemm_("N", "C", &modes, &channels, &bands, one, psi, &modes, reinterpret_cast<const double*>(coupled.data()),
               &channels, zero, reinterpret_cast<double*>(projectors.data()), &modes);
        for (int proj = 0; proj < np; ++proj)
        {
            for (int mode = 0; mode < modes; ++mode)
            {
                const auto factor = std::conj(phase[mode] * angular[proj]);
                const auto& jet = jets[static_cast<std::size_t>(proj) * modes + mode];
                const auto& q = momentum[mode];
                for (int mag = 0; mag <= 2 * data.kb[proj].l; ++mag)
                {
                    const auto weighted =
                        factor * projectors[static_cast<std::size_t>(offset[proj] + mag) * modes + mode];
                    add_outer(out.virial_ha, 2 * std::real(weighted), q, jet.gradient[mag]);
                    if (!kb_ha_bohr.empty())
                    {
                        const auto lift = 2 * std::imag(weighted) * jet.value[mag];
                        for (int axis = 0; axis < 3; ++axis)
                            kb_ha_bohr[atom][axis] += lift * q[axis];
                    }
                }
            }
        }
    }
    for (int a = 0; a < 3; ++a)
        out.virial_ha[4 * static_cast<std::size_t>(a)] += out.energy_ha;
    return out;
}
} // namespace ATV::cpu::pw::internal
