#include "atomiverse/cpu/planewave/internal/frozen_operator_virial.h"
#include "atomiverse/cpu/planewave/internal/pw_radial_derivatives.h"
#include "atomiverse/cpu/planewave/internal/radial_table.h"
#include <cmath>
#include <stdexcept>
#include <vector>
extern "C" void zgemm_(const char*, const char*, const int*, const int*,
                       const int*, const double*, const double*, const int*,
                       const double*, const int*, const double*, double*,
                       const int*);
namespace ATV::cpu::pw::internal {
namespace {
using C = std::complex<AccReal>;
constexpr AccReal pi = 3.14159265358979323846;
void orbital_shape(const GVectorList& gv, FrozenBandView o) {
    if (o.coefficients.size() != o.occupations.size() * gv.count())
        throw std::invalid_argument("band/full-complex G shape mismatch");
}
} // namespace

FrozenOperatorVirial kinetic_frozen_virial(const GVectorList& gv,
                                           FrozenBandView o) {
    orbital_shape(gv, o);
    FrozenOperatorVirial out;
    for (int mode = 0; mode < gv.count(); ++mode) {
        const auto momentum = gv.g[mode] + gv.kvec;
        AccReal population = 0;
        for (std::size_t band = 0; band < o.occupations.size(); ++band)
            population += o.occupations[band]
                          * std::norm(o.coefficients[band * gv.count() + mode]);
        const auto weight = o.k_weight * population;
        out.energy_ha += .5 * weight * momentum.norm_squared();
        for (int row = 0; row < 3; ++row)
            for (int col = row; col < 3; ++col)
                out.virial_ha[3 * row + col] +=
                    weight * momentum[row] * momentum[col];
    }
    for (int row = 1; row < 3; ++row)
        for (int col = 0; col < row; ++col)
            out.virial_ha[3 * row + col] = out.virial_ha[3 * col + row];
    return out;
}
FrozenOperatorVirial hartree_frozen_virial(const GVectorList& gv,
                                           std::span<const C> rho,
                                           AccReal omega) {
    if (rho.size() != gv.g.size() || !(omega > 0))
        throw std::invalid_argument("density G/volume mismatch");
    FrozenOperatorVirial out;
    for (int g = 0; g < gv.count(); ++g) {
        const auto g2 = gv.g[g].norm_squared();
        if (g2 < AccReal(1e-16))
            continue;
        const auto e = 2 * pi * omega * std::norm(rho[g]) / g2;
        out.energy_ha += e;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                out.virial_ha[3 * a + b] +=
                    e * ((a == b ? 1. : 0.) - 2 * gv.g[g][a] * gv.g[g][b] / g2);
    }
    return out;
}
FrozenOperatorVirial local_potential_frozen_virial(const NcPotentialData& data,
                                                   const GVectorList& gv,
                                                   std::span<const Vec3> atoms,
                                                   std::span<const C> rho,
                                                   AccReal omega) {
    if (rho.size() != gv.g.size() || !(omega > 0))
        throw std::invalid_argument("local density G/volume mismatch");
    FrozenOperatorVirial out;
    LocalFourierTable local(data, omega, true);
    for (int g = 0; g < gv.count(); ++g) {
        const auto norm = gv.g[g].norm();
        const auto jet = local(norm);
        C structure{};
        for (const auto& r : atoms)
            structure += std::polar(AccReal(1), -gv.g[g].dot(r));
        const auto scalar = omega * std::real(std::conj(rho[g]) * structure);
        out.energy_ha += scalar * jet.value;
        if (norm > 0)
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                    out.virial_ha[3 * a + b] +=
                        scalar * jet.slope * gv.g[g][a] * gv.g[g][b] / norm;
    }
    for (int a = 0; a < 3; ++a)
        out.virial_ha[4 * a] += out.energy_ha;
    return out;
}
FrozenOperatorVirial nonlocal_frozen_virial(const NcPotentialData& data,
                                            const GVectorList& gv,
                                            std::span<const Vec3> atoms,
                                            FrozenBandView o, AccReal omega,
                                            std::span<Vec3> kb_ha_bohr) {
    orbital_shape(gv, o);
    data.validate();
    if (!kb_ha_bohr.empty() && kb_ha_bohr.size() != atoms.size())
        throw std::invalid_argument("nonlocal force atom count");
    if (!(omega > 0))
        throw std::invalid_argument("nonlocal volume");
    FrozenOperatorVirial out;
    const int np = data.n_proj();
    const int modes = gv.count();
    const int bands = static_cast<int>(o.occupations.size());
    if (!np || !modes || !bands || atoms.empty())
        return out;
    // Projector channels (p, m) are stacked so that one ZGEMM forms every
    // band overlap <beta_pm|psi_n> and a second ZGEMM back-projects the
    // D-coupled, occupation-weighted overlaps onto the plane waves. Signed
    // occupations enter linearly; there is no positive-only screening.
    std::vector<int> offset(np + 1);
    for (int proj = 0; proj < np; ++proj)
        offset[proj + 1] = offset[proj] + 2 * data.kb[proj].l + 1;
    const int channels = offset.back();
    std::vector<Vec3> momentum(modes);
    for (int mode = 0; mode < modes; ++mode)
        momentum[mode] = gv.g[mode] + gv.kvec;
    // Geometry-only jets are cached across atoms and bands; D stays full in
    // the original radial representation.
    std::vector<ProjectorCartesianJet> jets(std::size_t(np) * modes);
    std::vector<C> angular(np);
    for (int proj = 0; proj < np; ++proj) {
        RadialTable radial([&](AccReal radius) {
            return nc_projector_radial_jet(data, proj, radius);
        });
        for (int mode = 0; mode < modes; ++mode)
            jets[std::size_t(proj) * modes + mode] =
                radial(momentum[mode].norm())
                    .cartesian(data.kb[proj].l, momentum[mode]);
        const auto phase_l = minus_i_power(data.kb[proj].l);
        angular[proj] = C{phase_l.re, phase_l.im};
    }
    const auto size = std::size_t(modes) * channels;
    std::vector<C> phase(modes), beta(size), projected(size);
    std::vector<C> overlaps(std::size_t(channels) * bands),
        coupled(overlaps.size());
    const double one[] = {1, 0}, zero[] = {0, 0};
    const auto* psi = reinterpret_cast<const double*>(o.coefficients.data());
    const auto prefactor = 4 * pi / std::sqrt(omega);
    for (std::size_t atom = 0; atom < atoms.size(); ++atom) {
        for (int mode = 0; mode < modes; ++mode)
            phase[mode] =
                std::polar(prefactor, -momentum[mode].dot(atoms[atom]));
        for (int proj = 0; proj < np; ++proj)
            for (int mode = 0; mode < modes; ++mode) {
                const auto& jet = jets[std::size_t(proj) * modes + mode];
                for (int mag = 0; mag <= 2 * data.kb[proj].l; ++mag)
                    beta[std::size_t(offset[proj] + mag) * modes + mode] =
                        phase[mode] * angular[proj] * jet.value[mag];
            }
        zgemm_("C", "N", &channels, &bands, &modes, one,
               reinterpret_cast<const double*>(beta.data()), &modes, psi,
               &modes, zero, reinterpret_cast<double*>(overlaps.data()),
               &channels);
        for (int band = 0; band < bands; ++band) {
            const auto weight = o.k_weight * o.occupations[band];
            for (int target = 0; target < np; ++target) {
                const int ell = data.kb[target].l;
                for (int mag = 0; mag <= 2 * ell; ++mag) {
                    C product{};
                    for (int source = 0; source < np; ++source)
                        if (data.kb[source].l == ell)
                            product += data.d_ij[source * np + target]
                                       * overlaps[std::size_t(band) * channels
                                                  + offset[source] + mag];
                    const auto index =
                        std::size_t(band) * channels + offset[target] + mag;
                    coupled[index] = weight * product;
                    out.energy_ha +=
                        std::real(std::conj(coupled[index]) * overlaps[index]);
                }
            }
        }
        zgemm_("N", "C", &modes, &channels, &bands, one, psi, &modes,
               reinterpret_cast<const double*>(coupled.data()), &channels,
               zero, reinterpret_cast<double*>(projected.data()), &modes);
        for (int proj = 0; proj < np; ++proj)
            for (int mode = 0; mode < modes; ++mode) {
                const auto factor = std::conj(phase[mode] * angular[proj]);
                const auto& jet = jets[std::size_t(proj) * modes + mode];
                const auto& q = momentum[mode];
                for (int mag = 0; mag <= 2 * data.kb[proj].l; ++mag) {
                    const auto weighted =
                        factor
                        * projected[std::size_t(offset[proj] + mag) * modes
                                    + mode];
                    const auto scale = 2 * std::real(weighted);
                    for (int row = 0; row < 3; ++row)
                        for (int col = 0; col < 3; ++col)
                            out.virial_ha[3 * row + col] +=
                                scale * q[row] * jet.gradient[mag][col];
                    if (!kb_ha_bohr.empty()) {
                        const auto lift =
                            2 * std::imag(weighted) * jet.value[mag];
                        for (int axis = 0; axis < 3; ++axis)
                            kb_ha_bohr[atom][axis] += lift * q[axis];
                    }
                }
            }
    }
    for (int a = 0; a < 3; ++a)
        out.virial_ha[4 * a] += out.energy_ha;
    return out;
}
} // namespace ATV::cpu::pw::internal
