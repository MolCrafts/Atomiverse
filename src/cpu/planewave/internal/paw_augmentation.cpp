#include "atomiverse/cpu/planewave/internal/paw_augmentation.h"
#include "atomiverse/core/internal/special_functions.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/planewave/internal/density_builder.h"
#include "atomiverse/cpu/planewave/internal/projector_harmonics.h"
#include "atomiverse/cpu/planewave/internal/radial_table.h"
#include "atomiverse/cpu/planewave/pw.h"
#include <algorithm>
#include <numbers>
#include <numeric>
#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif
namespace ATV::cpu::pw::internal
{
namespace
{
using linalg::internal::gemm;
using Complex = std::complex<double>;

// Store real amplitudes. Even pairs are real and odd pairs imaginary
// before applying the atomic phase, so each needs just one scalar per G.
std::vector<double> transform(const NcPotentialData& data, const PawOneCenter& center, const GVectorList& gv)
{
    const int ng = gv.count();
    const int n = center.size();
    std::vector<double> q(static_cast<std::size_t>(ng) * n * (n + 1) / 2);
    const auto support = data.kb.front().radial_points;
    std::vector<double> samples(support);
    std::vector<double> y(static_cast<std::size_t>(ng) * (2 * data.l_max + 1) * (2 * data.l_max + 1));
    for (int g = 0; g < ng; ++g)
    {
        const auto& v = gv.g[g];
        const double length = v.norm();
        const double inv = length > 0 ? 1 / length : 0;
        for (int m = 0; m < (2 * data.l_max + 1) * (2 * data.l_max + 1); ++m)
        {
            y[m * ng + g] = center.harmonics()(m, v[0] * inv, v[1] * inv, v[2] * inv);
        }
    }
    for (const auto& channel : center.channels())
    {
        const int l = channel.l;
        RadialTable radial([&](double k) {
            for (std::size_t i = 0; i < support; ++i)
            {
                samples[i] = (*channel.charge)[i] * detail::spherical_bessel(l, k * data.r[i]);
            }
            return 4 * std::numbers::pi * data.integrate_radial(samples);
        });
        const auto phase = minus_i_power(l % 4);
        std::vector<double> values(ng);
        for (int g = 0; g < ng; ++g)
        {
            values[g] = (phase.re + phase.im) * radial(gv.g[g].norm());
        }
        for (auto term : channel.products)
        {
            for (int g = 0; g < ng; ++g)
            {
                q[term.pair * ng + g] += term.gaunt * values[g] * y[term.lm * ng + g];
            }
        }
    }
    return q;
}
} // namespace

PawAugmentation::PawAugmentation(const PWSetup& setup, PWResult& result, bool rounded)
    : setup_(setup), result_(result), rounded_(rounded)
{
    const auto& ions = setup.ions;
    const int ng = setup.gv0.count();
    for (const auto& data : ions.species)
    {
        centers_.emplace_back(*data);
        transforms_.push_back(transform(*data, centers_.back(), setup.gv0));
    }
    for (std::size_t a = 0; a < ions.positions.size(); ++a)
    {
        const auto kind = ions.atom_species[a];
        const auto& data = *ions.species[kind];
        const auto& center = centers_[kind];
        const int n = center.size();
        const int pairs = n * (n + 1) / 2;
        auto& block = blocks_.emplace_back();
        block.size = n;
        block.q.resize(static_cast<std::size_t>(n) * n);
        block.d.resize(static_cast<std::size_t>(n) * n);
        auto& p = result_.paw_density.emplace_back(pairs, 0.);
        int t = 0;
        for (int i = 0; i < n; ++i)
        {
            const int shell = center.shells()[i];
            p[t] = data.paw->occupations[shell] / (2 * data.kb[shell].l + 1);
            for (int j = i; j < n; ++j, ++t)
            {
                block.q[i * n + j] = block.q[j * n + i] = transforms_[kind][static_cast<std::size_t>(t) * ng];
            }
        }
        moments_.resize(moments_.size() + pairs);
        if (static_cast<int>(delta_.size()) < pairs)
        {
            delta_.resize(pairs);
        }
        for (const auto& g : setup.gv0.g)
        {
            const auto& r = ions.positions[a];
            phases_.emplace_back(std::polar(1., -(g[0] * r[0] + g[1] * r[1] + g[2] * r[2])));
        }
    }
    in_.resize({ng + moments_.size()});
    out_.resize(in_.shape());
    field_.resize(std::size_t{2} * ng);
    contraction_.resize(2 * delta_.size());
}

void PawAugmentation::potential(const PWWorkspace& ws)
{
    const int ng = ws.n_g;
    correction_ = 0;
    std::ranges::fill(moments_, 0);
    result_.paw_terms_ha.fill(0);
    for (std::size_t a = 0; a < blocks_.size(); ++a)
    {
        const auto kind = setup_.ions.atom_species[a];
        const auto& data = *setup_.ions.species[kind];
        auto& center = centers_[kind];
        auto& block = blocks_[a];
        const int n = block.size;
        const int pairs = n * (n + 1) / 2;
        const auto& p = result_.paw_density[a];
        const auto e = center.evaluate(p, std::span(delta_).first(pairs), rounded_);
        for (int i = 0; i < 4; ++i)
        {
            result_.paw_terms_ha[i] += e[i];
        }
        for (int g = 0; g < ng; ++g)
        {
            const Complex v = std::conj(phases_[a * ng + g]) * ws.V_eff_G[g];
            field_[g] = v.real();
            field_[ng + g] = v.imag();
        }
        gemm('T', 'N', pairs, 2, ng, 1, transforms_[kind].data(), ng, field_.data(), ng, 0, contraction_.data(), pairs);
        int t = 0;
        for (int i = 0; i < n; ++i)
        {
            for (int j = i; j < n; ++j, ++t)
            {
                const int x = center.shells()[i];
                const int y = center.shells()[j];
                const int l = data.kb[x].l;
                const int m = data.kb[y].l;
                const bool diagonal =
                    l == m &&
                    i - (std::find(center.shells().begin(), center.shells().end(), x) - center.shells().begin()) ==
                        j - (std::find(center.shells().begin(), center.shells().end(), y) - center.shells().begin());
                const double bare = diagonal ? data.d_ij[x * data.n_proj() + y] : 0;
                block.d[i * n + j] = block.d[j * n + i] = bare + delta_[t] + contraction_[t + ((l + m) % 2) * pairs];
                correction_ -= p[t] * delta_[t];
            }
        }
    }
    result_.paw_energy_ha = std::accumulate(result_.paw_terms_ha.begin(), result_.paw_terms_ha.end(), 0.);
    correction_ += result_.paw_energy_ha;
}

void PawAugmentation::accumulate(const ProjectorPanel& panel, double weight, int bands, const double* occ)
{
    const auto np = panel.coupling.size();
    for (int b = 0; b < bands; ++b)
    {
        const double f = weight * (occ ? occ[b] : 2);
        const auto* coeff = panel.ritz.data() + b * np;
        std::size_t t = 0;
        for (const auto& block : blocks_)
        {
            for (int i = 0; i < block.size; ++i)
            {
                for (int j = i; j < block.size; ++j)
                {
                    moments_[t++] += f * (i == j ? 1 : 2) * std::real(std::conj(coeff[i]) * coeff[j]);
                }
            }
            coeff += block.size;
        }
    }
}

double PawAugmentation::finish(PWWorkspace& ws, DensityBuilder& density, double& energy)
{
#ifdef ATV_HAS_MPI
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (initialized)
    {
        MPI_Allreduce(MPI_IN_PLACE, moments_.data(), static_cast<int>(moments_.size()), MPI_DOUBLE, MPI_SUM,
                      MPI_COMM_WORLD);
    }
#endif
    energy += correction_;
    const int ng = ws.n_g;
    std::copy_n(ws.rho_G.begin(), ng, in_.begin());
    density.extract(ws, ws.rho_G);
    std::size_t index = 0;
    double residual = 0;
    for (std::size_t a = 0; a < blocks_.size(); ++a)
    {
        const auto kind = setup_.ions.atom_species[a];
        const auto& data = *setup_.ions.species[kind];
        const auto& shells = centers_[kind].shells();
        const int n = blocks_[a].size;
        const int pairs = n * (n + 1) / 2;
        int t = 0;
        for (int i = 0; i < n; ++i)
        {
            for (int j = i; j < n; ++j, ++t, ++index)
            {
                const auto old = result_.paw_density[a][t];
                const double next = moments_[index];
                in_[ng + index] = old / ws.omega;
                out_[ng + index] = next / ws.omega;
                residual += std::pow(next - old, 2);
                const int parity = (data.kb[shells[i]].l + data.kb[shells[j]].l) % 2;
                contraction_[t + parity * pairs] = next;
                contraction_[t + (1 - parity) * pairs] = 0;
            }
        }
        gemm('N', 'N', ng, 2, pairs, 1 / ws.omega, transforms_[kind].data(), ng, contraction_.data(), pairs, 0,
             field_.data(), ng);
        for (int g = 0; g < ng; ++g)
        {
            ws.rho_G[g] += phases_[a * ng + g] * Complex(field_[g], field_[ng + g]);
        }
    }
    result_.paw_residual = std::sqrt(residual);
    double charge = 0;
    for (int g = 0; g < ng; ++g)
    {
        out_[g] = ws.rho_G[g];
        charge += std::norm(out_[g] - in_[g]);
    }
    if (!std::isfinite(charge + residual))
    {
        throw std::runtime_error("PAW: nonfinite residual");
    }
    pulay_mix(out_, in_, ws.pulay_res, ws.pulay_rho, ws.mix_beta, ws.pulay_depth);
    std::copy_n(out_.begin(), ng, ws.rho_G.begin());
    index = ng;
    for (auto& atom : result_.paw_density)
    {
        for (auto& entry : atom)
        {
            entry = out_[index++].real() * ws.omega;
        }
    }
    return std::max(std::sqrt(charge), result_.paw_residual);
}
} // namespace ATV::cpu::pw::internal
