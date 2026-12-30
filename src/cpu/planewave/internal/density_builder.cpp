/// @file cpu/planewave/internal/density_builder.cpp
/// @brief Build charge density from wavefunctions using FFT + Pulay mixing.
#include "atomiverse/cpu/planewave/internal/density_builder.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace ATV::cpu::pw::internal
{

void DensityBuilder::prepare(const PWWorkspace& ws)
{
    if (ws.nspin == 2 && ws.rho_G.size() > 0)
    {
        spin_input_.resize({static_cast<std::size_t>(2) * ws.rho_G.size()});
        spin_output_.resize(spin_input_.shape());
    }
    if (ws.nr <= 0)
        return;
    rho_r_accum_.resize(static_cast<std::size_t>(ws.nr));
    psi_cc_.resize(static_cast<std::size_t>(ws.nr));
    if (ws.fft)
        wave_fft_.prepare(ws);
    rho_g_full_.resize(static_cast<std::size_t>(ws.nc));
}

void DensityBuilder::reset(PWWorkspace& ws)
{
    ws.pulay_res.clear();
    ws.pulay_rho.clear();
}

AccReal DensityBuilder::mix_spin(PWWorkspace& ws, const xt::xarray<std::complex<AccReal>>& alpha,
                                 const xt::xarray<std::complex<AccReal>>& beta)
{
    const auto n = static_cast<std::size_t>(ws.n_g);
    if (ws.nspin != 2 || ws.n_g < 1 || ws.rho_spin_G.size() != 2 || ws.rho_spin_G_old.size() != 2 ||
        alpha.size() != n || beta.size() != n || ws.rho_G.size() != n || ws.rho_G_old.size() != n ||
        ws.rho_spin_G[0].size() != n || ws.rho_spin_G[1].size() != n || ws.rho_spin_G_old[0].size() != n ||
        ws.rho_spin_G_old[1].size() != n)
        throw std::invalid_argument("PW spin density mix: incompatible shapes");
    if (!std::isfinite(ws.mix_beta))
        throw std::invalid_argument("PW spin density mix: nonfinite fraction");
    const xt::xarray<std::complex<AccReal>>* output[2] = {&alpha, &beta};
    AccReal residual2 = 0;
    for (int spin = 0; spin < 2; ++spin)
    {
        for (std::size_t g = 0; g < n; ++g)
        {
            const auto value = (*output[spin])[g];
            const auto previous = ws.rho_spin_G[spin][g];
            if (!std::isfinite(value.real()) || !std::isfinite(value.imag()) || !std::isfinite(previous.real()) ||
                !std::isfinite(previous.imag()))
                throw std::invalid_argument("PW spin density mix: nonfinite density");
            residual2 += std::norm(value - previous);
        }
    }
    const AccReal residual = std::sqrt(residual2);
    if (!std::isfinite(residual))
        throw std::invalid_argument("PW spin density mix: residual overflow");
    if (spin_input_.size() != 2 * n || spin_output_.size() != 2 * n)
        throw std::invalid_argument("PW spin density mix: call prepare for this G-sphere");
    for (int spin = 0; spin < 2; ++spin)
    {
        for (std::size_t g = 0; g < n; ++g)
        {
            spin_input_[spin * n + g] = ws.rho_spin_G[spin][g];
            spin_output_[spin * n + g] = (*output[spin])[g];
        }
    }
    internal::pulay_mix(spin_output_, spin_input_, ws.pulay_res, ws.pulay_rho, ws.mix_beta, ws.pulay_depth);
    for (std::size_t g = 0; g < n; ++g)
    {
        ws.rho_G_old[g] = ws.rho_G[g];
        for (int spin = 0; spin < 2; ++spin)
        {
            ws.rho_spin_G_old[spin][g] = ws.rho_spin_G[spin][g];
            ws.rho_spin_G[spin][g] = spin_output_[spin * n + g];
        }
        ws.rho_G[g] = ws.rho_spin_G[0][g] + ws.rho_spin_G[1][g];
    }
    return residual;
}

void DensityBuilder::begin(const PWWorkspace& ws)
{
    auto* acc = rho_r_accum_.data();
    for (int i = 0; i < ws.nr; ++i)
        acc[i] = static_cast<AccReal>(0);
}

void DensityBuilder::accumulate_kpoint(const PWWorkspace& ws, AccReal weight, int n_bands, AccReal spin_degen)
{
    accumulate(ws, weight, n_bands, spin_degen, nullptr);
}

void DensityBuilder::accumulate_kpoint(const PWWorkspace& ws, AccReal weight, int n_bands, const AccReal* occ)
{
    accumulate(ws, weight, n_bands, 2, occ);
}

void DensityBuilder::accumulate(const PWWorkspace& ws, AccReal weight, int bands, AccReal degen, const AccReal* occ)
{
    if (ws.nr <= 0 || !ws.fft || !ws.n_g || ws.wfc.dimension() != 2)
        return;
    const int nb = std::min({bands, static_cast<int>(ws.eigenvalues.size()), static_cast<int>(ws.wfc.shape(0))});
    wave_fft_.bind(ws);
    const auto partner = reflected_modes(ws);
    using Complex = std::complex<AccReal>;
    const auto paired = [&](const Complex* v) {
        if (partner.empty())
            return false;
        for (int i = 0; i < ws.n_g; ++i)
        {
            if (v[i] != std::conj(v[partner[i]]))
                return false;
        }
        return true;
    };
    auto* grid = psi_cc_.data();
    auto* acc = rho_r_accum_.data();
    for (int b = 0; b < nb; ++b)
    {
        AccReal f = occ ? occ[b] : degen;
        if (f == 0)
            continue;
        const auto* v = ws.wfc.data() + static_cast<std::ptrdiff_t>(b) * ws.n_g;
        // Reflected conjugate columns share a pointwise phase. Thus
        // |sqrt(f) u + i sqrt(g) v|² = f |u|² + g |v|² even away from Γ.
        // Signed occupations and complex orbitals use individual transforms.
        if (b + 1 < nb && f > 0)
        {
            const AccReal next = occ ? occ[b + 1] : degen;
            if (next > 0 && paired(v) && paired(v + ws.n_g))
            {
                packed_.resize(ws.n_g);
                const AccReal a = std::sqrt(f);
                const AccReal c = std::sqrt(next);
                for (int i = 0; i < ws.n_g; ++i)
                {
                    const auto z = v[ws.n_g + i];
                    packed_[i] = a * v[i] + c * Complex(-z.imag(), z.real());
                }
                v = packed_.data();
                f = 1;
                ++b;
            }
        }
        wave_fft_.inverse(ws, v, grid);
        const AccReal scale = weight * f / ws.omega;
        for (int i = 0; i < ws.nr; ++i)
            acc[i] += scale * (grid[i][0] * grid[i][0] + grid[i][1] * grid[i][1]);
    }
}

AccReal DensityBuilder::finish(PWWorkspace& ws, Preconditioner preconditioner)
{
    if (ws.nr <= 0 || !ws.fft)
        throw std::logic_error("PW density mix: no prepared FFT grid");
    if (ws.rho_G.size() != static_cast<std::size_t>(ws.n_g))
        throw std::invalid_argument("PW density mix: incompatible G-sphere");

    ws.rho_G_old = ws.rho_G;
    extract(ws, ws.rho_G);
    AccReal residual2 = 0;
    for (int ig = 0; ig < ws.n_g; ++ig)
        residual2 += std::norm(ws.rho_G[ig] - ws.rho_G_old[ig]);
    const AccReal residual = std::sqrt(residual2);
    if (!std::isfinite(residual))
        throw std::invalid_argument("PW density mix: nonfinite residual");
    if (preconditioner == Preconditioner::kerker)
    {
        // Kerker, Phys. Rev. B 23, 3082 (1981). The Hartree response
        // amplifies long waves as 1/G². Screen the residual in O(n_G)
        // before Pulay forms both its Gram matrix and its density step.
        // Leave the mean charge and the convergence test above unchanged.
        constexpr AccReal q = 0.5; // inverse screening length [Bohr⁻¹]
        for (int ig = 0; ig < ws.n_g; ++ig)
        {
            const auto g2 = ws.gvec->g[ig].norm_squared();
            if (g2 > 0)
                ws.rho_G[ig] = ws.rho_G_old[ig] + (ws.rho_G[ig] - ws.rho_G_old[ig]) * (g2 / (g2 + q * q));
        }
    }
    internal::pulay_mix(ws.rho_G, ws.rho_G_old, ws.pulay_res, ws.pulay_rho, ws.mix_beta, ws.pulay_depth);
    return residual;
}

void DensityBuilder::extract(const PWWorkspace& ws, xt::xarray<std::complex<AccReal>>& rho_out)
{
    if (ws.nr <= 0 || !ws.fft)
        return;

    int nc = ws.nc;
    auto* rho_g_full = rho_g_full_.data();
    ws.fft->r2c(rho_r_accum_.data(), rho_g_full);

    if (static_cast<int>(rho_out.size()) != ws.n_g)
        rho_out.resize({static_cast<std::size_t>(ws.n_g)});

    int nx = ws.fft_nx;
    int ny = ws.fft_ny;
    int nz = ws.fft_nz;
    const auto& gv = *ws.gvec;
    AccReal inv_nr = static_cast<AccReal>(1) / static_cast<AccReal>(ws.nr);
    for (int ig = 0; ig < ws.n_g; ++ig)
    {
        if (!below_nyquist(gv.h[ig], gv.k[ig], gv.l[ig], nx, ny, nz))
        {
            rho_out[ig] = 0;
            continue;
        }
        bool conj = false;
        const int idx = half_complex_index(gv.h[ig], gv.k[ig], gv.l[ig], nx, ny, nz, conj);
        if (idx >= 0 && idx < nc)
        {
            rho_out[ig] =
                std::complex<AccReal>(static_cast<AccReal>(rho_g_full[idx][0]) * inv_nr,
                                      static_cast<AccReal>(conj ? -rho_g_full[idx][1] : rho_g_full[idx][1]) * inv_nr);
        }
        else
        {
            rho_out[ig] = std::complex<AccReal>(0, 0);
        }
    }
}

} // namespace ATV::cpu::pw::internal
