/// @file cpu/planewave/internal/wave_fft.cpp
/// @brief WaveFFT and reflected_modes.
#include "atomiverse/cpu/planewave/internal/wave_fft.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace ATV::cpu::pw::internal
{

namespace
{

// A wavefunction sphere spans half the density bandwidth, so its shifted
// support fits in the first half of each axis of the density grid. Round that
// width up to an even count (the transform batches vectors in pairs).
int wave_width(int n) { return std::min(n, 2 * ((n + 3) / 4)); }

} // namespace

void WaveFFT::prepare(const PWWorkspace& ws, PrunedFFT3D::Planning planning)
{
    const int nx = ws.fft_nx;
    const int ny = ws.fft_ny;
    const int nz = ws.fft_nz;
    if (pruned_ && pruned_->nx() == nx && pruned_->ny() == ny && pruned_->nz() == nz)
        return;
    if (nx <= 0 || ny <= 0 || nz <= 0 || nx * ny * nz != ws.nr)
        throw std::invalid_argument("PW: inconsistent wavefunction FFT grid");
    indices_.clear();
    pruned_ = std::make_unique<PrunedFFT3D>(PrunedFFT3D::Layout::complex, nx, ny, nz, wave_width(nx), wave_width(ny),
                                            false, planning);
}

void WaveFFT::bind(const PWWorkspace& ws)
{
    indices_.clear();
    if (!pruned_ || ws.fft_nx != pruned_->nx() || ws.fft_ny != pruned_->ny() || ws.fft_nz != pruned_->nz() || !ws.n_g)
        return;
    const auto& g = *ws.gvec;
    const auto [h0, h1] = std::ranges::minmax_element(g.h);
    const auto [k0, k1] = std::ranges::minmax_element(g.k);
    const int nx = pruned_->nx();
    const int ny = pruned_->ny();
    if (*h1 - *h0 >= wave_width(nx) || *k1 - *k0 >= wave_width(ny))
        return;
    // Shift both sides of <G|V|G'> by the same reciprocal vector.
    indices_.resize(ws.n_g);
    for (int i = 0; i < ws.n_g; ++i)
        indices_[i] = g.h[i] - *h0 + nx * (g.k[i] - *k0 + ny * fft_index(g.l[i], ws.fft_nz));
}

int WaveFFT::index(const PWWorkspace& ws, int mode) const
{
    if (!indices_.empty())
        return indices_[mode];
    const auto& g = *ws.gvec;
    return fft_index(g.h[mode], ws.fft_nx) +
           ws.fft_nx * (fft_index(g.k[mode], ws.fft_ny) + ws.fft_ny * fft_index(g.l[mode], ws.fft_nz));
}

void WaveFFT::scatter_(const PWWorkspace& ws, const std::complex<AccReal>* psi, fftw_complex* grid) const
{
    std::memset(grid, 0, ws.nr * sizeof(fftw_complex));
    for (int i = 0; i < ws.n_g; ++i)
    {
        auto& value = grid[index(ws, i)];
        value[0] = psi[i].real();
        value[1] = psi[i].imag();
    }
}

void WaveFFT::inverse(const PWWorkspace& ws, const std::complex<AccReal>* psi, fftw_complex* grid) const
{
    scatter_(ws, psi, grid);
    if (indices_.empty())
    {
        ws.fft->c2c_bwd(grid);
    }
    else
    {
        pruned_->backward(grid);
    }
}

void WaveFFT::apply_local(const PWWorkspace& ws, const std::complex<AccReal>* psi, std::complex<AccReal>* result,
                          fftw_complex* grid) const
{
    const auto& g = *ws.gvec;
    scatter_(ws, psi, grid);
    if (indices_.empty())
    {
        ws.fft->c2c_bwd(grid);
        for (int i = 0; i < ws.nr; ++i)
        {
            grid[i][0] *= ws.V_eff_r[i];
            grid[i][1] *= ws.V_eff_r[i];
        }
        ws.fft->c2c_fwd(grid);
    }
    else
    {
        pruned_->apply_real(grid, ws.V_eff_r.data());
    }
    const AccReal inv_n = static_cast<AccReal>(1) / ws.nr;
    for (int i = 0; i < ws.n_g; ++i)
    {
        const auto& value = grid[index(ws, i)];
        result[i] = std::complex<AccReal>(value[0], value[1]) * inv_n + g.ekin[i] * psi[i];
    }
}

std::vector<int> reflected_modes(const PWWorkspace& ws)
{
    const int ng = ws.n_g;
    if (!ng || !ws.gvec || ws.fft_nx <= 0 || ws.fft_ny <= 0 || ws.fft_nz <= 0 ||
        ws.nr != ws.fft_nx * ws.fft_ny * ws.fft_nz)
        return {};
    const auto& g = *ws.gvec;
    const auto bounds = [](const auto& axis) {
        const auto [lo, hi] = std::minmax_element(axis.begin(), axis.end());
        return *lo + *hi;
    };
    const int h = bounds(g.h);
    const int k = bounds(g.k);
    const int l = bounds(g.l);
    const auto index = [&](int x, int y, int z) {
        return fft_index(x, ws.fft_nx) + ws.fft_nx * (fft_index(y, ws.fft_ny) + ws.fft_ny * fft_index(z, ws.fft_nz));
    };
    std::vector<int> lookup(ws.nr, -1);
    std::vector<int> partner(ng);
    for (int i = 0; i < ng; ++i)
    {
        auto& slot = lookup[index(g.h[i], g.k[i], g.l[i])];
        if (slot >= 0)
            return {};
        slot = i;
    }
    for (int i = 0; i < ng; ++i)
    {
        const int j = lookup[index(h - g.h[i], k - g.k[i], l - g.l[i])];
        if (j < 0 || g.h[i] + g.h[j] != h || g.k[i] + g.k[j] != k || g.l[i] + g.l[j] != l)
            return {};
        partner[i] = j;
    }
    return partner;
}

} // namespace ATV::cpu::pw::internal
