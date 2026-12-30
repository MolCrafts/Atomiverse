/// @file cpu/planewave/internal/translation_predictor.cpp
/// @brief Bloch decomposition of the fixed-occupation SCF predictor.
#include "atomiverse/cpu/planewave/internal/translation_predictor.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>

namespace ATV::cpu::pw::internal
{

// Absolute cancellation error [Ha] in a Fourier coefficient. This only
// selects the initial guess. The accepting solve uses all coefficients.
constexpr auto kFourierNoise = 64 * std::numeric_limits<AccReal>::epsilon();

TranslationPredictor::TranslationPredictor(PWGridView grid, const PWWorkspace& full, const PWWorkspace& bands,
                                           int occupied)
{
    // A nonlocal operator may couple different residues even when Vloc does not.
    for (const auto& atom : bands.kb_proj)
    {
        if (!atom.empty())
            return;
    }

    // If all nonzero Fourier indices are multiples of p, V(r+a/p) = V(r).
    // Use only periods sampled by both grids. Allow structure-factor cancellation
    // noise here and check the actual effective potential on every trial below.
    int px = std::gcd(full.fft_nx, bands.fft_nx);
    int py = std::gcd(full.fft_ny, bands.fft_ny);
    int pz = std::gcd(full.fft_nz, bands.fft_nz);
    const auto& density = grid.modes;
    for (int i = 0; i < density.count(); ++i)
    {
        if (std::abs(grid.local_potential[i]) <= kFourierNoise)
            continue;
        px = std::gcd(px, density.h[i]);
        py = std::gcd(py, density.k[i]);
        pz = std::gcd(pz, density.l[i]);
        if (px == 1 && py == 1 && pz == 1)
            return;
    }
    // A band insulator fills an integer number of bands per translation
    // sector. Use the largest compatible subgroup for this trial filling.
    px = std::gcd(px, occupied);
    py = std::gcd(py, occupied / px);
    pz = std::gcd(pz, occupied / (px * py));
    const int count = px * py * pz;
    if (count == 1)
        return;
    for (int i = 0; i < density.count(); ++i)
    {
        if (density.h[i] % px || density.k[i] % py || density.l[i] % pz)
            coupling_.push_back(i);
    }
    filled_ = occupied / count;
    sectors_.resize(count);
    const auto& g = *bands.gvec;
    const auto residue = [&](int i) {
        return fft_index(g.h[i], px) + px * (fft_index(g.k[i], py) + py * fft_index(g.l[i], pz));
    };
    // G = p m + r. The common Bloch phase of each residue cancels in
    // |psi|² and in V(G-G'). Keep physical momenta and T unchanged.
    for (int i = 0; i < bands.n_g; ++i)
    {
        auto& sector = sectors_[residue(i)];
        sector.indices.push_back(i);
        auto& modes = sector.modes;
        modes.g.push_back(g.g[i]);
        modes.ekin.push_back(g.ekin[i]);
        modes.h.push_back((g.h[i] - fft_index(g.h[i], px)) / px);
        modes.k.push_back((g.k[i] - fft_index(g.k[i], py)) / py);
        modes.l.push_back((g.l[i] - fft_index(g.l[i], pz)) / pz);
    }
    partner_ = conjugate_indices(bands);
    for (int i = 0; i < count; ++i)
    {
        auto& sector = sectors_[i];
        if (sector.modes.count() < filled_)
            return;
        sector.modes.kvec = g.kvec;
        if (!partner_.empty())
        {
            const int opposite = residue(partner_[sector.indices.front()]);
            if (opposite != i)
                sector.multiplicity = opposite > i ? 2 : 0;
        }
    }
    const auto prepare_grid = [&](PWWorkspace& dst, const PWWorkspace& src) {
        dst.fft_nx = src.fft_nx / px;
        dst.fft_ny = src.fft_ny / py;
        dst.fft_nz = src.fft_nz / pz;
        dst.fft = std::make_unique<FFTPlan3D>(dst.fft_nx, dst.fft_ny, dst.fft_nz);
        dst.nr = dst.fft->nr();
        dst.nc = dst.fft->nc();
        dst.omega = full.omega; // coefficients are normalized in the original cell
    };
    prepare_grid(small_, bands);
    prepare_grid(tile_, full);
    small_.V_eff_r.resize({static_cast<std::size_t>(small_.nr)});
    // Both workspaces receive the eigenvalue buffer in turn.
    const auto bands_per_sector = static_cast<std::size_t>(filled_);
    small_.eigenvalues.resize({bands_per_sector});
    tile_.eigenvalues.resize({bands_per_sector});
    density_.prepare(tile_);
    solver_.emplace(filled_, 0., 40);
    for (auto& sector : sectors_)
    {
        if (sector.multiplicity == 0)
            continue;
        small_.bind({sector.modes});
        // Davidson treats a matrix as a trial even when adding independent
        // seeds. Keep the storage flat until the first solve shapes it in place.
        sector.orbitals.resize({bands_per_sector * small_.n_g});
        solver_->prepare(small_);
        solver_->prepare_seeds(small_, sector.seeds);
    }
}

bool TranslationPredictor::step(PWWorkspace& bands, const PWWorkspace& full, AccReal weight, AccReal tolerance,
                                DavidsonSolver::TrialRefinement refinement, AccReal* density)
{
    if (!solver_)
        return false;
    // A symmetry-breaking density must be free to evolve. Abandon folding
    // permanently on a mismatch, even if a later potential regains the period.
    for (int i : coupling_)
    {
        if (!(std::abs(full.V_eff_G[i]) <= kFourierNoise))
        {
            solver_.reset();
            return false;
        }
    }

    // Average over translations to project V onto its sector diagonal.
    // Checking the forbidden coefficients before transforming avoids
    // mistaking accumulated FFT roundoff for a physical coupling.
    small_.V_eff_r.fill(0);
    for (std::ptrdiff_t z = 0; z < bands.fft_nz; ++z)
    {
        for (std::ptrdiff_t y = 0; y < bands.fft_ny; ++y)
        {
            const auto* row = bands.V_eff_r.data() + bands.fft_nx * (y + bands.fft_ny * z);
            auto* tile =
                small_.V_eff_r.data() + small_.fft_nx * (y % small_.fft_ny + small_.fft_ny * (z % small_.fft_nz));
            for (int x = 0; x < bands.fft_nx; x += small_.fft_nx)
            {
                for (int i = 0; i < small_.fft_nx; ++i)
                    tile[i] += row[x + i];
            }
        }
    }
    small_.V_eff_r /= static_cast<AccReal>(sectors_.size());

    // With P sectors, N bands and M grid points the local products now cost
    // O(N (M/P) log(M/P)). Each sector retains its own warm Ritz vectors.
    solver_->set_tolerance(tolerance);
    density_.begin(tile_);
    const auto n = sectors_.size() * filled_;
    bands.wfc.resize({n, static_cast<std::size_t>(bands.n_g)});
    bands.wfc.fill(std::complex<AccReal>{});
    bands.eigenvalues.resize({n});
    int first = 0;
    for (auto& sector : sectors_)
    {
        const int copies = sector.multiplicity;
        if (!copies)
            continue;
        small_.bind({sector.modes});
        std::swap(small_.wfc, sector.orbitals);
        const bool warm = small_.wfc.dimension() == 2;
        solver_->step(small_, &sector.seeds, warm, nullptr, refinement);
        tile_.bind(small_.point());
        std::swap(tile_.wfc, small_.wfc);
        std::swap(tile_.eigenvalues, small_.eigenvalues);
        density_.accumulate_kpoint(tile_, copies * weight, filled_);
        // A conjugate pair u, Ju gives the real basis (u+Ju)/√2,
        // (u-Ju)/(i√2). This preserves the occupied projector and the
        // paired transforms on the subsequent full-cell sweep.
        for (int b = 0; b < filled_; ++b)
        {
            bands.eigenvalues[first] = tile_.eigenvalues[b];
            if (copies == 2)
                bands.eigenvalues[first + 1] = tile_.eigenvalues[b];
            for (int j = 0; j < tile_.n_g; ++j)
            {
                const int i = sector.indices[j];
                const auto v = tile_.wfc(b, j);
                if (copies == 1)
                {
                    bands.wfc(first, i) = v;
                    continue;
                }
                const auto c = v / std::numbers::sqrt2;
                bands.wfc(first, i) = c;
                bands.wfc(first, partner_[i]) = std::conj(c);
                bands.wfc(first + 1, i) = {c.imag(), -c.real()};
                bands.wfc(first + 1, partner_[i]) = {c.imag(), c.real()};
            }
            first += copies;
        }
        std::swap(tile_.wfc, sector.orbitals);
    }
    for (std::ptrdiff_t z = 0; z < full.fft_nz; ++z)
    {
        for (std::ptrdiff_t y = 0; y < full.fft_ny; ++y)
        {
            auto* row = density + full.fft_nx * (y + full.fft_ny * z);
            const auto* values =
                density_.accumulation() + tile_.fft_nx * (y % tile_.fft_ny + tile_.fft_ny * (z % tile_.fft_nz));
            for (int x = 0; x < full.fft_nx; x += tile_.fft_nx)
            {
                for (int i = 0; i < tile_.fft_nx; ++i)
                    row[x + i] += values[i];
            }
        }
    }
    return true;
}
} // namespace ATV::cpu::pw::internal
