/// @file cpu/planewave/internal/pw_subspace.cpp
/// @brief Davidson subspace utilities.

#include "atomiverse/cpu/planewave/internal/pw_subspace.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "atomiverse/cpu/planewave/internal/projector_harmonics.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <span>

namespace ATV::cpu::pw::internal
{

namespace
{

/// Deterministic LCG in [-0.5, 0.5) for the atomic+random initial-guess
/// perturbation. Seeded per subspace-vector index so the result is
/// independent of which MPI rank handles which k-point (std::rand's
/// global stream would make the wavefunction guess rank-layout
/// dependent).
struct TinyRng
{
    std::uint32_t state;
    explicit TinyRng(std::uint32_t seed) : state(seed * 2654435761u + 1u) {}
    AccReal next()
    {
        state = state * 1664525u + 1013904223u;
        return static_cast<AccReal>(state) / static_cast<AccReal>(4294967296.0) - static_cast<AccReal>(0.5);
    }
};

} // namespace

void compute_ylm(AccReal x, AccReal y, AccReal z, AccReal r, int l, AccReal* out)
{
    if (l < 0 || l > kMaxProjectorAngular)
        reject_projector_angular();
    for (int m = 0; m < n_m_for_l(l); ++m)
        out[m] = real_spherical_harmonic(l, m, x, y, z, r);
}

namespace
{
// Cholesky QR on a projected panel X. Test X†X - δI before changing X:
// σ_min(X) must clear both the drop threshold and Gram roundoff.
// Otherwise use the recursive projections below,
// which can recover small independent directions after cancellation.
bool panel_qr(double* x, int rows, int count, bool real_bloch, std::vector<double>& overlaps, AccReal min_norm2)
{
    const auto gram = real_bloch ? dsyrk_ : zherk_;
    const auto factor = real_bloch ? dpotrf_ : zpotrf_;
    const auto solve = real_bloch ? dtrsm_ : ztrsm_;
    const std::size_t width = real_bloch ? 1 : 2;
    const int ld = count + 1;
    const auto stride = width * ld;
    const auto size = stride * count;
    if (size > overlaps.capacity())
        return false;
    if (overlaps.size() < size)
        overlaps.resize(size);
    auto* r = overlaps.data();
    auto* probe = r + width;
    constexpr double one[] = {1, 0};
    constexpr double zero[] = {0, 0};
    // Pack the transpose one row below the upper triangle. It has the
    // same spectrum even for complex X. The two diagonals are disjoint,
    // so the shifted test leaves the unshifted Gram matrix intact.
    gram("U", real_bloch ? "T" : "C", &count, &rows, one, x, &rows, zero, r, &ld);
    const auto diagonal = width * (ld + 1);
    double trace = 0;
    double largest = 0;
    for (int j = 0; j < count; ++j)
    {
        trace += r[j * diagonal];
        largest = std::max(largest, r[j * diagonal]);
    }
    const auto shift = std::max(2 * min_norm2, std::sqrt(std::numeric_limits<double>::epsilon()) * trace);
    const auto single_pass = std::max(shift, .01 * largest);
    int info = 0;
    const auto independent = [&](double bound) {
        for (int j = 0; j < count; ++j)
        {
            for (int i = 0; i <= j; ++i)
                std::copy_n(r + width * i + stride * j, width, probe + width * j + stride * i);
            probe[j * diagonal] -= bound;
        }
        factor("L", &count, probe, &ld, &info);
        return info == 0;
    };
    const bool well_conditioned = independent(single_pass);
    if (!well_conditioned && !independent(shift))
        return false;
    // X†X = R†R, Q = X R⁻¹. For less well-conditioned panels use
    // CholeskyQR2 (Yamamoto et al., 2015) to recover orthogonality.
    for (int pass = 0; pass < (well_conditioned ? 1 : 2); ++pass)
    {
        if (pass)
            gram("U", real_bloch ? "T" : "C", &count, &rows, one, x, &rows, zero, r, &ld);
        factor("U", &count, r, &ld, &info);
        if (info != 0)
            throw std::runtime_error("PW: loss of rank during Cholesky QR");
        solve("R", "U", "N", "N", &rows, &count, one, r, &ld, x, &rows);
    }
    return true;
}
// Daniel–Gragg–Kaufman–Stewart reorthogonalization. By Pythagoras,
// a column retains at most half its squared norm iff ||x_new||²
// <= ||Q†x_old||². A partial norm can rule this out early. If
// any column needs the second pass, keep the whole BLAS panel.
bool needs_reorthogonalization(const std::complex<AccReal>* v, int ng, int count, const double* coefficients,
                               int stride)
{
    for (int j = 0; j < count; ++j, v += ng, coefficients += stride)
    {
        AccReal removed = 0;
        for (int i = 0; i < stride; ++i)
            removed += coefficients[i] * coefficients[i];
        AccReal retained = 0;
        for (int i = 0; i < ng && retained <= removed; ++i)
            retained += std::norm(v[i]);
        if (retained <= removed)
            return true;
    }
    return false;
}

AccReal column_norm2(const std::complex<AccReal>* v, int ng, std::span<const std::complex<AccReal>> metric, int first)
{

    AccReal norm2 = 0;
    if (metric.empty())
    {
        for (int i = 0; i < ng; ++i)
            norm2 += std::norm(v[i]);
    }
    else
    {
        const auto* sv = metric.data() + static_cast<std::ptrdiff_t>(first) * ng;
        for (int i = 0; i < ng; ++i)
            norm2 += std::real(std::conj(v[i]) * sv[i]);
        if (!std::isfinite(norm2) || norm2 < -1e-20)
            throw std::runtime_error("PW overlap is not positive definite");
    }

    return norm2;
}
void retain_column(std::span<std::complex<AccReal>> image, int width, int first, int kept, AccReal scale)
{
    if (image.empty())
        return;
    for (int i = 0; i < width; ++i)
    {
        image[static_cast<std::size_t>(kept) * width + i] = image[static_cast<std::size_t>(first) * width + i] * scale;
    }
}
} // namespace

// The prefix is already orthonormal. Compact only
// independent new directions into the same column storage.
int orthonormalize(std::vector<std::complex<AccReal>>& sub_vectors, int ng, int kept, int n_sub,
                   std::vector<double>& overlaps, bool real_bloch, AccReal min_norm2, std::vector<int>* dropped,
                   std::span<std::complex<AccReal>> metric, std::span<std::complex<AccReal>> projected)
{
    // Split each panel in two. Once the left half is orthonormal, project
    // all remaining columns with X -= Q (Q† X). For reflected Bloch
    // columns the imaginary part of Q† X cancels pairwise.
    // The metric projection is (S Q)† X. Apply the same right factor
    // to X, S X and B† X to preserve both cached images by linearity.
    if (n_sub <= kept || n_sub <= 0)
        return kept;
    const bool selective = metric.empty() && projected.empty();
    const int np = projected.empty() ? 0 : static_cast<int>(projected.size() / n_sub);
    const int rows = real_bloch ? 2 * ng : ng;
    const int components = real_bloch ? 1 : 2;
    const auto gemm = real_bloch ? dgemm_ : zgemm_;
    constexpr double one[] = {1, 0};
    constexpr double zero[] = {0, 0};
    constexpr double minus_one[] = {-1, 0};

    auto column = [&](int i) { return sub_vectors.data() + static_cast<std::size_t>(i) * ng; };
    const auto project = [&](int start, int first, int count) {
        const int rank = kept - start;
        const auto* q = reinterpret_cast<const double*>(column(start));
        const auto* sq = metric.empty()
                             ? q
                             : reinterpret_cast<const double*>(metric.data() + static_cast<std::ptrdiff_t>(start) * ng);
        auto* x = reinterpret_cast<double*>(column(first));
        const auto size = static_cast<std::size_t>(rank) * count * (real_bloch ? 1 : 2);
        if (overlaps.size() < size)
            overlaps.resize(size);
        const auto update = [&](std::span<std::complex<AccReal>> image, int width) {
            const int stride = real_bloch ? 2 * width : width;
            auto* data = reinterpret_cast<double*>(image.data());
            gemm("N", "N", &stride, &count, &rank, minus_one, data + static_cast<std::ptrdiff_t>(start) * 2 * width,
                 &stride, overlaps.data(), &rank, one, data + static_cast<std::ptrdiff_t>(first) * 2 * width, &stride);
        };
        gemm(real_bloch ? "T" : "C", "N", &rank, &count, &rows, one, sq, &rows, x, &rows, zero, overlaps.data(), &rank);
        gemm("N", "N", &rows, &count, &rank, minus_one, q, &rows, overlaps.data(), &rank, one, x, &rows);
        if (!metric.empty())
            update(metric, ng);
        if (np)
            update(projected, np);
    };
    auto append = [&](auto&& self, int prefix, int first, int count) -> void {
        if (kept > prefix)
        {
            project(prefix, first, count);
            // A late loss of rank can amplify roundoff against earlier panels.
            // Repeat against the whole prefix in the Euclidean metric. Coupled
            // overlap and projector images retain both passes at each level.
            if (!selective)
            {
                project(prefix, first, count);
            }
            else if (needs_reorthogonalization(column(first), ng, count, overlaps.data(), components * (kept - prefix)))
            {
                project(0, first, count);
            }
        }
        // Stay within the reserved projection scratch.
        // Compaction and coupled images still need the columnwise updates.
        if (selective && kept == first && count > 1 && count <= ng - kept &&
            panel_qr(reinterpret_cast<double*>(column(first)), rows, count, real_bloch, overlaps, min_norm2))
        {
            kept += count;
            return;
        }
        if (count > 1)
        {
            const int start = kept;
            self(self, start, first, count / 2);
            self(self, start, first + count / 2, count - count / 2);
            return;
        }
        const auto* v = column(first);
        const auto norm2 = column_norm2(v, ng, metric, first);
        if (norm2 < min_norm2)
        {
            if (dropped)
                dropped->push_back(first);
            return;
        }
        const AccReal scale = 1 / std::sqrt(norm2);
        retain_column(sub_vectors, ng, first, kept, scale);
        retain_column(metric, ng, first, kept, scale);
        retain_column(projected, np, first, kept, scale);
        ++kept;
    };
    append(append, 0, kept, n_sub - kept);
    return kept;
}

namespace
{
struct KineticMode
{
    AccReal val;
    int idx;
};

/// Random perturbation, deterministic per state index (see TinyRng). It keeps
/// v(-q) = conj(v(q)) when the modes are paired.
void add_noise(std::span<const int> partner, int state, std::span<std::complex<AccReal>> column)
{
    TinyRng rng(static_cast<std::uint32_t>(state + 1));
    for (std::size_t ig = 0; ig < column.size(); ++ig)
    {
        const AccReal rnd = rng.next() * static_cast<AccReal>(1e-4);
        const auto j = partner.empty() ? ig : static_cast<std::size_t>(partner[ig]);
        if (j == ig)
        {
            column[ig] += rnd;
        }
        else if (ig < j)
        {
            const std::complex<AccReal> noise(rnd, rng.next() * static_cast<AccReal>(1e-4));
            column[ig] += noise;
            column[j] += std::conj(noise);
        }
    }
}

} // namespace

void fill_atomic_orbital(const GVectorList& modes, std::span<const AccReal> chi_G, int l, int m, const Vec3& position,
                         std::span<std::complex<AccReal>> column)
{
    // i^l = conj((−i)^l)
    const auto phase_l = minus_i_power(l);
    const std::complex<AccReal> il(phase_l.re, -phase_l.im);
    for (std::size_t ig = 0; ig < column.size(); ++ig)
    {
        const AccReal chi = chi_G[ig];
        if (std::abs(chi) < static_cast<AccReal>(1e-30))
            continue; // The column starts at zero.
        const AccReal Gx = modes.g[ig][0] + modes.kvec[0];
        const AccReal Gy = modes.g[ig][1] + modes.kvec[1];
        const AccReal Gz = modes.g[ig][2] + modes.kvec[2];
        const AccReal Gr = std::sqrt(Gx * Gx + Gy * Gy + Gz * Gz);
        const AccReal ylm = real_spherical_harmonic(l, m, Gx, Gy, Gz, Gr);
        const AccReal phase = Gx * position[0] + Gy * position[1] + Gz * position[2];
        const std::complex<AccReal> S(std::cos(phase), -std::sin(phase));
        column[ig] = il * ylm * chi * S;
    }
}

namespace
{
/// All atomic orbitals, one column after the other.
void fill_atomic_orbitals(const GVectorList& modes, AtomicOrbitalView orbitals, std::span<const Vec3> positions,
                          std::span<const int> partner, std::complex<AccReal>* columns)
{
    const int ng = modes.count();
    int j = 0;
    for (std::size_t ia = 0; ia < orbitals.size(); ++ia)
    {
        for (const auto& wave : orbitals[ia])
        {
            for (int m = 0; m < 2 * wave.l + 1; ++m, ++j)
            {
                const std::span column(columns + static_cast<std::ptrdiff_t>(j) * ng, static_cast<std::size_t>(ng));
                fill_atomic_orbital(modes, {wave.chi_G.data(), wave.chi_G.size()}, wave.l, m, positions[ia], column);
                add_noise(partner, j, column);
            }
        }
    }
}

/// Cosine and sine columns of the selected mode pairs. They are orthonormal
/// by construction and satisfy v(-q) = conj(v(q)), enabling real Davidson
/// projections.
void fill_standing_waves(std::span<const KineticMode> modes, const std::vector<bool>& selected,
                         std::span<const int> partner, std::complex<AccReal>* column)
{
    const auto ng = static_cast<std::ptrdiff_t>(partner.size());
    const AccReal scale = 1 / std::numbers::sqrt2;
    for (const auto& mode : modes)
    {
        const int i = mode.idx;
        const int j = partner[i];
        if (!selected[i] || j < i)
            continue;
        if (i == j)
        {
            column[i] = 1;
        }
        else
        {
            column[i] = column[j] = scale;
            column += ng;
            column[i] = {0, scale};
            column[j] = {0, -scale};
        }
        column += ng;
    }
}
} // namespace

int init_subspace(const GVectorList& modes, AtomicOrbitalView orbitals, std::span<const Vec3> positions,
                  const xt::xarray<std::complex<AccReal>>& trial, int n_bands,
                  std::vector<std::complex<AccReal>>& sub_vectors, std::vector<std::complex<AccReal>>* seeds,
                  std::span<const int> partner, std::vector<double>* scratch)
{
    std::vector<double> local;
    auto& overlaps = scratch ? *scratch : local;
    int ng = modes.count();
    int nb = n_bands;
    const bool have_wavefunctions = trial.dimension() == 2 && trial.shape()[0] >= static_cast<std::size_t>(nb) &&
                                    trial.shape()[1] == static_cast<std::size_t>(ng);

    if (seeds && !seeds->empty())
    {
        sub_vectors = *seeds;
        const int kept = static_cast<int>(sub_vectors.size() / ng);
        if (!have_wavefunctions)
            return kept;
        sub_vectors.insert(sub_vectors.end(), trial.begin(), trial.begin() + static_cast<std::size_t>(nb) * ng);
        return orthonormalize(sub_vectors, ng, kept, kept + nb, overlaps);
    }

    // ── Initialize subspace: lowest T(G) plane waves ──
    std::vector<KineticMode> diag(ng);
    for (int i = 0; i < ng; ++i)
        diag[i] = {modes.ekin[i], i};
    std::ranges::sort(diag, [](const KineticMode& a, const KineticMode& b) { return a.val < b.val; });

    // Count atomic wavefunction states: n_atoms × Σ (2l+1)
    int n_atom_states = 0;
    for (const auto& orbital : orbitals)
    {
        for (const auto& wave : orbital)
            n_atom_states += 2 * wave.l + 1;
    }

    int n_sub = 0;
    std::vector<bool> selected;
    if (n_atom_states >= nb)
    {
        n_sub = n_atom_states; // start from atomic wavefunctions
    }
    else
    {
        // Pad the occupied kinetic sphere by a surface-sized shell.
        // A fixed multiple of its volume makes the cubic Ritz solve
        // expensive even before any residual directions are added.
        const int shell = static_cast<int>(std::ceil(std::cbrt(static_cast<double>(nb) * nb)));
        n_sub = std::min(ng, nb + 3 * shell);
        if (!partner.empty())
        {
            // Close the kinetic pool under reflection even when the cutoff
            // splits a degenerate shell. Keep every original direction.
            selected.resize(ng);
            for (int j = 0; j < n_sub; ++j)
            {
                const int i = diag[j].idx;
                selected[i] = selected[partner[i]] = true;
            }
            n_sub = static_cast<int>(std::count(selected.begin(), selected.end(), true));
        }
    }
    const int warm_states = have_wavefunctions ? nb : 0;
    sub_vectors.assign(static_cast<std::size_t>(n_sub + warm_states) * ng, std::complex<AccReal>(0, 0));

    if (n_atom_states >= nb)
    {
        fill_atomic_orbitals(modes, orbitals, positions, partner, sub_vectors.data());
        n_sub = orthonormalize(sub_vectors, ng, 0, n_atom_states, overlaps);
    }
    else if (partner.empty())
    {
        for (int j = 0; j < n_sub; ++j)
            sub_vectors[static_cast<std::size_t>(j) * ng + diag[j].idx] = 1;
    }
    else
    {
        fill_standing_waves(diag, selected, partner, sub_vectors.data());
    }

    const int kept = n_sub;
    // Rank-deficient pools still need the joint top-up below. Never cache
    // those extra directions, which depend on the incoming trial orbitals.
    if (seeds && kept >= nb)
        seeds->assign(sub_vectors.begin(), sub_vectors.begin() + static_cast<std::ptrdiff_t>(kept) * ng);
    if (have_wavefunctions)
    {
        // Keep the atomic/kinetic seed pool: after H changes, old occupied
        // vectors alone could be an exact excited invariant subspace with
        // zero residual. Append coefficients only as numerical guesses; all
        // H images are recomputed in the current Davidson solve.
        for (int band = 0; band < nb; ++band)
        {
            for (int ig = 0; ig < ng; ++ig)
                sub_vectors[static_cast<std::size_t>(n_sub + band) * ng + ig] = trial(band, ig);
        }
        n_sub = orthonormalize(sub_vectors, ng, kept, kept + nb, overlaps);
    }

    // Top up with lowest-T(G) plane waves if drops left fewer than nb.
    for (int d = 0; n_sub < nb && d < ng; ++d)
    {
        auto* vj = &sub_vectors[static_cast<size_t>(n_sub) * ng];
        for (int ig = 0; ig < ng; ++ig)
            vj[ig] = std::complex<AccReal>(0, 0);
        vj[diag[d].idx] = std::complex<AccReal>(1, 0);
        for (int k = 0; k < n_sub; ++k)
        {
            const auto* vk = &sub_vectors[static_cast<size_t>(k) * ng];
            std::complex<AccReal> ov(0, 0);
            for (int ig = 0; ig < ng; ++ig)
                ov += std::conj(vk[ig]) * vj[ig];
            for (int ig = 0; ig < ng; ++ig)
                vj[ig] -= ov * vk[ig];
        }
        AccReal nrm2 = 0;
        for (int ig = 0; ig < ng; ++ig)
            nrm2 += std::norm(vj[ig]);
        if (nrm2 < static_cast<AccReal>(1e-6))
            continue;
        AccReal inv = static_cast<AccReal>(1) / std::sqrt(nrm2);
        for (int ig = 0; ig < ng; ++ig)
            vj[ig] *= inv;
        ++n_sub;
    }
    return n_sub;
}

} // namespace ATV::cpu::pw::internal
