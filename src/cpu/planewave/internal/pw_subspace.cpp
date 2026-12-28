/// @file cpu/planewave/internal/pw_subspace.cpp
/// @brief Davidson subspace utilities (moved verbatim from pw_davidson.cpp).

#include "atomiverse/cpu/planewave/internal/pw_subspace.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/planewave/internal/projector_harmonics.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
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

void jacobi_eigh(int n, AccReal* A, AccReal* eig, AccReal* vecs, int max_sweep)
{
    // Initialize eigenvectors to identity
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            vecs[i * n + j] = (i == j) ? static_cast<AccReal>(1) : static_cast<AccReal>(0);
        eig[i] = A[i * n + i];
    }

    for (int sweep = 0; sweep < max_sweep; ++sweep)
    {
        AccReal max_off = 0;
        for (int i = 0; i < n; ++i)
        {
            for (int j = i + 1; j < n; ++j)
                max_off = std::max(max_off, std::abs(A[i * n + j]));
        }
        if (max_off < static_cast<AccReal>(1e-14))
            break;

        for (int p = 0; p < n - 1; ++p)
        {
            for (int q = p + 1; q < n; ++q)
            {
                AccReal apq = A[p * n + q];
                if (std::abs(apq) < static_cast<AccReal>(1e-14))
                    continue;
                AccReal app = A[p * n + p];
                AccReal aqq = A[q * n + q];
                AccReal theta = static_cast<AccReal>(0.5) * std::atan2(static_cast<AccReal>(2) * apq, aqq - app);
                AccReal c = std::cos(theta);
                AccReal s = std::sin(theta);

                // Rotate A
                A[p * n + p] = c * c * app + s * s * aqq - static_cast<AccReal>(2) * c * s * apq;
                A[q * n + q] = s * s * app + c * c * aqq + static_cast<AccReal>(2) * c * s * apq;
                A[p * n + q] = A[q * n + p] = static_cast<AccReal>(0);
                for (int r = 0; r < n; ++r)
                {
                    if (r == p || r == q)
                        continue;
                    AccReal arp = A[r * n + p];
                    AccReal arq = A[r * n + q];
                    A[r * n + p] = A[p * n + r] = c * arp - s * arq;
                    A[r * n + q] = A[q * n + r] = s * arp + c * arq;
                }
                // Rotate eigenvectors
                for (int r = 0; r < n; ++r)
                {
                    AccReal vrp = vecs[r * n + p];
                    AccReal vrq = vecs[r * n + q];
                    vecs[r * n + p] = c * vrp - s * vrq;
                    vecs[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    for (int i = 0; i < n; ++i)
        eig[i] = A[i * n + i];

    // Sort eigenpairs ascending: callers take the first n_bands columns
    // as the occupied bands, which is only correct in ascending order.
    std::vector<int> order(n);
    for (int i = 0; i < n; ++i)
        order[i] = i;
    std::ranges::sort(order, [&](int a, int b) { return eig[a] < eig[b]; });
    std::vector<AccReal> eig_s(n);
    std::vector<AccReal> vecs_s(static_cast<size_t>(n) * n);
    for (int k = 0; k < n; ++k)
    {
        eig_s[k] = eig[order[k]];
        for (int i = 0; i < n; ++i)
            vecs_s[i * n + k] = vecs[i * n + order[k]];
    }
    for (int i = 0; i < n; ++i)
        eig[i] = eig_s[i];
    for (size_t i = 0; i < vecs_s.size(); ++i)
        vecs[i] = vecs_s[i];
}

void jacobi_eigh_hermitian(int n, std::complex<AccReal>* A, AccReal* eig, std::complex<AccReal>* vecs, int max_sweep)
{
    // Initialize eigenvectors to identity.
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            vecs[i * n + j] = (i == j) ? std::complex<AccReal>(1, 0) : std::complex<AccReal>(0, 0);
        eig[i] = A[i * n + i].real();
    }

    for (int sweep = 0; sweep < max_sweep; ++sweep)
    {
        AccReal max_off = 0;
        for (int i = 0; i < n; ++i)
        {
            for (int j = i + 1; j < n; ++j)
                max_off = std::max(max_off, std::abs(A[i * n + j]));
        }
        if (max_off < static_cast<AccReal>(1e-14))
            break;

        for (int p = 0; p < n - 1; ++p)
        {
            for (int q = p + 1; q < n; ++q)
            {
                const std::complex<AccReal> apq = A[p * n + q];
                const AccReal m = std::abs(apq);
                if (m < static_cast<AccReal>(1e-14))
                    continue;
                const AccReal app = A[p * n + p].real();
                const AccReal aqq = A[q * n + q].real();
                // Phase e^{i phi} of a_pq; in the basis (e_p, e^{-i phi} e_q)
                // the 2x2 block is real symmetric with off-diagonal m, and
                // the standard real rotation applies.
                const std::complex<AccReal> ph = apq / m; // e^{i phi}
                const std::complex<AccReal> phc = std::conj(ph);
                const AccReal theta = static_cast<AccReal>(0.5) * std::atan2(static_cast<AccReal>(2) * m, aqq - app);
                const AccReal c = std::cos(theta);
                const AccReal s = std::sin(theta);

                // Rotate A (U columns: U_p = c e_p - s e^{-i phi} e_q,
                //                      U_q = s e_p + c e^{-i phi} e_q).
                A[p * n + p] =
                    std::complex<AccReal>(c * c * app + s * s * aqq - static_cast<AccReal>(2) * c * s * m, 0);
                A[q * n + q] =
                    std::complex<AccReal>(s * s * app + c * c * aqq + static_cast<AccReal>(2) * c * s * m, 0);
                A[p * n + q] = A[q * n + p] = std::complex<AccReal>(0, 0);
                for (int r = 0; r < n; ++r)
                {
                    if (r == p || r == q)
                        continue;
                    const std::complex<AccReal> arp = A[r * n + p];
                    const std::complex<AccReal> arq = A[r * n + q];
                    A[r * n + p] = c * arp - s * (phc * arq);
                    A[r * n + q] = s * arp + c * (phc * arq);
                    A[p * n + r] = std::conj(A[r * n + p]);
                    A[q * n + r] = std::conj(A[r * n + q]);
                }
                // Rotate eigenvector columns.
                for (int r = 0; r < n; ++r)
                {
                    const std::complex<AccReal> vrp = vecs[r * n + p];
                    const std::complex<AccReal> vrq = vecs[r * n + q];
                    vecs[r * n + p] = c * vrp - s * (phc * vrq);
                    vecs[r * n + q] = s * vrp + c * (phc * vrq);
                }
            }
        }
    }
    for (int i = 0; i < n; ++i)
        eig[i] = A[i * n + i].real();

    // Sort eigenpairs ascending (callers take the first n_bands columns).
    std::vector<int> order(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i)
        order[static_cast<size_t>(i)] = i;
    std::ranges::sort(order, [&](int a, int b) { return eig[a] < eig[b]; });
    std::vector<AccReal> eig_s(static_cast<size_t>(n));
    std::vector<std::complex<AccReal>> vecs_s(static_cast<size_t>(n) * n);
    for (int k = 0; k < n; ++k)
    {
        eig_s[static_cast<size_t>(k)] = eig[order[static_cast<size_t>(k)]];
        for (int i = 0; i < n; ++i)
        {
            vecs_s[static_cast<std::size_t>(i) * n + k] =
                vecs[static_cast<std::size_t>(i) * n + order[static_cast<size_t>(k)]];
        }
    }
    for (int i = 0; i < n; ++i)
        eig[i] = eig_s[static_cast<size_t>(i)];
    for (size_t i = 0; i < vecs_s.size(); ++i)
        vecs[i] = vecs_s[i];
}

// The prefix has already passed both projection sweeps. Compact only
// independent new directions into the same column storage.
int orthonormalize(std::vector<std::complex<AccReal>>& sub_vectors, int ng, int kept, int n_sub,
                   std::vector<double>& overlaps, bool real_bloch, AccReal min_norm2, std::vector<int>* dropped)
{
    // Split each panel in two. Once the left half is orthonormal, project
    // all remaining columns twice with X -= Q (Q† X). For reflected Bloch
    // columns the imaginary part of Q† X cancels pairwise.
    const int rows = real_bloch ? 2 * ng : ng;
    const auto gemm = real_bloch ? dgemm_ : zgemm_;
    constexpr double one[] = {1, 0};
    constexpr double zero[] = {0, 0};
    constexpr double minus_one[] = {-1, 0};

    auto column = [&](int i) { return sub_vectors.data() + static_cast<std::size_t>(i) * ng; };
    auto append = [&](auto&& self, int prefix, int first, int count) -> void {
        const int rank = kept - prefix;
        if (rank > 0)
        {
            const auto* q = reinterpret_cast<const double*>(column(prefix));
            auto* x = reinterpret_cast<double*>(column(first));
            const auto size = static_cast<std::size_t>(rank) * count * (real_bloch ? 1 : 2);
            if (overlaps.size() < size)
                overlaps.resize(size);
            for (int pass = 0; pass < 2; ++pass)
            {
                gemm(real_bloch ? "T" : "C", "N", &rank, &count, &rows, one, q, &rows, x, &rows, zero, overlaps.data(),
                     &rank);
                gemm("N", "N", &rows, &count, &rank, minus_one, q, &rows, overlaps.data(), &rank, one, x, &rows);
            }
        }
        if (count > 1)
        {
            const int start = kept;
            self(self, start, first, count / 2);
            self(self, start, first + count / 2, count - count / 2);
            return;
        }
        const auto* v = column(first);
        AccReal norm2 = 0;
        for (int i = 0; i < ng; ++i)
            norm2 += std::norm(v[i]);
        if (norm2 < min_norm2)
        {
            if (dropped)
                dropped->push_back(first);
            return;
        }
        auto* out = column(kept++);
        const AccReal scale = 1 / std::sqrt(norm2);
        for (int i = 0; i < ng; ++i)
            out[i] = v[i] * scale;
    };
    if (n_sub > kept)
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

/// ψ_nlm(q) = i^l Y_lm(q̂) χ(q) exp(-iq·R) on q = k+G, plus noise.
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
