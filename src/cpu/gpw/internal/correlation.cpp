/// @file src/cpu/gpw/internal/correlation.cpp
/// @brief MP2, direct RPA and spectral G0W0 on GPW orbitals.

#include "atomiverse/cpu/gpw/internal/correlation.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/cpu/gpw/internal/fft_cache.h"
#include "atomiverse/cpu/gpw/internal/mt_poisson.h"
#include "atomiverse/cpu/gpw/internal/poisson_fft.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/quasiparticle_root.h"

namespace ATV::cpu::gpw::internal
{
namespace
{

using scf::internal::SelfEnergyPole;
using Cplx = std::complex<double>;

constexpr double kMinGap = 1e-10;     // [Hartree]
constexpr double kMinSquared = 1e-10; // [Hartree²]

double conjugate(double x) { return x; }
Cplx conjugate(Cplx x) { return std::conj(x); }

double real_part(double x) { return x; }
double real_part(Cplx x) { return x.real(); }

double squared_norm(double x) { return x * x; }
double squared_norm(Cplx x) { return std::norm(x); }

// ── Momentum ────────────────────────────────────────────────────────────────

using Momentum = std::array<double, 3>; // fractional

bool same_component(double a, double b)
{
    const double difference = a - b;
    return std::abs(difference - std::round(difference)) < 1e-8;
}

bool same_momentum(const Momentum& a, const Momentum& b)
{
    return same_component(a[0], b[0]) && same_component(a[1], b[1]) && same_component(a[2], b[2]);
}

Momentum difference(const Momentum& a, const Momentum& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }

/// All steps k_from → k_to of the mesh with one momentum transfer.
struct Transfer
{
    Momentum q;
    std::vector<std::array<int, 2>> steps; ///< {from, to}.
};

std::vector<Transfer> momentum_transfers(const std::vector<Momentum>& k)
{
    const int nk = static_cast<int>(k.size());
    std::vector<Transfer> transfers;
    for (int from = 0; from < nk; ++from)
    {
        for (int to = 0; to < nk; ++to)
        {
            const Momentum q = difference(k[to], k[from]);
            auto found = std::ranges::find_if(transfers, [&](const Transfer& t) { return same_momentum(t.q, q); });
            if (found == transfers.end())
                found = transfers.insert(transfers.end(), {q, {}});
            found->steps.push_back({from, to});
        }
    }
    if (std::ranges::any_of(transfers, [&](const Transfer& t) { return std::cmp_not_equal(t.steps.size(), nk); }))
        throw std::invalid_argument("GPW correlation needs a uniform k mesh");
    return transfers;
}

/// Index of k_i + k_j − k_a.
int conserved_momentum(const std::vector<Momentum>& k, int ki, int kj, int ka)
{
    Momentum wanted;
    for (int d = 0; d < 3; ++d)
        wanted[d] = k[ki][d] + k[kj][d] - k[ka][d];
    const auto found = std::ranges::find_if(k, [&](const Momentum& kb) { return same_momentum(kb, wanted); });
    if (found == k.end())
        throw std::invalid_argument("GPW correlation needs a uniform k mesh");
    return static_cast<int>(found - k.begin());
}

// ── Pair densities and their repulsion ──────────────────────────────────────

/// Pair density conj(left) · right on the grid.
template <class T>
struct Pair
{
    const T* left;
    const T* right;
    double gap; ///< Orbital energy of the virtual minus the occupied one [Hartree].

    void density(std::size_t npts, T* rho, std::size_t offset = 0) const
    {
        for (std::size_t g = 0; g < npts; ++g)
            rho[g] = conjugate(left[offset + g]) * right[offset + g];
    }
};

/// Append the pairs ψ_i*(k_from) ψ_a(k_to) of a channel, i before a.
template <class T>
void append_pairs(const OrbitalChannel<T>& channel, int from, int to, std::vector<Pair<T>>& pairs)
{
    for (int i = 0; i < channel.n_occ; ++i)
    {
        for (int a = channel.n_occ; a < channel.n_occ + channel.n_virt; ++a)
        {
            pairs.push_back({channel.orbital(from, i), channel.orbital(to, a),
                             channel.energies[to][a] - channel.energies[from][i]});
        }
    }
}

/// Coulomb potential of a density with momentum @p q.
std::vector<double> coulomb_potential(const UniformGrid& grid, const std::vector<double>& rho, const Momentum& /*q*/)
{
    return solve_poisson(grid, rho).v_r;
}

/// The density is e^{iqr} times a periodic function u, and the potential is
/// e^{iqr} Σ_G 4π / |q + G|² u_G e^{iGr}. The term q + G = 0 is left out.
std::vector<Cplx> coulomb_potential(const UniformGrid& grid, const std::vector<Cplx>& rho, const Momentum& q)
{
    std::array<std::vector<Cplx>, 3> phase;   // e^{iqr} along each axis
    std::array<std::vector<double>, 3> wave2; // (q + G)² along each axis
    for (int d = 0; d < 3; ++d)
    {
        const int n = grid.n[d];
        const double fraction = q[d] - std::round(q[d]);
        for (int i = 0; i < n; ++i)
        {
            phase[d].push_back(std::polar(1.0, 2.0 * std::numbers::pi * fraction * i / n));
            const double wave = 2.0 * std::numbers::pi / grid.L[d] * (fraction + (i > n / 2 ? i - n : i));
            wave2[d].push_back(wave * wave);
        }
    }
    const auto for_each_point = [&](const auto& visit) {
        std::size_t g = 0;
        for (int i = 0; i < grid.n[0]; ++i)
        {
            for (int j = 0; j < grid.n[1]; ++j)
            {
                for (int k = 0; k < grid.n[2]; ++k)
                    visit(g++, i, j, k);
            }
        }
    };

    C2cFft& fft = C2cFft::for_shape(grid.n[0], grid.n[1], grid.n[2]);
    fftw_complex* in = fft.in();
    fftw_complex* out = fft.out();
    for_each_point([&](std::size_t g, int i, int j, int k) {
        const Cplx u = rho[g] * std::conj(phase[0][i] * phase[1][j] * phase[2][k]);
        in[g][0] = u.real();
        in[g][1] = u.imag();
    });
    fft.execute_fwd();
    const double scale = 4.0 * std::numbers::pi / static_cast<double>(rho.size());
    for_each_point([&](std::size_t g, int i, int j, int k) {
        const double k2 = wave2[0][i] + wave2[1][j] + wave2[2][k];
        const double kernel = k2 > 1e-12 ? scale / k2 : 0.0;
        in[g][0] = kernel * out[g][0];
        in[g][1] = kernel * out[g][1];
    });
    fft.execute_bwd();
    std::vector<Cplx> v(rho.size());
    for_each_point([&](std::size_t g, int i, int j, int k) {
        v[g] = Cplx(out[g][0], out[g][1]) * (phase[0][i] * phase[1][j] * phase[2][k]);
    });
    return v;
}

std::vector<double> truncated_potential(const UniformGrid& grid, const std::vector<double>& rho)
{
    return solve_poisson_mt(grid, rho).v_r;
}

/// The operator is real: the two parts are independent.
std::vector<Cplx> truncated_potential(const UniformGrid& grid, const std::vector<Cplx>& rho)
{
    std::vector<double> part(rho.size());
    std::ranges::transform(rho, part.begin(), [](Cplx x) { return x.real(); });
    const std::vector<double> real = truncated_potential(grid, part);
    std::ranges::transform(rho, part.begin(), [](Cplx x) { return x.imag(); });
    const std::vector<double> imaginary = truncated_potential(grid, part);
    std::vector<Cplx> v(rho.size());
    for (std::size_t g = 0; g < v.size(); ++g)
        v[g] = {real[g], imaginary[g]};
    return v;
}

template <class T>
std::vector<T> pair_potential(const CorrelationOrbitals<T>& orbitals, const Pair<T>& pair, const Momentum& q)
{
    std::vector<T> rho(static_cast<std::size_t>(orbitals.grid.npts()));
    pair.density(orbitals.grid.npts(), rho.data());
    return orbitals.isolated ? truncated_potential(orbitals.grid, rho) : coulomb_potential(orbitals.grid, rho, q);
}

/// Potentials of all pairs, pairs × grid points by rows.
template <class T>
std::vector<T> pair_potentials(const CorrelationOrbitals<T>& orbitals, const std::vector<Pair<T>>& pairs,
                               const Momentum& q)
{
    const auto npts = static_cast<std::ptrdiff_t>(orbitals.grid.npts());
    if (!std::in_range<int>(npts) || !std::in_range<int>(pairs.size()))
        throw std::overflow_error("GPW pair potentials: grid or pair count exceeds BLAS integer range");
    std::vector<T> all(pairs.size() * static_cast<std::size_t>(npts));
    for (std::size_t p = 0; p < pairs.size(); ++p)
        std::ranges::copy(pair_potential(orbitals, pairs[p], q), all.begin() + static_cast<std::ptrdiff_t>(p) * npts);
    return all;
}

/// Quadrature weight of an integral of four orbitals. The orbitals are
/// normalized in one cell, and the crystal of the mesh has nk cells.
template <class T>
double integral_weight(const CorrelationOrbitals<T>& orbitals)
{
    return orbitals.grid.weight() / orbitals.nk();
}

/// C = factor A B† + beta C. A is packed, B and C retain their row strides.
template <class T>
void multiply_adjoint(int rows, int columns, int n, double factor, const T* a, const T* b, int b_stride, double beta,
                      T* c, int row_stride)
{
    // Column-major BLAS sees the transpose of each row-major buffer.
    // Compute Cᵀ = (Bᵀ)† Aᵀ directly, including B's full grid stride.
    if constexpr (std::is_same_v<T, double>)
    {
        linalg::internal::gemm('T', 'N', columns, rows, n, factor, b, b_stride, a, n, beta, c, row_stride);
    }
    else
    {
        const double scale[2] = {factor, 0.0};
        const double accumulate[2] = {beta, 0.0};
        zgemm_("C", "N", &columns, &rows, &n, scale, reinterpret_cast<const double*>(b), &b_stride,
               reinterpret_cast<const double*>(a), &n, accumulate, reinterpret_cast<double*>(c), &row_stride);
    }
}

/// Copy the triangle bra ≤ ket of a Hermitian matrix to the other one.
template <class T>
void mirror(std::vector<T>& matrix, std::size_t n)
{
    for (std::size_t ket = 0; ket < n; ++ket)
    {
        for (std::size_t bra = 0; bra < ket; ++bra)
            matrix[bra * n + ket] = conjugate(matrix[ket * n + bra]);
    }
}

/// Repulsion ∫ v[ρ_bra]* ρ_ket of all pairs, kets × bras by rows.
/// @param potentials Potentials of the bras, by rows.
/// @param hermitian Whether the bras are the kets: only a triangle is computed.
template <class T>
std::vector<T> repulsion(const CorrelationOrbitals<T>& orbitals, const std::vector<T>& potentials,
                         const std::vector<Pair<T>>& kets, bool hermitian)
{
    constexpr std::size_t kPanel = 32;
    const auto npts = static_cast<std::size_t>(orbitals.grid.npts());
    const std::size_t n_bra = potentials.size() / npts;
    std::vector<T> result(kets.size() * n_bra);
    // V = (w / nk) sum_t rho[:, t] potentials[:, t]†. Keep a grid slice
    // hot across ket panels and bound density scratch to 32 x 512 scalars.
    constexpr std::size_t kTile = 512;
    std::vector<T> densities(std::min(kets.size(), kPanel) * std::min(npts, kTile));
    for (std::size_t start = 0; start < npts; start += kTile)
    {
        const std::size_t width = std::min(kTile, npts - start);
        for (std::size_t first = 0; first < kets.size(); first += kPanel)
        {
            const std::size_t count = std::min(kPanel, kets.size() - first);
            for (std::size_t p = 0; p < count; ++p)
                kets[first + p].density(width, densities.data() + p * width, start);
            const std::size_t columns = hermitian ? first + count : n_bra;
            multiply_adjoint(static_cast<int>(count), static_cast<int>(columns), static_cast<int>(width),
                             integral_weight(orbitals), densities.data(), potentials.data() + start,
                             static_cast<int>(npts), start == 0 ? 0.0 : 1.0, result.data() + first * n_bra,
                             static_cast<int>(n_bra));
        }
    }
    if (hermitian)
        mirror(result, n_bra);
    return result;
}

/// The same matrix with one stored potential.
template <class T>
std::vector<T> direct_repulsion(const CorrelationOrbitals<T>& orbitals, const std::vector<Pair<T>>& bras,
                                const Momentum& q, const std::vector<Pair<T>>& kets, bool hermitian)
{
    const long npts = orbitals.grid.npts();
    const auto n_ket = static_cast<std::ptrdiff_t>(kets.size());
    std::vector<T> result(kets.size() * bras.size());
    for (std::size_t bra = 0; bra < bras.size(); ++bra)
    {
        const std::vector<T> v = pair_potential(orbitals, bras[bra], q);
#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t ket = hermitian ? static_cast<std::ptrdiff_t>(bra) : 0; ket < n_ket; ++ket)
        {
            const Pair<T>& pair = kets[ket];
            T sum(0.0);
            for (long g = 0; g < npts; ++g)
                sum += conjugate(v[g]) * (conjugate(pair.left[g]) * pair.right[g]);
            result[static_cast<std::size_t>(ket) * bras.size() + bra] = integral_weight(orbitals) * sum;
        }
    }
    if (hermitian)
        mirror(result, bras.size());
    return result;
}

// ── MP2 ─────────────────────────────────────────────────────────────────────

/// Pairs of the electrons in one term of the double sum.
template <class T>
struct Doubles
{
    std::vector<Pair<T>> first;     ///< i → a.
    std::vector<Pair<T>> second;    ///< j → b.
    const std::vector<T>* direct;   ///< (ia|jb), second × first by rows.
    const std::vector<T>* exchange; ///< (ib|ja), null for opposite spins only.
    int first_virtuals;             ///< Virtual orbitals a.
    int second_virtuals;            ///< Virtual orbitals b.
};

template <class T>
void add_doubles(const Doubles<T>& term, double weight, Mp2Energies& e)
{
    const std::size_t n_first = term.first.size();
    for (std::size_t jb = 0; jb < term.second.size(); ++jb)
    {
        for (std::size_t ia = 0; ia < n_first; ++ia)
        {
            const double denominator = -(term.first[ia].gap + term.second[jb].gap);
            if (std::abs(denominator) < 1e-12)
                continue;
            const T v = (*term.direct)[jb * n_first + ia];
            e.opposite_spin += squared_norm(v) * (weight / denominator);
            if (term.exchange == nullptr)
                continue;
            // Exchange of a and b.
            const std::size_t a = ia % term.first_virtuals;
            const std::size_t b = jb % term.second_virtuals;
            const T swapped = (*term.exchange)[(jb - b + a) * n_first + (ia - a + b)];
            e.same_spin += 0.25 * squared_norm(v - swapped) * (weight / denominator);
        }
    }
}

/// Double sum over the pairs of two channels. The same-spin part is zero for
/// two different channels.
template <class T>
Mp2Energies pair_energies(const CorrelationOrbitals<T>& orbitals, const OrbitalChannel<T>& one,
                          const OrbitalChannel<T>& two, PairAssembly assembly)
{
    Mp2Energies e;
    if (one.pairs() == 0 || two.pairs() == 0)
        return e;
    const bool same = &one == &two;
    const bool hermitian = same && std::is_same_v<T, double>;
    const int nk = orbitals.nk();
    const auto pairs = [](const OrbitalChannel<T>& channel, int from, int to) {
        std::vector<Pair<T>> list;
        append_pairs(channel, from, to, list);
        return list;
    };
    // The bra enters the integral conjugated: ρ_ai instead of ρ_ia.
    const auto conjugated = [&](int from, int to) {
        std::vector<Pair<T>> list = pairs(one, from, to);
        for (Pair<T>& pair : list)
            std::swap(pair.left, pair.right);
        return list;
    };

    std::vector<std::vector<T>> potentials;
    if (assembly == PairAssembly::stored)
    {
        for (int ki = 0; ki < nk; ++ki)
        {
            for (int ka = 0; ka < nk; ++ka)
            {
                potentials.push_back(pair_potentials(orbitals, conjugated(ki, ka),
                                                     difference(orbitals.k_frac[ki], orbitals.k_frac[ka])));
            }
        }
    }
    const auto integrals = [&](int ki, int ka, int kj, int kb) {
        if (assembly == PairAssembly::stored)
        {
            return repulsion(orbitals, potentials[static_cast<std::size_t>(ki) * nk + ka], pairs(two, kj, kb),
                             hermitian);
        }
        return direct_repulsion(orbitals, conjugated(ki, ka), difference(orbitals.k_frac[ki], orbitals.k_frac[ka]),
                                pairs(two, kj, kb), hermitian);
    };

    for (int ki = 0; ki < nk; ++ki)
    {
        for (int kj = 0; kj < nk; ++kj)
        {
            std::vector<int> partner(nk);
            std::vector<std::vector<T>> blocks(nk);
            for (int ka = 0; ka < nk; ++ka)
            {
                partner[ka] = conserved_momentum(orbitals.k_frac, ki, kj, ka);
                blocks[ka] = integrals(ki, ka, kj, partner[ka]);
            }
            for (int ka = 0; ka < nk; ++ka)
            {
                const int kb = partner[ka];
                add_doubles<T>({pairs(one, ki, ka), pairs(two, kj, kb), &blocks[ka], same ? &blocks[kb] : nullptr,
                                one.n_virt, two.n_virt},
                               1.0 / nk, e);
            }
        }
    }
    return e;
}

// ── Direct RPA ──────────────────────────────────────────────────────────────

/// Transitions of all channels with one momentum transfer.
template <class T>
std::vector<Pair<T>> transitions(const CorrelationOrbitals<T>& orbitals, const Transfer& transfer)
{
    std::vector<Pair<T>> pairs;
    for (const auto& [from, to] : transfer.steps)
    {
        for (const OrbitalChannel<T>& channel : orbitals.channels)
            append_pairs(channel, from, to, pairs);
    }
    if (std::ranges::any_of(pairs, [](const Pair<T>& pair) { return !(pair.gap > kMinGap); }))
        throw std::runtime_error("GPW direct RPA: an excitation has no positive orbital energy difference");
    return pairs;
}

using RealSquare = xt::xtensor<double, 2>;

/// √D (D + 2 f V) √D with the energy differences D: its eigenvalues are Ω².
template <class T, class Matrix>
Matrix response_matrix(const std::vector<Pair<T>>& pairs, const std::vector<T>& v, double degeneracy)
{
    const std::size_t n = pairs.size();
    Matrix m(typename Matrix::shape_type{n, n});
    for (std::size_t p = 0; p < n; ++p)
    {
        for (std::size_t q = 0; q < n; ++q)
        {
            const double scale = std::sqrt(pairs[p].gap) * std::sqrt(pairs[q].gap);
            // `v` holds the bra in the column.
            m(p, q) = scale * (2.0 * degeneracy * v[q * n + p] + (p == q ? pairs[p].gap : 0.0));
        }
    }
    return m;
}

std::vector<double> excitation_energies(std::vector<double> squared)
{
    for (double& value : squared)
    {
        if (!(value > kMinSquared) || !std::isfinite(value))
        {
            throw std::runtime_error("GPW direct RPA: the response is not stable (squared excitation energy " +
                                     std::to_string(value) + " Ha^2)");
        }
        value = std::sqrt(value);
    }
    return squared;
}

template <class T>
struct Excitations
{
    std::vector<double> energies;
    std::vector<T> amplitudes; ///< X + Y, excitations × pairs by rows.
};

Excitations<double> solve_response(const std::vector<Pair<double>>& pairs, const std::vector<double>& v,
                                   double degeneracy, bool want_amplitudes)
{
    const std::size_t n = pairs.size();
    const auto m = response_matrix<double, RealSquare>(pairs, v, degeneracy);
    if (!want_amplitudes)
    {
        const auto squared = xt::linalg::eigvalsh(m, 'L');
        return {excitation_energies({squared.begin(), squared.end()}), {}};
    }
    const auto [squared, z] = xt::linalg::eigh(m, 'L');
    Excitations<double> out{excitation_energies({squared.begin(), squared.end()}), std::vector<double>(n * n)};
    for (std::size_t s = 0; s < n; ++s)
    {
        for (std::size_t p = 0; p < n; ++p)
            out.amplitudes[s * n + p] = std::sqrt(pairs[p].gap / out.energies[s]) * z(p, s);
    }
    return out;
}

Excitations<Cplx> solve_response(const std::vector<Pair<Cplx>>& pairs, const std::vector<Cplx>& v, double degeneracy,
                                 bool want_amplitudes)
{
    const std::size_t n = pairs.size();
    std::vector<double> squared;
    linalg::CplxMatrix z;
    linalg::eigh_hermitian(response_matrix<Cplx, linalg::CplxMatrix>(pairs, v, degeneracy), squared, z);
    Excitations<Cplx> out{excitation_energies(std::move(squared)), {}};
    if (!want_amplitudes)
        return out;
    out.amplitudes.resize(n * n);
    for (std::size_t s = 0; s < n; ++s)
    {
        for (std::size_t p = 0; p < n; ++p)
            out.amplitudes[s * n + p] = std::sqrt(pairs[p].gap / out.energies[s]) * z(p, s);
    }
    return out;
}

// ── G0W0 ────────────────────────────────────────────────────────────────────

/// Poles of Σ_c from the excitations with one momentum transfer, for every
/// orbital p at every k point.
template <class T>
void add_poles(const CorrelationOrbitals<T>& orbitals, const Transfer& transfer,
               std::vector<std::vector<std::vector<SelfEnergyPole>>>& poles,
               std::vector<std::vector<double>>* periodic_exchange)
{
    const OrbitalChannel<T>& channel = orbitals.channels.front();
    const auto pairs = transitions(orbitals, transfer);
    const auto potentials = pair_potentials(orbitals, pairs, transfer.q);
    const auto gram = repulsion(orbitals, potentials, pairs, true);
    const Excitations<T> excitations = solve_response(pairs, gram, orbitals.degeneracy(), true);
    const auto n_orb = channel.energies.front().size();
    const auto modes = static_cast<int>(pairs.size()); // checked by pair_potentials
    // At each transfer one intermediate k contributes n_orb poles per mode.
    if (poles.front().front().empty())
    {
        if (poles.front().front().max_size() / n_orb / transfer.steps.size() < pairs.size())
            throw std::overflow_error("GPW G0W0: pole count exceeds vector capacity");
        for (auto& row : poles)
            for (auto& list : row)
                list.reserve(n_orb * transfer.steps.size() * pairs.size());
    }

    // Project before mixing modes. J[mp,t] = <rho_t|v|rho_mp>/nk, so
    // sqrt(f) J (X+Y)† is the conjugate of the residue amplitude. Only
    // its norm enters Σ_c. This avoids constructing a grid per mode.
    // The projection costs O(K N² P (G + P)) for N orbitals, P modes
    // and G grid points. Reuse the occupied–virtual rows of the Gram
    // matrix for both the projection and periodic exchange.
    constexpr std::size_t panel = 256;
    std::vector<Pair<T>> products;
    std::vector<std::array<int, 2>> indices;
    products.reserve(panel);
    indices.reserve(panel);
    std::vector<T> elements(std::min(panel, n_orb * n_orb) * pairs.size());
    std::size_t first_pair = 0;
    for (const auto& [from, to] : transfer.steps)
    {
        const auto project = [&](const T* integrals) {
            multiply_adjoint(static_cast<int>(indices.size()), modes, modes, std::sqrt(orbitals.degeneracy()),
                             integrals, excitations.amplitudes.data(), modes, 0.0, elements.data(), modes);
            for (std::size_t j = 0; j < indices.size(); ++j)
            {
                const auto [m, p] = indices[j];
                const double sign = m < channel.n_occ ? -1.0 : 1.0;
                for (std::size_t s = 0; s < pairs.size(); ++s)
                    poles[to][p].push_back({channel.energies[from][m] + sign * excitations.energies[s],
                                            squared_norm(elements[j * pairs.size() + s])});
            }
            indices.clear();
        };
        // The first channel comes first within each step of transitions().
        std::size_t t = first_pair;
        for (int i = 0; i < channel.n_occ; ++i)
        {
            for (int a = channel.n_occ; a < channel.n_occ + channel.n_virt; ++a, ++t)
            {
                indices.push_back({i, a});
                if (periodic_exchange != nullptr)
                    (*periodic_exchange)[to][a] -= real_part(gram[t * pairs.size() + t]);
                if (indices.size() == panel)
                    project(gram.data() + (t + 1 - panel) * pairs.size());
            }
        }
        if (!indices.empty())
            project(gram.data() + (t - indices.size()) * pairs.size());
        first_pair += pairs.size() / transfer.steps.size();

        const auto integrate = [&] {
            project(repulsion(orbitals, potentials, products, false).data());
            products.clear();
        };
        for (int m = 0; std::cmp_less(m, n_orb); ++m)
        {
            for (int p = 0; std::cmp_less(p, n_orb); ++p)
            {
                if (m < channel.n_occ && p >= channel.n_occ && p < channel.n_occ + channel.n_virt)
                    continue;
                products.push_back({channel.orbital(from, m), channel.orbital(to, p), 0.0});
                indices.push_back({m, p});
                if (products.size() == panel)
                    integrate();
            }
        }
        if (!products.empty())
            integrate();
    }
}

/// The crystal of a k mesh along the axes of the cell: as many cells as points.
UniformGrid crystal_grid(const UniformGrid& cell, const std::vector<Momentum>& k)
{
    UniformGrid crystal = cell;
    int cells = 1;
    for (int d = 0; d < 3; ++d)
    {
        std::vector<double> points; // different components of k along this axis
        for (const Momentum& point : k)
        {
            const bool known = std::ranges::any_of(points, [&](double x) { return same_component(x, point[d]); });
            if (!known)
                points.push_back(point[d]);
        }
        const auto n = static_cast<int>(points.size());
        crystal.n[d] *= n;
        crystal.L[d] *= n;
        cells *= n;
    }
    if (std::cmp_not_equal(cells, k.size()))
        throw std::invalid_argument("GPW G0W0 needs a k mesh along the axes of the cell, such as MonkhorstPack");
    return crystal;
}

/// Repulsion ∫ ρ* v[ρ] of pair densities with the interaction cut off at the
/// boundary of the crystal of the k mesh. It has no divergence at q + G = 0 and
/// converges fast with the mesh (Spencer, Alavi, Phys. Rev. B 77, 193110 (2008);
/// Sundararaman, Arias, Phys. Rev. B 87, 165122 (2013)).
class CrystalRepulsion
{
  public:
    template <class T>
    explicit CrystalRepulsion(const CorrelationOrbitals<T>& orbitals)
        : cell_(orbitals.grid), crystal_(crystal_grid(orbitals.grid, orbitals.k_frac))
    {
        if constexpr (std::is_same_v<T, Cplx>)
            kernel_ = mt_kernel(crystal_);
    }

    /// The crystal of real orbitals is the cell.
    [[nodiscard]] double operator()(const std::vector<double>& rho, const Momentum& /*q*/) const
    {
        return 2.0 * solve_poisson_mt(cell_, rho).e_hartree;
    }

    /// A density of momentum @p q has the waves q + G of the cell, which are
    /// waves of the crystal.
    [[nodiscard]] double operator()(const std::vector<Cplx>& rho, const Momentum& q) const
    {
        std::array<std::vector<Cplx>, 3> phase;       // e^{-iqr} along each axis
        std::array<std::vector<std::size_t>, 3> wave; // |q + G| along each axis in waves of the crystal
        for (int d = 0; d < 3; ++d)
        {
            const int n = cell_.n[d];
            const int cells = crystal_.n[d] / n;
            for (int i = 0; i < n; ++i)
            {
                phase[d].push_back(std::polar(1.0, -2.0 * std::numbers::pi * q[d] * i / n));
                const long m = std::lround(cells * (q[d] + i)) % crystal_.n[d];
                const long positive = m < 0 ? m + crystal_.n[d] : m;
                wave[d].push_back(static_cast<std::size_t>(std::min(positive, crystal_.n[d] - positive)));
            }
        }
        C2cFft& fft = C2cFft::for_shape(cell_.n[0], cell_.n[1], cell_.n[2]);
        std::size_t g = 0;
        for (int i = 0; i < cell_.n[0]; ++i)
        {
            for (int j = 0; j < cell_.n[1]; ++j)
            {
                const Cplx plane = phase[0][i] * phase[1][j];
                for (int k = 0; k < cell_.n[2]; ++k, ++g)
                {
                    const Cplx u = rho[g] * (plane * phase[2][k]);
                    fft.in()[g][0] = u.real();
                    fft.in()[g][1] = u.imag();
                }
            }
        }
        fft.execute_fwd();
        const fftw_complex* u = fft.out();
        const auto rows = static_cast<std::size_t>(crystal_.n[1]);
        const auto columns = static_cast<std::size_t>(crystal_.n[2]) / 2 + 1;
        double sum = 0.0;
        g = 0;
        for (const std::size_t i : wave[0])
        {
            for (const std::size_t j : wave[1])
            {
                const double* kernel = kernel_.data() + (i * rows + j) * columns;
                for (const std::size_t k : wave[2])
                {
                    sum += kernel[k] * (u[g][0] * u[g][0] + u[g][1] * u[g][1]);
                    ++g;
                }
            }
        }
        return cell_.weight() * sum / static_cast<double>(cell_.npts());
    }

  private:
    UniformGrid cell_;
    UniformGrid crystal_;
    std::vector<double> kernel_; ///< Half spectrum of the crystal.
};

/// Diagonal of the exchange operator of a channel at orbital p of point k.
template <class T>
double exchange_diagonal(const CorrelationOrbitals<T>& orbitals, const std::optional<CrystalRepulsion>& crystal, int k,
                         int p)
{
    const OrbitalChannel<T>& channel = orbitals.channels.front();
    const long npts = orbitals.grid.npts();
    std::vector<T> rho(static_cast<std::size_t>(npts));
    double sum = 0.0;
    for (int from = 0; from < orbitals.nk(); ++from)
    {
        const Momentum q = difference(orbitals.k_frac[from], orbitals.k_frac[k]);
        for (int i = 0; i < channel.n_occ; ++i)
        {
            Pair<T>{channel.orbital(k, p), channel.orbital(from, i), 0.0}.density(npts, rho.data());
            if (crystal)
                sum -= (*crystal)(rho, q);
            else
            {
                const auto potential = coulomb_potential(orbitals.grid, rho, q);
                double integral = 0.0;
                for (std::size_t g = 0; g < rho.size(); ++g)
                    integral += real_part(conjugate(rho[g]) * potential[g]);
                sum -= orbitals.grid.weight() * integral;
            }
        }
    }
    return sum / orbitals.nk();
}

} // namespace

std::vector<double> orbitals_on_grid(const CompactBasisGrid& basis, const linalg::RealMatrix& C, int first, int count)
{
    if (first < 0 || count < 0 || std::cmp_greater(first + count, C.shape(1)))
        throw std::invalid_argument("orbitals_on_grid: the orbitals are not in the matrix");
    const auto npts = static_cast<std::ptrdiff_t>(basis.npts);
    std::vector<double> values(static_cast<std::size_t>(count) * basis.npts, 0.0);
    // Each active point occurs once, so each thread owns whole orbital sums.
#pragma omp parallel for schedule(static)
    for (std::size_t point = 0; point < basis.gidx.size(); ++point)
    {
        double* column = values.data() + basis.gidx[point];
        for (std::size_t entry = basis.off[point]; entry < basis.off[point + 1]; ++entry)
        {
            for (int p = 0; p < count; ++p)
                column[p * npts] += C(basis.fu[entry], first + p) * basis.fv[entry];
        }
    }
    return values;
}

std::vector<Cplx> orbitals_on_grid(const KpointBasisGrid& basis, int ik, const linalg::CplxMatrix& C, int first,
                                   int count)
{
    if (first < 0 || count < 0 || std::cmp_greater(first + count, C.shape(1)) ||
        std::cmp_not_equal(C.shape(0), basis.nb))
        throw std::invalid_argument("orbitals_on_grid: the orbitals are not in the matrix");
    const auto npts = static_cast<std::ptrdiff_t>(basis.npts);
    std::vector<Cplx> values(static_cast<std::size_t>(count) * basis.npts);
#pragma omp parallel for schedule(static)
    for (std::ptrdiff_t g = 0; g < npts; ++g)
    {
        const Cplx* chi = basis.chi[ik].data() + g * basis.nb;
        for (int p = 0; p < count; ++p)
        {
            Cplx sum(0.0, 0.0);
            for (int u = 0; u < basis.nb; ++u)
                sum += C(u, first + p) * chi[u];
            values[p * npts + g] = sum;
        }
    }
    return values;
}

template <class T>
Mp2Energies mp2_energies(const CorrelationOrbitals<T>& orbitals, PairAssembly assembly)
{
    const OrbitalChannel<T>& alpha = orbitals.channels.front();
    Mp2Energies e = pair_energies(orbitals, alpha, alpha, assembly);
    if (orbitals.channels.size() == 1)
    {
        e.same_spin *= 2.0;
        return e;
    }
    const OrbitalChannel<T>& beta = orbitals.channels.back();
    e.same_spin += pair_energies(orbitals, beta, beta, assembly).same_spin;
    e.opposite_spin = pair_energies(orbitals, alpha, beta, assembly).opposite_spin;
    return e;
}

template <class T>
RpaEnergy rpa_energy(const CorrelationOrbitals<T>& orbitals, PairAssembly assembly)
{
    RpaEnergy out;
    for (const Transfer& transfer : momentum_transfers(orbitals.k_frac))
    {
        const auto pairs = transitions(orbitals, transfer);
        const std::vector<T> v = assembly == PairAssembly::stored
                                     ? repulsion(orbitals, pair_potentials(orbitals, pairs, transfer.q), pairs, true)
                                     : direct_repulsion(orbitals, pairs, transfer.q, pairs, true);
        const std::vector<double> energies = solve_response(pairs, v, orbitals.degeneracy(), false).energies;
        double sum = 0.0;
        for (const double energy : energies)
            sum += energy;
        double trace = 0.0;
        for (std::size_t p = 0; p < pairs.size(); ++p)
            trace += pairs[p].gap + orbitals.degeneracy() * real_part(v[p * pairs.size() + p]);
        const double weight = 1.0 / orbitals.nk();
        out.correlation += weight * 0.5 * (sum - trace);
        out.trace += weight * trace;
        out.excitations.insert(out.excitations.end(), energies.begin(), energies.end());
    }
    std::ranges::sort(out.excitations);
    return out;
}

template <class T>
Quasiparticles quasiparticles(const CorrelationOrbitals<T>& orbitals, const std::vector<double>& v_xc,
                              G0W0Exchange exchange)
{
    const OrbitalChannel<T>& channel = orbitals.channels.front();
    const int nk = orbitals.nk();
    const std::size_t n_orb = channel.energies[0].size();
    const std::vector<Transfer> transfers = momentum_transfers(orbitals.k_frac);
    std::optional<CrystalRepulsion> crystal;
    if (exchange == G0W0Exchange::crystal)
        crystal.emplace(orbitals);
    else
    {
        if (orbitals.isolated)
            throw std::invalid_argument("GPW G0W0: periodic exchange requires a periodic cell");
        (void)crystal_grid(orbitals.grid, orbitals.k_frac);
    }
    Quasiparticles out;
    out.exchange.assign(nk, std::vector<double>(n_orb));
    std::vector<std::vector<std::vector<SelfEnergyPole>>> poles(nk, std::vector<std::vector<SelfEnergyPole>>(n_orb));
    for (const Transfer& transfer : transfers)
        add_poles(orbitals, transfer, poles, crystal ? nullptr : &out.exchange);

    out.energies = channel.energies;
    out.xc.assign(nk, std::vector<double>(n_orb));
    for (int k = 0; k < nk; ++k)
    {
        for (int p = 0; std::cmp_less(p, n_orb); ++p)
        {
            const T* psi = channel.orbital(k, p);
            double xc = 0.0;
            for (std::size_t g = 0; g < v_xc.size(); ++g)
                xc += squared_norm(psi[g]) * v_xc[g];
            out.xc[k][p] = orbitals.grid.weight() * xc;
            if (crystal || p < channel.n_occ || p >= channel.n_occ + channel.n_virt)
                out.exchange[k][p] = exchange_diagonal(orbitals, crystal, k, p);
            const double center = channel.energies[k][p] + out.exchange[k][p] - out.xc[k][p];
            out.converged &= scf::internal::solve_quasiparticle(center, std::move(poles[k][p]), out.energies[k][p]);
        }
    }
    return out;
}

template Mp2Energies mp2_energies(const CorrelationOrbitals<double>&, PairAssembly);
template Mp2Energies mp2_energies(const CorrelationOrbitals<Cplx>&, PairAssembly);
template RpaEnergy rpa_energy(const CorrelationOrbitals<double>&, PairAssembly);
template RpaEnergy rpa_energy(const CorrelationOrbitals<Cplx>&, PairAssembly);
template Quasiparticles quasiparticles(const CorrelationOrbitals<double>&, const std::vector<double>&, G0W0Exchange);
template Quasiparticles quasiparticles(const CorrelationOrbitals<Cplx>&, const std::vector<double>&, G0W0Exchange);

} // namespace ATV::cpu::gpw::internal
