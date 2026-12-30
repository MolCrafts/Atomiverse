/// @file
/// @brief Stationary strain derivative on the moving FFT grid.
#include "atomiverse/cpu/scf/internal/kpoint_hf_stress.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <omp.h>

namespace ATV::cpu::scf::internal
{
namespace
{
using Axis = std::array<double, 3>;
using Complex = std::complex<double>;
constexpr size_t kGridBudget = 256ULL * 1024 * 1024;

// Bound the grid in fractional coordinates by projecting the Gaussian
// sphere on the three face normals. The grid is centered on zero.
struct GridRange
{
    int first[3]{}, last[3]{};
    GridRange(const Box& box, const std::array<int, 3>& mesh, const Vec3& center, double radius)
    {
        const auto s = box.to_fractional(center);
        for (int d = 0; d < 3; ++d)
        {
            const double span = radius / box.face_height(d);
            const int half = mesh[d] / 2;
            first[d] = static_cast<int>(std::max(-static_cast<double>(half), std::ceil((s[d] - span) * mesh[d])));
            last[d] = static_cast<int>(std::min(static_cast<double>(half), std::floor((s[d] + span) * mesh[d])));
        }
    }
};
// Contract a primitive sum at a single displacement, before image reduction.
void accumulate_gaussian(const native::Shell& sh, std::span<const Complex> phases, size_t idx, const Vec3& u, double r2,
                         GridPanel& ao, GridPanel* gradient, std::span<const GridPanel> adjoints, Strain& result)
{
    double v = 0.;
    double dv = 0.;
    for (int p = 0; p < sh.n_prim; ++p)
    {
        const double a = sh.alpha[p];
        if (a * r2 > 42.)
            continue;
        const double e = sh.coeff[p] * std::exp(-a * r2);
        v += e;
        dv -= 2 * a * e;
    }
    const double poly = sh.l == 0 ? 1. : u[sh.cart];
    if (adjoints.empty())
    {
        ao[idx] += phases.front() * (poly * v);
        if (gradient)
        {
            for (int d = 0; d < 3; ++d)
            {
                (*gradient)[3 * idx + d] -= phases.front() * (poly * dv * u[d] + (sh.l == 1 && sh.cart == d ? v : 0.));
            }
        }
        return;
    }
    // du = strain u. The Bloch phase is fixed. Include
    // the Cartesian polynomial derivative of a p shell.
    // Sum Re(A_k* exp(i k.T)) before applying the k-independent
    // Gaussian derivative. Only the weights depend on the Bloch vector.
    double weight = 0.;
    for (size_t k = 0; k < adjoints.size(); ++k)
    {
        const auto a = adjoints[k][idx];
        weight += a.real() * phases[k].real() + a.imag() * phases[k].imag();
    }
    add_dyad(result, u, weight * poly * dv);
    if (sh.l == 1)
    {
        result[sh.cart] += weight * v * poly;
        for (int d = 0; d < 3; ++d)
        {
            if (d != sh.cart)
                result[2 + d + sh.cart] += 0.5 * weight * v * u[d];
        }
    }
}
} // namespace

Strain collocate(std::span<const native::Shell> shells, std::span<const Axis> images, const Box& box,
                 std::array<int, 3> mesh, std::span<const double> coords, std::span<const Axis> kpts, GridPanel& ao,
                 GridPanel* gradient, std::span<const GridPanel> adjoints)
{
    const size_t n = shells.size();
    if (adjoints.empty())
        ao.assign(n * (coords.size() / 3), 0.);
    if (gradient)
        gradient->assign(3 * ao.size(), 0.);
    GridPanel phases(images.size() * kpts.size());
    for (size_t i = 0; i < images.size(); ++i)
    {
        const auto& t = images[i];
        for (size_t k = 0; k < kpts.size(); ++k)
            phases[i * kpts.size() + k] = std::polar(1., std::inner_product(t.begin(), t.end(), kpts[k].begin(), 0.));
    }
    std::vector<Strain> moments(n);
#pragma omp parallel for schedule(dynamic)
    for (size_t mu = 0; mu < n; ++mu)
    {
        const auto& sh = shells[mu];
        auto& result = moments[mu];
        // exp(-42) is below double precision even with the quadratic moment.
        const double radius = std::sqrt(42. / *std::min_element(sh.alpha, sh.alpha + sh.n_prim));
        for (size_t i = 0; i < images.size(); ++i)
        {
            const auto& t = images[i];
            const Vec3 center{sh.center[0] + t[0], sh.center[1] + t[1], sh.center[2] + t[2]};
            const GridRange range(box, mesh, center, radius);
            const auto phase = std::span(phases).subspan(i * kpts.size(), kpts.size());
            for (int x = range.first[0]; x <= range.last[0]; ++x)
            {
                for (int y = range.first[1]; y <= range.last[1]; ++y)
                {
                    const int base = ((x < 0 ? x + mesh[0] : x) * mesh[1] + (y < 0 ? y + mesh[1] : y)) * mesh[2];
                    for (int z = range.first[2]; z <= range.last[2]; ++z)
                    {
                        const int g = base + (z < 0 ? z + mesh[2] : z);
                        const auto idx = g * n + mu;
                        const Vec3 u{coords[size_t{3} * g] - center[0], coords[size_t{3} * g + 1] - center[1],
                                     coords[size_t{3} * g + 2] - center[2]};
                        const double r2 = u.norm_squared();
                        if (r2 > radius * radius)
                            continue;
                        accumulate_gaussian(sh, phase, idx, u, r2, ao, gradient, adjoints, result);
                    }
                }
            }
        }
    }
    Strain sum{};
    for (const auto& term : moments)
    {
        for (size_t d = 0; d < sum.size(); ++d)
            sum[d] += term[d];
    }
    return sum;
}

namespace
{
// Forward transform once per occupied pair. The inverse provides the
// adjoint of the ket. Interchanging bra and ket gives its conjugate,
// so twice this real contraction includes both orbital derivatives.
void exchange_pair(const KpointFft& fft, int ng, const OccupiedPanel& left, const OccupiedPanel& right,
                   const GridPanel& bra, const GridPanel& ket, const GridPanel& phase, const double* kernel,
                   double weight, GridPanel& adjoint, std::vector<double>& power)
{
    if (ng == 0 || left.count == 0 || right.count == 0)
        return;
    const auto bytes = static_cast<size_t>(ng) * (2 * sizeof(Complex) + sizeof(double));
    const int workers =
        std::min({omp_get_max_threads(), right.count, static_cast<int>(std::max(size_t{1}, kGridBudget / bytes))});
    const size_t size = static_cast<size_t>(workers) * ng;
    GridPanel input(size);
    GridPanel output(size);
    std::vector<double> norms(size);
#pragma omp parallel for schedule(static) num_threads(workers)
    for (int j = 0; j < right.count; ++j)
    { // NOLINT(openmp-exception-escape): both transform spans cover the validated grid
        const size_t offset = static_cast<size_t>(omp_get_thread_num()) * ng;
        auto a = std::span(input).subspan(offset, ng);
        auto p = std::span(output).subspan(offset, ng);
        for (int i = 0; i < left.count; ++i)
        {
            for (int g = 0; g < ng; ++g)
                a[g] = std::conj(bra[i * ng + g]) * ket[j * ng + g] * phase[g];
            fft.transform(a, p, false);
            for (int g = 0; g < ng; ++g)
            {
                norms[offset + g] += std::norm(p[g]);
                p[g] *= kernel[g];
            }
            fft.transform(p, a, true);
            for (int g = 0; g < ng; ++g)
                adjoint[j * ng + g] += weight * a[g] * bra[i * ng + g] * std::conj(phase[g]);
        }
    }
    for (size_t i = 0; i < size; i += ng)
    {
        for (int g = 0; g < ng; ++g)
            power[g] += norms[i + g];
    }
}
} // namespace

Strain grid_strain(const Box& box, std::array<int, 3> mesh, std::span<const native::Shell> shells,
                   std::span<const Axis> images, std::span<const Axis> kpts, std::span<const double> coords,
                   std::span<const double> gv, std::span<GridPanel> ao, std::span<const double> coul_j,
                   std::span<const double> coul_k, const GridPanel& vnuc, const GridPanel& hartree, const Strain& probe,
                   std::span<const OccupiedPanel> occupied, KpointFft& fft)
{
    const int n = static_cast<int>(shells.size());
    const int nk = static_cast<int>(kpts.size());
    const int ng = static_cast<int>(hartree.size());
    const int spins = static_cast<int>(occupied.size()) / nk;
    const double filling = 2. / spins;
    const double volume = box.volume();
    Strain total{};
    // Recover the two potentials of the accepted Fock trace. With forward
    // coefficients divided by ng, E_J = Ω sum |rho|²v/2 and
    // E_nuc = -sum Re(rho* Z)v. Only J has an explicit volume factor.
    auto jg = hartree;
    auto vg = vnuc;
    fft.transform(jg, false);
    fft.transform(vg, false);
    for (int g = 1; g < ng; ++g)
    {
        const Vec3 q{gv[size_t{3} * g], gv[size_t{3} * g + 1], gv[size_t{3} * g + 2]};
        const auto rho = jg[g] / (ng * coul_j[g]);
        const double ej = 0.5 * volume * std::norm(rho) * coul_j[g];
        const double en = std::real(std::conj(rho) * vg[g]);
        add_trace(total, ej);
        add_dyad(total, q, 2. * (ej + en) / q.norm_squared());
    }

    // Column-major grid-by-orbital panels. No virtual pair transforms.
    const double one[2] = {1., 0.};
    const double zero[2] = {};
    std::vector<GridPanel> orbitals(occupied.size());
    for (size_t index = 0; index < occupied.size(); ++index)
    {
        const auto& occ = occupied[index];
        if (!occ.count)
            continue;
        orbitals[index].resize(static_cast<size_t>(ng) * occ.count);
        zgemm_("T", "N", &ng, &occ.count, &n, one, reinterpret_cast<const double*>(ao[index % nk].data()), &n,
               reinterpret_cast<const double*>(occ.coefficients.data()), &n, zero,
               reinterpret_cast<double*>(orbitals[index].data()), &ng);
    }
    const auto b = box.recip_cell();
    const double scale = -0.5 * filling * volume / nk / nk / ng / ng;
    GridPanel phase(ng);
    std::vector<double> power(ng);
    // Share each primitive evaluation across as many k points as fit
    // in the grid scratch budget, with at least one full AO panel.
    const size_t panel_size = static_cast<size_t>(n) * ng;
    const size_t batch = std::max(size_t{1}, kGridBudget / sizeof(Complex) / (panel_size + images.size()));
    std::vector<GridPanel> actions;
    for (int k = 0; k < nk; ++k)
    {
        std::vector<GridPanel> adjoints(spins);
        for (int sp = 0; sp < spins; ++sp)
        {
            const auto& psi = orbitals[sp * nk + k];
            auto& adj = adjoints[sp];
            adj.resize(psi.size());
            for (size_t i = 0; i < psi.size(); ++i)
            {
                const auto g = i % ng;
                adj[i] = (2. * filling / nk) * (vnuc[g].real() + volume / ng * hartree[g].real()) * psi[i];
            }
        }
        for (int l = 0; l < nk; ++l)
        {
            const Vec3 shift{kpts[k][0] - kpts[l][0], kpts[k][1] - kpts[l][1], kpts[k][2] - kpts[l][2]};
            const auto* kernel = coul_k.data() + (static_cast<size_t>(k) * nk + l) * ng;
            for (int g = 0; g < ng; ++g)
            {
                const Vec3 r{coords[size_t{3} * g], coords[size_t{3} * g + 1], coords[size_t{3} * g + 2]};
                phase[g] = std::polar(1., -shift.dot(r));
            }
            std::ranges::fill(power, 0.);
            for (int sp = 0; sp < spins; ++sp)
            {
                const int left = sp * nk + l;
                const int right = sp * nk + k;
                exchange_pair(fft, ng, occupied[left], occupied[right], orbitals[left], orbitals[right], phase, kernel,
                              4.0 * ng * scale, adjoints[sp], power);
            }
            for (int g = 0; g < ng; ++g)
            {
                const double e = scale * kernel[g] * power[g];
                add_trace(total, e);
                if (g == 0 && k == l)
                {
                    // v0 = nk Ω M, M = -2 E_probe. Keep its sign even at M=0.
                    add_trace(total, e);
                    for (size_t d = 0; d < total.size(); ++d)
                        total[d] -= 2 * scale * power[g] * nk * volume * probe[d];
                    continue;
                }
                const auto q = wrapped_wavevector(box.cell(), b, mesh.data(), gv.data() + size_t{3} * g, shift);
                add_dyad(total, q, 2 * e / q.norm_squared());
            }
        }
        // adj_A = adj_psi C†. Conjugating both factors permits use of
        // transposed storage. Conjugate the result back before collocation.
        auto& action = actions.emplace_back(panel_size);
        for (int sp = 0; sp < spins; ++sp)
        {
            const auto& occ = occupied[sp * nk + k];
            if (!occ.count)
                continue;
            zgemm_("N", "C", &n, &ng, &occ.count, one, reinterpret_cast<const double*>(occ.coefficients.data()), &n,
                   reinterpret_cast<const double*>(adjoints[sp].data()), &ng, one,
                   reinterpret_cast<double*>(action.data()), &n);
        }
        for (auto& v : action)
            v = std::conj(v);
        if (actions.size() == batch || k + 1 == nk)
        {
            const auto points = kpts.subspan(k + 1 - actions.size(), actions.size());
            const auto moments = collocate(shells, images, box, mesh, coords, points, ao[k], nullptr, actions);
            for (size_t d = 0; d < total.size(); ++d)
                total[d] += moments[d];
            actions.clear();
        }
    }
    return total;
}
} // namespace ATV::cpu::scf::internal
