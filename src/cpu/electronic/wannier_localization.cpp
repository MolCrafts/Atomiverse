/// @file cpu/electronic/wannier_localization.cpp
/// @brief Marzari–Vanderbilt localization on link matrices.

#include "atomiverse/cpu/electronic/wannier_localization.h"

#include "atomiverse/core/log.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/orbital_tangent.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <map>
#include <stdexcept>

#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::electronic
{

namespace
{

using linalg::CplxMatrix;
using Cplx = std::complex<double>;
using Vec = std::array<double, 3>;
using Step = std::array<int, 3>;

/// |M_nn|² below which a link has no phase.
constexpr double kNoPhase = 1e-24;

template <class A, class B>
auto dot(const A& a, const B& b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

template <class A>
A cross(const A& a, const A& b)
{
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

template <class A>
A sum(const A& a, const A& b)
{
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

/// Lattice vector in Cartesian [Å] and in integer coordinates.
struct Member
{
    Vec cart;
    Step index;
};

/// Selling reduction to a superbase with no acute pair.
std::array<Member, 4> obtuse_superbase(const Mat3& cell)
{
    std::array<Member, 4> e{};
    for (int d = 0; d < 3; ++d)
    {
        e[d + 1].cart = {static_cast<double>(cell(0, d)), static_cast<double>(cell(1, d)),
                         static_cast<double>(cell(2, d))};
        e[d + 1].index[d] = 1;
        for (int c = 0; c < 3; ++c)
            e[0].cart[c] -= e[d + 1].cart[c];
        e[0].index[d] = -1;
    }
    double scale = 0;
    for (const auto& member : e)
        scale = std::max(scale, dot(member.cart, member.cart));
    // Each pass lowers Σ|e_i|² by 4 e_i·e_j, so the loop ends.
    for (bool reduced = false; !reduced;)
    {
        reduced = true;
        for (int i = 0; i < 4 && reduced; ++i)
        {
            for (int j = i + 1; j < 4 && reduced; ++j)
            {
                if (dot(e[i].cart, e[j].cart) <= 1e-12 * scale)
                    continue;
                for (int k = 0; k < 4; ++k)
                {
                    if (k != i && k != j)
                        e[k] = {sum(e[k].cart, e[i].cart), sum(e[k].index, e[i].index)};
                }
                for (int c = 0; c < 3; ++c)
                {
                    e[i].cart[c] = -e[i].cart[c];
                    e[i].index[c] = -e[i].index[c];
                }
                reduced = false;
            }
        }
    }
    return e;
}

/// Star of the reciprocal lattice of `cell`.
std::vector<StarVector> selling_star(const Mat3& cell)
{
    const Vec a[3] = {
        {static_cast<double>(cell(0, 0)), static_cast<double>(cell(1, 0)), static_cast<double>(cell(2, 0))},
        {static_cast<double>(cell(0, 1)), static_cast<double>(cell(1, 1)), static_cast<double>(cell(2, 1))},
        {static_cast<double>(cell(0, 2)), static_cast<double>(cell(1, 2)), static_cast<double>(cell(2, 2))}};
    const double volume = dot(a[0], cross(a[1], a[2]));
    const double size = std::sqrt(dot(a[0], a[0]) * dot(a[1], a[1]) * dot(a[2], a[2]));
    if (!(std::abs(volume) > 1e-10 * size))
        throw std::invalid_argument("WannierMesh: singular cell");
    const double unit = 2 * units::pi; // b = unit · dual vector
    const auto e = obtuse_superbase(cell);
    std::vector<StarVector> star;
    for (int i = 0; i < 4; ++i)
    {
        for (int j = i + 1; j < 4; ++j)
        {
            const double weight = -dot(e[i].cart, e[j].cart);
            if (weight <= 1e-12 * dot(e[i].cart, e[i].cart))
                continue;
            int rest[2];
            int n = 0;
            for (int k = 0; k < 4; ++k)
            {
                if (k != i && k != j)
                    rest[n++] = k;
            }
            StarVector s{cross(e[rest[0]].index, e[rest[1]].index), {}, weight / (2 * unit * unit)};
            const Vec dual[3] = {cross(a[1], a[2]), cross(a[2], a[0]), cross(a[0], a[1])};
            for (int d = 0; d < 3; ++d)
            {
                for (int c = 0; c < 3; ++c)
                    s.b_cart[c] += unit * s.step[d] * dual[d][c] / volume;
            }
            star.push_back(s);
        }
    }
    // Every star spans the mesh, so some triple is unimodular.
    const int n = static_cast<int>(star.size());
    for (int i = 0; i < n; ++i)
    {
        for (int j = i + 1; j < n; ++j)
        {
            for (int k = j + 1; k < n; ++k)
            {
                if (std::abs(dot(star[i].step, cross(star[j].step, star[k].step))) == 1)
                {
                    std::swap(star[0], star[i]);
                    std::swap(star[1], star[j]);
                    std::swap(star[2], star[k]);
                    return star;
                }
            }
        }
    }
    throw std::logic_error("WannierMesh: star does not span the mesh");
}

/// M ← U†(from) M U(to) for every link.
std::vector<CplxMatrix> rotate(const WannierMesh& mesh, std::span<const CplxMatrix> overlaps,
                               const std::vector<CplxMatrix>& gauge)
{
    std::vector<CplxMatrix> rotated(overlaps.size());
    for (std::size_t l = 0; l < overlaps.size(); ++l)
    {
        rotated[l] =
            linalg::c_dagger_mul(gauge[mesh.links[l].from], linalg::c_mul(overlaps[l], gauge[mesh.links[l].to]));
    }
    return rotated;
}

double real_trace(const std::vector<CplxMatrix>& a, const std::vector<CplxMatrix>& b)
{
    double value = 0;
    for (std::size_t k = 0; k < a.size(); ++k)
    {
        for (std::size_t i = 0; i < a[k].size(); ++i)
            value += std::real(std::conj(a[k].data()[i]) * b[k].data()[i]);
    }
    return value;
}

/// exp(−αD) for one anti-Hermitian D and many α.
struct Rotation
{
    std::vector<double> angles;
    CplxMatrix vectors;

    explicit Rotation(const CplxMatrix& direction)
    {
        // −αD = iα(iD) with iD Hermitian.
        linalg::eigh_hermitian(CplxMatrix(Cplx(0, 1) * direction), angles, vectors);
    }
    [[nodiscard]] CplxMatrix apply(const CplxMatrix& gauge, double alpha) const
    {
        CplxMatrix phased = xt::conj(xt::transpose(vectors));
        for (std::size_t i = 0; i < angles.size(); ++i)
        {
            for (std::size_t j = 0; j < angles.size(); ++j)
                phased(i, j) *= std::polar(1.0, alpha * angles[i]);
        }
        return linalg::c_mul(gauge, linalg::c_mul(vectors, phased));
    }
};

void check_links(const WannierMesh& mesh, std::span<const CplxMatrix> overlaps)
{
    if (overlaps.size() != mesh.links.size())
        throw std::invalid_argument("Wannier: one overlap matrix per link");
    for (const auto& m : overlaps)
    {
        if (m.shape(0) != m.shape(1) || m.shape(0) != overlaps[0].shape(0) || m.shape(0) == 0)
            throw std::invalid_argument("Wannier: link matrices must be square and of one size");
    }
}

} // namespace

WannierMesh::WannierMesh(std::span<const std::array<double, 3>> k_frac, const std::array<int, 3>& mesh,
                         const Mat3& cell)
    : n_kpts(static_cast<int>(k_frac.size()))
{
    std::size_t n_mesh = 1;
    Mat3 supercell = cell;
    for (int d = 0; d < 3; ++d)
    {
        if (mesh[d] < 1)
            throw std::invalid_argument("WannierMesh: every axis of the mesh needs at least one point");
        n_mesh *= static_cast<std::size_t>(mesh[d]);
        for (int c = 0; c < 3; ++c)
            supercell(c, d) *= mesh[d];
    }
    if (k_frac.size() != n_mesh)
        throw std::invalid_argument("WannierMesh: need every k-point of the mesh");
    star = selling_star(supercell);

    const auto wrap = [&mesh](Step p) {
        for (int d = 0; d < 3; ++d)
            p[d] = ((p[d] % mesh[d]) + mesh[d]) % mesh[d];
        return p;
    };
    std::vector<Step> position(k_frac.size());
    std::map<Step, int> index;
    for (int ik = 0; ik < n_kpts; ++ik)
    {
        for (int d = 0; d < 3; ++d)
        {
            const double x = (k_frac[ik][d] - k_frac[0][d]) * mesh[d];
            position[ik][d] = static_cast<int>(std::lround(x));
            if (!(std::abs(x - position[ik][d]) < 1e-6))
            {
                throw std::invalid_argument("WannierMesh: k-points are not on "
                                            "one uniform mesh");
            }
        }
        if (!index.emplace(wrap(position[ik]), ik).second)
            throw std::invalid_argument("WannierMesh: repeated k-point");
    }
    links.reserve(k_frac.size() * star.size());
    for (int ik = 0; ik < n_kpts; ++ik)
    {
        for (int s = 0; s < static_cast<int>(star.size()); ++s)
        {
            const Step target = sum(position[ik], star[s].step);
            WannierLink link{ik, index.at(wrap(target)), s, {}};
            for (int d = 0; d < 3; ++d)
                link.umklapp[d] = (target[d] - position[link.to][d]) / mesh[d];
            links.push_back(link);
        }
    }
}

WannierSpread wannier_spread(const WannierMesh& mesh, std::span<const linalg::CplxMatrix> overlaps)
{
    check_links(mesh, overlaps);
    const std::size_t n = overlaps[0].shape(0);
    WannierSpread out;
    out.centers.assign(n, {});
    out.spreads.assign(n, 0);
    out.phases.assign(overlaps.size(), std::vector<double>(n));
    // The first three star vectors are a basis of the mesh, so their principal
    // phases fix one centre, and with it the branch of every other link.
    const auto& star = mesh.star;
    const double volume = dot(star[0].b_cart, cross(star[1].b_cart, star[2].b_cart));
    for (std::size_t w = 0; w < n; ++w)
    {
        Cplx mean[3]{};
        for (std::size_t l = 0; l < overlaps.size(); ++l)
        {
            if (mesh.links[l].star < 3)
                mean[mesh.links[l].star] += overlaps[l](w, w);
        }
        Vec guide{};
        for (int s = 0; s < 3; ++s)
        {
            const auto dual = cross(star[(s + 1) % 3].b_cart, star[(s + 2) % 3].b_cart);
            for (int c = 0; c < 3; ++c)
                guide[c] -= std::arg(mean[s]) * dual[c] / volume;
        }
        for (std::size_t l = 0; l < overlaps.size(); ++l)
        {
            const Cplx m = overlaps[l](w, w);
            const auto& s = star[mesh.links[l].star];
            const double shift = dot(s.b_cart, guide);
            const double phase = (std::norm(m) > kNoPhase ? std::arg(m * std::polar(1.0, shift)) : 0.0) - shift;
            out.phases[l][w] = phase;
            // Both directions of the link contribute equally.
            const double weight = 2 * s.weight / mesh.n_kpts;
            out.spreads[w] += weight * (phase * phase + 1 - std::norm(m));
            for (int c = 0; c < 3; ++c)
                out.centers[w][c] -= weight * s.b_cart[c] * phase;
        }
        out.spreads[w] -= dot(out.centers[w], out.centers[w]);
        out.total += out.spreads[w];
    }
    return out;
}

std::vector<linalg::CplxMatrix> wannier_gradient(const WannierMesh& mesh, std::span<const linalg::CplxMatrix> overlaps,
                                                 const WannierSpread& spread)
{
    check_links(mesh, overlaps);
    const std::size_t n = overlaps[0].shape(0);
    std::vector<CplxMatrix> gradient(mesh.n_kpts, CplxMatrix(xt::zeros<Cplx>({n, n})));
    for (std::size_t l = 0; l < overlaps.size(); ++l)
    {
        const auto& link = mesh.links[l];
        const auto& s = mesh.star[link.star];
        const auto& m = overlaps[l];
        auto& from = gradient[link.from];
        auto& to = gradient[link.to];
        for (std::size_t w = 0; w < n; ++w)
        {
            // The squared centre contributes b·r_n beside the link phase.
            if (!(std::norm(m(w, w)) > kNoPhase))
            {
                throw std::invalid_argument("Wannier: a diagonal overlap vanishes, so the spread has "
                                            "no gradient. Start from a projection on trial_centers or "
                                            "use a finer k_mesh");
            }
            const double q = spread.phases[l][w] + dot(s.b_cart, spread.centers[w]);
            const Cplx factor = -4 * s.weight * (std::conj(m(w, w)) + Cplx(0, q) / m(w, w));
            for (std::size_t v = 0; v < n; ++v)
            {
                from(v, w) += m(v, w) * factor;
                to(w, v) -= m(w, v) * factor;
            }
        }
    }
    for (auto& g : gradient)
        g = CplxMatrix(0.5 * (g - xt::conj(xt::transpose(g))));
    return gradient;
}

double wannier_invariant_spread(const WannierMesh& mesh, std::span<const linalg::CplxMatrix> overlaps)
{
    check_links(mesh, overlaps);
    double total = 0;
    for (std::size_t l = 0; l < overlaps.size(); ++l)
    {
        auto deficit = static_cast<double>(overlaps[l].shape(0));
        for (const auto z : overlaps[l])
            deficit -= std::norm(z);
        total += 2 * mesh.star[mesh.links[l].star].weight * deficit;
    }
    return total / mesh.n_kpts;
}

linalg::CplxMatrix unitary_from_projection(const linalg::CplxMatrix& projection)
{
    if (projection.shape(0) != projection.shape(1) || projection.size() == 0)
        throw std::invalid_argument("Wannier: projection must be square");
    const auto [left, sigma, right] = xt::linalg::svd(projection);
    const double floor = static_cast<double>(projection.shape(0)) * std::numeric_limits<double>::epsilon() * sigma(0);
    if (!(sigma(sigma.size() - 1) > floor))
    {
        throw std::invalid_argument("Wannier: rank-deficient projection. Give one distinct trial "
                                    "centre per occupied band");
    }
    return linalg::c_mul(CplxMatrix(left), CplxMatrix(right));
}

WannierLocalization localize_wannier(const WannierMesh& mesh, std::span<const linalg::CplxMatrix> overlaps,
                                     std::vector<linalg::CplxMatrix> gauge, int max_iter, double tol, double step)
{
    if (gauge.size() != static_cast<std::size_t>(mesh.n_kpts))
        throw std::invalid_argument("Wannier: one gauge matrix per k-point");
    WannierLocalization out;
    out.invariant = wannier_invariant_spread(mesh, overlaps);
    out.identity = wannier_spread(mesh, overlaps).total;

    double weights = 0;
    for (const auto& s : mesh.star)
        weights += 2 * s.weight;
    double alpha = step / (4 * weights);

    auto links = rotate(mesh, overlaps, gauge);
    out.spread = wannier_spread(mesh, links);
    auto gradient = wannier_gradient(mesh, links, out.spread);
    auto direction = gradient;
    double norm = real_trace(gradient, gradient);
    const auto largest = [](const std::vector<CplxMatrix>& g) {
        double value = 0;
        for (const auto& matrix : g)
        {
            for (const auto z : matrix)
                value = std::max(value, std::abs(z));
        }
        return value;
    };
    out.converged = max_iter == 0;
    while (true)
    {
        const double gmax = largest(gradient);
        ATV_DEBUG_CAT("electronic", "wannier iter={} |G|={:.3e} Omega={:.8f}", out.iterations, gmax, out.spread.total);
        out.converged = out.converged || gmax < tol;
        if (out.converged || out.iterations == max_iter)
            break;
        ++out.iterations;

        double slope = real_trace(gradient, direction);
        if (!(slope > 0))
        { // no longer downhill
            direction = gradient;
            slope = norm;
        }
        std::vector<Rotation> rotation;
        rotation.reserve(direction.size());
        for (const auto& d : direction)
            rotation.emplace_back(d);
        const auto move = [&](double a) {
            auto moved = gauge;
            for (std::size_t k = 0; k < moved.size(); ++k)
                moved[k] = rotation[k].apply(gauge[k], a);
            return moved;
        };

        // The direction commutes with its own exponential, so the slope at the
        // trial point is a trace too. Its zero gives the step, which stays
        // exact where differences of the spread are lost to rounding.
        const auto trial = rotate(mesh, overlaps, move(alpha));
        const auto trial_gradient = wannier_gradient(mesh, trial, wannier_spread(mesh, trial));
        const double drop = slope - real_trace(trial_gradient, direction);
        double length = drop > 0 ? std::min(alpha * slope / drop, 10 * alpha) : 2 * alpha;

        bool accepted = false;
        const double limit = out.spread.total + 1e-13 * std::max(1.0, out.spread.total);
        for (int attempt = 0; attempt < 30 && !accepted; ++attempt)
        {
            auto moved = move(length);
            auto moved_links = rotate(mesh, overlaps, moved);
            auto spread = wannier_spread(mesh, moved_links);
            if (spread.total <= limit)
            {
                gauge = std::move(moved);
                links = std::move(moved_links);
                out.spread = std::move(spread);
                accepted = true;
            }
            else
            {
                length /= 2;
            }
        }
        if (!accepted)
            break;
        alpha = length;
        gradient = wannier_gradient(mesh, links, out.spread);
        const double next = real_trace(gradient, gradient);
        const double mix = next / norm; // Fletcher–Reeves
        norm = next;
        for (std::size_t k = 0; k < direction.size(); ++k)
            direction[k] = CplxMatrix(gradient[k] + mix * direction[k]);
    }
    return out;
}

} // namespace ATV::cpu::electronic
