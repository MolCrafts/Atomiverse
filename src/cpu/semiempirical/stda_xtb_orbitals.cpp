#include "stda_xtb_internal.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/nearest_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/semiempirical/basis_data/stda_xtb_tables.h"
#include "atomiverse/cpu/semiempirical/internal/factored_orbitals.h"
#include "atomiverse/cpu/units/frame.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <optional>
#include <stdexcept>

namespace ATV::cpu::semiempirical::internal::stda
{
using basis::Shell;
using basis_data::kStdaElements;
using linalg::RealMatrix;
using linalg::internal::gemm;

// Differentiate S_ss and T_ss = rho (3 - 2 rho R²) S_ss with respect to
// either centre for each p factor. In the position moment, each p factor
// along the measured axis contributes one Gaussian variance 1/(2 sum).
Moment integrals(const Shell& a, int i, const Point& ra, const Shell& b, int j, const Point& rb)
{
    const Point r{ra[0] - rb[0], ra[1] - rb[1], ra[2] - rb[2]};
    const double r2 = std::inner_product(r.begin(), r.end(), r.begin(), 0.);
    Moment out;
    for (const auto& p : a.prim)
    {
        for (const auto& q : b.prim)
        {
            const double inv = 1 / (p.a + q.a);
            const double rho = p.a * q.a * inv;
            const double axis = std::sqrt(basis::kPi * inv);
            const double ss = p.c * q.c * axis * axis * axis * std::exp(-rho * r2);
            const double u = i < 0 ? 1. : -q.a * inv * r[i];
            const double v = j < 0 ? 1. : p.a * inv * r[j];
            const double variance = i >= 0 && i == j ? .5 * inv : 0.;
            const double s = ss * (u * v + variance);
            out.overlap += s;
            out.kinetic += rho * ((3 - 2 * rho * r2) * s +
                                  2 * ss * ((static_cast<int>(i >= 0) + static_cast<int>(j >= 0)) * u * v + variance));
            for (int d = 0; d < 3; ++d)
            {
                out.position[d] +=
                    (rb[d] + p.a * inv * r[d]) * s + .5 * inv * ss * ((d == i ? v : 0) + (d == j ? u : 0));
            }
        }
    }
    return out;
}

double onsite(double level_ev, double cn, bool extended)
{
    return level_ev * (1 + (extended ? .027 : .003) * cn) / basis_data::kStdaFitEvPerHa;
}

void subtract_population(std::span<double> charge, std::span<const int> owner, const RealMatrix& c,
                         const RealMatrix& sc, int occupied)
{
    for (int i = 0; i < occupied; ++i)
    {
        for (std::size_t mu = 0; mu < owner.size(); ++mu)
            charge[owner[mu]] -= 2 * c(mu, i) * sc(mu, i);
    }
}

namespace
{
constexpr double virtual_shift = 3.1 / basis_data::kStdaFitEvPerHa;

struct Expansion
{
    int nprim[4], pqn[4], ang[4];
    double zeta[4];
};

void append_shells(int atom, int index, double cn, bool extended, std::vector<Shell>& shells, std::vector<int>& owner)
{
    const auto& el = kStdaElements[index];
    const bool hydrogen = index == 0;
    const double* z = extended ? el.extended_zeta : el.minimal_zeta;
    const double* e = extended ? el.extended_ev : el.minimal_ev;
    const double scale = 1 + (extended ? .0343 : .065) * cn;
    const int diffuse = hydrogen ? 1 : 2;
    const Expansion fit{{4, 4, 3, hydrogen ? 4 : 3},
                        {hydrogen ? 1 : 2, 2, hydrogen ? 2 : 3, hydrogen ? 2 : 3},
                        {0, 1, 0, 1},
                        {z[0] * scale, z[1] * scale, extended ? z[diffuse] : 0, extended ? z[diffuse] : 0}};
    const auto first = shells.size();
    for (int k = 0; k < (extended ? 4 : 2); ++k)
    {
        if (hydrogen && k == 1)
            continue;
        Shell sh;
        sh.atom = atom;
        sh.l = fit.ang[k];
        sh.ao0 = static_cast<int>(owner.size());
        sh.nao = 2 * sh.l + 1;
        sh.valence = k < 2;
        const double split = sh.valence || hydrogen ? 0 : (sh.l == 0 ? -.7 : .7);
        sh.h = onsite(e[sh.valence ? k : diffuse] + split, cn, extended);
        basis::fill_shell_prims(sh, fit, k, k == 2 ? &shells[first] : nullptr);
        // Concentric p projection includes the variance that is absent for s.
        const int axis = sh.l - 1;
        if (k == 3 && !hydrogen)
        {
            const auto& valence = shells[first + 1];
            const double projection = integrals(sh, axis, {}, valence, axis, {}).overlap;
            for (const auto& p : valence.prim)
                sh.prim.push_back({p.a, -projection * p.c});
        }
        const double norm = std::sqrt(integrals(sh, axis, {}, sh, axis, {}).overlap);
        if (!(norm > 0))
            throw std::runtime_error("StdaXtb: singular shell");
        for (auto& p : sh.prim)
            p.c /= norm;
        owner.insert(owner.end(), sh.nao, atom);
        shells.push_back(std::move(sh));
    }
}

double coupling(const Shell& a, const Shell& b, const Moment& m, bool extended)
{
    const double average = .5 * (a.h + b.h) * m.overlap;
    if (!a.valence || !b.valence)
        return average * (a.valence || b.valence ? 1.765 : 2.275);
    const double ks = extended ? 1.6 : 1.8;
    const double kp = extended ? 2.18 : 2.835;
    return average * (ks + .5 * (a.l + b.l) * (kp - ks)) - (extended ? .258 : .33) * m.kinetic;
}

void shell_block(const Shell& left, const Shell& right, const std::vector<Point>& xyz, bool extended, RealMatrix& h0,
                 Orbitals& ref)
{
    const int a = left.atom;
    const int b = right.atom;
    for (int i = 0; i < left.nao; ++i)
    {
        for (int j = 0; j < right.nao; ++j)
        {
            const int mu = left.ao0 + i;
            const int nu = right.ao0 + j;
            if (mu < nu)
                continue;
            const auto moment = integrals(left, left.l ? i : -1, xyz[a], right, right.l ? j : -1, xyz[b]);
            ref.overlap(mu, nu) = ref.overlap(nu, mu) = moment.overlap;
            h0(mu, nu) = h0(nu, mu) = mu == nu ? left.h : coupling(left, right, moment, extended);
            if (extended)
            {
                for (int d = 0; d < 3; ++d)
                    ref.position[d](mu, nu) = ref.position[d](nu, mu) = moment.position[d];
            }
        }
    }
}

// Pair damping and selection depend on individual transition charges. Fix
// the freedom to mix tied orbitals by projecting molecular-frame AO rows
// into the remaining subspace. Givens rotations align the largest projection
// with column k, breaking numerical ties by row order. Only orbital signs remain arbitrary.
void orient_orbitals(Orbitals& ref)
{
    auto& c = ref.coefficients;
    const int m = ref.offset.back();
    for (int first = 0; first < ref.virtual_end;)
    {
        int end = first + 1;
        while (end < ref.virtual_end && ref.eps(end) - ref.eps(first) <= 1e-12)
            ++end;
        for (int k = first; k + 1 < end; ++k)
        {
            int pivot = 0;
            double largest = 0;
            for (int i = 0; i < m; ++i)
            {
                double norm2 = 0;
                for (int j = k; j < end; ++j)
                    norm2 += c(i, j) * c(i, j);
                if (norm2 > largest * (1 + 1e-10))
                {
                    largest = norm2;
                    pivot = i;
                }
            }
            for (int j = k + 1; j < end; ++j)
            {
                const double length = std::hypot(c(pivot, k), c(pivot, j));
                if (length == 0)
                    continue;
                const double cosine = c(pivot, k) / length;
                const double sine = c(pivot, j) / length;
                for (int i = 0; i < m; ++i)
                {
                    const double a = c(i, k);
                    const double b = c(i, j);
                    c(i, k) = cosine * a + sine * b;
                    c(i, j) = cosine * b - sine * a;
                }
            }
        }
        first = end;
    }
}

void solve_orbitals(Orbitals& ref, FactoredOrbitals& solver, std::optional<double> window_ha, const RealMatrix& h,
                    RealMatrix& sc, RealMatrix& hc)
{
    const auto size = ref.eps.size();
    const int m = static_cast<int>(size);
    const auto& overlap = ref.overlap;
    auto& coefficients = ref.coefficients;
    auto& eps = ref.eps;
    // Select before backtransformation. High-energy diffuse orbitals outside
    // the response window can amplify roundoff in H C - S C eps.
    auto select = [&](const auto& spectrum) {
        ref.virtual_end = ref.occupied;
        if (window_ha)
        {
            const double upper = spectrum(ref.occupied - 1) + *window_ha;
            while (ref.virtual_end < m && spectrum(ref.virtual_end) + virtual_shift < upper &&
                   spectrum(ref.virtual_end) + virtual_shift <= 3.)
                ++ref.virtual_end;
        }
        return ref.virtual_end;
    };
    coefficients = h;
    solver.diagonalize(coefficients, eps, select);
    solver.backtransform(coefficients, ref.virtual_end);
    auto orient_and_check = [&] {
        orient_orbitals(ref);
        const int columns = ref.virtual_end;
        sc.resize({size, static_cast<std::size_t>(columns)});
        hc.resize(sc.shape());
        gemm('N', 'N', m, columns, m, 1, overlap.data(), m, coefficients.data(), m, 0, sc.data(), m);
        gemm('N', 'N', m, columns, m, 1, h.data(), m, coefficients.data(), m, 0, hc.data(), m);
        for (int j = 0; j < columns; ++j)
        {
            double norm2 = 0;
            for (int i = 0; i < m; ++i)
            {
                const double diff = hc(i, j) - eps(j) * sc(i, j);
                norm2 += diff * diff;
            }
            if (!(norm2 <= 1e-22))
                return false;
        }
        return true;
    };
    if (!orient_and_check())
    {
        // Diffuse functions can put the largest eigenvalue many orders of
        // magnitude above the occupied band. Compress the spectrum with
        // S u = lambda (H - shift S) u, shift one Ha below its lower edge.
        // Then eps = shift + 1/lambda and u^T S u = lambda.
        const double shift = eps(0) - 1.;
        linalg::GeneralizedEigenSolver reciprocal(m);
        reciprocal.solve(overlap, h - shift * overlap);
        const auto& lambda = reciprocal.eigenvalues();
        if (!(lambda(0) > 0))
            throw std::runtime_error("StdaXtb: nonpositive reciprocal eigenvalue");
        for (int j = 0; j < m; ++j)
            eps(j) = shift + 1 / lambda(m - 1 - j);
        select(eps);
        for (int j = 0; j < ref.virtual_end; ++j)
        {
            const int k = m - 1 - j;
            const double scale = 1 / std::sqrt(lambda(k));
            for (int i = 0; i < m; ++i)
                coefficients(i, j) = scale * reciprocal.eigenvectors()(i, k);
        }
        if (!orient_and_check())
            throw std::runtime_error("StdaXtb: orbital residual exceeds 1e-11 Ha");
    }
}

void solve_basis(Orbitals& ref, const NearestPairs& pairs, const std::vector<Point>& xyz, const std::vector<int>& index,
                 const std::vector<double>& cn, const RealMatrix& g, const std::vector<double>& baseline,
                 std::vector<double>& charge, std::optional<double> window_ha)
{
    const bool extended = window_ha.has_value();
    const int n = static_cast<int>(xyz.size());
    std::vector<double> potential(n);
    auto& overlap = ref.overlap;
    auto& coefficients = ref.coefficients;
    auto& eps = ref.eps;
    std::vector<int> owner;
    std::vector<Shell> shells;
    std::vector<int> start(n + 1);
    for (int a = 0; a < n; ++a)
    {
        append_shells(a, index[a], cn[a], extended, shells, owner);
        ref.offset[a + 1] = static_cast<int>(owner.size());
        start[a + 1] = static_cast<int>(shells.size());
    }
    const auto size = owner.size();
    const int m = static_cast<int>(size);
    FactoredOrbitals solver(size);
    overlap.resize({size, size});
    eps.resize({size});
    RealMatrix h0 = RealMatrix::from_shape({size, size});
    if (extended)
    {
        for (auto& component : ref.position)
            component.resize({size, size});
    }

    // A full row plus its own atom supplies all one-centre and two-centre blocks.
#pragma omp parallel for schedule(dynamic)
    for (int a = 0; a < n; ++a)
    {
        auto block = [&](int b) {
            if (b > a)
                return;
            for (int ia = start[a]; ia < start[a + 1]; ++ia)
            {
                const auto& left = shells[ia];
                for (int ib = start[b]; ib < start[b + 1]; ++ib)
                {
                    const auto& right = shells[ib];
                    shell_block(left, right, xyz, extended, h0, ref);
                }
            }
        };
        block(a);
        pairs.for_each(a, [&](int b, double, double, double, double) { block(b); });
    }
    solver.factor(overlap);
    RealMatrix sc;
    RealMatrix hc;
    for (int pass = 0; pass < (extended ? 1 : 2); ++pass)
    {
        for (int a = 0; a < n; ++a)
            potential[a] = (extended ? 1. : .391) * std::inner_product(charge.begin(), charge.end(), &g(0, a), 0.);
        RealMatrix h = h0;
        for (int j = 0; j < m; ++j)
        {
            for (int i = 0; i < m; ++i)
            {
                if (std::abs(overlap(i, j)) > 1e-6)
                    h(i, j) -= .5 * overlap(i, j) * (potential[owner[i]] + potential[owner[j]]);
            }
        }
        solve_orbitals(ref, solver, window_ha, h, sc, hc);
        if (!extended)
        {
            charge = baseline;
            subtract_population(charge, owner, coefficients, sc, ref.occupied);
        }
    }
}
} // namespace

Orbitals::Orbitals(const Frame& frame, double window_ha)
{
    const int n = frame.nlocal();
    if (n <= 0 || frame.nghost() != 0)
        throw std::invalid_argument("StdaXtb requires one nonempty molecule without ghost rows");
    Frame whole = units::needs_conversion(frame, "electronic") ? units::convert(frame, "electronic") : Frame(frame);
    const cpu::internal::OpenPositions open(whole);
    whole.box = Box{};
    const auto numbers = whole.span(kAtom_atomic_number);
    std::vector<int> index(n);
    std::vector<Point> xyz(n);
    int electrons = 0;
    for (int a = 0; a < n; ++a)
    {
        index[a] = basis_data::stda_index(numbers[a]);
        electrons += kStdaElements[index[a]].valence;
    }
    if (electrons % 2)
        throw std::invalid_argument("StdaXtb requires an even number of valence electrons");
    occupied = electrons / 2;
    double diameter2 = 0;
    int axis = 0;
    for (const auto& key : {kAtom_x, kAtom_y, kAtom_z})
    {
        const auto column = whole.span(key);
        const double origin = column[0];
        double lo = 0;
        double hi = 0;
        for (int a = 0; a < n; ++a)
        {
            const double value = (column[a] - origin) * units::kAngstromInBohr;
            if (!std::isfinite(value))
                throw std::invalid_argument("StdaXtb requires finite positions");
            xyz[a][axis] = value;
            column[a] = static_cast<StorageReal>(value);
            lo = std::min(lo, value);
            hi = std::max(hi, value);
        }
        diameter2 += (hi - lo) * (hi - lo);
        ++axis;
    }
    const double reach = std::sqrt(diameter2) * 1.001 + .01;
    if (!std::isfinite(reach))
        throw std::invalid_argument("StdaXtb: invalid molecular diameter");
    NeighborList<> neighbor(reach, .01);
    FramePairs snapshot(whole, neighbor);
    const NearestPairs pairs(snapshot.context(), NeighborListMode::Full, reach, "StdaXtb");
    const auto count = static_cast<std::size_t>(n);
    coulomb.resize({count, count});
    exchange.resize({count, count});
    RealMatrix g = RealMatrix::from_shape({count, count});
    std::vector<double> cn(n);
    std::vector<double> chi(n);
    std::vector<double> charge(n);
    std::vector<double> baseline(n);
    for (int a = 0; a < n; ++a)
    {
        const auto& u = kStdaElements[index[a]];
        baseline[a] = u.valence;
        g(a, a) = coulomb(a, a) = u.hardness_ha;
        exchange(a, a) = .5 * u.hardness_ha;
        int seen = 0;
        pairs.for_each(a, [&](int b, double, double, double, double r2) {
            ++seen;
            if (!(r2 > 0))
                throw std::invalid_argument("StdaXtb: coincident atoms");
            const auto& v = kStdaElements[index[b]];
            const double r = std::sqrt(r2);
            if (r2 <= 4000)
                cn[a] += 1 / (1 + std::exp(16 * (1 - (u.radius_bohr + v.radius_bohr) / r)));
            baseline[a] += basis_data::kStdaCm5[index[a]][index[b]] *
                           std::exp(-2.474 * (.52917726 * r - u.radius_cm5_ang - v.radius_cm5_ang));
            g(a, b) = 1 / (r + 1 / std::sqrt(u.hardness_ha * v.hardness_ha));
            const double inv = 2 / (u.hardness_ha + v.hardness_ha);
            coulomb(a, b) = 1 / std::sqrt(r2 + inv * inv);
            exchange(a, b) = 1 / std::sqrt(std::sqrt(r2 * r2 + 16 * inv * inv * inv * inv));
        });
        if (seen != n - 1)
            throw std::runtime_error("StdaXtb requires a complete molecular NeighborList");
        chi[a] = u.electronegativity + .59 * std::sqrt(cn[a]);
    }
    for (int a = 0; a < n; ++a)
    {
        pairs.for_each(a, [&](int b, double, double, double, double r2) {
            const double sum = kStdaElements[index[a]].radius_bohr + kStdaElements[index[b]].radius_bohr;
            const double weight = sum * sum / (4 * r2);
            charge[a] -= (chi[a] - chi[b]) * weight * weight * weight;
        });
    }

    // Use the same p axes for every shell and dipole component. The first
    // displacement sets z and the first independent one sets the xz plane.
    // A linear molecule has no transverse displacement to resolve.
    if (n > 1)
    {
        const Vec3 z = Vec3(xyz[1][0], xyz[1][1], xyz[1][2]).normalized();
        Vec3 y = Vec3::zeros();
        for (int a = 2; a < n; ++a)
        {
            const Vec3 r(xyz[a][0], xyz[a][1], xyz[a][2]);
            const Vec3 normal = z.cross(r);
            if (normal.norm() > 1e-12 * r.norm())
            {
                y = normal.normalized();
                break;
            }
        }
        const Vec3 x = y.cross(z);
        for (auto& point : xyz)
        {
            const Vec3 r(point[0], point[1], point[2]);
            point = {x.dot(r), y.dot(r), z.dot(r)};
        }
    }
    offset.resize(n + 1);

    solve_basis(*this, pairs, xyz, index, cn, g, baseline, charge, std::nullopt);
    solve_basis(*this, pairs, xyz, index, cn, g, baseline, charge, window_ha);
    if (virtual_end == occupied)
        throw std::invalid_argument("StdaXtb: empty orbital window");
    for (int i = occupied; i < virtual_end; ++i)
        eps(i) += virtual_shift;
}
} // namespace ATV::cpu::semiempirical::internal::stda
