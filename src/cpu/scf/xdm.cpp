#include "atomiverse/cpu/scf/internal/xdm.h"
#include "atomiverse/core/dispersion/internal/xdm.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/basis_data/xdm_neutral.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/lebedev_data.h"
#include <algorithm>
#include <numbers>
#include <numeric>
#include <xsimd/xsimd.hpp>

namespace ATV::cpu::scf
{
namespace
{
namespace math = ATV::dispersion::internal;
using Vec = std::array<double, 3>;

double distance(const double* a, const double* b)
{
    const double x = a[0] - b[0];
    const double y = a[1] - b[1];
    const double z = a[2] - b[2];
    return std::sqrt(x * x + y * y + z * z);
}

// Evaluate s and Cartesian p primitives. Screen each derivative separately
// before taking the trace, unlike eval_basis_all's radial cut.
void panels(const native::Shell& s, const Vec& point, double max_c, double* out)
{
    Vec d{};
    double r2 = 0;
    for (int k = 0; k < 3; ++k)
    {
        d[k] = point[k] - s.center[k];
        r2 += d[k] * d[k];
    }
    const double poly = s.l ? d[s.cart] : 1;
    std::fill_n(out, 5, 0.);
    for (int p = 0; p < s.n_prim; ++p)
    {
        const double u = 2 * s.alpha[p];
        const double g = s.coeff[p] * std::exp(-s.alpha[p] * r2);
        auto add = [&](int i, double value) {
            if (std::abs(value) * max_c > 1e-15)
                out[i] += value;
        };
        add(0, poly * g);
        for (int k = 0; k < 3; ++k)
        {
            const double dp = s.l != 0 && k == s.cart ? 1.0 : 0.0;
            const double v = u * d[k];
            add(k + 1, (dp - v * poly) * g);
            add(4, ((v * v - u) * poly - 2 * v * dp) * g);
        }
    }
}

constexpr int angular = std::size(lebedev::grid_194);
} // namespace

XDM::XDM(BasisSet basis, double a1, double a2) : basis_(basis), a1_(a1), a2_(a2), references_(internal::xdm_neutral())
{
    internal::validate_xdm(basis, a1, a2, *references_);
}

XDM::XDM(BasisSet basis, double a1, double a2, std::vector<Reference> references)
    : basis_(basis), a1_(a1), a2_(a2),
      references_(std::make_shared<const std::vector<Reference>>(std::move(references)))
{
    internal::validate_xdm(basis, a1, a2, *references_);
}

void internal::validate_xdm(BasisSet basis, double a1, double a2, std::span<const XDM::Reference> references)
{
    if (basis != BasisSet::STO3G || !std::isfinite(a1 + a2) || a1 < 0 || a2 <= 0 || references.empty())
    {
        throw std::invalid_argument("XDM requires STO-3G, finite a1 >= 0, a2 > "
                                    "0 and neutral atom data");
    }
    validate_references(references);
}

void internal::validate_references(std::span<const XDM::Reference> references)
{
    if (references.empty())
        throw std::invalid_argument("XDM requires neutral references");
    for (const auto& ref : references)
    {
        if ((ref.z != 1 && ref.z != 8) || ref.spline.empty() || !(ref.volume > 0 && ref.alpha > 0) ||
            !std::isfinite(ref.volume + ref.alpha) ||
            std::count_if(references.begin(), references.end(), [&](const auto& x) { return x.z == ref.z; }) != 1)
        {
            throw std::invalid_argument("XDM requires one positive free volume "
                                        "and polarizability per H/O species");
        }
        for (const auto& row : ref.spline)
        {
            for (double c : row)
            {
                if (!std::isfinite(c))
                    throw std::invalid_argument("XDM nonfinite spline");
            }
        }
    }
}

XDM::Pair XDM::pair(std::size_t i, std::size_t j) const
{
    // Use the lower triangle as in pair_energy_ so reversed queries round identically.
    if (i < j)
        std::swap(i, j);
    return math::xdm_pair<Pair>(atoms_.at(i), atoms_.at(j), a1_, a2_);
}

std::vector<const XDM::Reference*> internal::xdm_references(std::span<const native::Atom> centers,
                                                            std::span<const XDM::Reference> references)
{
    std::vector<const XDM::Reference*> refs;
    for (const auto& a : centers)
    {
        const auto it = std::ranges::find_if(references, [&](const auto& ref) { return ref.z == a.Z; });
        if (it == references.end())
            throw std::invalid_argument("XDM missing neutral reference for Z=" + std::to_string(a.Z));
        refs.push_back(&*it);
        for (double v : a.pos)
        {
            if (!std::isfinite(v))
                throw std::invalid_argument("XDM nonfinite position");
        }
    }
    return refs;
}

internal::XDMInput::XDMInput(const Frame& frame, const SlaterDeterminant& det, BasisSet basis,
                             std::span<const XDM::Reference> references)
{
    const int n = frame.nlocal();
    if (n < 1 || frame.nghost() || !det.restricted())
    {
        throw std::invalid_argument("XDM requires a complete isolated molecule "
                                    "and restricted determinant");
    }
    mol = AtomList(frame);
    refs = xdm_references(mol.atoms, references);
    shells = ShellList(mol, basis);
    const int nao = shells.n_basis;
    constexpr auto spin = SlaterDeterminant::Spin::alpha;
    const auto& c = det.coefficients(spin);
    const auto& occ = det.occupations(spin);
    no = det.n_electrons(spin);
    if (c.shape()[0] != static_cast<std::size_t>(nao) || no * 2 != mol.n_electrons)
        throw std::invalid_argument("XDM requires matching neutral AO and electron counts");
    int col = 0;
    for (std::size_t j = 0; j < occ.size(); ++j)
    {
        if (occ(j) == 0)
            continue;
        if (occ(j) != 1 || col >= no)
            throw std::invalid_argument("XDM requires integer occupations");
        columns.push_back(static_cast<int>(j));
        ++col;
    }
    if (col != no)
        throw std::invalid_argument("XDM occupied count mismatch");
}
internal::XDMQuadrature::XDMQuadrature(std::span<const native::Atom> centers)
{
    const int n = static_cast<int>(centers.size());
    scale.resize(n);
    sep.resize(static_cast<std::size_t>(n) * n);
    for (int i = 0; i < n; ++i)
    {
        const auto& a = centers[i];
        for (int j = 0; j < i; ++j)
        {
            const double r = distance(a.pos, centers[j].pos);
            if (!std::isfinite(r) || r <= 1e-5)
                throw std::invalid_argument("XDM invalid interatomic distance");
            sep[i * n + j] = sep[j * n + i] = r;
        }
        scale[i] = 1 / std::cbrt(a.Z);
        const int nr = a.Z == 1 ? 40 : 60;
        for (int j = 1; j <= nr; ++j)
        {
            const double q = static_cast<double>(j) / (nr + 1);
            const double r = scale[i] * q / (1 - q);
            nodes.push_back({i, r, 4 * std::numbers::pi * r * r * scale[i] / ((nr + 1) * (1 - q) * (1 - q))});
        }
    }
}
internal::XDMQuadrature::XDMQuadrature(const XDMInput& input, const SlaterDeterminant& det)
    : XDMQuadrature(input.mol.atoms)
{
    const auto& [mol, shells, refs, columns, no] = input;
    const int nao = shells.n_basis;
    occupied.resize(static_cast<std::size_t>(nao) * no);
    max_c.resize(nao);
    const auto& c = det.coefficients(SlaterDeterminant::Spin::alpha);
    for (int col = 0; col < no; ++col)
    {
        const auto j = columns[col];
        for (int i = 0; i < nao; ++i)
        {
            if (!std::isfinite(c(i, j)))
                throw std::invalid_argument("XDM nonfinite occupied coefficient");
            occupied[static_cast<std::size_t>(i) * no + col] = c(i, j);
            max_c[i] = std::max(max_c[i], std::abs(c(i, j)));
        }
    }
    det.validate(internal::IntegralWorkspace::overlap(shells));
}

double XDM::calc_energy(const Frame& frame, const SlaterDeterminant& det)
{
    // The same image of each atom as in the SCF that made the determinant.
    Frame whole(frame);
    const cpu::internal::OpenPositions open(whole);
    const auto input = internal::XDMInput(whole, det, basis_, *references_);
    const auto quadrature = internal::XDMQuadrature(input, det);
    auto atoms = quadrature.integrate(
        input.mol.atoms, input.refs, input.no, [&](std::span<const Vec> points, double* out, std::vector<double>&) {
            for (int i = 0; i < input.shells.n_basis; ++i)
            {
                for (std::size_t g = 0; g < points.size(); ++g)
                    panels(input.shells.shells[i], points[g], quadrature.max_c[i], out + 5 * (points.size() * i + g));
            }
            return std::span<const double>(quadrature.occupied);
        });
    return pair_energy_(std::move(atoms), input, quadrature);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): fused quadrature and partition reduction
std::vector<XDM::Atom> internal::XDMQuadrature::integrate(std::span<const native::Atom> centers,
                                                          std::span<const XDM::Reference* const> refs, int no,
                                                          const Panel& panel) const
{
    using Atom = XDM::Atom;
    const int n = static_cast<int>(centers.size());
    const int nao = static_cast<int>(occupied.size() / no);
    // One radial shell per tile. Fixed tile ownership of sums makes the
    // final reduction independent of OpenMP scheduling and team size.
    // Bound partial moment storage independently of the number of shells.
    const std::size_t groups = std::min<std::size_t>(nodes.size(), 256);
    std::vector<Atom> partial(groups * n);
#pragma omp parallel
    {
        std::vector<double> ao(static_cast<std::size_t>(angular) * 5 * nao);
        std::vector<double> mo(static_cast<std::size_t>(angular) * 5 * no);
        std::vector<double> scratch;
        std::vector<double> r(n);
        std::vector<double> partition(n);
        std::vector<double> density(n);
        std::array<Vec, angular> points;
#pragma omp for schedule(dynamic)
        for (std::size_t group = 0; group < groups; ++group)
        {
            for (std::size_t tile = group; tile < nodes.size(); tile += groups)
            {
                const auto [owner, radius, weight] = nodes[tile];
                const auto* origin = centers[owner].pos;
                for (int g = 0; g < angular; ++g)
                {
                    const auto& p = lebedev::grid_194[g];
                    points[g] = {origin[0] + radius * p.x, origin[1] + radius * p.y, origin[2] + radius * p.z};
                }
                const auto coefficients = panel(points, ao.data(), scratch);
                if (coefficients.empty())
                    continue;
                const int active = static_cast<int>(coefficients.size() / no);
                linalg::internal::gemm('N', 'T', no, 5 * angular, active, 1, coefficients.data(), no, ao.data(),
                                       5 * angular, 0, mo.data(), no);
                for (int g = 0; g < angular; ++g)
                {
                    const double* psi = mo.data() + std::ptrdiff_t{5} * g * no;
                    double rho = 0;
                    double lap = 0;
                    Vec half_grad{};
                    for (int j = 0; j < no; ++j)
                    {
                        rho += psi[j] * psi[j];
                        lap += psi[j] * psi[4 * no + j];
                        for (int k = 0; k < 3; ++k)
                            half_grad[k] += psi[j] * psi[(k + 1) * no + j];
                    }
                    if (rho == 0)
                        continue;
                    // The kinetic density cancels in (Laplacian rho - 2D)/6.
                    const double grad2 = std::inner_product(half_grad.begin(), half_grad.end(), half_grad.begin(), 0.);
                    const double b = math::hole(rho, (lap + grad2 / rho) / 3);
                    double total = 0;
                    bool at_nucleus = false;
                    for (int i = 0; i < n; ++i)
                    {
                        r[i] = distance(points[g].data(), centers[i].pos);
                        // At another nucleus this center's Becke weight is zero.
                        if (r[i] == 0)
                        {
                            at_nucleus = true;
                            break;
                        }
                        density[i] = internal::xdm_density(*refs[i], scale[i], r[i]);
                        total += density[i];
                        // Evaluate each pair once. Each lane owns a different
                        // partner and a partial product for the current center.
                        using V = xsimd::batch<double>;
                        const auto switching = [](auto x) {
                            for (int l = 0; l < 4; ++l)
                                x *= 1.5 - 0.5 * x * x;
                            return x;
                        };
                        const double* row = sep.data() + static_cast<std::size_t>(i) * n;
                        V product(1.);
                        int j = 0;
                        for (; j + static_cast<int>(V::size) <= i; j += V::size)
                        {
                            const V x =
                                switching((V(r[i]) - V::load_unaligned(r.data() + j)) / V::load_unaligned(row + j));
                            product *= 0.5 * (1 - x);
                            auto* partner = partition.data() + j;
                            (V::load_unaligned(partner) * (0.5 * (1 + x))).store_unaligned(partner);
                        }
                        partition[i] = xsimd::reduce_mul(product);
                        for (; j < i; ++j)
                        {
                            const double x = switching((r[i] - r[j]) / row[j]);
                            partition[i] *= 0.5 * (1 - x);
                            partition[j] *= 0.5 * (1 + x);
                        }
                    }
                    if (at_nucleus)
                        continue;
                    const double w = 2 * rho * weight * lebedev::grid_194[g].w * partition[owner] /
                                     std::accumulate(partition.begin(), partition.end(), 0.) / std::max(total, 1e-40);
                    for (int i = 0; i < n; ++i)
                        math::accumulate(partial[group * n + i], w * density[i], r[i], b);
                }
            }
        }
    }
    std::vector<Atom> result(n);
    for (std::size_t k = 0; k < partial.size(); ++k)
    {
        auto& a = result[k % n];
        const auto& p = partial[k];
        a.m1 += p.m1;
        a.m2 += p.m2;
        a.m3 += p.m3;
        a.volume += p.volume;
        a.population += p.population;
    }
    for (int i = 0; i < n; ++i)
    {
        auto& a = result[i];
        a.alpha = a.volume * refs[i]->alpha / refs[i]->volume;
        if (!(a.m1 > 0 && a.m2 > 0 && a.m3 > 0 && a.alpha > 0 && a.population > 0) ||
            !std::isfinite(a.m1 + a.m2 + a.m3 + a.alpha + a.volume + a.population))
            throw std::runtime_error("XDM invalid integrated atom or hole root");
    }
    return result;
}

double XDM::pair_energy_(std::vector<Atom> atoms, const internal::XDMInput& input,
                         const internal::XDMQuadrature& quadrature)
{
    const auto& centers = input.mol.atoms;
    const auto n = atoms.size();
    std::vector<Vec> forces(n);
    double energy = 0;
    for (std::size_t i = 0; i < n; ++i)
    {
        auto& a = atoms[i];
        for (std::size_t j = 0; j < i; ++j)
        {
            const auto p = math::xdm_pair<Pair>(a, atoms[j], a1_, a2_);
            const double r = quadrature.sep[i * n + j];
            const auto [e, force] = math::damped_pair(p, r * r);
            energy += e;
            for (int k = 0; k < 3; ++k)
            {
                const double f = force * (centers[j].pos[k] - centers[i].pos[k]);
                forces[i][k] += f;
                forces[j][k] -= f;
            }
        }
    }
    if (!std::isfinite(energy))
        throw std::runtime_error("XDM nonfinite pair energy");
    atoms_ = std::move(atoms);
    forces_ = std::move(forces);
    return energy;
}
} // namespace ATV::cpu::scf
