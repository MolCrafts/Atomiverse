/// @file benchmarks/perf/gpw/gpw_cpu.cpp
/// @brief CPU Gaussian and plane-wave calls checked against CP2K, and the
///        kernels between Gaussian products and the density grid.
///
/// gpw.water-cpu: PBE energy or forces of an isolated water molecule in a
/// 10 Å box, 400 Ry, one density grid. gpw.si-kpoints-cpu: PBE energy of the
/// four-atom silicon cell on a 2x2x2 mesh, 150 Ry, four density grids or one.
/// Basis sets and potentials are read (build) before the samples; a sample
/// is one calc_energy or calc_forces of the built method from the atomic
/// guess. gpw.products-cpu: both directions between Gaussian products and
/// one grid on one thread, checked against the integrals over all space.

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "../core/perf.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/gpw/gpw.h"
#include "atomiverse/cpu/gpw/internal/product_collint.h"
#include "atomiverse/cpu/xc/xc_functional.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

cpu::gpw::Kind kind(molrs::Element element, const char* potential)
{
    return {element, cpu::gpw::GaussianBasis(element, "DZVP-MOLOPT-GTH"), cpu::gpw::GthPotential(element, potential)};
}

template <std::size_t N>
cpu::Frame make_frame(const std::array<int, N>& elements, const double (&r)[N][3], const std::array<double, 3>& edges)
{
    cpu::Frame frame(N);
    for (std::size_t i = 0; i < N; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = elements[i];
        frame.span(kAtom_x)[i] = r[i][0] * edges[0];
        frame.span(kAtom_y)[i] = r[i][1] * edges[1];
        frame.span(kAtom_z)[i] = r[i][2] * edges[2];
    }
    frame.box = cpu::Box::orthorhombic(edges[0], edges[1], edges[2]);
    return frame;
}

/// Times one call of the built method and checks the last total energy.
template <class Call>
void run_case(Session& s, const cpu::Frame& frame, double reference_ha, Call call)
{
    s.warmup(call);
    cpu::gpw::GpwResult last;
    s.measure(1, "call", [&] { last = call(); });
    if (!last.converged || !std::isfinite(last.energy_ha))
        throw std::runtime_error("GPW SCF did not converge (raise --param max_iter)");
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("scf_iterations", last.iterations, "count");
    s.metric("energy_ha", last.energy_ha, "Ha");
    s.check_oracle("energy", last.energy_ha, reference_ha, 1e-3, 0.0, "Ha",
                   "CP2K Quickstep, same basis, potential and cutoff; the grids of the "
                   "two programs differ (docs/tutorial/methods/gpw-rks.md)");
}

ATV_PERF_CASE(s, {"gpw.water-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "CPU GPW PBE call, isolated water molecule",
                  {"energy", "forces"},
                  0.03,
                  1e-3})
{
    constexpr double r[3][3] = {{0.5, 0.5, 0.5}, {0.57586, 0.5, 0.55043}, {0.42414, 0.5, 0.55043}};
    cpu::Frame frame = make_frame<3>({8, 1, 1}, r, {10.0, 10.0, 10.0});
    cpu::gpw::GpwDft method{
        {kind(molrs::Element::O, "GTH-PBE-q6"), kind(molrs::Element::H, "GTH-PBE-q1")}, 400.0, cpu::xc::XCType::PBE};
    method.set_nonperiodic(true);
    method.set_convergence(s.param_number("tol", 1e-7));
    method.set_max_iter(static_cast<int>(s.param_number("max_iter", 100)));
    method.build(frame);
    const bool forces = s.variant() == "forces";
    run_case(s, frame, -17.21233715058673,
             [&] { return forces ? method.calc_forces(frame) : method.calc_energy(frame); });
    if (!forces)
        return;
    constexpr double reference[3][3] = {{-6.62274644e-8, -1.03414433e-6, -8.96660013e-2},
                                        {5.16349669e-2, -2.88080683e-9, 4.49073908e-2},
                                        {-5.16349704e-2, -2.33864544e-10, 4.49073720e-2}};
    double error = 0;
    for (int i = 0; i < 3; ++i)
    {
        const double f[3] = {frame.span(kAtom_fx)[i], frame.span(kAtom_fy)[i], frame.span(kAtom_fz)[i]};
        for (int d = 0; d < 3; ++d)
            error = std::max(error, std::abs(f[d] * units::kEvPerAngstromInHartreePerBohr - reference[i][d]));
    }
    s.check_oracle("largest_force_error", error, 0.0, 1e-3, 0.0, "Ha/Bohr",
                   "CP2K Quickstep ENERGY_FORCE of the same molecule (docs/tutorial/methods/gpw-rks.md)");
}

ATV_PERF_CASE(s, {"gpw.si-kpoints-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "CPU GPW PBE energy, four-atom silicon cell, 2x2x2 k points",
                  {"multigrid", "single-grid"},
                  0.03,
                  1e-3})
{
    constexpr double a = 5.43;
    constexpr double edge = a / std::numbers::sqrt2;
    constexpr double r[4][3] = {{0.0, 0.0, 0.0}, {0.5, 0.5, 0.5}, {0.5, 0.0, 0.25}, {0.0, 0.5, 0.75}};
    cpu::Frame frame = make_frame<4>({14, 14, 14, 14}, r, {edge, edge, a});
    cpu::gpw::GpwDft method{{kind(molrs::Element::Si, "GTH-PBE-q4")}, 150.0, cpu::xc::XCType::PBE};
    const bool multigrid = s.variant() == "multigrid";
    if (multigrid)
        method.set_grid(4, 60.0);
    method.set_eps_default(1e-7);
    method.set_k_points(ATV::electronic::MonkhorstPack{{2, 2, 2}});
    method.set_convergence(s.param_number("tol", 1e-8));
    method.set_max_iter(static_cast<int>(s.param_number("max_iter", 60)));
    method.build(frame);
    run_case(s, frame, multigrid ? -15.802416412503845 : -15.802416412655166,
             [&] { return method.calc_energy(frame); });
}

/// \(\int (x+d)^a x^b e^{-p x^2} dx\).
double axis_integral(int a, int b, double d, double p)
{
    double sum = 0;
    double binomial = 1;
    for (int k = 0; k <= a; ++k)
    {
        const int power = k + b;
        if (power % 2 == 0)
            sum += binomial * std::pow(d, a - k) * std::tgamma(0.5 * (power + 1)) / std::pow(p, 0.5 * (power + 1));
        binomial *= static_cast<double>(a - k) / (k + 1);
    }
    return sum;
}

ATV_PERF_CASE(s, {"gpw.products-cpu",
                  Backend::cpu,
                  Scope::kernel,
                  "Gaussian products of s, p and d shell pairs and one 48x48x48 grid, one thread",
                  {"collocate", "integrate"},
                  0.03,
                  1e-3})
{
    using cpu::gpw::GridProduct;
    struct Group
    {
        std::vector<GridProduct> products;
        std::vector<double> integrals;
    };
    cpu::gpw::UniformGrid grid;
    for (int d = 0; d < 3; ++d)
    {
        grid.n[d] = 48;
        grid.L[d] = 20.0;
    }
    constexpr double eps = 1e-10;
    constexpr double shift[3] = {0.7, -0.4, 0.9};
    std::vector<Group> groups;
    double largest = 0;
    for (const double p : {0.3, 0.6, 1.0, 1.6})
    {
        for (int shells = 0; shells < 9; ++shells)
        {
            const int la = shells / 3;
            const int lb = shells % 3;
            Group group;
            for (int bra = 0; bra < (la + 1) * (la + 1); ++bra)
            {
                for (int ket = 0; ket < (lb + 1) * (lb + 1); ++ket)
                {
                    GridProduct product;
                    const int a[3] = {bra / (la + 1), bra % (la + 1), la - bra / (la + 1) - bra % (la + 1)};
                    const int b[3] = {ket / (lb + 1), ket % (lb + 1), lb - ket / (lb + 1) - ket % (lb + 1)};
                    if (a[2] < 0 || b[2] < 0)
                        continue;
                    product.p = p;
                    product.k = 1;
                    double integral = 1;
                    for (int d = 0; d < 3; ++d)
                    {
                        product.pc[d] = product.rb[d] = 1.3 * (d + 1) + 0.37 * shells;
                        product.ra[d] = product.pc[d] - shift[d];
                        product.la[d] = a[d];
                        product.lb[d] = b[d];
                        integral *= axis_integral(a[d], b[d], shift[d], p);
                    }
                    group.products.push_back(product);
                    group.integrals.push_back(integral);
                    largest = std::max(largest, std::abs(integral));
                }
            }
            groups.push_back(std::move(group));
        }
    }
    const auto calls = s.steps(200);
    const bool collocate = s.variant() == "collocate";
    const std::vector<double> ones(grid.npts(), 1.0);
    std::vector<double> rho(grid.npts());
    std::vector<double> out(36);
    double error = 0;
    auto sample = [&] {
        error = 0;
        std::ranges::fill(rho, 0.0);
        double expected = 0;
        for (BigInt call = 0; call < calls; ++call)
        {
            for (const Group& group : groups)
            {
                const int n = static_cast<int>(group.products.size());
                if (collocate)
                {
                    cpu::gpw::internal::collint_collocate_group(grid, group.products.data(), ones.data(), n, 1.0, eps,
                                                                rho.data());
                    expected += std::accumulate(group.integrals.begin(), group.integrals.end(), 0.0);
                    continue;
                }
                cpu::gpw::internal::collint_integrate_group(grid, group.products.data(), n, 1.0, eps, ones.data(),
                                                            out.data());
                for (int i = 0; i < n; ++i)
                    error = std::max(error, std::abs(out[i] * grid.weight() - group.integrals[i]));
            }
        }
        if (collocate)
        {
            const double sum = std::accumulate(rho.begin(), rho.end(), 0.0);
            error = std::abs(sum * grid.weight() - expected) / static_cast<double>(calls);
        }
    };
    s.warmup(sample);
    s.measure(static_cast<double>(calls * static_cast<BigInt>(groups.size())), "group", sample);
    s.metric("groups", static_cast<double>(groups.size()), "count");
    s.check_oracle("integral_error", error / largest, 0.0, 1e-7, 0.0, "relative",
                   "closed-form Gaussian integrals over all space; products are cut at 1e-10");
}

} // namespace
