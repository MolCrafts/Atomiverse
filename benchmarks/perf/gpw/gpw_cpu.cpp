/// @file benchmarks/perf/gpw/gpw_cpu.cpp
/// @brief CPU Gaussian and plane-wave calls checked against CP2K, and the
///        kernels between Gaussian products and the density grid.
///
/// gpw.water-cpu: PBE energy or forces of an isolated water molecule in a
/// 10 Å box, 400 Ry, one density grid. gpw.si-kpoints-cpu: PBE energy of the
/// four-atom silicon cell on a 2x2x2 mesh, 150 Ry, four density grids or one.
/// gpw.charged-cpu includes the build for each solvated hydronium sample.
/// Water and silicon read basis sets and potentials before sampling. A sample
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

/// Time one solve and check the last total energy.
template <class Call>
void run_case(Session& s, const cpu::Frame& frame, double reference_ha, Call call, double energy_tol = 1e-3)
{
    s.warmup(call);
    cpu::gpw::GpwResult last;
    s.measure(1, "call", [&] { last = call(); });
    if (!last.converged || !std::isfinite(last.energy_ha))
        throw std::runtime_error("GPW SCF did not converge (raise --param max_iter)");
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("scf_iterations", last.iterations, "count");
    s.metric("energy_ha", last.energy_ha, "Ha");
    s.check_oracle("energy", last.energy_ha, reference_ha, energy_tol, 0.0, "Ha",
                   "CP2K Quickstep, same basis, potential and cutoff; the grids of the "
                   "two programs differ (docs/tutorial/methods/gpw-rks.md)");
}

template <std::size_t N>
void check_forces(Session& s, const cpu::Frame& frame, const double (&reference)[N][3], double tolerance)
{
    if (frame.nlocal() != static_cast<int>(N))
        throw std::runtime_error("GPW force reference must cover every atom");
    double error = 0;
    for (std::size_t i = 0; i < N; ++i)
    {
        const double f[3] = {frame.span(kAtom_fx)[i], frame.span(kAtom_fy)[i], frame.span(kAtom_fz)[i]};
        for (int d = 0; d < 3; ++d)
        {
            if (!std::isfinite(f[d]))
                throw std::runtime_error("GPW returned a nonfinite force component");
            error = std::max(error, std::abs(f[d] * units::kEvPerAngstromInHartreePerBohr - reference[i][d]));
        }
    }
    s.check_oracle("largest_force_error", error, 0.0, tolerance, 0.0, "Ha/Bohr",
                   "CP2K Quickstep ENERGY_FORCE with the same geometry, basis, potential and cutoff");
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
    check_forces(s, frame, reference, 1e-3);
}

// CP2K 2026.2 Quickstep ENERGY_FORCE, singlet, XYZ periodic, ADDED_MOS -1,
// GGA_X_PBE + GGA_C_PBE, analytic CORE_PPL, atomic guess, EPS_SCF 1e-7.
// One H3O+ and seven waters, one explicit Gamma point.
// atv_perf run --case gpw.charged-cpu --threads 16
// Larger cells: a fresh build and calc_forces in turn with cp2k.psmp at EPS_SCF 1e-9, process start
// included for both. AMD EPYC 9655, one rank, 16 threads each, best after one warm-up run.
// H3O+ and 31 waters (2x4x4 sites, 3.1 Å spacing, 97 atoms, 741 states): 61.452 s and 85.049 s, 3 runs.
// A +2 Si vacancy (5.43 Å diamond cells), Broyden mixing in Quickstep (0.2, history 6), 5 runs:
// 2x2x2 (63 atoms, 819 states) 21.326 s and 25.723 s, 1x2x2 (31 atoms, 403 states) 9.959 s and 12.102 s.
ATV_PERF_CASE(s, {"gpw.charged-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "PBE forces of periodic solvated hydronium",
                  {"forces"},
                  0.03,
                  1e-3})
{
    constexpr double spacing = 3.1;
    cpu::Frame frame(25);
    frame.box = cpu::Box::cubic(2 * spacing);
    int row = 0;
    for (int i = 0; i < 8; ++i)
    {
        const std::array<int, 3> site{i / 4, i / 2 % 2, i % 2};
        const auto place = [&](int z, double dx, double dy, double dz) {
            frame.span(kAtom_atomic_number)[row] = z;
            frame.span(kAtom_x)[row] = spacing * (0.5 + site[0]) + dx;
            frame.span(kAtom_y)[row] = spacing * (0.5 + site[1]) + dy;
            frame.span(kAtom_z)[row] = spacing * (0.5 + site[2]) + dz;
            ++row;
        };
        place(8, 0, 0, 0);
        place(1, 0.7586, 0, 0.5043);
        place(1, -0.7586, 0, 0.5043);
        if (i == 0)
            place(1, 0, 0.86, -0.49);
    }
    const auto solve = [&] {
        cpu::gpw::GpwDft method{{kind(molrs::Element::H, "GTH-PBE-q1"), kind(molrs::Element::O, "GTH-PBE-q6")},
                                280.0,
                                cpu::xc::XCType::PBE};
        method.set_charge(1);
        method.set_k_points(electronic::KPointList{{{0.0, 0.0, 0.0}}, {1.0}});
        method.set_grid(4, 60);
        method.set_local_pp_on_grid(false);
        method.set_eps_default(1e-12);
        method.set_convergence(1e-7, 1e-7);
        method.set_max_iter(60);
        method.build(frame);
        return method.calc_forces(frame);
    };
    run_case(s, frame, -138.1283125361931, solve, 1e-5);
    constexpr double reference[][3] = {{2.35425669926955e-12, 1.24910750669187e-02, -1.00620531050907e-01},
                                       {5.62998194337219e-02, -6.23373222334155e-03, 5.71503321863509e-02},
                                       {-5.62998194337270e-02, -6.23373222333794e-03, 5.71503321863708e-02},
                                       {5.08219221070551e-14, 1.26250902488874e-02, -2.85393190955519e-03},
                                       {1.77410295995828e-12, 3.14305156563922e-03, -9.05571203516629e-02},
                                       {4.13122046963681e-02, -2.88988733126266e-03, 3.91626080723766e-02},
                                       {-4.13122046963681e-02, -2.88988733126303e-03, 3.91626080723947e-02},
                                       {1.83482402523343e-12, -1.41599548042836e-02, -9.86594810872141e-02},
                                       {3.85220332430842e-02, 2.05917318670823e-03, 5.06387479118472e-02},
                                       {-3.85220332430858e-02, 2.05917318670686e-03, 5.06387479118661e-02},
                                       {1.70188252179800e-12, -2.13912843664762e-03, -9.41144319882907e-02},
                                       {3.70685423705823e-02, 1.59917965049521e-03, 4.48681074291222e-02},
                                       {-3.70685423705825e-02, 1.59917965049436e-03, 4.48681074291410e-02},
                                       {1.77812881722590e-12, 7.49390400151116e-04, -1.02768126619838e-01},
                                       {2.42618777157491e-02, -1.06939078792289e-03, 5.43256993513991e-02},
                                       {-2.42618777157542e-02, -1.06939078792349e-03, 5.43256993514145e-02},
                                       {1.69693471433559e-12, 6.47598809498533e-04, -9.66638794923846e-02},
                                       {3.16138995332633e-02, -7.42794318477565e-04, 4.59272774258986e-02},
                                       {-3.16138995332678e-02, -7.42794318477410e-04, 4.59272774259156e-02},
                                       {1.70409770092581e-12, -9.17427975767294e-04, -9.83020024502288e-02},
                                       {3.05492818893800e-02, 6.69701424286838e-04, 5.03518792578284e-02},
                                       {-3.05492818893847e-02, 6.69701424285799e-04, 5.03518792578419e-02},
                                       {1.65630591366279e-12, -5.97434168495119e-04, -9.64339298078212e-02},
                                       {3.28987575469506e-02, 5.97891929862136e-04, 4.69217739495659e-02},
                                       {-3.28987575469553e-02, 5.97891929862025e-04, 4.69217739495847e-02}};
    check_forces(s, frame, reference, 1e-5);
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
