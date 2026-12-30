/// @brief Two-body XDM energy on a converged isolated PBE water cluster.
/// 12 waters, AMD EPYC 9655, one thread, best of five alternating samples.
/// atv_perf run --case gpw.xdm-cpu --threads 1 --repeats 1 --warmup 1 took 3.90402 s.
/// postg 1c227da0 BJ 0.4283 2.4690 twelve.wfx pbe took 37.8464 s on the same orbitals.
#include "../core/perf.h"
#include "atomiverse/cpu/gpw/internal/xdm_moments.h"
#include "atomiverse/cpu/scf/basis_data/xdm_neutral.h"
#include <cmath>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"gpw.xdm-cpu", Backend::cpu, Scope::kernel, "GPW orbital XDM on inequivalent waters", {"pbe"}})
{
    constexpr int waters = 12;
    constexpr double edge = 12.5;
    cpu::Frame frame(3 * waters);
    frame.box = cpu::Box::orthorhombic(edge, edge, edge);
    constexpr double sites[6][3] = {{5, 7, 7},          {5.9572, 7, 7},     {4.760, 7.927, 7},
                                    {7.85, 7.16, 7.12}, {8.33, 7.98, 7.20}, {8.37, 6.42, 6.87}};
    const int side = static_cast<int>(std::ceil(std::cbrt(waters)));
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        frame.span(kAtom_atomic_number)[i] = i % 3 == 0 ? 8 : 1;
        int index = i / 3;
        int k = 0;
        for (const auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            const double offset = sites[i % 6][k] - sites[i % 6 < 3 ? 0 : 3][k];
            frame.span(key)[i] =
                edge * .5 + 3.05 * (index % side - .5 * (side - 1)) + .045 * std::sin((i / 3 + 1) * (k + 1)) + offset;
            index /= side;
            ++k;
        }
    }
    std::vector<cpu::gpw::Kind> kinds;
    for (auto z : {molrs::Element::H, molrs::Element::O})
    {
        kinds.emplace_back(z, cpu::gpw::GaussianBasis(z, "DZVP-MOLOPT-GTH"),
                           cpu::gpw::GthPotential(z, z == molrs::Element::H ? "GTH-PBE-q1" : "GTH-PBE-q6"));
    }
    cpu::gpw::GpwDft method{std::move(kinds), 110., cpu::xc::XCType::PBE};
    method.set_nonperiodic(true);
    method.set_grid(1);
    method.set_convergence(1e-10, 1e-9);
    method.build(frame);
    auto& result = method.calc_energy(frame);
    if (!result.converged)
        throw std::runtime_error("GPW reference did not converge");
    const auto& geometry = cpu::gpw::internal::GpwDftAccess::geometry(method);
    const auto refs = cpu::scf::internal::xdm_neutral();
    double energy = 0;
    const auto call = [&] {
        energy = cpu::gpw::internal::xdm_energy(geometry, result.C, method.n_occ(), *refs, result);
    };
    s.warmup(call);
    s.measure(1, "call", call);
    s.metric("atoms", frame.nlocal(), "count");
    s.check_oracle("dispersion", energy, -1.475962046416e-2, 1e-6, 0., "Ha",
                   "postg 1c227da0, BJ 0.4283 2.4690, same valence WFX, PBE");
}
} // namespace
