/// Standalone aminoalkoxy doublets. Three methylene groups reproduce the
/// OpenMOPAC aminoalkoxy geometry (version 23.2.5).
#pragma once
#include "atomiverse/cpu/semiempirical/am1.h"
#include "nddo_water.h"
#include <limits>
#include <memory>

namespace atv_perf::nddo_uhf
{
template <class Method>
void measure(Session& s)
{
    using namespace ATV;
    nddo_water::require_single_thread(s);
    const int groups = s.size(3);
    if (groups < 1 || groups > (std::numeric_limits<int>::max() - 10) / 6)
        throw UsageError("expected a positive methylene count within the AO index range");
    const bool peroxy = s.variant().starts_with("peroxy-");
    cpu::Frame frame(4 + 3 * groups + peroxy);
    int i = 0;
    auto atom = [&](int z, double mass, double x, double y, double height) {
        frame.span(kAtom_atomic_number)[i] = z;
        frame.span(kAtom_mass)[i] = mass;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_x)[i] = x;
        frame.span(kAtom_y)[i] = y;
        frame.span(kAtom_z)[i++] = height;
    };
    atom(7, 14.007, 0, 0, 0);
    atom(1, 1.008, -.83, .58, 0);
    atom(1, 1.008, 0, -.58, .83);
    for (int j = 1; j <= groups; ++j)
    {
        const double x = j * 1.252;
        atom(6, 12.011, x, j % 2 ? .885 : 0, 0);
        for (double z : {-.89, .89})
            atom(1, 1.008, x, j % 2 ? 1.515 : -.63, z);
    }
    atom(8, 15.999, groups * 1.252 + 1.17, groups % 2 ? .058 : .827, 0);
    if (peroxy)
        atom(8, 15.999, groups * 1.252 + 2.34, groups % 2 ? .885 : 0, 0);
    cpu::semiempirical::AM1 reference(0, 2);
    reference.set_convergence(1e-10, 1e-12);
    reference.set_max_iter(1000);
    const auto& twin = reference.calc_forces(frame);
    std::unique_ptr<Method> method;
    const bool cold = s.variant().ends_with("cold");
    auto call = [&] {
        if (cold || !method)
        {
            method = std::make_unique<Method>(0, 2);
            method->set_convergence(1e-10, 1e-12);
            method->set_max_iter(1000);
        }
        method->calc_forces(frame);
    };
    call();
    nddo_water::check_twin(s, method->last_result(), twin, "doublet, fresh CPU AM1 at the same geometry");
    s.warmup(call);
    s.measure(1, "call", call);
    const auto& result = method->last_result();
    nddo_water::check_publication(result, frame);
    s.metric("scf_iterations", result.iterations, "count");
    s.metric("orbitals", 10 + 6 * groups + 4 * peroxy, "count");
}
} // namespace atv_perf::nddo_uhf
