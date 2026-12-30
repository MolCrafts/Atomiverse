#include "../core/perf.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/scf/ghf.h"
#include "atomiverse/cpu/scf/post_hf.h"

#include <cmath>
#include <numbers>
#include <stdexcept>

namespace
{
using namespace ATV;
using namespace atv_perf;

// Neutral equilateral H3 triangles in parallel planes. Fresh real GHF
// with a 120 degree spin seed, then all-electron spinor MP2, STO-3G.
ATV_PERF_CASE(
    s, {"scf.gmp2-cpu", Backend::cpu, Scope::warm_e2e, "Real GHF and canonical GMP2 on stacked hydrogen triangles", {}})
{
    const int count = s.size(8);
    if (count < 1)
        throw UsageError("--size must be positive");
    cpu::Frame prototype(3 * count);
    prototype.box = cpu::Box::cubic(20. + 5. * count);
    for (int i = 0; i < prototype.nlocal(); ++i)
    {
        prototype.span(kAtom_atomic_number)[i] = 1;
        prototype.span(kAtom_mass)[i] = 1.008;
        prototype.span(kAtom_x)[i] = i % 3 == 2 ? 0.7 : 1.4 * (i % 3);
        prototype.span(kAtom_y)[i] = i % 3 == 2 ? 0.7 * std::numbers::sqrt3 : 0.;
        const int layer = i / 3;
        prototype.span(kAtom_z)[i] = 5. * layer;
    }
    cpu::scf::MP2Result result;
    double reference = 0.;
    double published = 0.;
    auto call = [&] {
        auto frame = prototype;
        cpu::scf::GHF mf(cpu::scf::BasisSet::STO3G, frame.nlocal());
        mf.set_convergence(1e-10, 1e-8);
        mf.set_max_iter(500);
        mf.set_guess_spin_rotation(2. * std::numbers::pi / 3.);
        mf.set_damping(0.7);
        mf.set_diis(6, 5);
        result = cpu::scf::MP2{mf}.calc_energy(frame);
        reference = mf.energy();
        published = frame.meta.get(kEnergy) * units::kEvInHartree;
        if (!mf.converged() || !std::isfinite(result.e_tot) || !(result.e_corr < 0.))
            throw std::runtime_error("Invalid GHF or GMP2 energy");
    };
    s.warmup(call);
    s.measure(1, "call", call);
    s.metric("nao", prototype.nlocal(), "count");
    s.metric("energy", result.e_tot, "Ha");
    s.metric("correlation", result.e_corr, "Ha");
    s.check_invariant("frame_energy", std::abs(published - result.e_tot), 1e-10, "Ha", "Frame energy conversion");
    s.check_invariant("reference_energy", std::abs(reference + result.e_corr - result.e_tot), 1e-12, "Ha",
                      "GHF plus correlation");
}
} // namespace
