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

// Neutral equilateral H3 triangles around a ring. Fresh real GHF
// with a 120 degree spin seed, then all-electron spinor MP2, STO-3G.
// atv_perf run --case scf.gmp2-cpu --size 48 --threads 1 --warmup 0 --repeats 1
// Best of five alternating calls after warm-up on AMD EPYC 9655, one thread each,
// 144 H, energy 1e-10 Ha, residual 1e-8, one-minute load 35–151.
// Native 27.9397 s, Python MP2(ghf).calc_energy 27.4016 s,
// PySCF 2.15.1 GHF + GMP2.kernel(with_t2=False) 71.7594 s.
ATV_PERF_CASE(
    s,
    {"scf.gmp2-cpu", Backend::cpu, Scope::warm_e2e, "Real GHF and canonical GMP2 on a ring of hydrogen triangles", {}})
{
    const int count = s.size(48);
    if (count < 3)
        throw UsageError("--size needs at least three triangles");
    // Adjacent base midpoints are 8 Å apart. The radial bases have length 1.4 Å.
    const double radius = 4. / std::sin(std::numbers::pi / count);
    cpu::Frame prototype(3 * count);
    prototype.box = cpu::Box::cubic(20. + 2. * radius);
    for (int k = 0; k < count; ++k)
    {
        const double angle = 2. * std::numbers::pi * k / count;
        for (int site = 0; site < 3; ++site)
        {
            const int i = 3 * k + site;
            const double r = radius + (site == 2 ? 0. : 1.4 * site - 0.7);
            prototype.span(kAtom_atomic_number)[i] = 1;
            prototype.span(kAtom_mass)[i] = 1.008;
            prototype.span(kAtom_x)[i] = r * std::cos(angle);
            prototype.span(kAtom_y)[i] = r * std::sin(angle);
            prototype.span(kAtom_z)[i] = site == 2 ? 0.7 * std::numbers::sqrt3 : 0.;
        }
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
    if (count == 48)
    {
        s.check_oracle("total_energy", result.e_tot, -67.21177985495306, 1e-8, 0., "Ha",
                       "PySCF 2.15.1 real GHF and GMP2 on 48 H3 triangles");
    }
    s.metric("nao", prototype.nlocal(), "count");
    s.metric("energy", result.e_tot, "Ha");
    s.metric("correlation", result.e_corr, "Ha");
    s.check_invariant("frame_energy", std::abs(published - result.e_tot), 1e-10, "Ha", "Frame energy conversion");
    s.check_invariant("reference_energy", std::abs(reference + result.e_corr - result.e_tot), 1e-12, "Ha",
                      "GHF plus correlation");
}
} // namespace
