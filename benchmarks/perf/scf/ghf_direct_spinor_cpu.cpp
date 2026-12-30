#include "../core/perf.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/scf/complex_ghf.h"

#include <cmath>
#include <stdexcept>

namespace
{
using namespace ATV;
using namespace atv_perf;

// Neutral HCl on a 3.8 Å lattice, alternating 1.275 Å bonds along z.
// Fresh contracted X2C-1e, Cartesian 6-31G*, core guess, direct 1e-13,
// CDIIS(8), energy 1e-11 Ha and occupied–virtual norm 1e-8 Ha.
// atv_perf run --case scf.ghf-direct-spinor-cpu --size 8 --threads 1 --warmup 0 --repeats 1
// Five alternating solves after warm-up, AMD EPYC 9655, one thread each.
// Best of five for 8 HCl (168 AOs) was 49.9629 s here and 68.2396 s for PySCF 2.15.1.
ATV_PERF_CASE(s, {"scf.ghf-direct-spinor-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Direct complex GHF with contracted X2C-1e on HCl clusters",
                  {}})
{
    const int count = s.size(8);
    if (count < 1)
        throw UsageError("--size must be positive");
    int side = 1;
    while (static_cast<BigInt>(side) * side * side < count)
        ++side;
    cpu::Frame prototype(2 * count);
    prototype.box = cpu::Box::cubic(20. + 3.8 * side);
    for (int m = 0; m < count; ++m)
    {
        const int x = m % side;
        const int y = (m / side) % side;
        const int z = m / (side * side);
        for (int h = 0; h < 2; ++h)
        {
            const int i = 2 * m + h;
            prototype.span(kAtom_atomic_number)[i] = h ? 1 : 17;
            prototype.span(kAtom_mass)[i] = h ? 1.008 : 35.45;
            prototype.span(kAtom_x)[i] = 3.8 * x;
            prototype.span(kAtom_y)[i] = 3.8 * y;
            prototype.span(kAtom_z)[i] = 3.8 * z + h * ((x + y + z) % 2 ? -1.275 : 1.275);
        }
    }
    electronic::EnergyResult result;
    double published = 0.;
    auto call = [&] {
        auto frame = prototype;
        cpu::scf::ComplexGHF method(cpu::scf::BasisSet::Pople631Gs, 0, 1e-11, 100, true, 1e-8);
        result = method.calc_energy(frame);
        published = frame.meta.get(kEnergy) * units::kEvInHartree;
        if (!result.converged || !std::isfinite(result.energy_ha))
            throw std::runtime_error("Invalid complex GHF energy");
    };
    s.warmup(call);
    s.measure(1, "call", call);
    s.metric("nao", 21 * count, "count");
    s.metric("energy", result.energy_ha, "Ha");
    s.metric("scf_iterations", result.iterations, "count");
    s.check_invariant("frame_energy", std::abs(published - result.energy_ha), 1e-10, "Ha",
                      "Frame conversion to Hartree");
    if (count == 8)
    {
        s.check_oracle("energy", result.energy_ha, -3692.0399427888883, 1e-8, 0., "Ha",
                       "PySCF 2.15.1 direct GHF with contracted X2C-1e on the eight-HCl lattice");
    }
    else if (count == 1)
    {
        s.check_oracle("energy", result.energy_ha, -461.51187816282436, 1e-8, 0., "Ha",
                       "PySCF 2.15.1 contracted X2C-1e HCl");
    }
}
} // namespace
