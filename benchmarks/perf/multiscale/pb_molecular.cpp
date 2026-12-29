/// @brief Fixed-grid molecular reaction energy of a liquid-density water cluster.
/// atv_perf run --case multiscale.pb-molecular-cpu --threads 1 --warmup 0 --repeats 1
/// 46,875 sites, 127³, grounded, 150 mM, relative L1 <= 1e-12 for both solves.
/// AMD EPYC 9655, one busy thread, best of five alternating samples after warm-up.
/// Native 1.19550 s, Python calc_energy 1.23438 s, AmberTools 26.0 Sander 12.79737 s
/// (imin=5, phiout=0, wet and dry wall intervals from grid setup to the FDPB summary).
#include "atomiverse/cpu/potentials/pb_molecular.h"
#include "../core/perf.h"
#include "atomiverse/cpu/units/frame.h"
#include <cmath>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"multiscale.pb-molecular-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Linear PB reaction of 15625 waters, 127 cubed grid, 150 mM",
                  {"water"}})
{
    constexpr int count = 3 * 25 * 25 * 25;
    constexpr double eps0 = 8.8542e-12 * 1.6606e-27 * 1e24 / (1.6022e-19 * 1.6022e-19 * 1e30);
    constexpr double kb = 1.3807e-23 / 1.6606e-27 * 1e-4;
    const double kappa = std::sqrt(2 * 6.0220e-7 * 150 / (78.5 * eps0 * kb * 300));
    cpu::Frame frame(count);
    units::annotate(frame, "real");
    int i = 0;
    for (int z = -12; z <= 12; ++z)
    {
        for (int y = -12; y <= 12; ++y)
        {
            for (int x = -12; x <= 12; ++x)
            {
                for (double dx : {0., .757, -.757})
                {
                    frame.span(kAtom_type)[i] = dx == 0 ? 0 : 1;
                    frame.span(kAtom_charge)[i] = dx == 0 ? -.834 : .417;
                    frame.span(kAtom_x)[i] = 3.1 * x + dx + .013;
                    frame.span(kAtom_y)[i] = 3.1 * y + .017;
                    frame.span(kAtom_z)[i] = 3.1 * z + (dx == 0 ? 0 : (x + y) % 4 != 0 ? .586 : -.586) + .029;
                    ++i;
                }
            }
        }
    }
    double energy = 0;
    double residual = 0;
    auto run = [&] {
        cpu::PbMolecular pb({1.5, 1.2}, {127, 127, 127}, {-64, -64, -64}, 1, 2, 78.5, 1.4, 2, kappa);
        pb.calc_energy(frame);
        energy = frame.meta.get(kEnergy);
        residual = std::max(residual, pb.residual());
    };
    s.warmup(run);
    s.measure(1, "evaluation", run);
    s.metric("atoms", count, "count");
    s.metric("energy", energy, "kcal/mol");
    const double scale = units::from_style("real").coulomb_constant() / (18.2223 * 18.2223);
    s.check_oracle("polar_energy", energy, -7211.219965192373 * scale, 0., 1e-8, "kcal/mol",
                   "AmberTools 26.0 Sander, solvopt=2 bcopt=1 sasopt=1 smoothopt=0 space=1 fillratio=1.5. "
                   "Half charge contraction of wet minus homogeneous phiform=1 grids, in run units.");
    s.check_invariant("relative_residual", residual, 1e-12, "1", "Both fine-grid solves meet tolerance");
}
} // namespace
