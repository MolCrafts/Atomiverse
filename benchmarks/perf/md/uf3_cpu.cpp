// atv_perf run --case component.pair.uf3-cpu --threads 1 --artifacts snapshots
// Compare run 0 pre yes post no, pair_style uf3 3, on the exported metal-unit
// tables and coordinates with a 0.3 angstrom skin. Include neighbour rebuilds.
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

#include "../core/timer.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/sw.h"
#include "atomiverse/cpu/potentials/uf3.h"
#include "lj_liquid.h"
#include "snapshot.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// Dense quasi-interpolant of the silicon two- and three-body laws sampled
// at Greville abscissae. Hold the repulsive core below 1 angstrom and
// zero the last three coefficients on each axis. This is a timing model.
std::string silicon_tables(const cpu::SWPotential& si)
{
    std::ostringstream out;
    out << std::setprecision(17);
    auto knots = [&](int radius) {
        out << "0 0 0 ";
        for (int q = 0; q <= 4 * radius; ++q)
            out << .25 * q << ' ';
        out << radius << ' ' << radius << ' ' << radius << '\n';
    };
    auto distance = [](int i) { return std::max(1., .25 * (i - 1)); };
    out << "#UF3 POT UNITS: metal\n2B Si Si 0 3 uk\n6 31\n";
    knots(6);
    out << "27\n";
    for (int i = 0; i < 24; ++i)
        out << .5 * si.phi2(distance(i)) << ' ';
    out << "0 0 0\n#\n#UF3 POT UNITS: metal\n3B Si Si Si 0 3 uk\n8 4 4 39 23 23\n";
    knots(8);
    knots(4);
    knots(4);
    out << "19 19 35\n";
    for (int i = 0; i < 19; ++i)
    {
        for (int j = 0; j < 19; ++j)
        {
            const double a = distance(i);
            const double b = distance(j);
            const double scale = si.lambda_eps() * (si.g(a) * si.g(b));
            for (int k = 0; k < 32; ++k)
            {
                const double c = distance(k);
                const double deviation = (a * a + b * b - c * c) / (2 * a * b) - si.cos_theta0();
                out << (i < 16 && j < 16 ? scale * deviation * deviation : 0) << ' ';
            }
            out << "0 0 0\n";
        }
    }
    out << "#\n";
    return out.str();
}

ATV_PERF_CASE(
    s,
    {"component.pair.uf3-cpu", Backend::cpu, Scope::warm_e2e, "UF3 pairs and triples on liquid silicon", {"periodic"}})
{
    const int side = s.size(37);
    if (side < 5 || side > 1290)
        throw UsageError("choose a lattice side in [5,1290]");
    auto frame = liquid::make_liquid(side, .055, false);
    const int n = frame.nlocal();
    const double scale = std::sqrt(5000 * liquid::kMass / (2 * liquid::kTemperature * 28.0855));
    for (int i = 0; i < n; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 14;
        frame.span(kAtom_mass)[i] = 28.0855;
        for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
            frame.span(key)[i] *= scale;
    }
    cpu::SWPotential si{molrs::Element::Si, "stillinger-weber"};
    cpu::md::MD melt;
    melt.set_units("metal");
    melt.set_neighbor(cpu::NeighborList<>{si.cutoff(), .3});
    melt.set_integrator(cpu::md::VelocityVerlet{.002});
    melt.set_evaluator(cpu::StillingerWeber{si});
    melt.build();
    atv_perf::advance(melt, frame, 150);

    const auto text = silicon_tables(si);
    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(cpu::NeighborList<>{6., .3});
    eval.set_evaluator(cpu::UF3{text, {{14, "Si"}}});
    eval.build();
    Timer timer(s, eval, frame, 1);
    timer.warmup();
    timer.measure();
    s.artifact("snapshot.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    s.artifact("si.uf3", [&](std::ostream& out) { out << text; });
    const double energy = frame.meta.get(kEnergy);
    s.metric("atoms", n, "atoms");
    s.metric("potential", energy, "eV");
    s.check_invariant("pair energy", energy - frame.meta.get(kEnergyPair), 0, "eV", "Only pair forces are active");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "eV/angstrom", "Zero net force per atom");
    }
}
} // namespace
