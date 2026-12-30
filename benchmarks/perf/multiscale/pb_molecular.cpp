/// @brief Evaluate molecular PB for the resolved fragment of PDB 2IAH chain A.
/// atv_perf run --case multiscale.pb-molecular-cpu --threads 1 --warmup 0 --repeats 1
/// 752 residues, 11,641 atoms, 159 x 111 x 95, grounded, 1 Å, 150 mM, relative L1 <= 1e-12.
/// AMD EPYC 9655, one thread, best of five alternating samples after warm-up.
/// Native Evaluate 1.04347 s, Python Evaluate 0.98589 s, AmberTools 26.0 Sander 11.30754 s
/// (imin=5, phiout=0, wet and dry wall intervals from grid setup to the FDPB summary).
#include "atomiverse/cpu/potentials/pb_molecular.h"
#include "../core/perf.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include <cmath>
#include <xtensor/containers/xarray.hpp>
#include <xtensor/io/xnpy.hpp>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"multiscale.pb-molecular-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Evaluate linear PB reaction of 2IAH chain A, 1 Å, 150 mM",
                  {"protein"}})
{
    // PDB 2IAH chain A (44–815), ff14SB, mbondi2. Columns are x,y,z (Å), q (e), radius (Å).
    const auto data = xt::load_npy<double>(source_path("tests/data/reference/pb_2iah.npy"));
    constexpr int count = 11641;
    if (data.dimension() != 2 || data.shape()[0] != count || data.shape()[1] != 5)
        throw std::runtime_error("Expected the five-column 2IAH fragment");
    constexpr double eps0 = 8.8542e-12 * 1.6606e-27 * 1e24 / (1.6022e-19 * 1.6022e-19 * 1e30);
    constexpr double kb = 1.3807e-23 / 1.6606e-27 * 1e-4;
    const double kappa = std::sqrt(2 * 6.0220e-7 * 150 / (78.5 * eps0 * kb * 300));
    std::vector<double> radii;
    std::vector<int> types(count);
    for (int i = 0; i < count; ++i)
    {
        const auto radius = data(i, 4);
        const auto it = std::ranges::find(radii, radius);
        types[i] = static_cast<int>(it - radii.begin());
        if (it == radii.end())
            radii.push_back(radius);
    }
    double energy = 0;
    double residual = 0;
    auto run = [&] {
        cpu::Frame frame(count);
        for (int i = 0; i < count; ++i)
        {
            frame.span(kAtom_tag)[i] = i + 1;
            frame.span(kAtom_type)[i] = types[i];
            frame.span(kAtom_x)[i] = data(i, 0);
            frame.span(kAtom_y)[i] = data(i, 1);
            frame.span(kAtom_z)[i] = data(i, 2);
            frame.span(kAtom_charge)[i] = data(i, 3);
        }
        cpu::PbMolecular pb(radii, {159, 111, 95}, {-86, -57, -51}, 1, 2, 78.5, 1.4, 2, kappa);
        cpu::Evaluate driver;
        driver.set_units("real");
        driver.set_evaluator_ref(pb);
        driver.run(frame);
        energy = frame.meta.get(kEnergy);
        residual = std::max(residual, pb.residual());
    };
    s.warmup(run);
    s.measure(1, "evaluation", run);
    s.metric("atoms", count, "count");
    s.metric("energy", energy, "kcal/mol");
    const double scale = units::from_style("real").coulomb_constant() / (18.2223 * 18.2223);
    s.check_oracle("polar_energy", energy, -1948.8445453986787 * scale, 0., 1e-8, "kcal/mol",
                   "AmberTools 26.0 Sander, solvopt=2 bcopt=1 sasopt=1 smoothopt=0 space=1 fillratio=1.5. "
                   "Half charge contraction of wet minus homogeneous phiform=1 grids, in run units.");
    s.check_invariant("relative_residual", residual, 1e-12, "1", "Both fine-grid solves meet tolerance");
}
} // namespace
