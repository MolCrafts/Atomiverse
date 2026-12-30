/// @file benchmarks/perf/pw/pw_cpu.cpp
/// @brief pw.si-supercell-cpu: complete CPU plane-wave LSDA SCF calls on
///        diamond-Si supercells (si_supercell.h), checked against the
///        PseudoDojo E_min band.
#include "atomiverse/core/unit_constants.h"
#include "pz81.h"
#include "si_supercell.h"

namespace
{
using namespace ATV;
using namespace atv_perf;
using namespace atv_perf::pw_si;

ATV_PERF_CASE(s, {"pw.si-supercell-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "CPU plane-wave LSDA SCF call, diamond-Si supercell",
                  {"lsda"},
                  0.03,
                  1e-3})
{
    const auto o = settings(s);
    run_case<cpu::pw::PW>(s, o, make_si_supercell(size_of(s)), [] {});
}

ATV_PERF_CASE(s, {"pw.pz81-derivatives-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "PZ81 Gamma forces and stress including setup",
                  {"al2", "h3"},
                  0.03,
                  1e-3})
{
    pz81_derivatives<cpu::pw::PW>(s);
}

// atv_perf run --case pw.si-offsets-cpu --variant 101 --size 4 --threads 1 --warmup 0 --repeats 1
// Alternate with pw.x 7.6 -in skew.in on 32 Si (68 bands, 36x36x144 FFT), tol 1e-10, one thread each.
// AMD EPYC 9655, best of five after warm-up: 49.0683 s here and 57.2935 s for pw.x.
ATV_PERF_CASE(s, {"pw.si-offsets-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "PBE energy, forces and stress on skew silicon with a folded 2x3x1 mesh",
                  {"101", "energy-223"},
                  0.03,
                  1e-3})
{
    // Only z is replicated. Allow up to the same atom count as a 4x4x4 cube.
    const int layers = s.size(1);
    if (layers < 1 || layers > 64)
        throw UsageError("--size must be in [1, 64]");
    auto frame = make_si_supercell(1, false, layers);
    const bool skew = s.variant() == "101";
    if (skew)
    {
        // Shear both the cell and the diamond sites, then break site symmetry.
        auto cell = frame.box.cell();
        cell(0, 1) = .04 * kA;
        frame.box.set_cell(cell);
        for (int i = 0; i < frame.nlocal(); ++i)
            frame.span(kAtom_x)[i] += .04 * frame.span(kAtom_y)[i];
        frame.span(kAtom_x)[0] += .04; // Å
    }
    const electronic::MonkhorstPack mesh{skew ? std::array{2, 3, 1} : std::array{2, 2, 3}, false, true,
                                         std::array{1, 0, 1}};
    const auto path = source_path("tests/data/pw/Si_no_f.upf");
    cpu::pw::PWResult last;
    std::array<double, 6> stress{};
    auto sample = [&] {
        cpu::pw::PW method{{std::make_shared<cpu::pw::UpfPseudopotential>(path)}, 26, cpu::xc::XCType::PBE, {}, true};
        method.set_grid({36, 36, 36 * layers});
        method.set_k_points(mesh);
        method.set_smearing(electronic::Smearing::fermi_dirac, .02);
        method.set_extra_bands(4);
        method.set_mixing(.5);
        method.set_convergence(skew ? 1e-10 : 1e-8);
        method.set_max_iter(200);
        require(method.calc_energy(frame), "pw.si-offsets");
        if (skew)
        {
            method.calc_forces(frame);
            stress = method.calc_stress(frame);
        }
        last = method.last_result();
    };
    s.warmup(sample);
    s.measure(1, "call", sample);
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("iterations", last.iterations, "count");
    s.metric("energy", last.energy_ha, "Ha");
    s.check_invariant("k_points", last.n_kpts - (skew ? 3 : 6), 0, "count", "Each point has a distinct inverse");
    s.check_invariant("population", last.n_elec_occ - 4 * frame.nlocal(), 1e-8, "electrons", "Silicon valence");
    if (skew)
    {
        const double fx = frame.span(kAtom_fx)[0] * units::kEvPerAngstromInHartreePerBohr;
        s.metric("force_x", fx, "Ha/Bohr");
        s.metric("stress_xy", stress[3], "eV/Å³");
        // QE 7.6 XML etot, forces and stress. K_POINTS automatic 2 3 1 1 0 1,
        // nosym, noinv=false, tprnfor, tstress, conv_thr=1e-10 Ry.
        if (layers >= 3 && layers <= 5)
        {
            constexpr double energy[] = {-94.5248885119398, -126.0274694736202, -157.533952393056};
            constexpr double force[] = {-0.010200073008, -0.010196033994, -0.01019263850867495};
            constexpr double shear[] = {-0.026277544844, -0.026006634065, -0.02583292914795685};
            s.check_oracle("energy", last.energy_ha, energy[layers - 3], 1e-5, 0, "Ha", "QE 7.6");
            s.check_oracle("force_x", fx, force[layers - 3], 1e-4, 0, "Ha/Bohr", "QE 7.6");
            s.check_oracle("stress_xy", stress[3], shear[layers - 3], 2e-3, 0, "eV/Å³", "QE 7.6");
        }
    }
    else if (layers == 3)
    {
        s.check_oracle("energy", last.energy_ha, -94.55415859934213, 1e-5, 0, "Ha",
                       "QE 7.6, nosym, noinv=false, conv_thr=1e-10 Ry");
    }
}

} // namespace
