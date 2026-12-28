/// Public PW silicon path and mesh, including the SCF in each call.
#include "atomiverse/cpu/planewave/bands_dos.h"
#include "atomiverse/cpu/planewave/rounded_units.h"
#include "si_supercell.h"

namespace {
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"pw.si2-bands-dos-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Diamond Si spin FD bands and DOS, including SCF",
                  {"bands", "dos"}}) {
    cpu::Frame frame(2);
    Mat3 cell;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            cell(i, j) = i == j ? 0 : pw_si::kA / 2;
    frame.box.set_cell(cell);
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_atomic_number)[i] = 14;
        frame.span(kAtom_mass)[i] = 28.0855;
        frame.span(kAtom_x)[i] = frame.span(kAtom_y)[i] =
            frame.span(kAtom_z)[i] = i * pw_si::kA / 4;
    }
    cpu::pw::PW method{{std::make_shared<cpu::pw::UpfPseudopotential>(
                           source_path("tests/data/pw/Si_lda_nc.upf"))},
                       15,
                       2,
                       cpu::xc::XCType::LSDA};
    method.spin_polarized = true;
    method.smearing = electronic::Smearing::fermi_dirac;
    method.degauss = 0.02;
    method.extra_bands = 4;
    method.tol = 1e-8;
    method.mix_beta = 0.5;
    method.fft_grid = {32, 32, 32};
    cpu::pw::Bands bands;
    bands.set_diamond_path(4);
    cpu::pw::Dos dos;
    dos.n_bins = 801;
    dos.sigma_ry = 0.05;
    dos.e_min_ry = -15 / cpu::pw::rounded_units::rydberg_to_ev;
    dos.e_max_ry = 25 / cpu::pw::rounded_units::rydberg_to_ev;
    const bool path = s.variant() == "bands";
    double gap = 0;
    auto sample = [&] {
        auto record = [&](const auto& result) {
            if (!result.scf_converged || !std::isfinite(result.gap_ry))
                throw std::runtime_error("PW spectrum did not converge");
            gap = result.gap_ry;
        };
        if (path)
            record(bands.compute(method, frame));
        else
            record(dos.compute(method, frame));
    };
    s.warmup(sample);
    s.measure(1, "call", sample);
    s.check_oracle(
        "gap_ry", gap, path ? 0.042614539101619386 : 0.04261454107120377,
        2 * 3.414472555499798e-7, 0, "Ry",
        "QE 7.6 spin-fd/1d-12, regressions/pw/bands-dos/qe-pins.json");
}
} // namespace
