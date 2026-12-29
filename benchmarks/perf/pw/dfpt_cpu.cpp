/// Complete restricted Gamma response of conventional diamond Si.
#include "atomiverse/cpu/planewave/dfpt_phonon.h"
#include "si_supercell.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(
    s, {"pw.dfpt-cpu", Backend::cpu, Scope::warm_e2e, "Si Gamma phonons with signed MP occupations", {"mp2", "mp3"}})
{
    const auto copies = pw_si::size_of(s);
    const auto frame = pw_si::make_si_supercell(copies);
    const int grid = 24 * copies;
    const int order = s.variant() == "mp2" ? 2 : 3;
    const auto si = std::make_shared<cpu::pw::UpfPseudopotential>(source_path("tests/data/pw/Si_lda_nc.upf"));
    double optical = 0;
    double asymmetry = 0;
    auto sample = [&] {
        cpu::pw::PW method{{si}, 10, cpu::xc::XCType::LSDA};
        method.set_grid({grid, grid, grid});
        method.set_k_points({{1, 1, 1}, true, false});
        method.set_smearing(electronic::Smearing::methfessel_paxton, .15, order);
        method.set_extra_bands(6 * frame.nlocal());
        method.set_convergence(1e-10);
        method.set_max_iter(200);
        cpu::pw::DfptPhonon phonon;
        phonon.set_mixing(.7);
        const auto result = phonon.compute(method, frame);
        optical = result.frequencies.back();
        asymmetry = result.max_asymmetry;
        if (!result.scf_converged || !result.response_converged || !std::isfinite(optical))
            throw std::runtime_error("Unconverged Si phonon calculation");
    };
    s.warmup(sample);
    s.measure(1, "call", sample);
    s.check_invariant("reciprocity", asymmetry, 1e-3, "eV/A^2",
                      "Mixed energy derivatives commute before symmetrization");
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("highest_frequency", optical, "cm^-1");
}
} // namespace
