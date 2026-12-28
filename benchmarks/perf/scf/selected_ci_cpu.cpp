#include "../harness/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/selected_ci.h"

namespace {
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"scf.selected-ci-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "RHF and variational selected CI on asymmetric H8/STO-3G",
                  {"cold", "warm"},
                  0.03,
                  1e-4}) {
    constexpr double xyz[][3] = {{0, 0, 0},           {0, 0, 0.74},
                                 {0.3, 0.1, 2},       {0.4, 0.2, 2.81},
                                 {0.12, 0.34, 4.21},  {0.24, 0.3, 4.98},
                                 {0.53, -0.16, 6.03}, {0.7, -0.2, 6.86}};
    cpu::Frame frame(8);
    frame.box = cpu::Box::cubic(40.);
    for (int i = 0; i < 8; ++i) {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_mass)[i] = 1.008;
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    cpu::scf::RHF hf{cpu::scf::BasisSet::STO3G, 0, 1e-12};
    cpu::scf::SelectedCIResult last{};
    auto run = [&] {
        if (s.variant() == "cold") {
            cpu::scf::RHF fresh{cpu::scf::BasisSet::STO3G, 0, 1e-12};
            last = cpu::scf::SelectedCI{fresh}.calc_energy(frame);
        } else {
            hf.reset_history();
            last = cpu::scf::SelectedCI{hf}.calc_energy(frame);
        }
    };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("macrocycles", last.macrocycles, "count");
    s.metric("ci_workspace", last.workspace_bytes, "bytes");
    s.metric("matvecs", last.matvecs, "count");
    s.metric("alpha_strings", last.alpha().size(), "count");
    s.metric("beta_strings", last.beta().size(), "count");
    s.check_oracle("selected_total", last.e_tot, -4.471907995362623, 1e-8, 0.,
                   "Ha",
                   "PySCF 2.15.1 selected_ci, H8, select=0.001, prune=0.0001");
}
} // namespace
