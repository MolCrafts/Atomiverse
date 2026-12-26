// Standalone H2/H3 GPW replay. See REFERENCE.md for CP2K records.
#include <array>
#include <cmath>
#include <cstdio>
#include <string_view>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/gpw/gpw_solver.h"
#include "atomiverse/cpu/gpw/internal/gpw_atom.h"
#include "atomiverse/molpy.hpp"

int main(int argc, char** argv) {
    using namespace ATV;
    using namespace ATV::cpu::gpw;
    using units::kBohrInAngstrom;
    using units::kHartreePerBohrInEvPerAngstrom;
    constexpr auto H = molrs::Element::H;
    const std::string_view name = argc == 2 ? argv[1] : "";
    if (name != "h2_gap" && name != "h2_fd" && name != "h2_mp1"
        && name != "h3_fd" && name != "h3_mp1")
        return 2;
    const bool gap = name == "h2_gap";
    const bool spin = name.starts_with("h3");
    const int n = spin ? 3 : 2;
    const double xyz[][3] = {{5.5, 6, 6}, {6.7, 6.1, 5.9}, {9.5, 6, 6}};
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(12 * kBohrInAngstrom);
    for (int i = 0; i < n; ++i) {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = xyz[i][0] * kBohrInAngstrom;
        frame.span(kAtom_y)[i] = xyz[i][1] * kBohrInAngstrom;
        frame.span(kAtom_z)[i] = xyz[i][2] * kBohrInAngstrom;
    }
    GpwDft method{{Kind{H, GaussianBasis(H, "DZV-GTH-PADE"),
                        GthPotential(H, "GTH-PADE-q1")}},
                  gap ? 100.0 : 400.0,
                  cpu::xc::XCType::PADE};
    if (spin) {
        method.n_alpha = 2;
        method.n_beta = 1;
    }
    method.k_mesh[2] = gap ? 2 : 3;
    method.smearing = name.ends_with("mp1")
                          ? electronic::Smearing::methfessel_paxton
                          : electronic::Smearing::fermi_dirac;
    method.degauss = gap ? .02 : (spin ? .08 : .30);
    method.extra_bands = gap ? 2 : (spin ? 4 : 3);
    method.max_iter = gap ? 60 : 300;
    if (!gap) {
        method.tol = 1e-10;
        method.residual_tol = 1e-9;
    }
    method.build(frame);
    const auto& r = method.forces(frame);
    std::printf("F %.15g entropy %.15g mu %.15g count %.15g\n", r.e_total,
                r.e_entropy, r.e_fermi, r.n_elec_occ);
    bool ok = r.converged && std::abs(r.n_elec_occ - n) <= 1e-10
              && r.n_kpts == (gap ? 1 : 2);
    // SCF doesn't publish S_k. Assemble it only for the trace diagnostic.
    using Access = ATV::cpu::gpw::internal::GpwDftAccess;
    const auto S =
        Access::overlap_k(method, Access::atoms_from_frame(method, frame));
    for (int s = 0; s <= (spin ? 1 : 0); ++s) {
        double pop = 0, trace = 0;
        for (int k = 0; k < r.n_kpts; ++k) {
            const auto& P = (s ? r.P_k_beta : r.P_k).at(k);
            const auto& occ = (s ? r.f_k_beta : r.f_k).at(k);
            const double w = r.k_weights.at(k);
            std::printf("spin %d z %.12g weight %.12g occ", s,
                        r.k_frac.at(k)[2], w);
            for (double q : occ) {
                pop += w * q;
                std::printf(" %.12g", q);
            }
            std::puts("");
            for (std::size_t i = 0; i < P.shape(0); ++i)
                for (std::size_t j = 0; j < P.shape(1); ++j)
                    trace += w * std::real(P(i, j) * S.at(k)(j, i));
        }
        std::printf("population %.12g trace %.12g\n", pop, trace);
        ok &= std::abs(pop - trace) <= 1e-9;
    }
    const auto keys = std::array{kAtom_fx, kAtom_fy, kAtom_fz};
    for (int i = 0; i < n; ++i) {
        std::printf("force");
        for (auto key : keys)
            std::printf(" %.12g",
                        frame.span(key)[i] / kHartreePerBohrInEvPerAngstrom);
        std::puts("");
    }
    if (gap) {
        ok &=
            r.eps_k.at(0).at(0) < r.e_fermi && r.e_fermi < r.eps_k.at(0).at(1);
        ok &= std::abs(r.e_total + 1.118469277632) <= 1e-5;
        ok &= std::abs(frame.span(kAtom_fx)[0] / kHartreePerBohrInEvPerAngstrom
                       + .014404059091)
              <= 1e-5;
        ok &= std::abs(frame.span(kAtom_fx)[1] / kHartreePerBohrInEvPerAngstrom
                       - .21449155103)
              <= 1e-5;
        const auto fd = gpw_forces_fd(frame, method, 1e-3 * kBohrInAngstrom);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < 3; ++j) {
                const double diff = (frame.span(keys[j])[i] - fd[i][j])
                                    / kHartreePerBohrInEvPerAngstrom;
                std::printf("gradient error %.12g\n", diff);
                ok &= std::abs(diff) <= 5e-5;
            }
    }
    return ok ? 0 : 1;
}
