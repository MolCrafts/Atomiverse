/// Public PW replay for the QE XML and dos.x pins. Arguments: case, density tolerance.
#include "atomiverse/cpu/planewave/bands_dos.h"
#include "atomiverse/cpu/planewave/rounded_units.h"
#include "atomiverse/electronic/smearing.h"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

using namespace ATV;

int main(int argc, char** argv) {
    if (argc != 3)
        return 2;
    const std::string name = argv[1];
    if (name != "fixed" && name != "fd" && name != "spin-fixed"
        && name != "spin-fd" && name != "spin-m2")
        throw std::invalid_argument("Unknown Si case");
    const bool asymmetric = name == "spin-m2";
    const bool fd = name.ends_with("fd");
    cpu::Frame frame(2);
    Mat3 cell;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            cell(i, j) = i == j ? 0 : 2.715;
    frame.box.set_cell(cell);
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_atomic_number)[i] = 14;
        frame.span(kAtom_mass)[i] = 28.0855;
        frame.span(kAtom_x)[i] = i * 2.715 * (asymmetric ? 0.62 : 0.5);
        frame.span(kAtom_y)[i] = i * 2.715 * (asymmetric ? 0.53 : 0.5);
        frame.span(kAtom_z)[i] = i * 2.715 * (asymmetric ? 0.45 : 0.5);
    }
    cpu::pw::PW method{{std::make_shared<cpu::pw::UpfPseudopotential>(
                           "tests/data/pw/Si_lda_nc.upf")},
                       15,
                       2,
                       cpu::xc::XCType::LSDA};
    method.tol = std::stod(argv[2]);
    method.fft_grid = {32, 32, 32};
    method.max_iter = 250;
    method.mix_beta = 0.5;
    method.spin_polarized = name.starts_with("spin");
    method.multiplicity = asymmetric ? 3 : 1;
    if (fd) {
        method.smearing = electronic::Smearing::fermi_dirac;
        method.degauss = 0.02;
        method.extra_bands = 4;
    }
    cpu::pw::Bands bands;
    bands.set_diamond_path(4);
    const auto path = bands.compute(method, frame);
    bands.kfrac.clear();
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k)
                bands.kfrac.push_back({i / 4., j / 4., k / 4.});
    const auto mesh = bands.compute(method, frame);
    cpu::pw::Dos dos;
    dos.n_bins = 801;
    dos.sigma_ry = 0.05;
    dos.e_min_ry = -15 / cpu::pw::rounded_units::rydberg_to_ev;
    dos.e_max_ry = 25 / cpu::pw::rounded_units::rydberg_to_ev;
    const auto result = dos.compute(method, frame);
    if (!path.scf_converged || !mesh.scf_converged || !result.scf_converged)
        throw std::runtime_error("SCF failed to converge");
    if (path.energy_ry != result.scf_energy_ry
        || path.energy_ry != mesh.energy_ry)
        throw std::runtime_error("Bands and DOS used different SCF states");
    if (!asymmetric && !(std::abs(result.n_elec_to_vbm - 8) <= 1))
        throw std::runtime_error(
            "Occupied diamond DOS outside the electron-count gate");
    const std::vector<double> weights(8, 1. / 64);
    std::cout << std::setprecision(17);
    for (auto* r : {&path, &mesh}) {
        std::cout << (r == &path ? "bands" : "nscf") << ' ' << r->gap_ry << ' '
                  << r->e_vbm_ry << ' ' << r->e_cbm_ry << ' ' << r->e_fermi_ry
                  << '\n';
        for (size_t k = 0; k < r->kfrac.size(); ++k) {
            for (int s = 0; s < r->nspin; ++s) {
                const auto& ev =
                    (s ? r->eigenvalues_beta_ry : r->eigenvalues_ry)[k];
                std::cout << "state";
                for (double e : ev)
                    std::cout << ' ' << e;
                if (fd && r == &mesh) {
                    const auto fill = electronic::fill_occupations(
                        ev, weights, result.e_fermi_ry, method.degauss,
                        method.smearing, method.mp_order, 1);
                    for (double f : fill.occ)
                        std::cout << ' ' << f;
                }
                std::cout << '\n';
            }
        }
    }
    std::cout << "dos " << result.gap_ry << ' ' << result.e_vbm_ry << ' '
              << result.e_cbm_ry << ' ' << result.e_fermi_ry << ' '
              << result.n_elec_to_vbm << '\n';
    for (size_t i = 0; i < result.dos.size(); ++i) {
        std::cout << "bin " << result.energy_ry[i] << ' ' << result.dos[i];
        if (result.nspin == 2)
            std::cout << ' ' << result.dos_alpha[i] << ' '
                      << result.dos_beta[i];
        std::cout << '\n';
    }
}
