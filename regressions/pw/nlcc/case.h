#pragma once
/// Scalar nonlinear core correction (NLCC) on a displaced Si₂ cell against
/// QE 7.6 (REFERENCE.md): PBE at Γ, restricted Fermi–Dirac and fixed
/// collinear spin, each with the PseudoDojo core (`Si-on.upf` = `Si.upf`) and
/// its core-free control (`Si-off.upf`: `PP_NLCC` removed,
/// `core_correction` T → F, written next to the run). Reads archived QE decks
/// (`qe/<case>.in`) and prints one JSON record per deck in the units of the
/// pin (pins.jsonl): energy [Ha], −TS [Ha], forces [Ha/Bohr, atom-major] and
/// stress [eV/Å³, compression positive, xx yy zz xy xz yz]. Public API only:
/// `forces()` then `stress()` on one method share one SCF. Compare with
/// `tools/qe_oracle/pin_nlcc.py check`.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"
#include "atomiverse/cpu/planewave/pw_solver.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <regex>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

using namespace ATV;

/// The QE deck fields this case reads.
struct NlccDeck {
    std::string name, potential;
    double ecut = 0, degauss = 0, mixing = 0;
    int bands = 0, magnetization = 0;
    bool spin = false, smearing = false;
    cpu::Frame frame;
};

inline std::string read_text(const std::string& path) {
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("cannot read " + path);
    std::stringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

inline NlccDeck read_nlcc_deck(const std::string& path) {
    const std::string text = read_text(path);
    auto field = [&](const std::string& key) {
        std::smatch match;
        if (!std::regex_search(text, match,
                               std::regex(key + R"(\s*=\s*([0-9.]+))")))
            throw std::runtime_error("deck has no " + key);
        return std::stod(match[1].str());
    };
    if (text.find("input_dft='PBE'") == std::string::npos
        || text.find("K_POINTS gamma") == std::string::npos)
        throw std::runtime_error(path + ": not a Γ PBE deck");
    NlccDeck deck;
    const std::filesystem::path file(path);
    deck.name = file.stem().string();
    deck.ecut = field("ecutwfc");
    deck.mixing = field("mixing_beta");
    deck.bands = int(field("nbnd"));
    deck.spin = text.find("nspin=2") != std::string::npos;
    deck.smearing = text.find("smearing='fermi-dirac'") != std::string::npos;
    if (deck.spin == deck.smearing)
        throw std::runtime_error(path
                                 + ": expected RKS Fermi–Dirac or "
                                   "fixed-occupation UKS");
    if (deck.smearing)
        deck.degauss = field("degauss");
    else
        deck.magnetization = int(field("tot_magnetization"));
    std::smatch species;
    if (!std::regex_search(text, species,
                           std::regex(R"(Si\s+28\.0855\s+(Si-(on|off)\.upf))")))
        throw std::runtime_error(path + ": no Si species");
    // Si-on.upf is the archived Si.upf; Si-off.upf is its core-free control.
    const auto source = (file.parent_path() / ".." / "Si.upf").string();
    if (species[2] == "on") {
        deck.potential = source;
    } else {
        std::string upf = read_text(source);
        const auto begin = upf.find("<PP_NLCC"), end = upf.find("</PP_NLCC>");
        const auto flag = upf.find("core_correction=\"T\"");
        if (begin == std::string::npos || end == std::string::npos
            || flag == std::string::npos)
            throw std::runtime_error(source + ": no core correction");
        upf.erase(begin, upf.find('\n', end) + 1 - begin);
        upf.replace(upf.find("core_correction=\"T\""), 19,
                    "core_correction=\"F\"");
        deck.potential = (std::filesystem::temp_directory_path()
                          / ("atv-nlcc-" + deck.name + "-Si-off.upf"))
                             .string();
        std::ofstream(deck.potential) << upf;
    }
    deck.frame = cpu::Frame(2);
    std::istringstream cell(
        text.substr(text.find("CELL_PARAMETERS angstrom") + 24));
    Mat3 lattice;
    for (int column = 0; column < 3; ++column) // QE rows are lattice vectors
        for (int row = 0; row < 3; ++row)
            cell >> lattice(row, column);
    deck.frame.box.set_cell(lattice);
    std::istringstream sites(
        text.substr(text.find("ATOMIC_POSITIONS angstrom") + 25));
    for (int atom = 0; atom < 2; ++atom) {
        std::string symbol;
        double x, y, z;
        sites >> symbol >> x >> y >> z;
        deck.frame.span(kAtom_x)[atom] = x;
        deck.frame.span(kAtom_y)[atom] = y;
        deck.frame.span(kAtom_z)[atom] = z;
        deck.frame.span(kAtom_atomic_number)[atom] = 14;
        deck.frame.span(kAtom_mass)[atom] = 28.0855;
    }
    if (!cell || !sites)
        throw std::runtime_error("unreadable deck " + path);
    return deck;
}

template <class Method>
int nlcc(const std::string& path) {
    NlccDeck deck = read_nlcc_deck(path);
    Method method(
        {std::make_shared<cpu::pw::UpfPseudopotential>(deck.potential)},
        deck.ecut, 1, cpu::xc::XCType::PBE);
    method.spin_polarized = deck.spin;
    method.multiplicity = deck.magnetization + 1;
    if (deck.smearing) {
        method.smearing = electronic::Smearing::fermi_dirac;
        method.degauss = deck.degauss;
        // QE nbnd = N_e / 2 + extra bands: eight Si valence electrons.
        method.extra_bands = deck.bands - 4;
    }
    method.mix_beta = deck.mixing;
    method.tol = 1e-9;
    method.max_iter = 250;
    const auto& result = method.forces(deck.frame);
    if (!result.converged) {
        std::fprintf(stderr, "%s: SCF did not converge in %d iterations\n",
                     deck.name.c_str(), result.iterations);
        return 1;
    }
    const double energy = result.energy_ha;
    const double smearing = result.e_entropy / 2; // −TS [Ry] → [Ha]
    const auto factor = units::convert(1., units::Force::eVPerAngstrom,
                                       units::Force::HartreePerBohr);
    std::vector<double> forces;
    const auto fx = deck.frame.span(kAtom_fx), fy = deck.frame.span(kAtom_fy),
               fz = deck.frame.span(kAtom_fz);
    for (int atom = 0; atom < 2; ++atom)
        forces.insert(forces.end(), {fx[atom] * factor, fy[atom] * factor,
                                     fz[atom] * factor});
    if constexpr (!std::is_same_v<Method, cpu::pw::PW>) {
        if (deck.name == "rks-on") {
            const int iterations = result.iterations;
            method.smearing = electronic::Smearing::gaussian;
            try {
                method.forces(deck.frame);
                throw std::runtime_error("accepted Gaussian NLCC forces");
            } catch (const std::invalid_argument& error) {
                if (std::string(error.what()).find("NLCC forces")
                    == std::string::npos)
                    throw;
            }
            const auto& accepted = method.last_result();
            if (!accepted.converged || accepted.iterations != iterations
                || accepted.energy_ha != energy)
                throw std::runtime_error("NLCC rejection lost the SCF result");
            method.smearing = electronic::Smearing::fermi_dirac;
        }
    }
    // Before any output: a backend may log while it evaluates the tensor.
    const auto stress = method.stress(deck.frame);
    std::cout << std::setprecision(16) << "{\"case\":\"" << deck.name
              << "\",\"energy\":" << energy << ",\"smearing\":" << smearing
              << ",\"forces\":[";
    for (std::size_t i = 0; i < forces.size(); ++i)
        std::cout << (i ? "," : "") << forces[i];
    std::cout << "],\"stress\":[";
    for (int lane = 0; lane < 6; ++lane)
        std::cout << (lane ? "," : "") << stress[lane];
    std::cout << "]}\n";
    return 0;
}

inline int nlcc_main(int argc, char** argv, int (*run)(const std::string&)) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s qe/<case>.in...\n", argv[0]);
        return 2;
    }
    int status = 0;
    for (int arg = 1; arg < argc; ++arg)
        status |= run(argv[arg]);
    return status;
}
