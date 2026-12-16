#pragma once
/// Scalar NC f projectors against QE 7.6 (REFERENCE.md): a displaced Si₂ in a
/// skew cell with an ONCVPSP potential carrying two l = 3 projectors and its
/// f-free control. Reads one archived QE deck (`qe/<case>.in`) and prints one
/// JSON record in the units of the pin (pins.jsonl): energy [Ha], forces
/// [Ha/Bohr, atom-major], stress [eV/Å³, compression positive, xx yy zz xy
/// xz yz]. Public API only: `forces()` then `stress()` on one method share
/// one SCF. Compare with `tools/qe_oracle/pin_nc_f_projectors.py check`.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"
#include "atomiverse/cpu/planewave/pw_solver.h"

#include <array>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

using namespace ATV;

/// The QE deck fields this case reads.
struct Deck {
    std::string name;
    double ecut = 0;   ///< ecutwfc [Ry].
    double mixing = 0; ///< mixing_beta.
    int k_mesh = 1;    ///< 1 (Γ) or 2 (the unshifted 2×2×2 crystal list).
    std::array<int, 3> grid{};
    std::filesystem::path upf;
    cpu::Frame frame;
};

inline Deck read_deck(const std::string& path) {
    std::ifstream in(path);
    std::stringstream buffer;
    buffer << in.rdbuf();
    const std::string text = buffer.str();
    auto field = [&](const std::string& key) {
        std::smatch match;
        if (!std::regex_search(text, match,
                               std::regex(key + R"(\s*=\s*([0-9.]+))")))
            throw std::runtime_error(path + ": deck has no " + key);
        return std::stod(match[1].str());
    };
    auto quoted = [&](const std::string& key) {
        std::smatch match;
        if (!std::regex_search(text, match,
                               std::regex(key + R"(\s*=\s*'([^']*)')")))
            throw std::runtime_error(path + ": deck has no " + key);
        return match[1].str();
    };
    if (text.find("input_dft='PBE'") == std::string::npos
        || text.find("occupations='fixed'") == std::string::npos
        || text.find("nat=2") == std::string::npos)
        throw std::runtime_error(path
                                 + ": not a fixed-occupation PBE Si2 deck");
    Deck deck;
    const std::filesystem::path deck_path(path);
    deck.name = deck_path.stem().string();
    deck.ecut = field("ecutwfc");
    deck.mixing = field("mixing_beta");
    deck.grid = {int(field("nr1")), int(field("nr2")), int(field("nr3"))};
    std::smatch species;
    if (!std::regex_search(text, species,
                           std::regex(R"(ATOMIC_SPECIES\s+Si\s+\S+\s+(\S+))")))
        throw std::runtime_error(path + ": no Si species");
    deck.upf =
        deck_path.parent_path() / quoted("pseudo_dir") / species[1].str();
    deck.frame = cpu::Frame(2);
    const double bohr =
        units::convert(1., units::Length::Bohr, units::Length::Angstrom);
    std::istringstream cell(
        text.substr(text.find("CELL_PARAMETERS bohr") + 20));
    Mat3 lattice;
    for (int column = 0; column < 3; ++column) // QE rows are lattice vectors
        for (int row = 0; row < 3; ++row) {
            cell >> lattice(row, column);
            lattice(row, column) *= bohr;
        }
    deck.frame.box.set_cell(lattice);
    std::istringstream sites(
        text.substr(text.find("ATOMIC_POSITIONS bohr") + 21));
    for (int atom = 0; atom < 2; ++atom) {
        std::string symbol;
        double x, y, z;
        sites >> symbol >> x >> y >> z;
        if (symbol != "Si")
            throw std::runtime_error(path + ": only Si sites");
        deck.frame.span(kAtom_x)[atom] = x * bohr;
        deck.frame.span(kAtom_y)[atom] = y * bohr;
        deck.frame.span(kAtom_z)[atom] = z * bohr;
        deck.frame.span(kAtom_atomic_number)[atom] = 14;
    }
    if (!cell || !sites)
        throw std::runtime_error("unreadable deck " + path);
    if (text.find("K_POINTS gamma") != std::string::npos)
        return deck;
    // Otherwise exactly the unshifted 2×2×2 crystal list, weight 1/8 each:
    // Atomiverse's k_mesh = 2 (Γ-centred Monkhorst–Pack, no reduction).
    std::istringstream points(text.substr(text.find("K_POINTS crystal") + 16));
    int count = 0;
    points >> count;
    if (count != 8)
        throw std::runtime_error(path + ": expected eight k points");
    for (int index = 0; index < count; ++index) {
        double kx, ky, kz, weight;
        points >> kx >> ky >> kz >> weight;
        if (!points || kx != .5 * (index >> 2) || ky != .5 * ((index >> 1) & 1)
            || kz != .5 * (index & 1) || weight != .125)
            throw std::runtime_error(path
                                     + ": expected the unshifted 2^3 mesh");
    }
    deck.k_mesh = 2;
    return deck;
}

template <class Method>
int nc_f_projectors(const std::string& path) {
    Deck deck = read_deck(path);
    Method method(
        {std::make_shared<cpu::pw::UpfPseudopotential>(deck.upf.string())},
        deck.ecut, deck.k_mesh, cpu::xc::XCType::PBE);
    method.fft_grid = deck.grid; // the deck's nr1/nr2/nr3
    method.mix_beta = deck.mixing;
    method.tol = 1e-9;
    method.max_iter = 200;
    const auto& result = method.forces(deck.frame);
    if (!result.converged) {
        std::fprintf(stderr, "%s: SCF did not converge in %d iterations\n",
                     deck.name.c_str(), result.iterations);
        return 1;
    }
    const double energy = result.energy_ha;
    const auto factor = units::convert(1., units::Force::eVPerAngstrom,
                                       units::Force::HartreePerBohr);
    std::vector<double> forces;
    const auto fx = deck.frame.span(kAtom_fx), fy = deck.frame.span(kAtom_fy),
               fz = deck.frame.span(kAtom_fz);
    for (int atom = 0; atom < 2; ++atom)
        forces.insert(forces.end(), {fx[atom] * factor, fy[atom] * factor,
                                     fz[atom] * factor});
    // Before any output: a backend may log while it evaluates the tensor.
    const auto stress = method.stress(deck.frame);
    std::cout << std::setprecision(16) << "{\"case\":\"" << deck.name
              << "\",\"energy\":" << energy << ",\"forces\":[";
    for (std::size_t i = 0; i < forces.size(); ++i)
        std::cout << (i ? "," : "") << forces[i];
    std::cout << "],\"stress\":[";
    for (int lane = 0; lane < 6; ++lane)
        std::cout << (lane ? "," : "") << stress[lane];
    std::cout << "]}\n";
    return 0;
}

inline int nc_f_projectors_main(int argc, char** argv,
                                int (*run)(const std::string&)) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s qe/<case>.in...\n", argv[0]);
        return 2;
    }
    int status = 0;
    for (int arg = 1; arg < argc; ++arg)
        status |= run(argv[arg]);
    return status;
}
