#pragma once
/// Periodic PBE-D3 against QE 7.6 (REFERENCE.md). Reads one archived QE
/// deck (`qe/<case>.in`) and prints one JSON record in the units of the pin
/// (pins.jsonl): energy [Ha], forces [Ha/Bohr, atom-major], stress
/// [eV/Å³, compression positive, xx yy zz xy xz yz]. Public API only: `forces()` then
/// `stress()` on one method share one SCF. Compare with
/// `tools/qe_oracle/pin_periodic_dispersion.py check`.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/pw_solver.h"

#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <regex>
#include <sstream>
#include <string>

using namespace ATV;

/// The QE deck fields this case reads.
struct Deck {
    std::string name;
    int version = 0;  ///< dftd3_version (0: no D3).
    bool atm = false; ///< dftd3_threebody.
    double ecut = 0;  ///< ecutwfc [Ry].
    std::array<int, 3> grid{};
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
            throw std::runtime_error("deck has no " + key);
        return std::stod(match[1].str());
    };
    Deck deck;
    deck.name = path.substr(path.find_last_of('/') + 1);
    deck.name = deck.name.substr(0, deck.name.find('.'));
    if (text.find("vdw_corr='grimme-d3'") != std::string::npos)
        deck.version = int(field("dftd3_version"));
    deck.atm = text.find("dftd3_threebody=.true.") != std::string::npos;
    deck.ecut = field("ecutwfc");
    deck.grid = {int(field("nr1")), int(field("nr2")), int(field("nr3"))};
    const int count = int(field("nat"));
    deck.frame = cpu::Frame(count);
    std::istringstream cell(text.substr(text.find("CELL_PARAMETERS angstrom")
                                        + 24));
    Mat3 lattice;
    for (int column = 0; column < 3; ++column) // QE rows are lattice vectors
        for (int row = 0; row < 3; ++row)
            cell >> lattice(row, column);
    deck.frame.box.set_cell(lattice);
    std::istringstream sites(
        text.substr(text.find("ATOMIC_POSITIONS angstrom") + 25));
    for (int atom = 0; atom < count; ++atom) {
        std::string symbol;
        double x, y, z;
        sites >> symbol >> x >> y >> z;
        deck.frame.span(kAtom_x)[atom] = x;
        deck.frame.span(kAtom_y)[atom] = y;
        deck.frame.span(kAtom_z)[atom] = z;
        deck.frame.span(kAtom_atomic_number)[atom] = symbol == "O" ? 8 : 1;
    }
    if (!cell || !sites)
        throw std::runtime_error("unreadable deck " + path);
    return deck;
}

template <class Method>
int periodic_dispersion(const std::string& path) {
    Deck deck = read_deck(path);
    // QE's input_dft='pbe' with the decks' pseudopotentials.
    std::vector<std::shared_ptr<const electronic::NormConservingPotential>>
        potentials{std::make_shared<cpu::pw::GthPseudopotential>(
            molrs::Element::H, "GTH-PBE-q1")};
    bool oxygen = false;
    for (int atom = 0; atom < deck.frame.nlocal(); ++atom)
        oxygen |= deck.frame.span(kAtom_atomic_number)[atom] == 8;
    if (oxygen)
        potentials.push_back(std::make_shared<cpu::pw::UpfPseudopotential>(
            "tests/data/pw/O_ONCV_PBE-1.2.upf"));
    pw::Dispersion dispersion;
    if (deck.version)
        dispersion = pw::D3{deck.version == 3 ? pw::D3Damping::zero
                                              : pw::D3Damping::bj,
                            deck.atm};
    Method method(std::move(potentials), deck.ecut, 1, cpu::xc::XCType::PBE,
                  dispersion);
    method.fft_grid = deck.grid; // the deck's nr1/nr2/nr3
    method.mix_beta = 0.3;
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
    std::cout << std::setprecision(16) << "{\"case\":\"" << deck.name
              << "\",\"energy\":" << energy << ",\"forces\":[";
    const auto fx = deck.frame.span(kAtom_fx), fy = deck.frame.span(kAtom_fy),
               fz = deck.frame.span(kAtom_fz);
    for (int atom = 0; atom < deck.frame.nlocal(); ++atom)
        std::cout << (atom ? "," : "") << fx[atom] * factor << ','
                  << fy[atom] * factor << ',' << fz[atom] * factor;
    const auto stress = method.stress(deck.frame);
    std::cout << "],\"stress\":[";
    for (int lane = 0; lane < 6; ++lane)
        std::cout << (lane ? "," : "") << stress[lane];
    std::cout << "]}\n";
    return 0;
}

inline int periodic_dispersion_main(int argc, char** argv,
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
