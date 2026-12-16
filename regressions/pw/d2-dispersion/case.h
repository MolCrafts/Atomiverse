#pragma once
/// Periodic Grimme D2 against QE 7.6 (REFERENCE.md). Reads one archived QE
/// deck (`qe/<case>.in`) and prints one JSON record in the units of the pin
/// (pins.jsonl): energy [Ha], forces [Ha/Bohr, atom-major], stress
/// [eV/Å³, compression positive, xx yy zz xy xz yz]. Public API only:
/// `forces()` then `stress()` on one method share one SCF. Compare with
/// `tools/qe_oracle/pin_periodic_dispersion.py check`.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/pw_solver.h"

#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <regex>
#include <sstream>
#include <string>

using namespace ATV;

/// Atomic number and Atomiverse potential of each deck species.
struct Species {
    int z;
    std::shared_ptr<const electronic::NormConservingPotential> potential;
};

inline Species species_of(const std::string& symbol) {
    // The decks' pseudopotentials: GTH-PBE H (q1), Si and C (q4) are the
    // analytic GTH rows; O is the archived ONCV UPF.
    if (symbol == "H")
        return {1, std::make_shared<cpu::pw::GthPseudopotential>(
                       molrs::Element::H, "GTH-PBE-q1")};
    if (symbol == "O")
        return {8, std::make_shared<cpu::pw::UpfPseudopotential>(
                       "tests/data/pw/O_ONCV_PBE-1.2.upf")};
    if (symbol == "Si")
        return {14, std::make_shared<cpu::pw::GthPseudopotential>(
                        molrs::Element::Si, "GTH-PBE-q4")};
    if (symbol == "C")
        return {6, std::make_shared<cpu::pw::GthPseudopotential>(
                       molrs::Element::C, "GTH-PBE-q4")};
    throw std::runtime_error("no potential for " + symbol);
}

/// The QE deck fields this case reads.
struct Deck {
    std::string name;
    double ecut = 0; ///< ecutwfc [Ry].
    std::array<int, 3> grid{};
    std::vector<std::shared_ptr<const electronic::NormConservingPotential>>
        potentials;
    pw::Dispersion dispersion;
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
    deck.ecut = field("ecutwfc");
    deck.grid = {int(field("nr1")), int(field("nr2")), int(field("nr3"))};
    const int types = int(field("ntyp"));
    std::istringstream table(text.substr(text.find("ATOMIC_SPECIES") + 14));
    std::map<std::string, int> numbers;
    std::map<int, dispersion::D2Element> elements;
    for (int type = 1; type <= types; ++type) {
        std::string symbol, mass, file;
        table >> symbol >> mass >> file;
        const auto species = species_of(symbol);
        numbers[symbol] = species.z;
        deck.potentials.push_back(species.potential);
        if (text.find("vdw_corr='grimme-d2'") != std::string::npos) {
            // QE london_c6(i) [Ry Bohr^6] and london_rvdw(i) [Bohr].
            const auto index = "\\(" + std::to_string(type) + "\\)";
            elements[species.z] = {field("london_c6" + index),
                                   field("london_rvdw" + index)};
        }
    }
    if (text.find("vdw_corr='grimme-d2'") != std::string::npos)
        deck.dispersion =
            pw::D2{field("london_s6"), field("london_rcut"), elements};
    const int count = int(field("nat"));
    deck.frame = cpu::Frame(count);
    std::istringstream cell(
        text.substr(text.find("CELL_PARAMETERS angstrom") + 24));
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
        deck.frame.span(kAtom_atomic_number)[atom] = numbers.at(symbol);
    }
    if (!table || !cell || !sites)
        throw std::runtime_error("unreadable deck " + path);
    return deck;
}

template <class Method>
int d2_dispersion(const std::string& path) {
    Deck deck = read_deck(path);
    Method method(std::move(deck.potentials), deck.ecut, 1,
                  cpu::xc::XCType::PBE, deck.dispersion);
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

inline int d2_dispersion_main(int argc, char** argv,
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
