#pragma once
/// Collinear LSDA with Methfessel–Paxton (order 1) smearing at Γ against
/// QE 7.6 (REFERENCE.md): a three-H cell whose minority spin density turns
/// negative under the signed MP occupations. Reads one archived QE deck
/// (`qe/<case>.in`) and prints one JSON record in the units of the pin
/// (pins.jsonl): energy [Ha], forces [Ha/Bohr, atom-major], stress
/// [eV/Å³, compression positive, xx yy zz xy xz yz] and the smearing term
/// −TS [Ha]. Public API only: `forces()` then `stress()` on one method share
/// one SCF. Compare with `tools/qe_oracle/pin_mp_density_boundary.py check`.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"
#include "atomiverse/cpu/planewave/pw_solver.h"

#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

using namespace ATV;

/// The QE deck fields this case reads: ecutwfc [Ry], degauss [Ry], the
/// lattice and the H sites [Å].
struct Deck {
    std::string name;
    double ecut = 0, degauss = 0, mixing = 0;
    int bands = 0;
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
    if (text.find("smearing='methfessel-paxton'") == std::string::npos
        || text.find("nspin=2") == std::string::npos
        || text.find("input_dft='SLA+VWN+NOGX+NOGC'") == std::string::npos
        || text.find("K_POINTS gamma") == std::string::npos)
        throw std::runtime_error(path + ": not a Γ LSDA MP deck");
    Deck deck;
    deck.name = path.substr(path.find_last_of('/') + 1);
    deck.name = deck.name.substr(0, deck.name.rfind('.'));
    deck.ecut = field("ecutwfc");
    deck.degauss = field("degauss");
    deck.mixing = field("mixing_beta");
    deck.bands = int(field("nbnd"));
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
        if (symbol != "H")
            throw std::runtime_error(path + ": only H sites");
        deck.frame.span(kAtom_x)[atom] = x;
        deck.frame.span(kAtom_y)[atom] = y;
        deck.frame.span(kAtom_z)[atom] = z;
        deck.frame.span(kAtom_atomic_number)[atom] = 1;
    }
    if (!cell || !sites)
        throw std::runtime_error("unreadable deck " + path);
    return deck;
}

template <class Method>
int mp_density_boundary(const std::string& path) {
    Deck deck = read_deck(path);
    // H GTH-PBE-q1 is the analytic GTH row of the deck's H_GTH_PBE_q1.gth.
    Method method({std::make_shared<cpu::pw::GthPseudopotential>(
                      molrs::Element::H, "GTH-PBE-q1")},
                  deck.ecut, 1, cpu::xc::XCType::LSDA);
    method.spin_polarized = true;
    method.multiplicity = 2; // starting moment 1; the moment then floats
    method.smearing = electronic::Smearing::methfessel_paxton;
    method.mp_order = 1;
    method.degauss = deck.degauss;
    // QE nbnd = ceil(N_e / 2) + extra_bands per spin; each H carries one
    // valence electron.
    method.extra_bands = deck.bands - (deck.frame.nlocal() + 1) / 2;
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
    for (int atom = 0; atom < deck.frame.nlocal(); ++atom)
        forces.insert(forces.end(), {fx[atom] * factor, fy[atom] * factor,
                                     fz[atom] * factor});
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

inline int mp_density_boundary_main(int argc, char** argv,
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
