/// @file app/atomiverse/input_script.cpp
/// @brief Parse and execute a LAMMPS-shaped native input (LJ MD first slice).

#include "input_script.h"

#include "atomiverse/core/frame_schema.h" // kAtom_*, kEnergy
#include "atomiverse/cpu/dynamics/init.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#include <charconv>
#include <cmath>
#include <fstream>
#include <iostream>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <vector>

namespace ATV::app
{
namespace
{

std::vector<std::string> tokenize(const std::string& line)
{
    std::vector<std::string> tok;
    std::string cur;
    for (char c : line)
    {
        if (c == '#')
            break;
        if (c == ' ' || c == '\t' || c == '\r')
        {
            if (!cur.empty())
            {
                tok.push_back(cur);
                cur.clear();
            }
        }
        else
        {
            cur.push_back(c);
        }
    }
    if (!cur.empty())
        tok.push_back(cur);
    return tok;
}

[[noreturn]] void refuse(const std::string& message) { throw std::invalid_argument(message); }

/// The whole token must be one number: "1.0x" or "100.5 steps" is refused.
template <typename T>
T number(const std::string& token, const char* cmd)
{
    T value{};
    const char* end = token.data() + token.size();
    const auto [stop, error] = std::from_chars(token.data(), end, value);
    if (error != std::errc{} || stop != end)
    {
        refuse(std::string(cmd) + ": '" + token + "' is not " +
               (std::is_integral_v<T> ? "an integer in range" : "a finite number"));
    }
    if constexpr (std::is_floating_point_v<T>)
    {
        if (!std::isfinite(value))
            refuse(std::string(cmd) + ": '" + token + "' is not a finite number");
    }
    return value;
}

/// An atom type of `create_box`, or 0 for '*'.
int atom_type(const InputDeck& d, const std::string& token, const char* cmd, bool wildcard = true)
{
    if (wildcard && token == "*")
        return 0;
    if (d.ntypes == 0)
        refuse(std::string(cmd) + ": put create_box first");
    const int type = number<int>(token, cmd);
    if (type < 1 || type > d.ntypes)
        refuse(std::string(cmd) + ": type " + token + " is outside 1.." + std::to_string(d.ntypes) + " of create_box");
    return type;
}

} // namespace

InputDeck parse_input_script(std::istream& in)
{
    InputDeck d;
    std::string line;
    int lineno = 0;
    while (std::getline(in, line))
    {
        ++lineno;
        auto t = tokenize(line);
        if (t.empty())
            continue;
        const std::string& c = t[0];
        // The exact token count: a further keyword must not be dropped.
        const auto usage = [&](bool matches, const char* form) {
            if (!matches)
                refuse(std::string("only '") + form + "' is supported");
        };
        try
        {
            if (d.have_run)
            {
                refuse("'" + c +
                       "' after 'run': a script has one 'run', and "
                       "it is the last command");
            }
            if (c == "units")
            {
                usage(t.size() == 2, "units <style>");
                if (d.created_atoms || d.lattice_a > 0 || d.have_region || !d.masses.empty() || !d.pairs.empty() ||
                    d.pair_cut > 0 || d.neighbor_skin >= 0 || d.velocity_T >= 0 || d.timestep_explicit)
                    refuse("units: select the style before giving any value");
                d.units = units::parse_style(t[1]);
                d.timestep = units::from_style(d.units).dt;
            }
            else if (c == "dimension")
            {
                usage(t.size() == 2 && t[1] == "3", "dimension 3");
            }
            else if (c == "boundary")
            {
                usage(t.size() == 4 && t[1] == "p" && t[2] == "p" && t[3] == "p", "boundary p p p");
            }
            else if (c == "atom_style")
            {
                usage(t.size() == 2 && t[1] == "atomic", "atom_style atomic");
            }
            else if (c == "lattice")
            {
                usage(t.size() == 3 && t[1] == "sc", "lattice sc <a>");
                d.lattice_a = number<double>(t[2], "lattice");
                if (!(d.lattice_a > 0))
                    refuse("lattice: a must be > 0");
            }
            else if (c == "region")
            {
                usage(t.size() == 9 && t[2] == "block", "region <id> block <xlo> <xhi> <ylo> <yhi> <zlo> <zhi>");
                if (d.have_region)
                    refuse("region: only one region is supported");
                d.region_id = t[1];
                double* const bounds[] = {&d.xlo, &d.xhi, &d.ylo, &d.yhi, &d.zlo, &d.zhi};
                for (std::size_t k = 0; k < 6; ++k)
                    *bounds[k] = number<double>(t[3 + k], "region");
                if (!(d.xhi > d.xlo && d.yhi > d.ylo && d.zhi > d.zlo))
                    refuse("region: each upper bound must exceed the lower");
                d.have_region = true;
            }
            else if (c == "create_box")
            {
                usage(t.size() == 3, "create_box <ntypes> <region id>");
                if (!d.have_region || t[2] != d.region_id)
                    refuse("create_box: no region '" + t[2] + "'");
                if (d.ntypes != 0)
                    refuse("create_box: the box exists already");
                const int ntypes = number<int>(t[1], "create_box");
                if (ntypes < 1)
                    refuse("create_box: ntypes >= 1");
                d.ntypes = ntypes;
            }
            else if (c == "create_atoms")
            {
                usage(t.size() == 3 && t[2] == "box", "create_atoms <type> box");
                if (d.created_atoms)
                {
                    refuse("create_atoms: only one lattice of atoms is "
                           "supported");
                }
                if (!(d.lattice_a > 0))
                    refuse("create_atoms: put lattice first");
                d.type_id = atom_type(d, t[1], "create_atoms", false);
                d.created_atoms = true;
            }
            else if (c == "mass")
            {
                usage(t.size() == 3, "mass <type or *> <mass>");
                const int type = atom_type(d, t[1], "mass");
                const auto mass = number<double>(t[2], "mass");
                if (!(mass > 0))
                    refuse("mass: must be > 0");
                d.masses.emplace_back(type, mass);
            }
            else if (c == "pair_style")
            {
                usage(t.size() == 3 && t[1] == "lj/cut", "pair_style lj/cut <cutoff>");
                if (!d.pairs.empty())
                    refuse("pair_style: put it before pair_coeff");
                d.pair_cut = number<double>(t[2], "pair_style");
                if (!(d.pair_cut > 0))
                    refuse("pair_style: cutoff must be > 0");
            }
            else if (c == "pair_coeff")
            {
                usage(t.size() == 5, "pair_coeff <type or *> <type or *> <eps> <sigma>");
                if (!(d.pair_cut > 0))
                    refuse("pair_coeff: put pair_style first");
                const InputDeck::PairCoeff pair{atom_type(d, t[1], "pair_coeff"), atom_type(d, t[2], "pair_coeff"),
                                                number<double>(t[3], "pair_coeff"), number<double>(t[4], "pair_coeff")};
                if (pair.eps < 0 || !(pair.sigma > 0))
                    refuse("pair_coeff: eps must be >= 0 and sigma > 0");
                d.pairs.push_back(pair);
            }
            else if (c == "neighbor")
            {
                usage(t.size() == 3 && t[2] == "bin", "neighbor <skin> bin");
                d.neighbor_skin = number<double>(t[1], "neighbor");
                if (d.neighbor_skin < 0)
                    refuse("neighbor: skin must be >= 0");
            }
            else if (c == "timestep")
            {
                usage(t.size() == 2, "timestep <dt>");
                d.timestep = number<double>(t[1], "timestep");
                d.timestep_explicit = true;
                if (!(d.timestep > 0))
                    refuse("timestep: must be > 0");
            }
            else if (c == "thermo")
            {
                usage(t.size() == 2, "thermo <every>");
                d.thermo_every = number<int>(t[1], "thermo");
                if (d.thermo_every < 0)
                    refuse("thermo: interval must be >= 0");
            }
            else if (c == "velocity")
            {
                usage(t.size() == 5 && t[1] == "all" && t[2] == "create", "velocity all create <T> <seed>");
                if (!d.created_atoms)
                    refuse("velocity: put create_atoms first");
                d.velocity_T = number<double>(t[3], "velocity");
                if (d.velocity_T < 0)
                    refuse("velocity: temperature must be >= 0");
                d.velocity_seed = number<unsigned>(t[4], "velocity");
            }
            else if (c == "run")
            {
                usage(t.size() == 2, "run <steps>");
                d.run_steps = number<int>(t[1], "run");
                if (d.run_steps < 0)
                    refuse("run: steps >= 0");
                d.have_run = true;
            }
            else
            {
                refuse("command '" + c +
                       "' is not supported; remove the line "
                       "if the run does not need it");
            }
        }
        catch (const std::exception& e)
        {
            throw std::invalid_argument("line " + std::to_string(lineno) + ": " + e.what());
        }
    }
    return d;
}

double InputDeck::type_mass() const
{
    // The last line that names the type wins.
    for (const auto& masse : std::views::reverse(masses))
    {
        if (masse.first == 0 || masse.first == type_id)
            return masse.second;
    }
    throw std::invalid_argument("input: missing 'mass' of type " + std::to_string(type_id));
}

const InputDeck::PairCoeff& InputDeck::type_pair() const
{
    for (const auto& pair : std::views::reverse(pairs))
    {
        if ((pair.i == 0 || pair.i == type_id) && (pair.j == 0 || pair.j == type_id))
            return pair;
    }
    const std::string type = std::to_string(type_id);
    throw std::invalid_argument("input: missing pair_style/'pair_coeff' of "
                                "types " +
                                type + " " + type);
}

void run_input_deck(const InputDeck& d, std::ostream& log)
{
    if (!d.created_atoms)
        throw std::invalid_argument("input: missing 'create_atoms'");
    if (!d.have_run)
        throw std::invalid_argument("input: missing 'run <steps>'");
    const double atom_mass = d.type_mass();
    const auto& pair = d.type_pair();

    const double Lx = d.xhi - d.xlo;
    const double Ly = d.yhi - d.ylo;
    const double Lz = d.zhi - d.zlo;

    const int nx = static_cast<int>(std::floor(Lx / d.lattice_a + 1e-12));
    const int ny = static_cast<int>(std::floor(Ly / d.lattice_a + 1e-12));
    const int nz = static_cast<int>(std::floor(Lz / d.lattice_a + 1e-12));
    const int n = nx * ny * nz;
    if (n < 1)
        throw std::invalid_argument("input: lattice does not fit in the box");

    ATV::cpu::Frame frame(n);
    auto x = frame.span(ATV::kAtom_x);
    auto y = frame.span(ATV::kAtom_y);
    auto z = frame.span(ATV::kAtom_z);
    auto type = frame.span(ATV::kAtom_type);
    auto mass = frame.span(ATV::kAtom_mass);
    int i = 0;
    for (int ix = 0; ix < nx; ++ix)
    {
        for (int iy = 0; iy < ny; ++iy)
        {
            for (int iz = 0; iz < nz; ++iz)
            {
                x[i] = d.xlo + (ix + 0.5) * d.lattice_a;
                y[i] = d.ylo + (iy + 0.5) * d.lattice_a;
                z[i] = d.zlo + (iz + 0.5) * d.lattice_a;
                type[i] = d.type_id;
                mass[i] = atom_mass;
                ++i;
            }
        }
    }
    frame.box = ATV::cpu::Box::orthorhombic(Lx, Ly, Lz);

    ATV::cpu::md::MD sim;
    sim.set_units(units::style_name(d.units));
    sim.set_evaluator(ATV::cpu::PairLJCut{pair.eps, pair.sigma, d.pair_cut});
    sim.set_neighbor(ATV::cpu::md::NeighborList<>{d.pair_cut, d.neighbor_skin});
    sim.set_integrator(ATV::cpu::md::VelocityVerlet{d.timestep});
    if (d.velocity_T > 0)
        sim.set_observer(ATV::cpu::md::InitVelocity{d.velocity_T, d.velocity_seed});
    if (d.thermo_every > 0)
        sim.set_thermo(d.thermo_every);
    sim.build();

    log << "atomiverse native input: n=" << n << "  box=" << Lx << " " << Ly << " " << Lz
        << " units=" << units::style_name(d.units) << " dt=" << d.timestep << " steps=" << d.run_steps << "\n";
    // Zero steps still evaluate the energy of the initial state.
    sim.run(frame, d.run_steps);
    const double pe = frame.meta.get(ATV::kEnergy);
    log << "PE = " << pe << " [" << units::style_name(d.units) << "]\n";
}

int run_input_script(const std::string& path, const std::string& log_path)
{
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("cannot read '" + path + "'");
    const InputDeck deck = parse_input_script(in);
    if (log_path.empty() || log_path == "none")
    {
        run_input_deck(deck, std::cout);
        return 0;
    }
    std::ofstream log(log_path);
    if (!log)
        throw std::runtime_error("cannot write log '" + log_path + "'");
    run_input_deck(deck, log);
    return 0;
}

} // namespace ATV::app
