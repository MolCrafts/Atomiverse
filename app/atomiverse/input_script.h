/// @file app/atomiverse/input_script.h
/// @brief Native LAMMPS-shaped input deck for the `atomiverse` CLI.
///
/// App-only. The library never includes this header (no app → lib cycle).
/// Commands map to public ctor args / categorical setters — no Config bag.
#pragma once

#include "atomiverse/core/precision.h"
#include "atomiverse/core/unit_system.h"
#include <iosfwd>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ATV::app
{

/// @brief Parsed native input. Every value is in the script's `units` style;
///        lattice constant and region bounds are plain lengths.
///
/// A command is accepted only when the run honours it in full.
struct InputDeck
{
    /// One `pair_coeff` line; type 0 stands for '*'.
    struct PairCoeff
    {
        int i = 0, j = 0;
        double eps = 0;   ///< [energy]
        double sigma = 0; ///< [length]
    };

    units::Style units = units::Style::lj;
    bool timestep_explicit = false;
    double lattice_a = 0; ///< sc lattice constant [length]
    std::string region_id;
    double xlo = 0, xhi = 0;
    double ylo = 0, yhi = 0;
    double zlo = 0, zhi = 0;
    bool have_region = false;
    int ntypes = 0; ///< 0 until `create_box`
    bool created_atoms = false;
    int type_id = 0; ///< type of every created atom
    /// `mass` lines in order: type (0 = '*') and value [mass].
    std::vector<std::pair<int, double>> masses;
    double pair_cut = 0; ///< lj/cut cutoff [length]
    std::vector<PairCoeff> pairs;
    std::optional<double> neighbor_skin; ///< [length]; unset, the default of the unit style
    double timestep = .005;              ///< [time]
    int thermo_every = 0;
    double velocity_T = -1.0; ///< [temperature]; <0 = no InitVelocity
    unsigned velocity_seed = 42;
    BigInt run_steps = 0;
    bool have_run = false;

    /// @return Mass of the created atoms [mass].
    /// @throws std::invalid_argument when no `mass` line names their type.
    [[nodiscard]] double type_mass() const;
    /// @return Coefficients between the created atoms.
    /// @throws std::invalid_argument when no `pair_coeff` line names them.
    [[nodiscard]] const PairCoeff& type_pair() const;
};

/// @brief Parse a native input stream. Does not run physics.
/// @throws std::invalid_argument naming the line, on a command, keyword or
///         value that the run would not honour.
InputDeck parse_input_script(std::istream& in);

/// @brief Run a parsed deck (MD LJ only on this slice).
/// @throws std::invalid_argument / std::runtime_error on incomplete deck.
void run_input_deck(const InputDeck& deck, std::ostream& log);

/// @brief Open `path`, parse, run. Optional log file (empty = stdout).
int run_input_script(const std::string& path, const std::string& log_path);

} // namespace ATV::app
