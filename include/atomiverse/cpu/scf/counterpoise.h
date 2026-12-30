/// @file cpu/scf/counterpoise.h
/// @brief Boys–Bernardi counterpoise (CP) correction for BSSE.
///
/// Five independent RHF solves at the dimer geometry give the dimer energy
/// and both monomer energies in their own and the full dimer bases. A ghost
/// supplies basis functions but neither nuclear charge nor electrons.
///
/// Pitfalls (Jensen, *Introduction to Computational Chemistry*, basis/BSSE):
/// - Small bases often **over-correct** with CP.
/// - Site–site CP for multi-body clusters is not size-consistent with
///   full-cluster CP.
/// - Monomer deformation (geometry relaxation) is a separate correction;
///   this class evaluates CP at fixed dimer-fragment geometries only.
///
/// Citation: Boys & Bernardi, *Mol. Phys.* **19**, 553 (1970),
/// DOI 10.1080/00268977000101561.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/cpu/frame/frame.h"

#include "atomiverse/cpu/scf/internal/dimer_fragments.h"

namespace ATV::cpu::scf
{

/// @brief Boys–Bernardi counterpoise energies [Hartree].
///
/// All fields are total electronic energies (including nuclear repulsion)
/// in Hartree from the five SCF runs, plus derived interaction / BSSE
/// quantities. The signed difference is retained even for roundoff.
///   bsse = (e_a_ghost − e_a) + (e_b_ghost − e_b)
///   e_int_cp  = e_dimer − e_a_ghost − e_b_ghost
///   e_int_raw = e_dimer − e_a − e_b
struct CounterpoiseResult
{
    double e_dimer = 0;   ///< E_AB^{AB} dimer energy [Hartree].
    double e_a = 0;       ///< E_A^A monomer A in its own basis [Hartree].
    double e_b = 0;       ///< E_B^B monomer B in its own basis [Hartree].
    double e_a_ghost = 0; ///< E_A^{AB} A in dimer basis (B ghost) [Hartree].
    double e_b_ghost = 0; ///< E_B^{AB} B in dimer basis (A ghost) [Hartree].
    double e_int_cp = 0;  ///< CP-corrected interaction energy [Hartree].
    double e_int_raw = 0; ///< Uncorrected interaction energy [Hartree].
    /// @brief Basis-set superposition error [Hartree],
    ///        (e_a_ghost − e_a) + (e_b_ghost − e_b).
    double bsse = 0;
    /// @brief SCF cycles for AB, A, B, A with ghost B, B with ghost A.
    std::array<int, 5> iterations{};
};

/// @brief Boys–Bernardi counterpoise orchestrator for a bimolecular complex.
///
/// Set atoms.group_mask to 1 for A and 2 for B. Both fragments must have even electron counts.
/// Each leg clears SCF history to avoid seeding a different Hamiltonian.
/// The method retains diagnostics from the last attempted SCF.
class Counterpoise
{
  public:
    /// @brief Run the five-SCF Boys–Bernardi counterpoise sequence.
    ///
    /// Restores charge and ghost rows on exit, including on failure. Each
    /// monomer keeps its charge when the other fragment becomes a ghost.
    ///
    /// @tparam Method Closed-shell method supporting counterpoise legs.
    /// @param dimer Full geometry [Å] with atoms.group_mask 1 for A and 2 for B.
    /// @param m RHF method with the total dimer charge [e].
    /// @param charges Fragment charges [e] in A, B order. Their sum must equal m.charge().
    /// @param multiplicities Spin multiplicities in A, B order. Both must be singlets.
    /// @return CounterpoiseResult with all components [Hartree].
    /// @throws std::invalid_argument For an invalid partition, charge or multiplicity.
    /// @throws std::runtime_error If a leg fails to converge or gives a nonfinite energy.
    template <typename Method>
    CounterpoiseResult run(const Frame& dimer, Method& m, std::array<int, 2> charges = {0, 0},
                           std::array<int, 2> multiplicities = {1, 1}) const
    {
        const int total = m.charge();
        if (std::int64_t{charges[0]} + charges[1] != total)
            throw std::invalid_argument("Counterpoise: fragment charges must sum to the RHF charge");
        if (multiplicities[0] != 1 || multiplicities[1] != 1)
            throw std::invalid_argument("Counterpoise: RHF requires two singlet fragments (multiplicities 1, 1)");

        const internal::DimerFragments fragments(dimer, charges, "Counterpoise");

        const ATV::detail::ScopeExit restore(
            [&m, total, ghost = m.ghost_atoms()]() mutable { m.set_counterpoise_leg(total, std::move(ghost)); });

        CounterpoiseResult r;
        auto solve = [&](const Frame& frame, int charge, std::vector<int> ghosts, int leg, const char* name) {
            m.set_counterpoise_leg(charge, std::move(ghosts));
            m.calc_energy(frame);
            if (!m.converged())
                throw std::runtime_error(std::string("cpu::scf::Counterpoise: ") + name + " SCF did not converge");
            const double energy = m.energy();
            if (!std::isfinite(energy))
                throw std::runtime_error(std::string("cpu::scf::Counterpoise: ") + name + " SCF energy is nonfinite");
            r.iterations[leg] = m.iterations();
            return energy;
        };
        r.e_dimer = solve(dimer, total, {}, 0, "dimer");
        r.e_a = solve(fragments.monomer(0), charges[0], {}, 1, "monomer-A");
        r.e_b = solve(fragments.monomer(1), charges[1], {}, 2, "monomer-B");
        r.e_a_ghost = solve(dimer, charges[0], fragments.rows(1), 3, "A-in-AB-basis (B ghost)");
        r.e_b_ghost = solve(dimer, charges[1], fragments.rows(0), 4, "B-in-AB-basis (A ghost)");

        r.e_int_raw = r.e_dimer - r.e_a - r.e_b;
        r.e_int_cp = r.e_dimer - r.e_a_ghost - r.e_b_ghost;
        r.bsse = (r.e_a_ghost - r.e_a) + (r.e_b_ghost - r.e_b);
        return r;
    }
};

} // namespace ATV::cpu::scf
