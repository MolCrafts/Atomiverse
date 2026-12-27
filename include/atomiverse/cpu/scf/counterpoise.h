/// @file cpu/scf/counterpoise.h
/// @brief Boys–Bernardi counterpoise (CP) correction for BSSE.
///
/// Pure orchestration over a concrete mean-field method: five serial SCF
/// runs on a dimer Frame (dimer, monomer A, monomer B, A-in-AB-basis with B
/// ghost, B-in-AB-basis with A ghost). No Driver subclass, no Component, no
/// Plan registration. Ghost markers live on the method (`ghost_atoms`),
/// never on Frame.
///
/// Sign convention (locked; matches the CounterpoiseResult comment, unit tests,
/// and the tutorial BSSE section):
///   bsse = (E_A^{AB} − E_A^A) + (E_B^{AB} − E_B^B) ≤ 0
/// Monomer energy necessarily lowers in the larger dimer basis; |bsse| is
/// the basis-set superposition error magnitude.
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
#include <stdexcept>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"

#include "atomiverse/cpu/frame/group_mask.h"

namespace ATV {
namespace cpu {
namespace scf {

/// @brief Boys–Bernardi counterpoise energies [Hartree].
///
/// All fields are total electronic energies (including nuclear repulsion)
/// in Hartree from the five SCF runs, plus derived interaction / BSSE
/// quantities. Sign convention locked:
///   bsse = (e_a_ghost − e_a) + (e_b_ghost − e_b) ≤ 0
///   e_int_cp  = e_dimer − e_a_ghost − e_b_ghost
///   e_int_raw = e_dimer − e_a − e_b
struct CounterpoiseResult {
    double e_dimer = 0;   ///< E_AB^{AB} dimer energy [Hartree].
    double e_a = 0;       ///< E_A^A monomer A in its own basis [Hartree].
    double e_b = 0;       ///< E_B^B monomer B in its own basis [Hartree].
    double e_a_ghost = 0; ///< E_A^{AB} A in dimer basis (B ghost) [Hartree].
    double e_b_ghost = 0; ///< E_B^{AB} B in dimer basis (A ghost) [Hartree].
    double e_int_cp = 0;  ///< CP-corrected interaction energy [Hartree].
    double e_int_raw = 0; ///< Uncorrected interaction energy [Hartree].
    /// @brief Basis-set superposition error [Hartree],
    ///        (e_a_ghost − e_a) + (e_b_ghost − e_b); ≤ 0 by construction.
    double bsse = 0;
    /// @brief SCF cycles for AB, A, B, A with ghost B, B with ghost A.
    std::array<int, 5> iterations{};
};

/// @brief Boys–Bernardi counterpoise orchestrator for a bimolecular complex.
///
/// Set atoms.group_mask to 1 for A and 2 for B. Higher bits are ignored.
/// The method retains diagnostics from the last attempted SCF.
class Counterpoise {
  public:
    /// @brief Run the five-SCF Boys–Bernardi counterpoise sequence.
    ///
    /// Temporarily rewrites `m.ghost_atoms`, restored on exit even if an
    /// SCF throws. Geometry is const — uses
    /// `Method::run(const Frame&)`. Energies are read from `m.energy()`
    /// [Hartree].
    ///
    /// @tparam Method Concrete mean-field type (e.g. `RHF`) exposing
    ///         `ghost_atoms`, `charge`, `run(const Frame&)`, `energy()`,
    ///         `iterations()` and `converged()`.
    /// @param dimer Full complex geometry (Å); left untouched.
    /// @param m     Neutral method (charge 0) whose basis and knobs apply to
    ///              all five SCFs.
    /// @return CounterpoiseResult with all components [Hartree].
    /// @throws std::invalid_argument when `m.charge != 0` (charged fragments
    ///         are out of scope).
    /// @throws std::runtime_error when any of the five SCFs fails to
    ///         converge (no fallback).
    template <typename Method>
    CounterpoiseResult run(const Frame& dimer, Method& m) const {
        if (m.charge != 0)
            throw std::invalid_argument(
                "cpu::scf::Counterpoise: the method must be neutral "
                "(charge 0); charged fragments are out of scope");

        if (!dimer.has("atoms", "group_mask"))
            throw std::invalid_argument(
                "Counterpoise: set atoms.group_mask to 1 for A or 2 for B");
        const auto mask = dimer.span(kAtomGroupMask);
        std::vector<int> monomer_a, monomer_b;
        for (int i = 0; i < dimer.nlocal(); ++i) {
            const int fragment = mask[i] & 3;
            if (mask[i] < 0 || (fragment != 1 && fragment != 2))
                throw std::invalid_argument(
                    "Counterpoise: set exactly one of bits 1 and 2 in each "
                    "nonnegative atoms.group_mask");
            (fragment == 1 ? monomer_a : monomer_b).push_back(i);
        }
        if (monomer_a.empty() || monomer_b.empty())
            throw std::invalid_argument("Counterpoise: atoms.group_mask must "
                                        "select both fragments (1 and 2)");

        // RAII restore of the caller's ghost_atoms.
        struct Restore {
            Method& m;
            std::vector<int> ghost;
            ~Restore() { m.ghost_atoms = std::move(ghost); }
        } restore{m, m.ghost_atoms};

        CounterpoiseResult r;

        // 1. Dimer in dimer basis.
        m.ghost_atoms.clear();
        m.run(dimer);
        if (!m.converged())
            throw std::runtime_error(
                "cpu::scf::Counterpoise: dimer SCF did not converge");
        r.e_dimer = m.energy();
        r.iterations[0] = m.iterations();

        // 2. Monomer A in its own basis.
        {
            const Frame fa = sub_frame_(dimer, monomer_a);
            m.ghost_atoms.clear();
            m.run(fa);
            if (!m.converged())
                throw std::runtime_error(
                    "cpu::scf::Counterpoise: monomer-A SCF did not converge");
            r.e_a = m.energy();
            r.iterations[1] = m.iterations();
        }

        // 3. Monomer B in its own basis.
        {
            const Frame fb = sub_frame_(dimer, monomer_b);
            m.ghost_atoms.clear();
            m.run(fb);
            if (!m.converged())
                throw std::runtime_error(
                    "cpu::scf::Counterpoise: monomer-B SCF did not converge");
            r.e_b = m.energy();
            r.iterations[2] = m.iterations();
        }

        // 4. A in AB basis (B ghosted).
        m.ghost_atoms = monomer_b;
        m.run(dimer);
        if (!m.converged())
            throw std::runtime_error(
                "cpu::scf::Counterpoise: A-in-AB-basis (B ghost) SCF did "
                "not converge");
        r.e_a_ghost = m.energy();
        r.iterations[3] = m.iterations();

        // 5. B in AB basis (A ghosted).
        m.ghost_atoms = monomer_a;
        m.run(dimer);
        if (!m.converged())
            throw std::runtime_error(
                "cpu::scf::Counterpoise: B-in-AB-basis (A ghost) SCF did "
                "not converge");
        r.e_b_ghost = m.energy();
        r.iterations[4] = m.iterations();

        r.e_int_raw = r.e_dimer - r.e_a - r.e_b;
        r.e_int_cp = r.e_dimer - r.e_a_ghost - r.e_b_ghost;
        // Locked sign: monomer energy lowers in the larger basis → bsse ≤ 0.
        r.bsse = (r.e_a_ghost - r.e_a) + (r.e_b_ghost - r.e_b);
        return r;
    }

  private:
    /// @brief Build a sub-Frame from selected dimer rows (public Frame API).
    /// @param dimer Full complex geometry.
    /// @param idx   Local atom indices to copy (must be in range).
    /// @return New Frame with `idx.size()` atoms and the dimer's box.
    static Frame sub_frame_(const Frame& dimer, const std::vector<int>& idx) {
        const int n = static_cast<int>(idx.size());
        Frame sub(n);
        const auto sx = dimer.span(kAtom_x);
        const auto sy = dimer.span(kAtom_y);
        const auto sz = dimer.span(kAtom_z);
        const auto st = dimer.span(kAtom_atomic_number);
        auto dx = sub.span(kAtom_x);
        auto dy = sub.span(kAtom_y);
        auto dz = sub.span(kAtom_z);
        auto dt = sub.span(kAtom_atomic_number);
        for (int k = 0; k < n; ++k) {
            const int i = idx[static_cast<std::size_t>(k)];
            dx[k] = sx[i];
            dy[k] = sy[i];
            dz[k] = sz[i];
            dt[k] = st[i];
        }
        sub.box = dimer.box;
        return sub;
    }
};

} // namespace scf
} // namespace cpu
} // namespace ATV
