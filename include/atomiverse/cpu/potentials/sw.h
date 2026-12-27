/// @file cpu/potentials/sw.h
/// @brief cpu::StillingerWeber — the engine's first three-body force style.
///
/// Thread-owned force buffers and short-neighbor traversal ported from LAMMPS
/// `src/OPENMP/pair_sw_omp.cpp` and fused radial/angular coefficients from
/// `src/MANYBODY/pair_sw.cpp`, checkout
/// `a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b`.
/// Copyright (2003) Sandia Corporation. Under the terms of Contract
/// DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
/// certain rights in this software. Distributed under the GNU General
/// Public License (GPL-2.0-only).
#pragma once

#include <array>
#include <cmath>
#include <string_view>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/molpy.hpp"
#include "atomiverse/potentials/internal/sw_tables.h"

namespace ATV {
namespace cpu {

/// @brief Stillinger-Weber parameterization for one element (lookup, no parsing).
///
/// @see potentials/internal/sw_tables.h for the functional form and the published values.
class SWPotential {
  public:
    /// @brief Look up a Stillinger-Weber parameterization.
    /// @param element Chemical element (molpy periodic-table enum).
    /// @param name Parameterization name, e.g. `"stillinger-weber"`.
    /// @throws std::out_of_range if the (element, name) pair is not tabulated.
    SWPotential(molrs::Element element, std::string_view name);

    /// @brief Cutoff `a * sigma` [Angstrom]. Both terms vanish identically here.
    double cutoff() const { return potentials::internal::sw_si.cutoff; }

    /// @brief Two-body energy phi2(r) [eV]. Zero at and beyond the cutoff.
    /// @param r Separation [Angstrom].
    double phi2(double r) const {
        return potentials::internal::sw_si.pair[0][0].two_body(r, nullptr);
    }

    /// @brief d(phi2)/dr [eV/Angstrom]. Zero at and beyond the cutoff.
    /// @param r Separation [Angstrom].
    double dphi2(double r) const {
        double derivative;
        potentials::internal::sw_si.pair[0][0].two_body(r, &derivative);
        return derivative;
    }

    /// @brief Three-body radial factor exp(gamma*sigma/(r - a*sigma)).
    /// @param r Leg length [Angstrom].
    double g(double r) const {
        const double rc = cutoff();
        if (r >= rc)
            return 0.0;
        return std::exp(potentials::internal::sw_si.pair[0][0].gamma_sigma
                        / (r - rc));
    }

    /// @brief d(g)/dr [1/Angstrom].
    /// @param r Leg length [Angstrom].
    double dg(double r) const {
        const double rc = cutoff();
        if (r >= rc)
            return 0.0;
        return g(r)
               * (-potentials::internal::sw_si.pair[0][0].gamma_sigma
                  / ((r - rc) * (r - rc)));
    }

    /// @brief Three-body strength lambda * eps [eV].
    double lambda_eps() const {
        return potentials::internal::sw_si.angle[0][0][0].lambda_eps;
    }
    /// @brief Tetrahedral reference cosine from LAMMPS Si.sw.
    /// @return Dimensionless cosine rounded to -0.333333333333.
    double cos_theta0() const {
        return potentials::internal::sw_si.angle[0][0][0].cosine;
    }
};

/// @brief Stillinger-Weber three-body force style for silicon or GaN.
///
/// For each atom `i` the angular term enumerates every unordered pair `(j,k)` of
/// `i`'s neighbours. That enumeration is only possible over a **full** list: a half
/// list gives `i` only the half of its neighbours that happened to land in its own
/// CSR row, so most triplets at `i` would be invisible. The consumer declares
/// `NeighborListMode::Full`; its two-body term selects each pair once by tag.
///
/// Like `cpu::EAM`, this is a `Potential + NeighborConsumer` bound with
/// `.on(md::Phase::force).add(...)`. Owned centres use full neighbour rows;
/// ghost force contributions reverse to owners.
class StillingerWeber : public cpu::Potential, public cpu::NeighborConsumer {
  public:
    /// @brief Evaluate the single-element silicon potential.
    /// @param threebody Include angular interactions.
    /// @param potential Parameterization (constructed by lookup).
    explicit StillingerWeber(SWPotential potential, bool threebody = true);

    /// @brief Select the binary Bere–Serra potential by name.
    /// @param name "GaN" requires kAtom_atomic_number = 31 or 7 on each atom.
    /// @param threebody Include angular interactions.
    explicit StillingerWeber(std::string_view name, bool threebody = true);

    std::string name() const override { return "sw"; }
    /* role via Potential/kind base */

    /// @brief Cutoff the neighbor list must cover [Angstrom] — `a * sigma`.
    AccReal neighbor_cutoff() const override { return table_->cutoff; }
    NeighborListMode neighbor_list_mode() const override {
        return NeighborListMode::Full;
    }
    const cpu::NeighborConsumer* as_neighbor_consumer() const override {
        return this;
    }

    static constexpr std::array kGhosts = {
        GhostField::read_stable(kAtom_tag, "StillingerWeber"),
        GhostField::read_stable(kAtom_atomic_number, "StillingerWeber"),
    };
    std::span<const GhostField> declare_ghosts() const override {
        return std::span{kGhosts}.first(
            table_ == &potentials::internal::sw_gan ? 2 : 1);
    }

    void build(const cpu::BuildContext& ctx) override;
    void launch(const cpu::LaunchContext& ctx) override;

  private:
    const potentials::internal::SWTable* table_;
    bool threebody_;
};

} // namespace cpu
} // namespace ATV
