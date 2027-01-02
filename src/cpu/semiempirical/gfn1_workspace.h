/// @file src/cpu/semiempirical/gfn1_workspace.h
/// @brief Private GFN1 buffers and nested SCC driver.
#pragma once
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "atomiverse/cpu/semiempirical/internal/factored_orbitals.h"
#include "atomiverse/cpu/semiempirical/internal/gfn1_filling.h"
#include "atomiverse/cpu/semiempirical/internal/scc_mixer.h"
#include "atomiverse/cpu/semiempirical/internal/scc_stages.h"
#include "atomiverse/cpu/semiempirical/scc_method.h"
#include "gfn1_geometry.h"
#include "gfn1_lattice.h"
#include "gfn1_predictor.h"
#include "gfn_born.h"
#include "xtb_input.h"
#include "xtb_qm_rows.h"

#include <array>
#include <cstddef>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ATV::cpu::semiempirical
{
struct GFN1::Workspace
{
    struct SccOut
    {
        double entropy = 0, electron_count = 0;
        double energy_eh = 0;
        double residual = 0;
        int iterations = 0;
        linalg::RealMatrix P;
        linalg::RealMatrix W;
        std::vector<double> q;
        std::vector<double> V;
    };

    struct ThermalScc
    {
        internal::Gfn1System sys;
        SccOut out;
        std::optional<internal::GfnBorn> solvent;
        double solvation = 0;
        std::unique_ptr<internal::ChargeMixer> mixer;
        std::vector<double> q_out, q_at, ao_shift;
        std::vector<double> field_shift;
        linalg::RealMatrix H;
        linalg::RealVector energies;
        std::unique_ptr<internal::FactoredOrbitals> orbitals;
        std::unique_ptr<internal::Gfn1Filling> filling;
        internal::Gfn1Predictor predictor;
        int overlap_band = 0;
        double target = 0, tolerance = 0;
        double shell_boost = 0, relaxation = 0;
        internal::SccResidual criterion{out.residual, tolerance};
        SccDriver scc;

        void prepare();
        void bond_orders(std::span<double> orders);
        void mix();
        void solve(Runtime& host, int max_iter, double tol, double mix_beta, bool want_grad);
    };

    ThermalScc thermal;
    std::optional<internal::Gfn1Lattice> lattice;
    internal::XtbInput input;
    std::optional<internal::XtbQmRows> qm;
    gpw::D3MolecularWorkspace d3;
    std::vector<std::array<double, 3>> forces, grad_ha_bohr;
    std::optional<Runtime> local;
    std::optional<Runtime::ScopedFrame> binding;
    bool halogen_bonds = false;
    std::exception_ptr invalid_basis;
    double length = 1, energy = 1, force = 1, charge = 1;

    double evaluate(const LaunchContext& ctx, const GFN1& method, bool want_grad);
};

} // namespace ATV::cpu::semiempirical
