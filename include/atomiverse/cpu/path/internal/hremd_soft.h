/// @file cpu/path/internal/hremd_soft.h
/// @brief One-leg soft-core Hamiltonians for fixed-temperature exchange.
#pragma once

#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/path/internal/hremd_exchange.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/pair_lj_soft.h"
#include "atomiverse/cpu/units/frame.h"
#include <algorithm>
#include <optional>
#include <tuple>

namespace ATV::cpu::path::internal
{
class HRemdSoft
{
    struct PairParameters
    {
        double epsilon, sigma, cutoff, alpha, power;
    };
    std::optional<PairParameters> pair_;
    std::optional<double> cutoff_, skin_;
    std::vector<double> stiffness_, length_;
    std::vector<std::unique_ptr<Evaluate>> trials_;

  public:
    void set_pair(double epsilon, double sigma, double cutoff, double alpha, double power,
                  const std::vector<double>& ladder)
    {
        for (double v : {epsilon, sigma, cutoff, alpha, power})
        {
            if (!(std::isfinite(v) && v > 0))
                throw std::invalid_argument("HRemd: require finite positive LJSoft coefficients");
        }
        for (double lambda : ladder)
            potentials::internal::checked_coupling("HRemd", lambda, power);
        if (cutoff_ && *cutoff_ < cutoff)
            throw std::invalid_argument("HRemd: NeighborList must cover the LJSoft cutoff");
        pair_ = PairParameters{epsilon, sigma, cutoff, alpha, power};
    }

    void set_bonds(std::vector<double> stiffness, std::vector<double> length)
    {
        const auto valid = [](double x) { return std::isfinite(x) && x >= 0; };
        if (stiffness.empty() || stiffness.size() != length.size() || !std::ranges::all_of(stiffness, valid) ||
            !std::ranges::all_of(length, valid))
            throw std::invalid_argument("HRemd: supply matching finite nonnegative harmonic K and r0 tables");
        stiffness_ = std::move(stiffness);
        length_ = std::move(length);
    }

    void set_neighbor(double cutoff, std::optional<double> skin)
    {
        if (!(std::isfinite(cutoff) && cutoff > 0) || (skin && !(std::isfinite(*skin) && *skin >= 0)) ||
            (pair_ && cutoff < pair_->cutoff))
            throw std::invalid_argument("HRemd: supply a finite NeighborList covering LJSoft with nonnegative skin");
        cutoff_ = cutoff;
        skin_ = skin;
    }

    void validate(const Frame& f, units::Style style) const
    {
        if (!pair_ || !cutoff_)
            throw std::invalid_argument("HRemd: set_evaluator(LJSoft) and set_neighbor(NeighborList) before use");
        if (units::has_frame_units(f))
            units::require_frame_units(f, style);
        for (auto key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
        {
            const auto v = f.span(key);
            for (int i = 0; i < f.nlocal(); ++i)
            {
                if (!std::isfinite(v[i]))
                    throw std::invalid_argument("HRemd: supply finite positions and velocities");
            }
        }
        for (auto key : {kAtom_num_angle, kAtom_num_dihedral, kAtom_num_improper})
        {
            const auto counts = f.span(key);
            for (int i = 0; i < f.nlocal(); ++i)
            {
                if (counts[i])
                    throw std::invalid_argument("HRemd: only harmonic bonds are supported");
            }
        }
        const auto counts = f.span(kAtom_num_bond);
        const auto types = f.span(kAtom_bond_type);
        const auto tags = f.span(kAtom_tag);
        const auto partners = f.span(kAtom_bond_atom);
        for (int i = 0; i < f.nlocal(); ++i)
        {
            if (counts[i] < 0 || counts[i] > types.cols())
                throw std::invalid_argument("HRemd: invalid bond count");
            for (int b = 0; b < counts[i]; ++b)
            {
                if (tags[i] == partners(i, b))
                    throw std::invalid_argument("HRemd: bond endpoints must differ");
                if (types(i, b) < 0 || static_cast<std::size_t>(types(i, b)) >= stiffness_.size())
                    throw std::invalid_argument("HRemd: supply harmonic coefficients for every raw bond type");
            }
        }
    }

    template <class Driver>
    void install(Driver& driver, double lambda, bool bonds) const
    {
        if (!pair_ || !cutoff_)
            throw std::logic_error("HRemd: install requires both LJSoft and NeighborList");
        const auto& p = *pair_;
        NeighborList<> list(*cutoff_, skin_);
        if constexpr (std::is_same_v<Driver, Evaluate>)
            list.forbid_row_reordering();
        driver.set_neighbor(std::move(list));
        PairLJSoft pair(p.epsilon, p.sigma, p.cutoff, p.alpha, p.power);
        pair.set_lambda(lambda);
        driver.set_evaluator(std::move(pair));
        if (bonds && !stiffness_.empty())
            driver.set_evaluator(BondHarmonic{stiffness_, length_});
    }

    void prepare(const std::vector<double>& ladder, std::string_view style)
    {
        trials_.clear();
        for (double lambda : ladder)
        {
            auto& trial = trials_.emplace_back(std::make_unique<Evaluate>());
            trial->set_units(style);
            install(*trial, lambda, false);
            trial->enable_profiling(ProfileLevel::off);
            trial->build();
        }
    }

    double cross_pair(int slot, const Frame& donor)
    {
        Frame trial(donor);
        trial.set_nghost(0);
        trials_[slot]->run(trial);
        return trial.meta.get(kEnergyPair);
    }

    // The common bond terms cancel at each geometry before rounding any totals.
    static Proposal proposal(const Frame& x, const Frame& y, double li_y, double lj_x)
    {
        const double li_x = x.meta.get(kEnergyPair);
        const double lj_y = y.meta.get(kEnergyPair);
        const double bx = x.meta.get(kEnergyBond);
        const double by = y.meta.get(kEnergyBond);
        return {li_x + bx, lj_y + by, li_y + by, lj_x + bx, (lj_x - li_x) + (li_y - lj_y)};
    }
};
} // namespace ATV::cpu::path::internal
