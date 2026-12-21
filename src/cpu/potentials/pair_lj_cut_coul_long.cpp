/// @file src/cpu/potentials/pair_lj_cut_coul_long.cpp
/// @brief Fused multi-type LJ + analytic coul/long, one neighbor walk.
#include "atomiverse/cpu/potentials/pair_lj_cut_coul_long.h"

#include "internal/screened_lj_compute.h"
#include <cmath>
#include <limits>
namespace ATV::cpu {
PairLJCutCoulLong::PairLJCutCoulLong(std::vector<LJTypeCoeff> coeffs,
                                     double alpha, double cutoff)
    : Pair(cutoff), alpha_(alpha), cut_coul_(cutoff),
      cut_coulsq_(cutoff * cutoff),
      // Refuses an empty table and a non-positive cutoff.
      table_(std::move(coeffs), cutoff) {
    if (!(alpha > 0.0))
        throw std::invalid_argument("PairLJCutCoulLong: alpha must be > 0");
    refresh_cutoff_();
    set_special_bonds_amber();
}

void PairLJCutCoulLong::refresh_cutoff_() {
    // LAMMPS init_one returns max(cut_lj[i][j], cut_coul); cutforce is the
    // largest of those, and the neighbor list must cover it.
    const double rc = std::max(cut_coul_, table_.max_cutoff());
    cutoff_ = static_cast<AccReal>(rc);
    cut_sq_ = rc * rc;
}

PairLJCutCoulLong& PairLJCutCoulLong::set_type_coeff(const LJTypeCoeff& row) & {
    table_.set_coeff(row);
    refresh_cutoff_();
    return *this;
}

PairLJCutCoulLong PairLJCutCoulLong::set_type_coeff(const LJTypeCoeff& row) && {
    set_type_coeff(row);
    return std::move(*this);
}

PairLJCutCoulLong&
PairLJCutCoulLong::set_r4_attraction(std::vector<R4TypeCoeff> rows) & {
    table_.set_r4(std::move(rows));
    refresh_cutoff_();
    return *this;
}

PairLJCutCoulLong
PairLJCutCoulLong::set_r4_attraction(std::vector<R4TypeCoeff> rows) && {
    set_r4_attraction(std::move(rows));
    return std::move(*this);
}

PairLJCutCoulLong& PairLJCutCoulLong::set_special_bonds_amber() & {
    // LAMMPS `special_bonds amber`
    return set_special_bonds(0.0, 0.0, 0.5, 0.0, 0.0, 5.0 / 6.0);
}

PairLJCutCoulLong PairLJCutCoulLong::set_special_bonds_amber() && {
    set_special_bonds_amber();
    return std::move(*this);
}

PairLJCutCoulLong&
PairLJCutCoulLong::set_special_bonds(double lj12, double lj13, double lj14,
                                     double c12, double c13, double c14) & {
    lj12_ = lj12;
    lj13_ = lj13;
    lj14_ = lj14;
    c12_ = c12;
    c13_ = c13;
    c14_ = c14;
    return *this;
}

PairLJCutCoulLong PairLJCutCoulLong::set_special_bonds(double lj12, double lj13,
                                                       double lj14, double c12,
                                                       double c13,
                                                       double c14) && {
    set_special_bonds(lj12, lj13, lj14, c12, c13, c14);
    return std::move(*this);
}

PairLJCutCoulLong& PairLJCutCoulLong::set_compute_stress(bool on) & {
    compute_stress_ = on;
    return *this;
}
PairLJCutCoulLong PairLJCutCoulLong::set_compute_stress(bool on) && {
    compute_stress_ = on;
    return std::move(*this);
}

PairLJCutCoulLong& PairLJCutCoulLong::set_energy_shift(bool on) & {
    energy_shift_ = on;
    return *this;
}
PairLJCutCoulLong PairLJCutCoulLong::set_energy_shift(bool on) && {
    energy_shift_ = on;
    return std::move(*this);
}

PairLJCutCoulLong& PairLJCutCoulLong::set_tail_correction(bool on) & {
    tail_ = on;
    walk_.invalidate_tail();
    return *this;
}
PairLJCutCoulLong PairLJCutCoulLong::set_tail_correction(bool on) && {
    set_tail_correction(on);
    return std::move(*this);
}

PairLJCutCoulLong& PairLJCutCoulLong::set_force_switch(double inner) & {
    if (!std::isfinite(inner) || inner < 0)
        throw std::invalid_argument(
            "PairLJCutCoulLong: force-switch radius must be finite and >= 0");
    switch_inner_ = inner;
    return *this;
}
PairLJCutCoulLong PairLJCutCoulLong::set_force_switch(double inner) && {
    set_force_switch(inner);
    return std::move(*this);
}

void PairLJCutCoulLong::build(const BuildContext& ctx) {
    // The table must span every type the Frame carries; a type no row
    // names has no LJ site.
    const int* type = ctx.frame.span(kAtom_type);
    int max_type = -1;
    for (int i = 0; i < ctx.frame.nlocal(); ++i) {
        if (type[i] < 0)
            throw std::runtime_error(
                "PairLJCutCoulLong: atom types must be >= 0");
        max_type = std::max(max_type, type[i]);
    }
    if (max_type == std::numeric_limits<int>::max())
        throw std::invalid_argument(
            "PairLJCutCoulLong: type count exceeds the integer range");
    const bool switched = switch_inner_ > 0;
    if (switched && tail_)
        throw std::invalid_argument("PairLJCutCoulLong: the LJ tail correction "
                                    "assumes a hard cutoff; drop it or the "
                                    "force switch");
    // The switch polynomial zeroes the energy at the cutoff itself.
    table_.build(max_type + 1, energy_shift_ && !switched);
    switch_pairs_.clear();
    if (switched) {
        // GROMACS force switch per inverse power p of U = C r⁻ᵖ (Abraham et
        // al., GROMACS manual "Modified non-bonded interactions"):
        // A = −p C ((p+4) r_c − (p+1) r₁) / (r_c^{p+2} (r_c − r₁)²),
        // B =  p C ((p+3) r_c − (p+1) r₁) / (r_c^{p+2} (r_c − r₁)³),
        // offset = −C r_c⁻ᵖ + A w³/3 + B w⁴/4 with w = r_c − r₁.
        switch_pairs_.reserve(table_.pairs().size());
        for (const LJPairCoeff& row : table_.pairs()) {
            internal::LJForceSwitch sw;
            if (row.epsilon != 0 && row.cut_lj > 0) {
                const double rc = row.cut_lj, r1 = switch_inner_, w = rc - r1;
                if (!(w > 0))
                    throw std::invalid_argument(
                        "PairLJCutCoulLong: force-switch radius must lie "
                        "below every active LJ cutoff");
                for (const int p : {12, 6}) {
                    const double c = p == 12 ? row.lj3 : -row.lj4;
                    const double at_cut = c / std::pow(rc, p);
                    const double a = -p * at_cut * ((p + 4) * rc - (p + 1) * r1)
                                     / (rc * rc * w * w);
                    const double b = p * at_cut * ((p + 3) * rc - (p + 1) * r1)
                                     / (rc * rc * w * w * w);
                    sw.quadratic_force += a;
                    sw.cubic_force += b;
                    sw.energy_offset +=
                        -at_cut + w * w * w * (a / 3 + b * w / 4);
                }
            }
            switch_pairs_.push_back(sw);
        }
    }
    walk_.build(ctx, {lj12_, lj13_, lj14_}, {c12_, c13_, c14_}, switched);
}
void PairLJCutCoulLong::compute(const LaunchContext& ctx) {
    walk_.compute(
        ctx, table_, alpha_, cut_coulsq_, cut_sq_, compute_stress_, tail_,
        [](double r6inv) { return r6inv; },
        switch_pairs_.empty() ? nullptr : switch_pairs_.data(), switch_inner_);
}
void PairLJCutCoulLong::destroy(const DestroyContext&) { walk_.destroy(); }
std::size_t PairLJCutCoulLong::memory_bytes() const {
    return walk_.memory_bytes()
           + switch_pairs_.capacity() * sizeof(internal::LJForceSwitch);
}
} // namespace ATV::cpu
