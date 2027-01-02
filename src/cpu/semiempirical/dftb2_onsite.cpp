/// @file src/cpu/semiempirical/dftb2_onsite.cpp
/// @brief Domínguez, Niehaus and Frauenheim, J. Phys. Chem. A 119 (2015), 3535–3544.
#include "dftb2_onsite.h"
#include "dftb2_workspace.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "atomiverse/core/unit_constants.h"

namespace ATV::cpu::semiempirical
{
void DFTB2::set_onsite_correction(std::optional<std::vector<DftbOnsiteIntegral>> rows)
{
    if (rows)
    {
        if (range_separation_)
            throw std::invalid_argument("LC-DFTB does not support on-site corrections");
        if (!hubbard_correction_.empty())
            throw std::invalid_argument("DFTB2: remove FLL before setting on-site integrals");
        if (shell_resolved_scc_)
            throw std::invalid_argument("DFTB2: on-site correction needs atomic SCC");
        if (boundary_ == DftbBoundary::lattice &&
            (charge_ != 0 || multiplicity_ != 1 || electronic_temperature_ > 0 || !k_points_.is_gamma_only()))
            throw std::invalid_argument("DFTB2: periodic on-site correction needs a neutral singlet Gamma cell at 0 K");
        if (multiplicity_ != 1 && electronic_temperature_ > 0)
            throw std::invalid_argument("DFTB2: open-shell on-site correction requires 0 K");
        if (sk_set_ != DftbSkSet::MioSketch || has_hubbard_u() || (d3() && d3()->periodic))
        {
            throw std::invalid_argument("DFTB2: on-site correction needs mio without u_eff or periodic D3");
        }
        if (rows->empty())
            throw std::invalid_argument("DFTB2: provide on-site integrals for each species");
        for (const auto& row : *rows)
        {
            if (std::ranges::find(basis_data::kDftbElements, row.z, &basis_data::DftbElementRow::z) ==
                    std::end(basis_data::kDftbElements) ||
                std::ranges::count(*rows, row.z, &DftbOnsiteIntegral::z) != 1)
                throw std::invalid_argument("DFTB2: on-site rows need unique H, C, N or O atomic numbers");
            const std::size_t size = row.z == 1 ? 1 : 4;
            for (const auto* m : {&row.uu_ha, &row.ud_ha})
            {
                if (m->size() != size || m->front() != 0 || (size == 4 && (*m)[1] != (*m)[2]) ||
                    !std::ranges::all_of(*m, [](double v) { return std::isfinite(v); }))
                {
                    throw std::invalid_argument(
                        "DFTB2: each on-site matrix must be complete, finite, symmetric and have zero ss");
                }
            }
        }
    }
    const auto same_row = [](const auto& a, const auto& b) {
        return a.z == b.z && a.uu_ha == b.uu_ha && a.ud_ha == b.ud_ha;
    };
    if (rows.has_value() != onsite_.has_value() || (rows && !std::ranges::is_permutation(*rows, *onsite_, same_row)))
        invalidate_results();
    onsite_ = std::move(rows);
    workspace_->onsite.reset();
    workspace_->spin_species.clear();
    reset_predictor();
}

namespace internal::dftb2
{
void OnsiteBlocks::prepare(std::span<const int> species, std::span<const DftbOnsiteIntegral> rows,
                           const std::map<int, std::pair<std::string, double>>& blocks, bool shell_scc, bool polarized,
                           bool shell_spin)
{
    fll_ = !blocks.empty();
    shell_scc_ = shell_scc;
    shell_spin_ = shell_spin;
    spin_blocks_.clear();
    if (polarized)
        spin_blocks_.reserve(species.size());
    blocks_.clear();
    blocks_.reserve(species.size());
    std::size_t size = 0;
    for (int z : species)
    {
        const auto& element = element_row(z);
        auto& b = blocks_.emplace_back(Block{size, element.n_ao, element.n_val});
        size += element.n_ao == 1 ? 1 : 10;
        if (fll_)
        {
            if (const auto row = blocks.find(z); row != blocks.end())
            {
                const auto& [shell, u] = row->second;
                b.ss = shell == "p" ? 0. : u;
                b.sp = shell == "sp" ? u : 0.;
                b.pp = shell == "s" ? 0. : u;
            }
        }
        else
        {
            const auto row = std::ranges::find(rows, z, &DftbOnsiteIntegral::z);
            if (row == rows.end())
                throw std::invalid_argument("DFTB2: missing on-site integrals for Z=" + std::to_string(z));
            // The spin sum and difference diagonalize the two-spin kernel.
            const auto integrals = [&](Block& block, double sign) {
                if (element.n_ao == 1)
                    return;
                block.sp = (row->uu_ha[1] + sign * row->ud_ha[1]) * units::kHartreeInEv;
                block.pp = (row->uu_ha[3] + sign * row->ud_ha[3]) * units::kHartreeInEv;
            };
            integrals(b, 1.);
            if (polarized)
                integrals(spin_blocks_.emplace_back(Block{b.start, b.orbitals}), -1.);
        }
    }
    // Mix the total and spin blocks together, in two consecutive halves.
    for (auto& spin : spin_blocks_)
        spin.start += size;
    if (polarized)
        size *= 2;
    input_.resize(size);
    output_.resize(size);
}

void OnsiteBlocks::seed(std::span<const double> dq)
{
    std::ranges::fill(input_, 0.);
    std::size_t site = 0;
    for (auto& b : blocks_)
    {
        b.t.fill(0.);
        double* v = input_.data() + b.start;
        const double q = dq[site++];
        if (b.orbitals == 1)
        {
            v[0] = 1 + q;
        }
        else
        {
            v[0] = 2 + (shell_scc_ ? q : q / 4);
            v[2] = v[5] = v[9] = (b.valence - 2) / 3 + (shell_scc_ ? dq[site++] / 3 : q / 4);
        }
        if (fll_)
            fll_shift(b, v);
    }
    for (auto& b : spin_blocks_)
    {
        b.t.fill(0.);
        double* v = input_.data() + b.start;
        if (b.orbitals == 1 || shell_spin_)
            v[0] = dq[site++];
        if (b.orbitals > 1)
            v[2] = v[5] = v[9] = dq[site++] / 3;
    }
}

double OnsiteBlocks::populations(const linalg::RealMatrix& density, const linalg::RealMatrix& overlap,
                                 std::span<const int> ao0, const linalg::RealMatrix* beta)
{
    // Dot contiguous columns of P and S. Only the local blocks of (PS + SP)/2 are needed.
    const int n = ao0.back();
    const auto ps = [&](const auto& matrix, int i, int j) {
        const double* p = &matrix(0, i);
        return std::inner_product(p, p + n, &overlap(0, j), 0.);
    };
    const auto entry = [&](const auto& matrix, int i, int j) {
        return i == j ? ps(matrix, i, j) : 0.5 * (ps(matrix, i, j) + ps(matrix, j, i));
    };
    double residual = 0;
    std::size_t k = 0;
    for (std::size_t a = 0; a < blocks_.size(); ++a)
    {
        const auto& b = blocks_[a];
        double trace_change = 0;
        double spin_change = 0;
        const std::size_t first = k;
        for (int j = ao0[a]; j < ao0[a + 1]; ++j)
        {
            for (int i = ao0[a]; i <= j; ++i, ++k)
            {
                const bool s = i == ao0[a];
                const bool active = !fll_ || (j == ao0[a] ? b.ss : (s ? b.sp : b.pp)) != 0.;
                if (!active && i != j)
                {
                    output_[k] = 0.;
                    continue;
                }
                output_[k] = entry(density, i, j);
                if (beta)
                {
                    const double down = entry(*beta, i, j);
                    const auto m = k + input_.size() / 2;
                    output_[m] = output_[k] - down;
                    output_[k] += down;
                    const double delta = output_[m] - input_[m];
                    residual = std::max(residual, std::abs(delta));
                    if (i == j)
                        spin_change += delta;
                }
                const double change = output_[k] - input_[k];
                if (active || (shell_scc_ && s))
                    residual = std::max(residual, std::abs(change));
                if (i == j)
                    trace_change += change;
            }
        }
        residual = std::max({residual, std::abs(trace_change), std::abs(spin_change)});
        if (beta && shell_spin_)
        {
            const auto m = first + input_.size() / 2;
            residual = std::max(residual, std::abs(spin_change - (output_[m] - input_[m])));
        }
        if (shell_scc_)
            residual = std::max(residual, std::abs(trace_change - (output_[first] - input_[first])));
    }
    return residual;
}

void OnsiteBlocks::update(std::span<double> dq, ChargeMixer* mixer)
{
    // A degenerate, uncorrected p shell can rotate between iterations. Only
    // its trace enters SCC. Mix just the total atom population if neither
    // shell is resolved. Keep the accepted output intact for reporting.
    if (mixer && fll_)
    {
        for (const auto& b : blocks_)
        {
            if (b.orbitals == 1 || b.pp != 0.)
                continue;
            for (auto* v : {input_.data() + b.start, output_.data() + b.start})
            {
                const double p = v[2] + v[5] + v[9];
                v[2] = v[5] = v[9] = 0.;
                v[shell_scc_ || b.ss != 0. ? 2 : 0] += p;
            }
        }
    }
    input_ = mixer ? mixer->next(input_, output_) : output_;
    std::size_t site = 0;
    const auto project = [&](Block& b, bool split) {
        const double* v = input_.data() + b.start;
        const double trace = b.orbitals == 1 ? 0. : v[2] + v[5] + v[9];
        if (split && b.orbitals != 1)
        {
            const double s_ref = b.valence == 0 ? 0 : 2;
            dq[site++] = v[0] - s_ref;
            dq[site++] = trace - (b.valence - s_ref);
        }
        else
        {
            dq[site++] = v[0] - b.valence + trace;
        }
        if (fll_)
        {
            fll_shift(b, v);
            return;
        }
        if (b.orbitals == 1)
            return;
        // Remove the spherical p part. The neutral reference cancels under this projection.
        std::size_t k = 1;
        for (int j = 1; j < 4; ++j)
        {
            for (int i = 0; i <= j; ++i, ++k)
                b.t[4 * i + j] = b.t[4 * j + i] = (i == 0 ? b.sp : b.pp) * (v[k] - (i == j ? trace / 3 : 0.));
        }
    };
    for (auto& b : blocks_)
        project(b, shell_scc_);
    for (auto& b : spin_blocks_)
        project(b, shell_spin_);
}

double OnsiteBlocks::energy() const
{
    double e = 0;
    for (const auto* channel : {&blocks_, &spin_blocks_})
    {
        for (const auto& b : *channel)
        {
            std::size_t k = b.start;
            for (int j = 0; j < b.orbitals; ++j)
            {
                for (int i = 0; i <= j; ++i, ++k)
                {
                    e += (i == j ? 0.5 : 1.) * b.t[4 * i + j] * input_[k];
                    // FLL has a linear term. Half the potential contraction misses U Tr(Q)/4.
                    if (fll_ && i == j)
                        e += 0.25 * (i == 0 ? b.ss : b.pp) * input_[k];
                }
            }
        }
    }
    return e;
}

void OnsiteBlocks::add_shift(const linalg::RealMatrix& x, std::span<const int> ao0, double scale,
                             linalg::RealMatrix& target, bool beta) const
{
    // Each local column panel contributes XT and its transpose. Skip zero rows of the overlap.
    for (std::size_t a = 0; a < blocks_.size(); ++a)
    {
        const int first = ao0[a];
        auto t = blocks_[a].t;
        if (!spin_blocks_.empty())
        {
            const auto& m = spin_blocks_[a].t;
            for (std::size_t i = 0; i < t.size(); ++i)
                t[i] += beta ? -m[i] : m[i];
        }
        if (ao0[a + 1] - first == 1)
        {
            if (t[0] != 0.)
            {
                for (int r = 0; r < ao0.back(); ++r)
                {
                    const double v = scale * x(r, first) * t[0];
                    target(r, first) += v;
                    target(first, r) += v;
                }
            }
            continue;
        }
        for (int r = 0; r < ao0.back(); ++r)
        {
            const double s = x(r, first);
            const double px = x(r, first + 1);
            const double py = x(r, first + 2);
            const double pz = x(r, first + 3);
            if (s == 0 && px == 0 && py == 0 && pz == 0)
                continue;
            for (int i = 0; i < 4; ++i)
            {
                const double v = scale * (s * t[i] + px * t[4 + i] + py * t[8 + i] + pz * t[12 + i]);
                target(r, first + i) += v;
                target(first + i, r) += v;
            }
        }
    }
}
} // namespace internal::dftb2
} // namespace ATV::cpu::semiempirical
