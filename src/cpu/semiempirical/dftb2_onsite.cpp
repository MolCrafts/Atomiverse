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
        if (shell_resolved_scc_)
            throw std::invalid_argument("DFTB2: on-site correction needs atomic SCC");
        if (sk_set_ != DftbSkSet::MioSketch || boundary_ != DftbBoundary::cluster || multiplicity_ != 1 ||
            electronic_temperature_ > 0 || has_hubbard_u() || (d3() && d3()->periodic))
        {
            throw std::invalid_argument(
                "DFTB2: on-site correction needs a restricted mio cluster at 0 K without u_eff or periodic D3");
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
void OnsiteBlocks::prepare(std::span<const int> species, std::span<const DftbOnsiteIntegral> rows)
{
    blocks_.clear();
    blocks_.reserve(species.size());
    std::size_t size = 0;
    for (int z : species)
    {
        const auto row = std::ranges::find(rows, z, &DftbOnsiteIntegral::z);
        if (row == rows.end())
            throw std::invalid_argument("DFTB2: missing on-site integrals for Z=" + std::to_string(z));
        const auto& element = element_row(z);
        const auto k = [&](int i) { return (row->uu_ha[i] + row->ud_ha[i]) * units::kHartreeInEv; };
        const bool hydrogen = element.n_ao == 1;
        blocks_.push_back({size, element.n_val, hydrogen ? 0. : k(1), hydrogen ? 0. : k(3), {}});
        size += hydrogen ? 1 : 10;
    }
    input_.resize(size);
    output_.resize(size);
}

void OnsiteBlocks::seed(std::span<const double> dq)
{
    std::ranges::fill(input_, 0.);
    for (std::size_t a = 0; a < blocks_.size(); ++a)
    {
        auto& b = blocks_[a];
        b.t.fill(0.);
        double* v = input_.data() + b.start;
        if (b.valence == 1)
        {
            v[0] = 1 + dq[a];
        }
        else
        {
            v[0] = 2 + dq[a] / 4;
            v[2] = v[5] = v[9] = (b.valence - 2) / 3 + dq[a] / 4;
        }
    }
}

double OnsiteBlocks::populations(const linalg::RealMatrix& density, const linalg::RealMatrix& overlap,
                                 std::span<const int> ao0)
{
    // Dot contiguous columns of P and S. Only the local blocks of (PS + SP)/2 are needed.
    const int n = ao0.back();
    const auto ps = [&](int i, int j) {
        const double* p = &density(0, i);
        return std::inner_product(p, p + n, &overlap(0, j), 0.);
    };
    double residual = 0;
    std::size_t k = 0;
    for (std::size_t a = 0; a < blocks_.size(); ++a)
    {
        double trace_change = 0;
        for (int j = ao0[a]; j < ao0[a + 1]; ++j)
        {
            for (int i = ao0[a]; i <= j; ++i, ++k)
            {
                output_[k] = i == j ? ps(i, j) : 0.5 * (ps(i, j) + ps(j, i));
                const double change = output_[k] - input_[k];
                residual = std::max(residual, std::abs(change));
                if (i == j)
                    trace_change += change;
            }
        }
        residual = std::max(residual, std::abs(trace_change));
    }
    return residual;
}

void OnsiteBlocks::update(std::span<double> dq, ChargeMixer* mixer)
{
    input_ = mixer ? mixer->next(input_, output_) : output_;
    for (std::size_t a = 0; a < blocks_.size(); ++a)
    {
        auto& b = blocks_[a];
        const double* v = input_.data() + b.start;
        dq[a] = v[0] - b.valence;
        if (b.valence == 1)
            continue;
        const double trace = v[2] + v[5] + v[9];
        dq[a] += trace;
        // Remove the spherical p part. The neutral reference cancels under this projection.
        std::size_t k = 1;
        for (int j = 1; j < 4; ++j)
        {
            for (int i = 0; i <= j; ++i, ++k)
                b.t[4 * i + j] = b.t[4 * j + i] = (i == 0 ? b.sp : b.pp) * (v[k] - (i == j ? trace / 3 : 0.));
        }
    }
}

double OnsiteBlocks::energy() const
{
    double e = 0;
    for (const auto& b : blocks_)
    {
        if (b.valence == 1)
            continue;
        std::size_t k = b.start + 1;
        for (int j = 1; j < 4; ++j)
        {
            for (int i = 0; i <= j; ++i, ++k)
                e += (i == j ? 0.5 : 1.) * b.t[4 * i + j] * input_[k];
        }
    }
    return e;
}

void OnsiteBlocks::add_shift(const linalg::RealMatrix& x, std::span<const int> ao0, double scale,
                             linalg::RealMatrix& target) const
{
    // Each local column panel contributes XT and its transpose. Skip zero rows of the overlap.
    for (std::size_t a = 0; a < blocks_.size(); ++a)
    {
        const int first = ao0[a];
        if (ao0[a + 1] - first == 1)
            continue;
        const auto& t = blocks_[a].t;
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
