/// @file cpu/potentials/agni.cpp
/// @brief Botu and Ramprasad, Phys. Rev. B 92, 094306 (2015) and Tran et al., J. Phys. Chem. C 123, 20715 (2019).
#include "atomiverse/cpu/potentials/agni.h"
#include "atomiverse/core/internal/read_finite.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <numbers>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <xsimd/xsimd.hpp>

#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/neighbor/pair_list.h"

namespace ATV::cpu
{
namespace
{
using Batch = xsimd::batch<double>;
constexpr auto lanes = Batch::size;

bool next_record(std::istream& input, std::istringstream& record)
{
    std::string line;
    while (std::getline(input, line))
    {
        const auto comment = line.find('#');
        if (comment != std::string::npos)
        {
            std::istringstream header(line.substr(comment + 1));
            std::string token;
            while (header >> token)
            {
                if (token == "UNITS:" && (!(header >> token) || token != "metal"))
                {
                    throw std::invalid_argument("AGNI: require UNITS: metal");
                }
            }
            line.resize(comment);
        }
        record.clear();
        record.str(line);
        if (record >> std::ws && !record.eof())
        {
            return true;
        }
    }
    return false;
}

double number(std::istream& record)
{
    double value{};
    if (!detail::read_finite(record, value) || (!record.eof() && !std::isspace(record.peek())))
    {
        throw std::invalid_argument("AGNI: expected a finite number");
    }
    return value;
}

double gaussian_denominator(double width)
{
    const double denominator = 2 * (width * width);
    if (!(width > 0 && denominator > 0 && std::isfinite(denominator) && std::isfinite(1 / denominator)))
    {
        throw std::invalid_argument("AGNI: supply a positive Gaussian width");
    }
    return denominator;
}
} // namespace

AGNI::AGNI(const std::string& text, const std::map<int, std::string>& mapping)
{
    if (mapping.size() != 1 || mapping.begin()->first < 1 || mapping.begin()->first > 118)
    {
        throw std::invalid_argument("AGNI: map one atomic number (1..118) to the model element");
    }
    species_ = mapping.begin()->first;
    std::istringstream input(text);
    const auto count = read_header(input, mapping.begin()->second);
    const auto dim = eta_.size();
    // Even single-digit records need at least one character per feature. Bound allocations by the input.
    if (!count || count > text.size() / (dim + 2) || count + lanes > training_.max_size() / dim)
    {
        throw std::invalid_argument("AGNI: invalid training dimensions");
    }
    read_training(input, count);
}

std::size_t AGNI::read_header(std::istream& input, const std::string& element)
{
    std::istringstream record;
    std::set<std::string> seen;
    std::size_t count{};
    double width{};
    while (next_record(input, record))
    {
        std::string key;
        record >> key;
        if (!seen.insert(key).second)
        {
            throw std::invalid_argument("AGNI: duplicate field " + key);
        }
        if (key == "element" || key == "interaction")
        {
            std::string label;
            if (!(record >> label) || label != element)
            {
                throw std::invalid_argument("AGNI: element and interaction must match the mapped label");
            }
        }
        else if (key == "eta")
        {
            while (record >> std::ws && !record.eof())
            {
                eta_.push_back(number(record));
            }
        }
        else if (key == "generation")
        {
            record >> generation_;
        }
        else if (key == "Rc")
        {
            cutoff_ = number(record);
        }
        else if (key == "gwidth")
        {
            width = number(record);
        }
        else if (key == "sigma")
        {
            kernel_scale_ = -1 / gaussian_denominator(number(record));
        }
        else if (key == "b")
        {
            bias_ = number(record);
        }
        else if (key == "n_train")
        {
            if (!(record >> count))
            {
                throw std::invalid_argument("AGNI: invalid training row count");
            }
        }
        else if (key == "Rs" || key == "neighbors" || key == "lambda")
        {
            number(record);
        }
        else if (key != "endVar" && (key != "n_elements" || number(record) != 1))
        {
            throw std::invalid_argument("AGNI: unknown field or non-elemental model: " + key);
        }
        std::string extra;
        if (record >> extra)
        {
            throw std::invalid_argument("AGNI: invalid field " + key);
        }
        if (key == "endVar")
        {
            break;
        }
    }
    for (const auto* field :
         {"n_elements", "element", "interaction", "generation", "eta", "Rc", "n_train", "sigma", "b", "endVar"})
    {
        if (!seen.contains(field))
        {
            throw std::invalid_argument(std::string("AGNI: missing field ") + field);
        }
    }
    if ((generation_ != 1 && generation_ != 2) || (generation_ == 1 && seen.contains("gwidth")))
    {
        throw std::invalid_argument("AGNI: use generation 1 or generation 2 with gwidth");
    }
    if (cutoff_ <= 0 || !std::isfinite(cutoff_ * cutoff_) || eta_.empty() ||
        std::ranges::any_of(eta_, [](double e) { return e <= 0; }))
    {
        throw std::invalid_argument("AGNI: require positive Rc and eta values");
    }
    if (generation_ == 2)
    {
        radial_denominator_ = gaussian_denominator(width);
        for (const auto e : eta_)
        {
            const double norm = 1 / (e * e * width * std::sqrt(2 * std::numbers::pi));
            if (!(norm > 0 && std::isfinite(norm)))
            {
                throw std::invalid_argument("AGNI: invalid radial normalization");
            }
            normalization_.push_back(norm);
        }
    }
    return count;
}

void AGNI::read_training(std::istream& input, std::size_t count)
{
    std::istringstream record;
    const auto dim = eta_.size();
    const auto padded = (count + lanes - 1) / lanes * lanes;
    weights_.resize(padded);
    training_.resize(padded * dim);
    std::vector<double> row;
    for (std::size_t t = 0; t < count; ++t)
    {
        if (!next_record(input, record))
        {
            throw std::invalid_argument("AGNI: missing training row");
        }
        row.clear();
        while (record >> std::ws && !record.eof())
        {
            row.push_back(number(record));
        }
        if (row.size() != dim + 2 && row.size() != dim + 3)
        {
            throw std::invalid_argument("AGNI: expected [index] features target weight");
        }
        const auto offset = row.size() - dim - 2;
        if (offset && (row.front() < 0 || row.front() != std::floor(row.front())))
        {
            throw std::invalid_argument("AGNI: invalid training index");
        }
        for (std::size_t k = 0; k < dim; ++k)
        {
            training_[(t / lanes * dim + k) * lanes + t % lanes] = row[offset + k];
        }
        weights_[t] = row.back();
    }
    if (next_record(input, record))
    {
        throw std::invalid_argument("AGNI: unexpected extra training rows");
    }
}

void AGNI::build(const BuildContext& ctx)
{
    if (std::string_view(ctx.runtime.units.name()) != "metal")
    {
        throw std::invalid_argument("AGNI: set units to metal");
    }
    const auto team = static_cast<std::size_t>(device::max_team());
    if (eta_.size() > scratch_.max_size() / team / 3)
    {
        throw std::length_error("AGNI: fingerprint scratch exceeds capacity");
    }
    scratch_.resize(3 * eta_.size() * team);
}

void AGNI::launch(const LaunchContext& ctx)
{
    if (!ctx.forces_requested)
    {
        return;
    }
    if (!ctx.runtime.md.full_pair_list)
    {
        throw std::runtime_error("AGNI: install a full neighbor list");
    }
    const auto& frame = ctx.frame;
    if (!frame.has("atoms", kAtom_atomic_number.key))
    {
        throw std::invalid_argument("AGNI: set atomic_number on every atom");
    }
    const auto species = frame.span(kAtom_atomic_number);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        if (species[i] != species_)
        {
            throw std::invalid_argument("AGNI: every atomic_number must match the model");
        }
    }
    if (generation_ == 1)
    {
        evaluate<false>(ctx);
    }
    else
    {
        evaluate<true>(ctx);
    }
}

template <bool Shifted>
void AGNI::evaluate(const LaunchContext& ctx)
{
    const auto& pairs = *ctx.runtime.md.full_pair_list;
    auto& frame = ctx.frame;
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    const auto fx = frame.span(kAtom_fx);
    const auto fy = frame.span(kAtom_fy);
    const auto fz = frame.span(kAtom_fz);
    const auto dim = eta_.size();
    const double limit = cutoff_ * cutoff_;
    // Signed fits amplify roundoff in the fingerprint. Visit spatial cells in z,y,x
    // order, retaining the supplied row order inside a cell. Sorting bounded tiles
    // keeps storage independent of system size and uses only the provider's images.
    std::array<double, 3> inverse_cell{};
    for (int axis = 0; axis < 3; ++axis)
    {
        const double length = frame.box.length(axis);
        const double reach = cutoff_ + ctx.runtime.md.neighbor_skin;
        if (length > 0)
        {
            inverse_cell[axis] = std::max(1., std::floor(2 * length / reach)) / length;
        }
    }
    [[maybe_unused]] const int threads = static_cast<int>(scratch_.size() / (3 * dim));
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
    for (int ii = 0; ii < pairs.inum; ++ii)
    // NOLINTNEXTLINE(openmp-exception-escape): only arithmetic and sorting on preallocated thread-local buffers
    {
        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif
        double* vx = scratch_.data() + 3 * dim * thread;
        double* vy = vx + dim;
        double* vz = vy + dim;
        std::fill_n(vx, 3 * dim, 0.);
        const int i = pairs.ilist[ii];
        const int first = pairs.firstneigh[i];
        constexpr int tile = 256;
        std::array<std::pair<std::array<double, 3>, int>, tile> order;
        for (int begin = 0; begin < pairs.numneigh[i];)
        {
            const int count = std::min(tile, pairs.numneigh[i] - begin);
            for (int n = 0; n < count; ++n)
            {
                const int j = pairs.neighbors[first + begin + n];
                order[n] = {{std::floor(z[j] * inverse_cell[2]), std::floor(y[j] * inverse_cell[1]),
                             std::floor(x[j] * inverse_cell[0])},
                            n};
            }
            std::sort(order.begin(), order.begin() + count);
            for (int n = 0; n < count; ++n)
            {
                const int j = pairs.neighbors[first + begin + order[n].second];
                const double dx = x[i] - x[j];
                const double dy = y[i] - y[j];
                const double dz = z[i] - z[j];
                const double q = dx * dx + dy * dy + dz * dz;
                if (!(q > 0 && q < limit))
                {
                    continue;
                }
                const double r = std::sqrt(q);
                const double cutoff = 0.5 * (1 + std::cos(std::numbers::pi * r / cutoff_));
                const double wx = cutoff * dx / r;
                const double wy = cutoff * dy / r;
                const double wz = cutoff * dz / r;
                for (std::size_t k = 0; k < dim; ++k)
                {
                    double radial{};
                    if constexpr (Shifted)
                    {
                        const double d = r - eta_[k];
                        radial = normalization_[k] * std::exp(-(d * d) / radial_denominator_);
                    }
                    else
                    {
                        radial = std::exp(-eta_[k] * q);
                    }
                    vx[k] += wx * radial;
                    vy[k] += wy * radial;
                    vz[k] += wz * radial;
                }
            }
            begin += count;
        }
        // One lane per training row. Share each feature load across axes and fold in file order
        // to preserve cancellation in the signed weights. Padded lanes have zero weight.
        std::array<double, 3> force{};
        for (std::size_t t = 0; t < weights_.size(); t += lanes)
        {
            Batch sx(0.);
            Batch sy(0.);
            Batch sz(0.);
            for (std::size_t k = 0; k < dim; ++k)
            {
                const Batch ref = Batch::load_unaligned(training_.data() + t * dim + k * lanes);
                const Batch a = Batch(vx[k]) - ref;
                const Batch b = Batch(vy[k]) - ref;
                const Batch c = Batch(vz[k]) - ref;
                sx += a * a;
                sy += b * b;
                sz += c * c;
            }

            std::array<double, lanes> terms{};
            const std::array distances{sx, sy, sz};
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                // A one-ulp change to exp can survive cancellation of large opposite weights.
                (distances[axis] * Batch(kernel_scale_)).store_unaligned(terms.data());
                for (std::size_t lane = 0; lane < lanes; ++lane)
                {
                    force[axis] += weights_[t + lane] * std::exp(terms[lane]);
                }
            }
        }
        fx[i] += force[0] + bias_;
        fy[i] += force[1] + bias_;
        fz[i] += force[2] + bias_;
    }
}
} // namespace ATV::cpu
