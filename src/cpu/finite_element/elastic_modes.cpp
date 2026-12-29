#include "atomiverse/cpu/finite_element/elastic_modes.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include <xtensor/generators/xbuilder.hpp>

#include "atomiverse/cpu/finite_element/assembly.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"

namespace ATV::cpu::fem
{

ElasticModes::ElasticModes(double density) : density_(density)
{
    if (!(density > 0) || !std::isfinite(density))
        throw std::invalid_argument("ElasticModes needs a positive finite density");
}

void ElasticModes::set_element(std::shared_ptr<const Element> element)
{
    if (!element)
        throw std::invalid_argument("ElasticModes requires an element");
    element_ = std::move(element);
}

void ElasticModes::set_weak_form(std::shared_ptr<const WeakForm> weak_form)
{
    if (!dynamic_cast<const AxialBar*>(weak_form.get()) && !dynamic_cast<const Elasticity*>(weak_form.get()))
        throw std::invalid_argument("ElasticModes requires AxialBar or Elasticity");
    weak_form_ = std::move(weak_form);
}

std::span<const Unknown> ElasticModes::unknowns() const
{
    if (!weak_form_)
        throw std::logic_error("ElasticModes: call set_weak_form first");
    return weak_form_->unknowns();
}

std::pair<std::vector<double>, std::vector<double>> ElasticModes::run(const Frame& frame) const
{
    if (!element_)
        throw std::logic_error("ElasticModes: call set_element first");
    const auto fields = unknowns();
    const std::size_t width = fields.size();
    if (width == 1)
    {
        if (!dynamic_cast<const LinearSegment*>(element_.get()))
            throw std::invalid_argument("ElasticModes: use LinearSegment with AxialBar");
        for_each_element(frame, *element_, [](int, std::span<const int>, std::span<const Vec3> p) {
            if (p[0].y() != p[1].y() || p[0].z() != p[1].z())
                throw std::invalid_argument("ElasticModes: align each bar segment with the x axis");
        });
    }
    else if (element_->dimension() != 3)
    {
        throw std::invalid_argument("ElasticModes: use a volume element with Elasticity");
    }

    // Free bodies are allowed. Each nonzero hold removes just one component.
    const std::size_t nodes = frame.block("nodes").rows();
    if (nodes > std::numeric_limits<int>::max() / width)
        throw std::length_error("ElasticModes: too many displacement components");
    std::vector<int> equation(nodes * width);
    for (std::size_t i = 0; i < width; ++i)
    {
        (void)frame.span(fields[i].value);
        (void)frame.span(fields[i].load);
        const auto held = frame.span(fields[i].held);
        for (std::size_t n = 0; n < nodes; ++n)
            equation[n * width + i] = held[n] != 0 ? -1 : 0;
    }
    int free_count = 0;
    for (int& row : equation)
    {
        if (row == 0)
            row = free_count++;
    }
    if (free_count == 0)
        throw std::invalid_argument("ElasticModes: leave at least one displacement component free");

    // DSYEVD with eigenvectors needs 1 + 6f + 2f² doubles and 3 + 5f integers.
    const std::uint64_t f = free_count;
    const auto workspace = 1 + 6 * f + 2 * f * f;
    if (workspace > std::numeric_limits<int>::max())
        throw std::length_error("ElasticModes: dense eigensolver workspace exceeds the integer limit");

    const auto k = stiffness(frame, *element_, *weak_form_);
    auto inverse_root = lumped_mass(frame, *element_, density_);
    for (double& mass : inverse_root)
    {
        if (!(mass > 0) || !std::isfinite(mass))
            throw std::invalid_argument("ElasticModes: every node needs positive finite mass");
        mass = 1 / std::sqrt(mass);
    }

    // A = M_f^(-1/2) K_ff M_f^(-1/2). Both triangles are stored in K, so
    // each sparse row supplies one contiguous lower column and its norm sum.
    linalg::RealMatrix a = xt::zeros<double>({free_count, free_count});
    double norm = 0;
    for (int r = 0; r < k.size(); ++r)
    {
        const int i = equation[r];
        double sum = 0;
        k.for_row(r, [&](int c, double entry) {
            if (!std::isfinite(entry))
                throw std::invalid_argument("ElasticModes: nonfinite stiffness");
            const int j = equation[c];
            if (i < 0 || j < 0)
                return;
            const double value = inverse_root[r / width] * entry * inverse_root[c / width];
            sum += std::abs(value);
            if (j >= i)
                a(j, i) = value;
        });
        if (!std::isfinite(sum))
            throw std::invalid_argument("ElasticModes: nonfinite mass-weighted stiffness");
        norm = std::max(norm, sum);
    }

    std::vector<double> omega(f);
    {
        const int lw = static_cast<int>(workspace);
        const int liw = 3 + 5 * free_count;
        std::vector<double> work(lw);
        std::vector<int> iwork(liw);
        int info = 0;
        dsyevd_("V", "L", &free_count, a.data(), &free_count, omega.data(), work.data(), &lw, iwork.data(), &liw,
                &info);
        if (info != 0)
            throw std::runtime_error("ElasticModes: eigensolver failed with info " + std::to_string(info));
    }

    // Allow roundoff on either side of zero at the backward error scale.
    // A column q of the orthogonal eigenbasis gives φ = M_f^(-1/2) q.
    const double tolerance = 8 * std::numeric_limits<double>::epsilon() * free_count * norm;
    std::vector<double> modes(f * equation.size());
    for (int mode = 0; mode < free_count; ++mode)
    {
        const double lambda = omega[mode];
        if (!std::isfinite(lambda) || lambda < -tolerance)
            throw std::runtime_error("ElasticModes: nonfinite or negative squared frequency");
        omega[mode] = lambda <= tolerance ? 0 : std::sqrt(lambda);
        for (std::size_t r = 0; r < equation.size(); ++r)
        {
            if (const int i = equation[r]; i >= 0)
                modes[mode * equation.size() + r] = inverse_root[r / width] * a(i, mode);
        }
    }
    return {std::move(omega), std::move(modes)};
}

} // namespace ATV::cpu::fem
