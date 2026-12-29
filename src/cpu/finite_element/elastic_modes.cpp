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

namespace
{

// Overwrite the mass-weighted stiffness with its orthonormal eigenvectors.
// A leading column with zeros below the first subdiagonal needs no
// Householder reflector. Reduce only the remaining t by t block: its
// first coordinate is fixed by Q, so the coupling to the prefix survives.
// This costs O(t³) for reduction and O(f t²) to lift all f eigenvectors.
std::vector<double> solve_modes(linalg::RealMatrix& a, int first, double norm)
{
    const int free_count = static_cast<int>(a.shape()[0]);
    // As in DSYEVD, keep the matrix in the safe range for reduction.
    const double small = std::sqrt(std::numeric_limits<double>::min() / std::numeric_limits<double>::epsilon());
    const bool rescale = norm > 0 && (norm < small || norm > 1 / small);
    if (rescale)
    {
        for (double& value : a)
            value /= norm;
    }

    const int tail = free_count - first;
    // Split the DSYEVD workspace into eigenvectors, the off-diagonal,
    // reflector coefficients and DSTEDC scratch (1 + 4f + f²).
    auto vectors = linalg::RealMatrix::from_shape(a.shape());
    const int lw = 1 + 4 * free_count + free_count * free_count;
    const int liw = 3 + 5 * free_count;
    std::vector<double> omega(free_count);
    std::vector<double> off_diagonal(free_count);
    std::vector<double> tau(tail);
    std::vector<double> work(lw);
    std::vector<int> iwork(liw);
    for (int i = 0; i < first; ++i)
    {
        omega[i] = a(i, i);
        if (i + 1 < free_count)
            off_diagonal[i] = a(i + 1, i);
    }
    int info = 0;
    if (tail > 0)
    {
        dsytrd_("L", &tail, &a(first, first), &free_count, omega.data() + first, off_diagonal.data() + first,
                tau.data(), work.data(), &lw, &info);
    }
    if (info == 0)
    {
        dstedc_("I", &free_count, omega.data(), off_diagonal.data(), vectors.data(), &free_count, work.data(), &lw,
                iwork.data(), &liw, &info);
    }
    if (info == 0 && tail > 0)
    {
        dormtr_("L", "L", "N", &tail, &free_count, &a(first, first), &free_count, tau.data(), &vectors(first, 0),
                &free_count, work.data(), &lw, &info);
    }
    if (info != 0)
        throw std::runtime_error("ElasticModes: eigensolver failed with info " + std::to_string(info));
    a = std::move(vectors);

    // Allow roundoff on either side of zero at the backward error scale.
    const double tolerance = 8 * std::numeric_limits<double>::epsilon() * free_count * norm;
    for (double& value : omega)
    {
        if (rescale)
            value *= norm;
        if (!std::isfinite(value) || value < -tolerance)
            throw std::runtime_error("ElasticModes: nonfinite or negative squared frequency");
        value = value <= tolerance ? 0 : std::sqrt(value);
    }
    return omega;
}

} // namespace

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
    int first = free_count;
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
            if (j > i + 1 && value != 0)
                first = std::min(first, i);
        });
        if (!std::isfinite(sum))
            throw std::invalid_argument("ElasticModes: nonfinite mass-weighted stiffness");
        norm = std::max(norm, sum);
    }

    // A column q of the orthogonal eigenbasis gives φ = M_f^(-1/2) q.
    auto omega = solve_modes(a, first, norm);
    std::vector<double> modes(f * equation.size());
    for (int mode = 0; mode < free_count; ++mode)
    {
        for (std::size_t r = 0; r < equation.size(); ++r)
        {
            if (const int i = equation[r]; i >= 0)
                modes[mode * equation.size() + r] = inverse_root[r / width] * a(i, mode);
        }
    }
    return {std::move(omega), std::move(modes)};
}

} // namespace ATV::cpu::fem
