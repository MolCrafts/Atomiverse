#include "atomiverse/cpu/finite_element/j2_plasticity.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

#include <xtensor/generators/xbuilder.hpp>

#include "atomiverse/cpu/finite_element/assembly.h"
#include "atomiverse/cpu/finite_element/internal/j2_return.h"
#include "atomiverse/cpu/finite_element/internal/number_equations.h"

namespace ATV::cpu::fem
{
namespace
{
using internal::Tensor;
constexpr auto& kFields = Elasticity::kUnknowns;

// One column of B per displacement. Each shear is half a displacement
// derivative because contract() counts both off-diagonal entries.
void strain_columns(std::span<const Vec3> gradient, std::span<Tensor> columns)
{
    for (std::size_t a = 0; a < gradient.size(); ++a)
    {
        const Vec3& g = gradient[a];
        columns[3 * a] = {g[0], 0, 0, g[1] / 2, 0, g[2] / 2};
        columns[3 * a + 1] = {0, g[1], 0, g[0] / 2, g[2] / 2, 0};
        columns[3 * a + 2] = {0, 0, g[2], 0, g[1] / 2, g[0] / 2};
    }
}

// Point fields remain columnar. Only the six entries needed for the
// current material calculation are gathered.
struct PointFields
{
    std::array<const double*, 6> previous{};
    const double* alpha;
    std::array<double*, 6> plastic{}, stress{};
    double* next_alpha;
};

PointFields point_fields(const Block& accepted, Block& trial)
{
    for (const auto& key : internal::kStress)
        if (!trial.contains(key.key))
            trial.insert(key.key, {.dtype = key.dtype});
    PointFields fields{};
    const auto scalar = [](auto& block, const auto& key) {
        const auto values = block.span(key);
        if (values.cols() != 1)
            throw std::invalid_argument("J2Plasticity: supply one scalar per integration point in each j2 column");
        return values.data();
    };
    fields.alpha = scalar(accepted, internal::kAlpha);
    fields.next_alpha = scalar(trial, internal::kAlpha);
    for (int i = 0; i < 6; ++i)
    {
        fields.previous[i] = scalar(accepted, internal::kPlastic[i]);
        fields.plastic[i] = scalar(trial, internal::kPlastic[i]);
        fields.stress[i] = scalar(trial, internal::kStress[i]);
    }
    for (int p = 0; p < accepted.rows(); ++p)
    {
        double trace = 0;
        double scale = 1;
        for (int i = 0; i < 6; ++i)
        {
            const double value = fields.previous[i][p];
            if (!std::isfinite(value))
                throw std::invalid_argument("J2Plasticity: supply finite plastic strains");
            if (i < 3)
                trace += value;
            scale = std::max(scale, std::abs(value));
        }
        if (!std::isfinite(fields.alpha[p]) || fields.alpha[p] < 0 ||
            std::abs(trace) > 64 * std::numeric_limits<double>::epsilon() * scale)
            throw std::invalid_argument(
                "J2Plasticity: supply deviatoric plastic strain and nonnegative finite equivalent plastic strain");
    }
    return fields;
}

double norm(const linalg::RealVector& values)
{
    double result = 0;
    for (const double value : values)
        result = std::hypot(result, value);
    return result;
}

} // namespace

J2Plasticity::J2Plasticity(double youngs_modulus, double poisson_ratio, double yield_stress, double hardening_modulus,
                           double tol, int max_iter)
    : youngs_modulus_(youngs_modulus), poisson_ratio_(poisson_ratio), yield_stress_(yield_stress),
      hardening_modulus_(hardening_modulus), tol_(tol), max_iter_(max_iter)
{
    const Elasticity elastic(youngs_modulus, poisson_ratio);
    const auto positive = [](double x) { return x > 0 && std::isfinite(x); };
    if (!positive(yield_stress) || !positive(hardening_modulus) || !positive(tol) || max_iter <= 0 ||
        !positive(elastic.bulk_modulus()) ||
        !positive(3 * (youngs_modulus / (2 * (1 + poisson_ratio))) + hardening_modulus))
        throw std::invalid_argument(
            "J2Plasticity: use positive finite moduli, yield stress, tolerance and correction limit");
}

void J2Plasticity::set_element(std::shared_ptr<const Element> element)
{
    const auto* hex = dynamic_cast<const LinearHexahedron*>(element.get());
    if (!element || element->dimension() != 3 || (hex && hex->strain() != HexahedronStrain::Standard))
        throw std::invalid_argument("J2Plasticity: select a standard three-dimensional displacement element");
    element_ = std::move(element);
}

void J2Plasticity::set_linear_solver(std::shared_ptr<const LinearSolver> linear_solver)
{
    if (!linear_solver)
        throw std::invalid_argument("J2Plasticity: supply a linear solver");
    linear_solver_ = std::move(linear_solver);
}

double J2Plasticity::run(Frame& frame) const
{
    if (!element_ || !linear_solver_)
        throw std::logic_error("J2Plasticity: call set_element and set_linear_solver before run");
    const Frame& input = frame;
    const int nodes = input.block("nodes").rows();
    const int elements = input.block("elements").rows();
    const std::size_t points = element_->points().size();
    const std::size_t size = element_->nodes().size();
    if (nodes <= 0 || elements <= 0 || size > static_cast<std::size_t>(nodes) ||
        points > static_cast<std::size_t>(std::numeric_limits<int>::max() / elements) ||
        static_cast<std::size_t>(input.block("j2").rows()) != elements * points)
        throw std::invalid_argument("J2Plasticity: supply a nonempty solid mesh and one j2 row per integration point");
    const auto equation = internal::number_equations(input, kFields);
    const std::size_t free_count = std::count_if(equation.begin(), equation.end(), [](int row) { return row >= 0; });
    std::vector<double> u(equation.size());
    linalg::RealVector load = xt::zeros<double>({free_count});
    for (int i = 0; i < 3; ++i)
    {
        const auto values = input.span(kFields[i].value);
        const auto forces = input.span(kFields[i].load);
        const auto positions = input.span(kNodePosition[i]);
        if (values.cols() != 1 || forces.cols() != 1 || positions.cols() != 1)
            throw std::invalid_argument("J2Plasticity: each nodal field must be a scalar");
        for (int n = 0; n < nodes; ++n)
        {
            if (!std::isfinite(values[n]) || !std::isfinite(forces[n]) || !std::isfinite(positions[n]))
                throw std::invalid_argument("J2Plasticity: supply finite coordinates, displacements and loads");
            const int dof = 3 * n + i;
            u[dof] = values[n];
            if (equation[dof] >= 0)
                load(equation[dof]) = forces[n];
        }
    }

    // Geometry is fixed for this increment only. Keep physical gradients
    // instead of the much larger strain matrices at all quadrature points.
    Block trial = input.block("j2");
    const auto fields = point_fields(input.block("j2"), trial);
    std::vector<Vec3> gradients;
    std::vector<double> weights;
    std::vector<int> dofs;
    std::vector<bool> used(nodes);
    const std::size_t width = 3 * size;
    gradients.reserve(size * points * elements);
    weights.reserve(points * elements);
    dofs.reserve(width * elements);
    double volume = 0;
    for_each_element(input, *element_, [&](int, std::span<const int> indices, std::span<const Vec3> position) {
        for (const int node : indices)
        {
            used[node] = true;
            for (int i = 0; i < 3; ++i)
                dofs.push_back(3 * node + i);
        }
        if (!integrate(*element_, position, [&](std::span<const Vec3> gradient, double weight) {
                if (!(weight > 0))
                    throw std::invalid_argument("J2Plasticity: expected positive quadrature weights");
                gradients.insert(gradients.end(), gradient.begin(), gradient.end());
                weights.push_back(weight);
                volume += weight;
            }))
            throw std::invalid_argument("J2Plasticity: flat or inverted solid element");
    });
    if (std::ranges::find(used, false) != used.end())
        throw std::invalid_argument("J2Plasticity: each node must belong to an element");
    const double applied = norm(load);
    const double scale = applied > 0 ? applied : yield_stress_ * std::pow(volume, 2.0 / 3);
    if (!std::isfinite(volume) || !(scale > 0) || !std::isfinite(scale))
        throw std::invalid_argument("J2Plasticity: nonfinite volume or invalid force scale");

    const double bulk = Elasticity(youngs_modulus_, poisson_ratio_).bulk_modulus();
    const double shear = youngs_modulus_ / (2 * (1 + poisson_ratio_));
    std::vector<std::map<int, double>> rows(free_count);
    std::vector<Tensor> b(width);
    std::vector<double> matrix(width * width);
    linalg::RealVector imbalance = load;
    for (int iteration = 0;; ++iteration)
    {
        imbalance = load;
        for (auto& row : rows)
            for (auto& entry : row)
                entry.second = 0;
        for (int e = 0; e < elements; ++e)
        {
            const auto local = std::span(dofs).subspan(e * width, width);
            std::ranges::fill(matrix, 0);
            for (std::size_t p = e * points; p < (e + 1) * points; ++p)
            {
                strain_columns(std::span(gradients).subspan(p * size, size), b);
                Tensor strain{}, previous{};
                for (int i = 0; i < 6; ++i)
                {
                    previous[i] = fields.previous[i][p];
                    for (std::size_t a = 0; a < width; ++a)
                        strain[i] += b[a][i] * u[local[a]];
                }
                const auto state = internal::radial_return(strain, previous, fields.alpha[p], bulk, shear,
                                                           yield_stress_, hardening_modulus_);
                fields.next_alpha[p] = state.alpha;
                for (int i = 0; i < 6; ++i)
                {
                    fields.plastic[i][p] = state.plastic[i];
                    fields.stress[i][p] = state.stress[i];
                }
                for (std::size_t a = 0; a < width; ++a)
                {
                    const int row = equation[local[a]];
                    if (row < 0)
                        continue;
                    imbalance(row) -= weights[p] * internal::contract(b[a], state.stress);
                    const auto action = internal::tangent_action(state, b[a]);
                    for (std::size_t c = 0; c <= a; ++c)
                        matrix[a * width + c] += weights[p] * internal::contract(b[c], action);
                }
            }
            for (std::size_t a = 0; a < width; ++a)
            {
                const int row = equation[local[a]];
                if (row < 0)
                    continue;
                for (std::size_t c = 0; c <= a; ++c)
                {
                    const int column = equation[local[c]];
                    if (column < 0)
                        continue;
                    const double entry = matrix[a * width + c];
                    rows[row][column] += entry;
                    if (a != c)
                        rows[column][row] += entry;
                }
            }
        }
        const double residual = norm(imbalance) / scale;
        if (!std::isfinite(residual))
            throw std::runtime_error("J2Plasticity: nonfinite force residual");
        if (residual < tol_)
        {
            for (int i = 0; i < 3; ++i)
            {
                const auto values = frame.span(kFields[i].value);
                for (int n = 0; n < nodes; ++n)
                    if (equation[3 * n + i] >= 0)
                        values[n] = u[3 * n + i];
            }
            frame.block("j2") = std::move(trial);
            return residual;
        }
        if (iteration == max_iter_)
            throw std::runtime_error("J2Plasticity: Newton correction limit reached before equilibrium");
        std::size_t entries = 0;
        for (const auto& row : rows)
        {
            entries += row.size();
            if (entries > std::numeric_limits<int>::max() ||
                !std::ranges::all_of(row, [](const auto& entry) { return std::isfinite(entry.second); }))
                throw std::runtime_error("J2Plasticity: oversized or nonfinite stiffness matrix");
        }
        const auto correction = linear_solver_->solve(SparseMatrix(rows), imbalance);
        if (correction.size() != free_count)
            throw std::runtime_error("J2Plasticity: wrong correction size");
        for (std::size_t i = 0; i < u.size(); ++i)
        {
            if (equation[i] >= 0)
                u[i] += correction(equation[i]);
            if (!std::isfinite(u[i]))
                throw std::runtime_error("J2Plasticity: nonfinite displacement");
        }
    }
}

} // namespace ATV::cpu::fem
