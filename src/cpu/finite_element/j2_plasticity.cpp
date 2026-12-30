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
    {
        if (!trial.contains(key.key))
            trial.insert(key.key, {.dtype = key.dtype});
    }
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
        {
            throw std::invalid_argument(
                "J2Plasticity: supply deviatoric plastic strain and nonnegative finite equivalent plastic strain");
        }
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

// Geometry, numbering and work arrays live for exactly one target increment.
class NewtonSystem
{
  public:
    NewtonSystem(const Frame& input, const Element& element, const J2Plasticity& material)
        : equation_(internal::number_equations(input, kFields)), u_(equation_.size()), size_(element.nodes().size()),
          width_(3 * size_), points_(element.points().size()),
          bulk_(Elasticity(material.youngs_modulus(), material.poisson_ratio()).bulk_modulus()),
          shear_(material.youngs_modulus() / (2 * (1 + material.poisson_ratio()))),
          rows_(std::count_if(equation_.begin(), equation_.end(), [](int row) { return row >= 0; })),
          load_(xt::zeros<double>({rows_.size()})), b_(width_), matrix_(width_ * width_)
    {
        const int nodes = input.block("nodes").rows();
        const int elements = input.block("elements").rows();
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
                u_[dof] = values[n];
                if (equation_[dof] >= 0)
                    load_(equation_[dof]) = forces[n];
            }
        }

        std::vector<bool> used(nodes);
        gradients_.reserve(size_ * points_ * elements);
        weights_.reserve(points_ * elements);
        tangents_.resize(points_ * elements);
        dofs_.reserve(width_ * elements);
        double volume = 0;
        for_each_element(input, element, [&](int, std::span<const int> indices, std::span<const Vec3> position) {
            for (const int node : indices)
            {
                used[node] = true;
                for (int i = 0; i < 3; ++i)
                    dofs_.push_back(3 * node + i);
            }
            if (!integrate(element, position, [&](std::span<const Vec3> gradient, double weight) {
                    if (!(weight > 0))
                        throw std::invalid_argument("J2Plasticity: expected positive quadrature weights");
                    gradients_.insert(gradients_.end(), gradient.begin(), gradient.end());
                    weights_.push_back(weight);
                    volume += weight;
                }))
                throw std::invalid_argument("J2Plasticity: flat or inverted solid element");
        });
        if (std::ranges::find(used, false) != used.end())
            throw std::invalid_argument("J2Plasticity: each node must belong to an element");
        const double applied = norm(load_);
        scale_ = applied > 0 ? applied : material.yield_stress() * std::pow(volume, 2.0 / 3);
        if (!std::isfinite(volume) || !(scale_ > 0) || !std::isfinite(scale_))
            throw std::invalid_argument("J2Plasticity: nonfinite volume or invalid force scale");
    }

    enum class Tangent
    {
        Elastic,
        Consistent
    };

    double update_residual(const J2Plasticity& material, const PointFields& fields, Tangent tangent)
    {
        imbalance_ = load_;
        for (std::size_t e = 0; e < dofs_.size() / width_; ++e)
            add_forces(e, material, fields, tangent);
        const double residual = norm(imbalance_) / scale_;
        if (!std::isfinite(residual))
            throw std::runtime_error("J2Plasticity: nonfinite force residual");
        return residual;
    }

    double correct(const LinearSolver& solver, const J2Plasticity& material, const PointFields& fields, double residual)
    {
        // Backtracking and convergence use only the residual. Form Bᵀ C B
        // once per correction from the last accepted point tangents.
        for (auto& row : rows_)
        {
            for (auto& entry : row)
                entry.second = 0;
        }
        for (std::size_t e = 0; e < dofs_.size() / width_; ++e)
            add_tangent(e);

        std::size_t entries = 0;
        for (const auto& row : rows_)
        {
            entries += row.size();
            if (entries > std::numeric_limits<int>::max() ||
                !std::ranges::all_of(row, [](const auto& entry) { return std::isfinite(entry.second); }))
                throw std::runtime_error("J2Plasticity: oversized or nonfinite stiffness matrix");
        }
        const auto correction = solver.solve(SparseMatrix(rows_), imbalance_);
        if (correction.size() != load_.size())
            throw std::runtime_error("J2Plasticity: wrong correction size");
        // At unloading the plastic tangent can overshoot the entire
        // elastic interval. Along a Newton direction the residual has
        // derivative -r, so backtrack until its norm decreases.
        previous_u_ = u_;
        for (int cut = 0; cut < std::numeric_limits<double>::digits; ++cut)
        {
            const double step = std::ldexp(1.0, -cut);
            for (std::size_t i = 0; i < u_.size(); ++i)
            {
                if (equation_[i] >= 0)
                    u_[i] = previous_u_[i] + step * correction(equation_[i]);
                if (!std::isfinite(u_[i]))
                    throw std::runtime_error("J2Plasticity: nonfinite displacement");
            }
            const double next = update_residual(material, fields, Tangent::Consistent);
            if (next < material.tol() || next < residual * (1 - 1e-4 * step))
                return next;
        }
        throw std::runtime_error("J2Plasticity: Newton correction failed to reduce the force imbalance");
    }

    void scatter(Frame& frame) const
    {
        const int nodes = frame.block("nodes").rows();
        for (int i = 0; i < 3; ++i)
        {
            const auto values = frame.span(kFields[i].value);
            for (int n = 0; n < nodes; ++n)
            {
                if (equation_[3 * n + i] >= 0)
                    values[n] = u_[3 * n + i];
            }
        }
    }

  private:
    void add_forces(std::size_t e, const J2Plasticity& material, const PointFields& fields, Tangent tangent)
    {
        const auto local = std::span(dofs_).subspan(e * width_, width_);
        for (std::size_t p = e * points_; p < (e + 1) * points_; ++p)
        {
            strain_columns(std::span(gradients_).subspan(p * size_, size_), b_);
            Tensor strain{};
            Tensor previous{};
            for (int i = 0; i < 6; ++i)
            {
                previous[i] = fields.previous[i][p];
                for (std::size_t a = 0; a < width_; ++a)
                    strain[i] += b_[a][i] * u_[local[a]];
            }
            const auto state = internal::radial_return(strain, previous, fields.alpha[p], bulk_, shear_,
                                                       material.yield_stress(), material.hardening_modulus());
            // At a committed yield point either one-sided derivative
            // is possible. Start from the unloading stiffness so roundoff
            // cannot select opposite branches at neighbouring points.
            // The stress and history always come from the actual return.
            tangents_[p] = tangent == Tangent::Elastic ? internal::J2Tangent{{}, bulk_, 2 * shear_, 0} : state.tangent;
            fields.next_alpha[p] = state.alpha;
            for (int i = 0; i < 6; ++i)
            {
                fields.plastic[i][p] = state.plastic[i];
                fields.stress[i][p] = state.stress[i];
            }
            for (std::size_t a = 0; a < width_; ++a)
            {
                const int row = equation_[local[a]];
                if (row >= 0)
                    imbalance_(row) -= weights_[p] * internal::contract(b_[a], state.stress);
            }
        }
    }

    void add_tangent(std::size_t e)
    {
        const auto local = std::span(dofs_).subspan(e * width_, width_);
        std::ranges::fill(matrix_, 0);
        for (std::size_t p = e * points_; p < (e + 1) * points_; ++p)
        {
            strain_columns(std::span(gradients_).subspan(p * size_, size_), b_);
            for (std::size_t a = 0; a < width_; ++a)
            {
                if (equation_[local[a]] < 0)
                    continue;
                const auto action = internal::tangent_action(tangents_[p], b_[a]);
                for (std::size_t c = 0; c <= a; ++c)
                {
                    if (equation_[local[c]] >= 0)
                        matrix_[a * width_ + c] += weights_[p] * internal::contract(b_[c], action);
                }
            }
        }
        for (std::size_t a = 0; a < width_; ++a)
        {
            const int row = equation_[local[a]];
            if (row < 0)
                continue;
            for (std::size_t c = 0; c <= a; ++c)
            {
                const int column = equation_[local[c]];
                if (column < 0)
                    continue;
                const double entry = matrix_[a * width_ + c];
                rows_[row][column] += entry;
                if (a != c)
                    rows_[column][row] += entry;
            }
        }
    }

    std::vector<int> equation_;
    std::vector<double> u_, previous_u_;
    std::size_t size_, width_, points_;
    double bulk_, shear_, scale_{};
    std::vector<Vec3> gradients_;
    std::vector<double> weights_;
    std::vector<internal::J2Tangent> tangents_;
    std::vector<int> dofs_;
    std::vector<std::map<int, double>> rows_;
    linalg::RealVector load_, imbalance_;
    std::vector<Tensor> b_;
    std::vector<double> matrix_;
};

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
    {
        throw std::invalid_argument(
            "J2Plasticity: use positive finite moduli, yield stress, tolerance and correction limit");
    }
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

    Block trial = input.block("j2");
    const auto fields = point_fields(input.block("j2"), trial);
    NewtonSystem system(input, *element_, *this);
    double residual = system.update_residual(*this, fields, NewtonSystem::Tangent::Elastic);
    for (int iteration = 0; residual >= tol_; ++iteration)
    {
        if (iteration == max_iter_)
            throw std::runtime_error("J2Plasticity: Newton correction limit reached before equilibrium");
        residual = system.correct(*linear_solver_, *this, fields, residual);
    }
    system.scatter(frame);
    frame.block("j2") = std::move(trial);
    return residual;
}

} // namespace ATV::cpu::fem
