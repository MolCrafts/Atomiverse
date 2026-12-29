#pragma once

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include <array>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace ATV::cpu
{
/// @brief Corrected reactive bond orders, dissociation and terminal triple-bond energy.
/// Single rank, real or metal run units. Fixed topology is untouched.
class ReaxFFBonds final : public Potential, public NeighborConsumer
{
  public:
    /// @brief Read general, four-line atom, two-line bond and off-diagonal records.
    /// @param text Standard ReaxFF parameter text in kcal/mol and angstrom.
    /// @param mapping Atomic number to distinct atom label in the parameter set.
    ReaxFFBonds(const std::string& text, const std::map<int, std::string>& mapping);
    /// @brief Range of the reactive neighbor search.
    /// @return Cutoff in angstrom excluding skin.
    [[nodiscard]] AccReal neighbor_cutoff() const override { return 5; }
    /// @brief Positive corrected total orders from the last evaluation.
    /// @return One dimensionless value per undirected image pair.
    [[nodiscard]] std::span<const double> bond_orders() const { return orders_; }
    /// @brief Endpoint tags aligned with bond_orders().
    /// @return Consecutive pairs of tags, smaller tag first.
    [[nodiscard]] std::span<const TagInt> bond_tags() const { return tags_; }
    [[nodiscard]] std::string name() const override { return "reaxff/bonds"; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

  private:
    struct Element
    {
        double val, val_angle, mass, boc3, boc4, boc5;
        std::array<double, 3> radius;
    };
    struct Channel
    {
        double inv_radius, coefficient, power, depth;
    };
    struct Bond
    {
        std::array<Channel, 3> channels;
        double be1, be2, boc3, boc4, boc5, cutoff_sq;
        bool over, correction13, terminal;
    };
    struct Site
    {
        int type;
        double raw, total, exp1, exp2, d_total, d_raw;
    };
    struct Edge
    {
        int i, j;
        double x, y, z;
        double b, p, q, db, dp, dq; // radial derivatives divided by distance
        double corrected, pi, pipi, scale;
        double df_i, df_j, dg_i, dg_j, dg_b; // logarithmic derivatives
        double d_order, d_pi, d_pipi, gradient;
    };
    class Records;
    void read_pairs(Records& file, const std::vector<int>& selected);
    void mix(Bond& bond, const Element& a, const Element& b, const double* p) const;
    void correct(Edge& edge);
    double energy(Edge& edge);
    void propagate(Edge& edge);

    std::array<int, 119> index_{};
    std::vector<Element> elements_;
    std::vector<Bond> bonds_;
    std::array<double, 38> global_{};
    double cutoff_order_ = 0, energy_scale_ = 1;
    std::vector<Site> sites_;
    std::vector<Edge> edges_;
    std::vector<double> orders_;
    std::vector<TagInt> tags_;
};
} // namespace ATV::cpu
