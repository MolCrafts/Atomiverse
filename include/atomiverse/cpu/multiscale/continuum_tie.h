/// @file cpu/multiscale/continuum_tie.h
/// @brief cpu::ContinuumTie — springs between atoms and points of a solid that
///        is known only by its nodes.
#pragma once

#include <array>
#include <span>
#include <string>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/finite_element/element.h"
#include "atomiverse/cpu/finite_element/mesh.h"
#include "atomiverse/cpu/multiscale/internal/nodal_force.h"

namespace ATV::cpu
{

/// Force of the ties on each node, written at every force evaluation.
inline constexpr std::array kNodeTieForce{fem::node_column<AccReal>("fx"), fem::node_column<AccReal>("fy"),
                                          fem::node_column<AccReal>("fz")};

/// Tag of each tied atom.
inline constexpr ColKey<TagInt> kTieAtom{"ties", "atom", kDynamicFieldId, ColDType::Tag};

/// Rows of the nodes that carry the point each atom is tied to.
inline constexpr ColKey<int> kTieNodes{"ties", "nodes", kDynamicFieldId, ColDType::Int};

/// Weight of each of those nodes. The weights of a tie add up to one; a node
/// of weight zero fills a row that needs fewer nodes than the others.
inline constexpr ColKey<AccReal> kTieWeights{"ties", "weights", kDynamicFieldId, ColDType::Acc};

/// @brief Tie atoms to points of a mesh: write the block `ties` with the shape
///        functions of the element around each point as weights.
/// @param frame   The mesh (see finite_element/mesh.h).
/// @param element The element it is made of.
/// @param atom    Tag of each tied atom.
/// @param point   Its point in the undeformed solid.
/// @throws std::invalid_argument if the two differ in length, a point lies
///         outside the mesh, overlapping elements give it conflicting nodal
///         weights, or the frame already has ties. A failed call leaves the frame unchanged.
void add_ties(Frame& frame, const fem::Element& element, std::span<const TagInt> atom, std::span<const Vec3> point);

/// @brief Write fixed surface ties using linear triangles and bilinear quadrilaterals.
/// @param frame Reference nodes, with or without a volume mesh. If atoms are
///              present, give the complete atom list before spatial decomposition.
/// @param faces Cyclic lists of three or four distinct zero-based node rows.
/// @param atom  Distinct nonnegative atom tags, in the desired tie order.
/// @param point One reference position per tag [length], on the surface to
///              1e-12 per coordinate or, when larger, 32 machine epsilons times
///              the face extent or 8 times the coordinate along that axis.
/// @throws std::invalid_argument for invalid geometry or tags, ambiguous or
///         uncovered points, or existing ties. Failure leaves the frame unchanged.
void add_surface_ties(Frame& frame, std::span<const std::vector<int>> faces, std::span<const TagInt> atom,
                      std::span<const Vec3> point);

/// @brief Springs between atoms and points of a solid.
///
/// The atom of tie t and a point that moves with the nodes, whatever moves
/// them, are joined by a spring of zero length:
///
///   U = Σ_t k/2 |x_t − Σ_a w_ta (X_a + u_a)|²
///
/// Atoms and nodes feel the exact gradient of U, so total force, torque and
/// work balance although atoms and nodes do not match. The force on the nodes
/// is left in `kNodeTieForce` for the solid: an `ElasticSolid`, or a solver
/// outside the engine. A displacement `ux`, `uy` or `uz` that the nodes lack is
/// zero. U enters `kEnergy` and the springs enter `kStress`.
///
/// Under spatial decomposition every rank holds all nodes and ties. The rank
/// that owns an atom evaluates its ties; the forces on the nodes are then
/// summed, so that every rank sees the same ones.
///
/// @code
/// add_ties(frame, fem::LinearTetrahedron{}, atoms, points);
/// ContinuumTie tie{stiffness};
/// sim.set_observer_ref(tie);
/// @endcode
class ContinuumTie : public multiscale::internal::NodalForce
{
  public:
    /// @param stiffness Spring constant k [energy/length²], positive.
    /// @throws std::invalid_argument if it is not.
    explicit ContinuumTie(double stiffness);

    [[nodiscard]] std::string name() const override { return "continuum_tie"; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override;
    [[nodiscard]] bool requires_tag_index() const override { return true; }

    /// @throws std::invalid_argument for a tie that names no atom or no node,
    ///         or whose weights do not add up to one.
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    /// @return U of the last force evaluation, over all ranks [energy].
    [[nodiscard]] double last_energy() const { return energy_; }

  private:
    double stiffness_, energy_ = 0;
    std::vector<int> axis_;    ///< directions in which the nodes can move
    std::vector<double> wire_; ///< node forces, U and tie count of all ranks
};

} // namespace ATV::cpu
