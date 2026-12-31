/// @file cpu/multiscale/internal/defect_transfer.h
/// @brief Conservative transfer of anti-plane dislocations between planar triangulations.
#pragma once

#include "atomiverse/cpu/multiscale/internal/defect_overlay.h"
#include "atomiverse/cpu/multiscale/internal/defect_radius.h"
#include "atomiverse/cpu/multiscale/internal/whitney_lift.h"

#include <array>
#include <cstddef>
#include <map>
#include <optional>
#include <span>
#include <vector>

namespace ATV::cpu::multiscale::internal
{

struct DefectMoment
{
    int charge;                   ///< Signed sum of the assigned source charges [Burgers periods].
    int count;                    ///< Number of assigned unit dislocations of either sign.
    std::array<double, 2> dipole; ///< Signed first moment about the target centroid [Burgers periods times length].
};

/// @brief Transfer elastic edge integrals with a minimum Whitney norm correction to the face charges.
class DefectTransfer
{
  public:
    /// @param source Oriented disk carrying the slips. Both meshes may be destroyed after construction.
    /// @param target Oriented disk covering the same domain in the same length units.
    DefectTransfer(const DefectMesh& source, const DefectMesh& target);

    /// @brief Prepare local corrections for frames with at most one signed unit charge.
    /// @param source Oriented disk carrying the slips.
    /// @param target Oriented disk covering the same domain in the same length units.
    /// @param core_faces Nonempty list of distinct source face rows the charge may occupy.
    /// @param budget Positive bound on the anti-plane reaction due to localizing the
    ///        exact minimum, in the elastic dual norm [Burgers periods]. Use half the
    ///        event budget at each endpoint. Solver and rounding errors are additional.
    DefectTransfer(const DefectMesh& source, const DefectMesh& target, std::span<const int> core_faces, double budget);

    /// @return Prepared correction for a positive unit charge. Negate its edges for a negative charge.
    /// @throws std::invalid_argument If this face was not prepared for local transfer.
    [[nodiscard]] const DefectRadius& local_correction(int source_face) const;

    /// @brief Correct the Whitney interpolant without reducing the transferred edges modulo one.
    /// The caller has exclusive use of this instance. Both outputs change only on success.
    /// @param slip Canonical source edge data as in DefectMesh::evaluate [Burgers periods].
    /// @param charge Signed integer circulation per source face [Burgers periods].
    /// @param edges One integral per canonical target edge [Burgers periods].
    /// @param moments One result per target face in input order.
    /// @return Squared Whitney norm of the correction [Burgers periods squared].
    /// @throws std::invalid_argument For invalid dimensions, incompatible data or unresolved results.
    [[nodiscard]] double transfer(std::span<const DefectSlip> slip, std::span<const int> charge,
                                  std::span<double> edges, std::span<DefectMoment> moments);

  private:
    DefectTransfer(const DefectMesh& source, const DefectMesh& target, std::optional<double> budget,
                   std::span<const int> core_faces);

    struct Side
    {
        int edge, sign;
        std::array<double, 2> start;
    };
    using Face = std::array<Side, 3>;

    struct Row
    {
        std::vector<int> owned;
        std::vector<DefectWeight> balance;
    };

    static std::vector<Face> oriented_faces(const DefectMesh& mesh);
    void check_source(std::span<const DefectSlip> slip, std::span<const int> charge) const;
    void distribute(std::span<const int> charge);
    double apply_local(std::span<const int> charge);

    DefectOverlay overlay_;
    std::optional<WhitneyLift> lift_;
    std::map<int, DefectRadius> local_;
    std::size_t source_edges_;
    std::vector<Face> source_, target_;
    std::vector<Row> rows_;
    std::vector<double> curl_, field_;
    std::vector<DefectMoment> moments_;
};

} // namespace ATV::cpu::multiscale::internal
