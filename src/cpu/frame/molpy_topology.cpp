#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/device/team.h"
#include "molpy_exchange_detail.h"
#include <algorithm>
#include <functional>
#include <vector>

namespace ATV::cpu::internal {

namespace {

int topology_rows(const molrs::FrameRef& src, const char* block) {
    return molrs::frame_has_block(src, block)
               ? checked_int(molrs::frame_block_n_rows(src, block), block)
               : 0;
}

rust::Vec<std::uint64_t> topology_column(const molrs::FrameRef& src,
                                         const char* block, const char* key,
                                         int n) {
    auto values = molrs::frame_column_u64(src, block, key);
    if (values.size() != static_cast<std::size_t>(n))
        throw std::runtime_error(
            "cpu::from_molpy: topology field '" + std::string(block) + "." + key
            + "' is missing or has the wrong dtype/row count");
    return values;
}

void check_endpoints(std::span<const std::uint64_t> rows, const char* block,
                     const char* key, std::size_t atoms) {
    for (auto row : rows) {
        if (row >= atoms)
            throw std::runtime_error(
                "cpu::from_molpy: " + std::string(block) + "." + key
                + " atom row " + std::to_string(row)
                + " is outside the atoms block; supply zero-based atom rows");
    }
}

std::vector<TagInt> endpoint_tags(const molrs::FrameRef& src, const char* block,
                                  const char* key, int n,
                                  std::span<const TagInt> tags) {
    const auto rows = topology_column(src, block, key, n);
    check_endpoints({rows.data(), rows.size()}, block, key, tags.size());
    std::vector<TagInt> result;
    result.reserve(rows.size());
    for (auto row : rows)
        result.push_back(tags[row]);
    return result;
}

} // namespace

void copy_topology(const molrs::FrameRef& src, Frame& frame, TagIndex& index,
                   std::span<const TagInt> indexed_tags, SpecialList special,
                   bool qm_mask, const AtomViews& views) {
    const int n = frame.nlocal();
    const auto count = static_cast<std::size_t>(n);
    const int nb = topology_rows(src, "bonds");
    const int na = topology_rows(src, "angles");
    const int nd = topology_rows(src, "dihedrals");
    const int ni = topology_rows(src, "impropers");
    const std::span<const TagInt> tags(frame.span(kAtom_tag).data(), count);
    // Strictly increasing tags prove uniqueness without a hash table. For
    // topology-free QM/MM runs the runtime builds an index on demand if a
    // mounted component requires one. Standalone imports keep their index.
    const bool topology = nb || na || nd || ni;
    if (!qm_mask || topology
        || std::adjacent_find(tags.begin(), tags.end(), std::greater_equal<>())
               != tags.end()) {
        // A match at every row also proves uniqueness. Never infer identity
        // from the input object, which molpy callers may edit between runs.
        bool matches = index.size() == count;
        if (matches && !indexed_tags.empty()) {
            matches = std::equal(tags.begin(), tags.end(), indexed_tags.begin(),
                                 indexed_tags.end());
        } else if (matches) {
            const auto& previous = index;
            const int team = device::team_for(n, 4096);
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1)      \
    reduction(&& : matches)
            for (int i = 0; i < n; ++i) {
                const auto it = previous.find(tags[i]);
                matches = matches && it != previous.end() && it->second == i;
            }
        }
        if (matches) {
            frame.meta.get(kTagIndex).swap(index);
        } else {
            frame.rebuild_tag_index(0, n);
            if (frame.meta.get(kTagIndex).size() != count)
                throw std::runtime_error("cpu::from_molpy: duplicate atom tag; "
                                         "supply unique atom tags");
        }
    }
    if (nb > 0) {
        // Molpy already gives us owner rows. Size the fresh Frame once,
        // then append in input order without resolving each tag back to a row.
        rust::Vec<std::uint64_t> owner_data, partner_data, kind_data;
        const auto bond_column = [&](const char* key,
                                     rust::Vec<std::uint64_t>& owned)
            -> std::span<const std::uint64_t> {
            const auto it = views.bonds.find(key);
            if (it != views.bonds.end()
                && it->second.size() == static_cast<std::size_t>(nb))
                return it->second;
            owned = topology_column(src, "bonds", key, nb);
            return {owned.data(), owned.size()};
        };
        const auto owners = bond_column("atomi", owner_data);
        const auto partners = bond_column("atomj", partner_data);
        const auto kind = bond_column("type_id", kind_data);
        check_endpoints(owners, "bonds", "atomi", count);
        check_endpoints(partners, "bonds", "atomj", count);
        auto degrees = frame.span(kAtom_num_bond);
        int width = 0;
        for (auto row : owners)
            width = std::max(width, ++degrees[row]);
        frame.grow_bond_per_atom(width);
        auto counts = frame.span(kAtom_num_bond);
        std::fill_n(counts.data(), n, 0);
        auto atoms = frame.span(kAtom_bond_atom);
        auto types = frame.span(kAtom_bond_type);
        const auto* owner_rows = owners.data();
        const auto* partner_rows = partners.data();
        const auto* type_ids = kind.data();
        for (int k = 0; k < nb; ++k) {
            const int row = static_cast<int>(owner_rows[k]);
            const int slot = counts[row]++;
            atoms(row, slot) = tags[partner_rows[k]];
            types(row, slot) = checked_int(type_ids[k], "topology type_id");
        }
    }
    if (na > 0) {
        auto atomi = endpoint_tags(src, "angles", "atomi", na, tags);
        auto atomj = endpoint_tags(src, "angles", "atomj", na, tags);
        auto atomk = endpoint_tags(src, "angles", "atomk", na, tags);
        auto kind = topology_column(src, "angles", "type_id", na);
        for (int k = 0; k < na; ++k)
            frame.add_angle(atomi[k], atomj[k], atomk[k],
                            checked_int(kind[k], "topology type_id"));
    }
    if (nd > 0) {
        auto atomi = endpoint_tags(src, "dihedrals", "atomi", nd, tags);
        auto atomj = endpoint_tags(src, "dihedrals", "atomj", nd, tags);
        auto atomk = endpoint_tags(src, "dihedrals", "atomk", nd, tags);
        auto atoml = endpoint_tags(src, "dihedrals", "atoml", nd, tags);
        auto kind = topology_column(src, "dihedrals", "type_id", nd);
        for (int k = 0; k < nd; ++k)
            frame.add_dihedral(atomi[k], atomj[k], atomk[k], atoml[k],
                               checked_int(kind[k], "topology type_id"));
    }
    if (ni > 0) {
        auto atomi = endpoint_tags(src, "impropers", "atomi", ni, tags);
        auto atomj = endpoint_tags(src, "impropers", "atomj", ni, tags);
        auto atomk = endpoint_tags(src, "impropers", "atomk", ni, tags);
        auto atoml = endpoint_tags(src, "impropers", "atoml", ni, tags);
        auto kind = topology_column(src, "impropers", "type_id", ni);
        for (int k = 0; k < ni; ++k)
            frame.add_improper(atomi[k], atomj[k], atomk[k], atoml[k],
                               checked_int(kind[k], "topology type_id"));
    }
    if (special == SpecialList::build)
        frame.build_special_list();
}

} // namespace ATV::cpu::internal
