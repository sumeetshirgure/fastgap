// Copyright 2026 fastgap contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef PYMATCHING2_FASTGAP_DUAL_STATE_H
#define PYMATCHING2_FASTGAP_DUAL_STATE_H

#include <unordered_map>
#include <vector>

#include "pymatching/fastgap/types.h"
#include "pymatching/sparse_blossom/matcher/mwpm.h"

namespace pm {
namespace fastgap {

/// The decoder's final dual state and matching (CLAUDE.md §2.4), read before shattering.
struct DualState {
    /// Detector id of each defect, in detection-event order (events on user boundary nodes skipped).
    std::vector<uint32_t> defects;
    std::vector<dist_int> y_leaf;
    /// rho_v = y_v + sum over blossoms S containing v of y_S.
    std::vector<dist_int> rho;
    /// Ancestor blossoms of each defect, ordered from the top-level blossom down to the leaf's
    /// immediate parent, so common ancestors of two defects form a common prefix. CSR layout.
    std::vector<uint32_t> anc_offset;
    std::vector<int32_t> anc_blossom;
    /// anc_prefix[anc_offset[i] + j] = sum of y over the first j + 1 ancestors of defect i.
    std::vector<dist_int> anc_prefix;
    std::vector<dist_int> y_blossom;
    std::vector<int32_t> blossom_depth;  // 0 = top level
    /// mate[i]: index of the defect matched to defect i, or MATE_L / MATE_R.
    std::vector<int32_t> mate;
    /// W* = sum of all y in internal units.
    dist_int w_star = 0;
    /// XOR of the observable masks of all match edges (canonical labels).
    pm::obs_int obs_mask = 0;

    /// Streaming only (CLAUDE.md §10.3): halo mates too far from the window for its index. Empty
    /// when there are none. A detached defect keeps its exact boundary distances (`detached_h_l`,
    /// `detached_h_r`) but offers no hop to or from other defects; its `defects` entry is unused.
    std::vector<uint8_t> detached;
    std::vector<dist_int> detached_h_l;
    std::vector<dist_int> detached_h_r;

    bool is_detached(size_t i) const {
        return !detached.empty() && detached[i];
    }
    size_t num_defects() const {
        return defects.size();
    }
    size_t num_blossoms() const {
        return y_blossom.size();
    }
    int32_t top_blossom(size_t i) const {
        return anc_offset[i] == anc_offset[i + 1] ? -1 : anc_blossom[anc_offset[i]];
    }
    /// beta(i, j): summed y_S over blossoms containing both defects.
    inline dist_int beta(size_t i, size_t j) const {
        uint32_t a = anc_offset[i], ae = anc_offset[i + 1];
        uint32_t b = anc_offset[j], be = anc_offset[j + 1];
        if (a == ae || b == be || anc_blossom[a] != anc_blossom[b])
            return 0;  // fast path: different (or no) top-level blossoms
        uint32_t k = 0;
        while (a + k + 1 < ae && b + k + 1 < be && anc_blossom[a + k + 1] == anc_blossom[b + k + 1])
            k++;
        return anc_prefix[a + k];
    }
    /// r(i) = rho_i - beta(i, mate(i)), so that dist(i, mate(i)) = r(i) + r(mate(i)).
    inline dist_int r(size_t i) const {
        int32_t m = mate[i];
        return m >= 0 ? rho[i] - beta(i, (size_t)m) : rho[i];
    }

    void clear();
};

/// Visits every defect of a *frozen, top-level* region without modifying anything (CLAUDE.md §10.3).
/// Calls visit(leaf, chain, mate_node, obs_mask) once per defect, where
///   - `leaf` is the defect's own region (its source node is `leaf->shell_area[0]`);
///   - `chain` lists its ancestor blossoms from the top level down to its immediate parent;
///   - `mate_node` is the matched defect's node, or nullptr for the boundary;
///   - `obs_mask` is the observable mask of the match edge.
/// The pairing inside a blossom is the one `Mwpm::shatter_blossom_and_extract_match_edges` picks:
/// the child holding the match edge's source inherits the match, and the others are paired up
/// around the odd cycle starting just after it.
template <typename Visit>
void visit_region_matches(
    const pm::GraphFillRegion* region,
    const pm::DetectorNode* source,
    const pm::DetectorNode* mate_node,
    pm::obs_int obs_mask,
    std::vector<const pm::GraphFillRegion*>& chain,
    const Visit& visit) {
    if (region->blossom_children.empty()) {
        if (region->shell_area.empty() || region->shell_area[0] != source)
            throw InvariantViolation("match edge does not start at its region's source defect");
        visit(region, chain, mate_node, obs_mask);
        return;
    }
    const pm::GraphFillRegion* heir = source->region_that_arrived;
    while (heir != nullptr && heir->blossom_parent != region)
        heir = heir->blossom_parent;
    const auto& cycle = region->blossom_children;
    size_t n = cycle.size(), index = 0;
    while (index < n && cycle[index].region != heir)
        index++;
    if (heir == nullptr || index == n)
        throw InvariantViolation("match edge does not start inside its blossom");
    chain.push_back(region);
    visit_region_matches(heir, source, mate_node, obs_mask, chain, visit);
    for (size_t i = 0; i + 1 < n; i += 2) {
        const auto& a = cycle[(index + i + 1) % n];
        const auto& b = cycle[(index + i + 2) % n];
        visit_region_matches(a.region, a.edge.loc_from, a.edge.loc_to, a.edge.obs_mask, chain, visit);
        visit_region_matches(b.region, a.edge.loc_to, a.edge.loc_from, a.edge.obs_mask, chain, visit);
    }
    chain.pop_back();
}

/// Reusable per-thread scratch for `extract_dual_state`.
struct DualStateScratch {
    std::vector<int32_t> defect_of_node;
    std::unordered_map<const pm::GraphFillRegion*, int32_t> blossom_ids;
    std::vector<const pm::GraphFillRegion*> chain;
};

/// Runs sparse blossom to completion on `detection_events`, reads the dual state before
/// shattering, then shatters to obtain the matching. `observable` is the gauge-fixed observable
/// whose bit on a boundary match edge means side L. Leaves the Mwpm ready for the next decode.
void extract_dual_state(
    pm::Mwpm& mwpm,
    const std::vector<uint64_t>& detection_events,
    size_t observable,
    DualState& out,
    DualStateScratch& scratch);

/// Same result as `extract_dual_state`, but `out.mate` and `out.obs_mask` are read without
/// shattering, so the regions stay alive. The Mwpm must have finished flooding exactly these events.
void read_dual_state(
    const pm::Mwpm& mwpm,
    const std::vector<uint64_t>& detection_events,
    size_t observable,
    DualState& out,
    DualStateScratch& scratch);

/// Copies the part of `in` that can lie on an L-R walk (CLAUDE.md §10.5): defects whose graph
/// component touches both L and R. X- and Z-type detectors form separate components, and only one
/// of them carries the observable. The order of the remaining defects is kept. `w_star` and
/// `obs_mask` still describe the whole matching.
void filter_to_logical_component(
    const DualState& in,
    const std::vector<dist_int>& h_l,
    const std::vector<dist_int>& h_r,
    DualState& out,
    std::vector<int32_t>& new_index);

}  // namespace fastgap
}  // namespace pm

#endif  // PYMATCHING2_FASTGAP_DUAL_STATE_H
