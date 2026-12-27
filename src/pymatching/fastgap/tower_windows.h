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

#ifndef PYMATCHING2_FASTGAP_TOWER_WINDOWS_H
#define PYMATCHING2_FASTGAP_TOWER_WINDOWS_H

#include <memory>
#include <unordered_map>
#include <vector>

#include "pymatching/fastgap/gap_decoder.h"

namespace pm {
namespace fastgap {

/// The subgraph on nodes [begin, end), renumbered from 0. It keeps the units and boundary edges and
/// drops edges that leave the range, so its distances are >= those of `graph`.
InteriorGraph slice_graph(const InteriorGraph& graph, uint32_t begin, uint32_t end);

/// One window of a tower, as ranges of tower detectors. Its distances come from `index`, built on
/// the slice that starts at `slice_begin`; they must be exact for detectors in [zone_begin, zone_end).
struct TowerWindow {
    uint32_t begin = 0;
    uint32_t end = 0;
    uint32_t zone_begin = 0;
    uint32_t zone_end = 0;
    uint32_t slice_begin = 0;
    std::shared_ptr<const GapIndex> index;
};

struct TowerResult {
    pm::obs_int prediction = 0;  // original (un-gauged) observable labels
    dist_int w_star = 0;
    /// min(d_LR, min over windows). With more than one window NOT a certified lower bound on the gap.
    dist_int gap_win = 0;
    uint32_t num_defects = 0;
    /// The exact gap of the tower (not windowed), or -1 if it was not found within the budget. Only
    /// with `certify_gap`.
    dist_int gap_exact = -1;
};

/// The windowed gap of CLAUDE.md §10.1 for a tower whose noise may vary in time, which
/// `StreamDecoder` does not support. Offline only: it decodes the whole tower at once, so all
/// windows trivially see the same final dual state (§10.4), and then searches window by window.
class TowerDecoder {
   public:
    /// `tower` is an index of the whole tower (any landmarks; only h_L, h_R and d_LR are used).
    /// `layer_begin[t]` is the first detector of round t, followed by the number of detectors.
    /// `w_perp` is a lower bound on the weight of any path that changes the round by one.
    TowerDecoder(
        std::shared_ptr<const GapIndex> tower, std::vector<TowerWindow> windows, std::vector<uint32_t> layer_begin,
        dist_int w_perp);

    /// `detection_events` must be sorted.
    ///
    /// `certify_gap` also computes the exact gap, much faster than the two-decode baseline on long
    /// towers. It searches the whole tower with exact distances, which gives Delta_sigma <= gap
    /// (CLAUDE.md §3.3), and evaluates the walk it finds, which gives gap <= cost(P) if the walk is
    /// simple (§3.5). If both agree, that is the gap. If not (a run through a blossom, or a walk
    /// that reuses a pair), it takes the minimum of cost(P) over all simple walks, which is the gap by
    /// §3.1, by branch and bound with the reduced cost to go as the bound. If that exceeds its
    /// budget, `gap_exact` is -1 and the caller has to use the baseline.
    TowerResult decode(
        const std::vector<uint64_t>& detection_events, const DecodeOptions& options, bool certify_gap = false);

    const GapIndex& tower() const {
        return *tower_;
    }

   private:
    void export_window(const TowerWindow& w, DualState& out);
    struct ExactHop {
        int32_t from;  // a defect, or -1 for L
        int32_t to;    // a defect, or -1 for R
        dist_int price;
        dist_int dist;
    };
    struct ExactWalk {
        dist_int price;  // Delta_sigma, or the limit if no walk is cheaper
        dist_int cost;   // cost(P) of the walk found, DIST_INF if there is none or it is not simple
    };
    ExactWalk exact_search(dist_int limit, std::vector<ExactHop>* all_hops);
    dist_int best_simple_walk(dist_int limit, const std::vector<ExactHop>& hops);
    dist_int certified_gap(dist_int upper_bound);

    std::shared_ptr<const GapIndex> tower_;
    std::vector<TowerWindow> windows_;
    pm::Mwpm mwpm_;
    DualState ds_;
    DualState window_ds_;
    DualStateScratch ds_scratch_;
    SearchScratch search_;
    SpinTeam team_{1};
    std::vector<int32_t> new_index_;  // per defect of ds_, -1 outside `export_window`
    std::vector<int32_t> picked_;
    std::unordered_map<int32_t, int32_t> blossoms_;
    // Exact search (`certified_gap`).
    std::vector<uint32_t> layer_of_;
    size_t num_layers_ = 0;
    dist_int w_perp_ = 0;
    std::vector<dist_int> layer_reach_;
    std::vector<int32_t> defect_at_;  // per detector, -1 outside `certified_gap`
    std::vector<dist_int> ball_;      // per detector, DIST_INF outside a ball
    std::vector<uint32_t> ball_touched_;
};

}  // namespace fastgap
}  // namespace pm

#endif  // PYMATCHING2_FASTGAP_TOWER_WINDOWS_H
