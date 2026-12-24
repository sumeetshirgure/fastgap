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

#ifndef PYMATCHING2_FASTGAP_STREAM_MATCHER_H
#define PYMATCHING2_FASTGAP_STREAM_MATCHER_H

#include <memory>
#include <unordered_map>
#include <vector>

#include "pymatching/fastgap/dual_state.h"
#include "pymatching/fastgap/stream_index.h"

namespace pm {
namespace fastgap {

struct TowerBlock;

/// A detector node that knows its place in the tower.
struct TowerNode : pm::DetectorNode {
    TowerBlock* block = nullptr;
    uint32_t layer = 0;  // within the block
    uint32_t local = 0;  // within the layer
    uint32_t base_degree = 0;  // neighbours inside the block, without any boundary edge
    int64_t uid = -1;    // defect number in arrival order, or -1
};

/// The nodes of one block. Blocks are allocated as they arrive and recycled between towers.
struct TowerBlock {
    std::vector<TowerNode> nodes;
    std::vector<uint32_t> layer_begin;
    std::vector<const LayerTemplate*> layers;
    size_t first_layer = 0;
    size_t kind = 0;  // recycling key; determines the layers and the seams
    bool has_seam_below = false;
    bool has_seam_above = false;
    int64_t first_uid = 0;
    int64_t end_uid = 0;
    /// Result of `StreamMatcher::decode`: the defects in arrival order, and the memory of their
    /// regions. It travels with the block, so that another thread can fuse it.
    std::vector<TowerNode*> defects;
    bool gauge_shift = false;
    pm::Arena<pm::GraphFillRegion> regions;
};

/// One defect as exported (CLAUDE.md §10.3): detector, rho, mate and blossom ancestors.
struct DefectRecord {
    const TowerNode* node = nullptr;
    dist_int y_leaf = 0;
    dist_int rho = 0;
    /// rho - beta(u, mate(u)); W* is the sum of `r` over all defects.
    dist_int r = 0;
    /// uid of the matched defect, or MATE_L / MATE_R / MATE_SEAM.
    int64_t mate = MATE_SEAM;
    /// Observables crossed by the match edge; pairs carry it on the defect with the smaller uid.
    pm::obs_int obs = 0;
    /// (blossom id, y_S) from the top level down. An id is never reused for another blossom.
    std::vector<std::pair<uint64_t, dist_int>> ancestors;
};

/// Core 0 of the streaming pipeline (CLAUDE.md §10.2, §10.3): one sparse-blossom matcher whose graph
/// grows block by block. `decode` runs P_b with both seams of the new block closed; `fuse`
/// runs F_b. After every fusion the state is an optimal dual solution of everything received so far,
/// where the open top end counts as a boundary. Always full duals, never truncated.
///
/// How a seam works. While closed, its edges are absent and each node on it has a boundary edge as
/// long as its side's share of the seam (`TowerTemplate::seam_low` / `seam_high`), unless its real
/// boundary edge is at least as short. Regions can therefore match to the seam, and never outgrow
/// it. Opening the seam restores the real boundary edges and adds the seam edges. That keeps the
/// duals feasible, because the two shares of an edge add up to its weight. The only matches it
/// breaks are those to the seam: these regions become roots of alternating trees again, and
/// ordinary sparse blossom runs until everything is matched.
///
/// If a call throws, the tower is lost and `reset` must be called.
class StreamMatcher {
   public:
    explicit StreamMatcher(std::shared_ptr<const StreamIndex> index);
    StreamMatcher(const StreamMatcher&) = delete;
    ~StreamMatcher();

    /// Forgets the current tower.
    void reset();

    struct Event {
        uint32_t layer;  // within the block
        uint32_t local;
    };
    /// P_b for block b. `rounds` is 0 for a block that is not the last one, else the tower's R. Does
    /// not touch the tower: one thread may decode blocks while another one fuses earlier blocks.
    std::unique_ptr<TowerBlock> decode(size_t b, const std::vector<Event>& events, size_t rounds);
    /// F_b: puts the next block onto the tower (the first one just starts it), then updates the
    /// records.
    void fuse(std::unique_ptr<TowerBlock> next);

    size_t num_blocks() const {
        return blocks_.size();
    }
    const TowerBlock& block(size_t b) const {
        return *blocks_[b];
    }
    const std::vector<DefectRecord>& records() const {
        return records_;
    }
    /// Defects of *older* blocks whose mate, radius or blossom ancestry the last `fuse` changed.
    const std::vector<int64_t>& changed() const {
        return changed_;
    }
    dist_int w_star() const {
        return w_star_;
    }
    /// Observables flipped by the matching, in canonical (gauge-fixed) labels.
    pm::obs_int obs_mask() const {
        return obs_mask_;
    }
    /// Gauge shift of observable k over all defects so far.
    bool gauge_shift() const {
        return gauge_shift_;
    }

    /// Exports blocks [first, last] in the coordinates of `map` (CLAUDE.md §10.3), keeping only the
    /// component that can carry a logical, and adding the halo: mates outside the blocks.
    /// `rounds` is 0 while the height is unknown. Returns whether some mate is still MATE_SEAM.
    bool export_blocks(
        size_t first, size_t last, const StreamIndex::WindowMap& map, size_t rounds, DualState& out);

    /// Debug: every region is frozen and matched, every edge of the merged graph is dual feasible,
    /// and every blossom keeps y >= 0. Throws InvariantViolation.
    void verify() const;

   private:
    std::unique_ptr<TowerBlock> acquire_block(size_t b, size_t rounds);
    void start_tree(pm::GraphFillRegion* region);
    void touch(pm::GraphFillRegion* region);
    void flood(pm::Mwpm& mwpm, bool track_changes);
    void refresh();
    void close_seams(TowerBlock& block);
    void close_seam_side(TowerBlock& block, size_t layer, const std::vector<LayerTemplate::Boundary>& share, pm::obs_int tag);
    static void set_boundary(TowerNode& node, const LayerTemplate::Boundary& b);
    static void restore_boundary(TowerNode& node);
    void release_regions();

    std::shared_ptr<const StreamIndex> index_;
    // Only the queues and the arenas of these are used; the graph is in the blocks.
    std::unique_ptr<pm::Mwpm> mwpm_;
    std::unique_ptr<pm::Mwpm> decode_mwpm_;  // used by `decode` only, as is free_blocks_ (and by `reset`)
    std::vector<std::unique_ptr<TowerBlock>> blocks_;
    std::unordered_map<size_t, std::vector<std::unique_ptr<TowerBlock>>> free_blocks_;
    std::vector<DefectRecord> records_;
    std::vector<int64_t> seam_matched_;  // defects matched to the open top end after the last fuse
    std::unordered_map<const pm::GraphFillRegion*, uint64_t> blossom_ids_;
    uint64_t next_blossom_id_ = 0;
    std::vector<uint8_t> touched_flag_;
    std::vector<int64_t> touched_;
    std::vector<int64_t> changed_;
    std::vector<const pm::GraphFillRegion*> chain_;
    dist_int w_star_ = 0;
    pm::obs_int obs_mask_ = 0;
    bool gauge_shift_ = false;
    bool ended_ = false;
    bool broken_ = false;
    // Export scratch.
    std::unordered_map<int64_t, int32_t> export_index_;
    std::unordered_map<uint64_t, int32_t> export_blossom_;
    std::vector<int64_t> export_uids_;
};

}  // namespace fastgap
}  // namespace pm

#endif  // PYMATCHING2_FASTGAP_STREAM_MATCHER_H
