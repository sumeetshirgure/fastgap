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

#include "pymatching/fastgap/stream_matcher.h"

#include <algorithm>

namespace pm {
namespace fastgap {

namespace {

// Observable-mask bits that mark a match to a closed seam (at most 62 observables, see
// TowerTemplate::extract).
constexpr pm::obs_int SEAM_BELOW = (pm::obs_int)1 << 62;  // the lower seam of the newest block
constexpr pm::obs_int SEAM_ABOVE = (pm::obs_int)1 << 63;  // the upper seam of a block
constexpr pm::obs_int SEAM_BITS = SEAM_BELOW | SEAM_ABOVE;

inline TowerNode* tower_node(pm::DetectorNode* n) {
    return static_cast<TowerNode*>(n);  // every node this matcher floods is a TowerNode
}
inline const TowerNode* tower_node(const pm::DetectorNode* n) {
    return static_cast<const TowerNode*>(n);
}

inline bool has_boundary(const pm::DetectorNode& n) {
    return !n.neighbors.empty() && n.neighbors[0] == nullptr;
}

inline dist_int common_mass(const DefectRecord& a, const DefectRecord& b) {
    dist_int out = 0;
    for (size_t k = 0; k < a.ancestors.size() && k < b.ancestors.size(); k++) {
        if (a.ancestors[k].first != b.ancestors[k].first)
            break;
        out += a.ancestors[k].second;
    }
    return out;
}

}  // namespace

StreamMatcher::StreamMatcher(std::shared_ptr<const StreamIndex> index)
    : index_(std::move(index)), mwpm_(std::make_unique<pm::Mwpm>()), decode_mwpm_(std::make_unique<pm::Mwpm>()) {
    if (!index_->finalized())
        throw std::invalid_argument("StreamIndex is not finalized");
}

// ---------------------------------------------------------------------------------------------
// Blocks

// A boundary edge has to be the first entry. It is swapped in and out in constant time instead of
// shifting the others: the order of the other entries does not matter, and removing the edge undoes
// adding it exactly.
void StreamMatcher::set_boundary(TowerNode& node, const LayerTemplate::Boundary& b) {
    if (!has_boundary(node)) {
        node.neighbors.push_back(nullptr);
        node.neighbor_weights.push_back(0);
        node.neighbor_observables.push_back(0);
        std::swap(node.neighbors.front(), node.neighbors.back());
        std::swap(node.neighbor_weights.front(), node.neighbor_weights.back());
        std::swap(node.neighbor_observables.front(), node.neighbor_observables.back());
    }
    node.neighbor_weights[0] = b.weight;
    node.neighbor_observables[0] = b.obs;
}

void StreamMatcher::restore_boundary(TowerNode& node) {
    const auto& real = node.block->layers[node.layer]->boundary[node.local];
    if (real.present) {
        set_boundary(node, real);
    } else if (has_boundary(node)) {
        node.neighbors.front() = node.neighbors.back();
        node.neighbor_weights.front() = node.neighbor_weights.back();
        node.neighbor_observables.front() = node.neighbor_observables.back();
        node.neighbors.pop_back();
        node.neighbor_weights.pop_back();
        node.neighbor_observables.pop_back();
    }
}

void StreamMatcher::close_seam_side(
    TowerBlock& block, size_t layer, const std::vector<LayerTemplate::Boundary>& share, pm::obs_int tag) {
    for (uint32_t x = block.layer_begin[layer]; x < block.layer_begin[layer + 1]; x++) {
        TowerNode& node = block.nodes[x];
        const auto& s = share[node.local];
        if (s.present && (!has_boundary(node) || s.weight < node.neighbor_weights[0]))
            set_boundary(node, {true, s.weight, tag});
    }
}

void StreamMatcher::close_seams(TowerBlock& block) {
    if (block.has_seam_below)
        close_seam_side(block, 0, index_->tower.seam_high, SEAM_BELOW);
    if (block.has_seam_above)
        close_seam_side(block, block.layers.size() - 1, index_->tower.seam_low, SEAM_ABOVE);
}

std::unique_ptr<TowerBlock> StreamMatcher::acquire_block(size_t b, size_t rounds) {
    const TowerTemplate& tower = index_->tower;
    const size_t B = index_->block_rounds;
    const size_t first = b * B;
    const size_t num_layers = rounds > 0 ? rounds + 1 - first : B;
    // Blocks with the same key have the same layers: the first block, a bulk block, or a last block
    // of the given size (on top of a bulk, or being the whole tower).
    const size_t kind = (rounds > 0 ? num_layers : 0) * 2 + (b == 0 ? 1 : 0);

    std::unique_ptr<TowerBlock> block;
    auto& pool = free_blocks_[kind];
    if (!pool.empty()) {
        block = std::move(pool.back());
        pool.pop_back();
    } else {
        block = std::make_unique<TowerBlock>();
        block->kind = kind;
        block->has_seam_below = b > 0;
        block->has_seam_above = rounds == 0;
        block->layer_begin.push_back(0);
        for (size_t t = 0; t < num_layers; t++) {
            block->layers.push_back(rounds > 0 ? &tower.layer(first + t, rounds) : &tower.layer(first + t));
            block->layer_begin.push_back(block->layer_begin.back() + block->layers[t]->num_nodes);
        }
        block->nodes = std::vector<TowerNode>(block->layer_begin.back());
        auto connect = [](TowerNode& u, TowerNode& v, const LayerTemplate::Edge& e) {
            u.neighbors.push_back(&v);
            u.neighbor_weights.push_back(e.weight);
            u.neighbor_observables.push_back(e.obs);
            v.neighbors.push_back(&u);
            v.neighbor_weights.push_back(e.weight);
            v.neighbor_observables.push_back(e.obs);
        };
        for (size_t t = 0; t < num_layers; t++) {
            TowerNode* here = block->nodes.data() + block->layer_begin[t];
            for (uint32_t i = 0; i < block->layers[t]->num_nodes; i++) {
                here[i].block = block.get();
                here[i].layer = (uint32_t)t;
                here[i].local = i;
            }
            for (const auto& e : block->layers[t]->intra)
                connect(here[e.a], here[e.b], e);
            if (t > 0) {
                TowerNode* below = block->nodes.data() + block->layer_begin[t - 1];
                for (const auto& e : block->layers[t]->down)
                    connect(here[e.a], below[e.b], e);
            }
        }
        for (auto& node : block->nodes) {
            node.base_degree = (uint32_t)node.neighbors.size();
            restore_boundary(node);
        }
        close_seams(*block);
    }
    block->first_layer = first;
    return block;
}

StreamMatcher::~StreamMatcher() {
    release_regions();
}

/// Destroys all regions of the tower and gives their memory back to the arenas it came from. While
/// fusing, regions of a block may be freed into the arena of `mwpm_`, so no arena may be used again
/// or destroyed before this.
void StreamMatcher::release_regions() {
    typedef pm::GraphFillRegion Region;
    std::vector<pm::Arena<Region>*> arenas{&mwpm_->flooder.region_arena};
    for (auto& block : blocks_)
        arenas.push_back(&block->regions);
    if (!broken_) {
        // Every live region is a defect's leaf or a blossom with an id: ids are assigned at the end
        // of each fusion, and blossoms that shatter lose theirs.
        for (const auto& rec : records_)
            rec.node->region_that_arrived->~Region();
        for (const auto& kv : blossom_ids_)
            const_cast<Region*>(kv.first)->~Region();
    } else {
        std::vector<Region*> dead;
        for (auto* arena : arenas)
            dead.insert(dead.end(), arena->available.begin(), arena->available.end());
        std::sort(dead.begin(), dead.end());
        for (auto* arena : arenas) {
            for (Region* region : arena->allocated) {
                if (!std::binary_search(dead.begin(), dead.end(), region))
                    region->~Region();
            }
        }
    }
    for (auto* arena : arenas)
        arena->available = arena->allocated;
    records_.clear();
    blossom_ids_.clear();
}

void StreamMatcher::reset() {
    release_regions();
    if (broken_)
        mwpm_ = std::make_unique<pm::Mwpm>();  // frees the trees that a failed fusion left behind
    mwpm_->flooder.queue.reset();
    for (auto& block : blocks_) {
        for (auto& node : block->nodes) {
            node.reset();
            node.uid = -1;
        }
        block->defects.clear();
        block->gauge_shift = false;
        // Only the outer layers ever change: they get closed-seam boundary edges and seam edges.
        for (size_t t : {(size_t)0, block->layers.size() - 1}) {
            for (uint32_t x = block->layer_begin[t]; x < block->layer_begin[t + 1]; x++) {
                TowerNode& node = block->nodes[x];
                const size_t degree = node.base_degree + (has_boundary(node) ? 1 : 0);
                node.neighbors.resize(degree);  // drops the seam edges, which were added last
                node.neighbor_weights.resize(degree);
                node.neighbor_observables.resize(degree);
                restore_boundary(node);
            }
        }
        close_seams(*block);  // ready for its next use, so that a block costs no setup when it arrives
        free_blocks_[block->kind].push_back(std::move(block));
    }
    blocks_.clear();
    seam_matched_.clear();
    next_blossom_id_ = 0;
    touched_flag_.clear();
    touched_.clear();
    changed_.clear();
    w_star_ = 0;
    obs_mask_ = 0;
    gauge_shift_ = false;
    ended_ = false;
    broken_ = false;
}

// ---------------------------------------------------------------------------------------------
// Matching

void StreamMatcher::touch(pm::GraphFillRegion* region) {
    if (!region->blossom_children.empty()) {
        for (auto& child : region->blossom_children)
            touch(child.region);
        return;
    }
    const int64_t uid = tower_node(region->shell_area[0])->uid;  // a leaf never loses its source node
    if (!touched_flag_[uid]) {
        touched_flag_[uid] = 1;
        touched_.push_back(uid);
    }
}

void StreamMatcher::start_tree(pm::GraphFillRegion* region) {
    touch(region);
    region->match.clear();
    auto* tree = mwpm_->node_arena.alloc_unconstructed();
    new (tree) pm::AltTreeNode(region);
    region->alt_tree_node = tree;
    mwpm_->flooder.set_region_growing(*region);
}

void StreamMatcher::flood(pm::Mwpm& mwpm, bool track_changes) {
    while (true) {
        auto event = mwpm.flooder.run_until_next_mwpm_notification();
        if (event.event_type == pm::NO_EVENT)
            break;
        if (track_changes && event.event_type == pm::REGION_HIT_REGION) {
            // A region outside every tree is about to be rematched or to join a tree together with
            // its partner. That is the only way a settled region can change.
            for (auto* region : {event.region_hit_region_event_data.region1, event.region_hit_region_event_data.region2}) {
                if (region->alt_tree_node == nullptr) {
                    touch(region);
                    if (region->match.region != nullptr)
                        touch(region->match.region);
                }
            }
        } else if (track_changes && event.event_type == pm::BLOSSOM_SHATTER) {
            blossom_ids_.erase(event.blossom_shatter_event_data.blossom_region);
        }
        mwpm.process_event(event);
    }
    if (mwpm.node_arena.allocated.size() != mwpm.node_arena.available.size())
        throw std::invalid_argument(
            "No perfect matching could be found. This likely means that the syndrome has odd parity in the "
            "support of a connected component without a boundary.");
}

std::unique_ptr<TowerBlock> StreamMatcher::decode(size_t b, const std::vector<Event>& events, size_t rounds) {
    if (rounds > 0 && (rounds < index_->tower.min_rounds() || index_->num_blocks(rounds) != b + 1))
        throw std::invalid_argument("a tower of " + std::to_string(rounds) + " rounds cannot end in this block");
    auto block = acquire_block(b, rounds);
    auto& flooder = decode_mwpm_->flooder;
    // Always start at time 0: ties between events are broken by the absolute time, and the result
    // must not depend on what was decoded before.
    flooder.queue.reset();
    auto swap_arenas = [&] {
        std::swap(flooder.region_arena.allocated, block->regions.allocated);
        std::swap(flooder.region_arena.available, block->regions.available);
    };
    swap_arenas();
    try {
        for (const auto& ev : events) {
            if (ev.layer >= block->layers.size() || ev.local >= block->layers[ev.layer]->num_nodes)
                throw std::invalid_argument("detection event outside its block");
            TowerNode& node = block->nodes[block->layer_begin[ev.layer] + ev.local];
            if (node.uid >= 0)
                throw std::invalid_argument("duplicate detection event");
            node.uid = (int64_t)block->defects.size();  // `fuse` assigns the final one
            block->defects.push_back(&node);
            block->gauge_shift ^= (bool)block->layers[ev.layer]->gauge[ev.local];

            // As Mwpm::create_detection_event.
            auto* region = flooder.region_arena.alloc_default_constructed();
            region->radius = pm::VaryingCT::growing_varying_with_zero_distance_at_time(flooder.queue.cur_time);
            auto* tree = decode_mwpm_->node_arena.alloc_unconstructed();
            new (tree) pm::AltTreeNode(region);
            region->alt_tree_node = tree;
            flooder.do_region_created_at_empty_detector_node(*region, node);
        }
        flood(*decode_mwpm_, false);
    } catch (...) {
        decode_mwpm_ = std::make_unique<pm::Mwpm>();  // with everything this block allocated
        throw;
    }
    swap_arenas();
    return block;
}

void StreamMatcher::fuse(std::unique_ptr<TowerBlock> next) {
    if (broken_ || ended_ || next->first_layer != blocks_.size() * index_->block_rounds)
        throw std::logic_error("StreamMatcher::fuse called out of order");
    broken_ = true;  // until this call succeeds
    ended_ = !next->has_seam_above;
    next->first_uid = (int64_t)records_.size();
    for (TowerNode* node : next->defects) {
        node->uid = (int64_t)records_.size();
        records_.emplace_back();
        records_.back().node = node;
        touched_flag_.push_back(1);
        touched_.push_back(node->uid);
    }
    next->end_uid = (int64_t)records_.size();
    gauge_shift_ ^= next->gauge_shift;
    blocks_.push_back(std::move(next));
    if (blocks_.size() > 1) {
        TowerBlock& upper = *blocks_.back();
        TowerBlock& lower = *blocks_[blocks_.size() - 2];
        const size_t last = lower.layers.size() - 1;
        for (uint32_t x = lower.layer_begin[last]; x < lower.layer_begin[last + 1]; x++)
            restore_boundary(lower.nodes[x]);
        for (uint32_t x = upper.layer_begin[0]; x < upper.layer_begin[1]; x++)
            restore_boundary(upper.nodes[x]);
        for (const auto& e : upper.layers[0]->down) {
            TowerNode& u = upper.nodes[e.a];
            TowerNode& v = lower.nodes[lower.layer_begin[last] + e.b];
            u.neighbors.push_back(&v);
            u.neighbor_weights.push_back(e.weight);
            u.neighbor_observables.push_back(e.obs);
            v.neighbors.push_back(&u);
            v.neighbor_weights.push_back(e.weight);
            v.neighbor_observables.push_back(e.obs);
        }
        // Collect the roots first: matches to this seam from below, and from above.
        std::vector<pm::GraphFillRegion*> roots;
        auto collect = [&](int64_t uid, pm::obs_int tag) {
            const TowerNode* node = records_[uid].node;
            pm::GraphFillRegion* top = node->region_that_arrived_top;
            if (top->match.region == nullptr && top->match.edge.loc_from == node && (top->match.edge.obs_mask & tag))
                roots.push_back(top);
        };
        for (int64_t uid : seam_matched_)
            collect(uid, SEAM_ABOVE);
        for (int64_t uid = upper.first_uid; uid < upper.end_uid; uid++)
            collect(uid, SEAM_BELOW);
        for (auto* region : roots)
            start_tree(region);
        flood(*mwpm_, true);
    }
    refresh();
    broken_ = false;
}

void StreamMatcher::refresh() {
    changed_.clear();
    seam_matched_.clear();
    const auto now = mwpm_->flooder.queue.cur_time;
    const int64_t first_new = blocks_.back()->first_uid;
    auto frozen = [&](const pm::GraphFillRegion* region) -> dist_int {
        if (!region->radius.is_frozen() || region->radius.y_intercept() < 0)
            throw InvariantViolation("region is not frozen, or has a negative radius, after a fusion");
        return region->radius.get_distance_at_time(now);
    };
    std::vector<int64_t> visited;
    visited.reserve(touched_.size());
    DefectRecord fresh;
    std::vector<uint8_t> changed_flag(touched_.size(), 0);
    // touched_flag_: 1 = to visit, 2 = done. All defects of a touched region are touched.
    for (int64_t start : touched_) {
        if (touched_flag_[start] == 2)
            continue;
        const pm::GraphFillRegion* top = records_[start].node->region_that_arrived_top;
        chain_.clear();
        visit_region_matches(
            top, top->match.edge.loc_from, top->match.edge.loc_to, top->match.edge.obs_mask, chain_,
            [&](const pm::GraphFillRegion* leaf, const std::vector<const pm::GraphFillRegion*>& chain,
                const pm::DetectorNode* mate_node, pm::obs_int obs) {
                const int64_t uid = tower_node(leaf->shell_area[0])->uid;
                if (touched_flag_[uid] != 1)
                    throw InvariantViolation("a fusion changed a defect that was not marked");
                touched_flag_[uid] = 2;
                DefectRecord& rec = records_[uid];
                fresh.node = rec.node;
                fresh.y_leaf = frozen(leaf);
                fresh.rho = fresh.y_leaf;
                fresh.ancestors.clear();
                for (const auto* b : chain) {
                    auto [it, inserted] = blossom_ids_.emplace(b, next_blossom_id_);
                    if (inserted)
                        next_blossom_id_++;
                    fresh.ancestors.push_back({it->second, frozen(b)});
                    fresh.rho += fresh.ancestors.back().second;
                }
                if (mate_node != nullptr) {
                    fresh.mate = tower_node(mate_node)->uid;
                    fresh.obs = uid < fresh.mate ? obs : 0;
                } else if (obs & SEAM_BITS) {
                    fresh.mate = MATE_SEAM;
                    fresh.obs = 0;
                    seam_matched_.push_back(uid);
                } else {
                    fresh.mate = ((obs >> index_->tower.observable) & 1) ? MATE_L : MATE_R;
                    fresh.obs = obs;
                }
                if (fresh.obs & SEAM_BITS)
                    throw InvariantViolation("a match edge crosses a closed seam");
                if (uid < first_new && (fresh.mate != rec.mate || fresh.y_leaf != rec.y_leaf || fresh.ancestors != rec.ancestors))
                    changed_.push_back(uid);
                obs_mask_ ^= rec.obs ^ fresh.obs;
                fresh.r = rec.r;  // replaced below, once every mate is up to date
                std::swap(rec, fresh);
                visited.push_back(uid);
            });
    }
    for (int64_t uid : visited) {
        DefectRecord& rec = records_[uid];
        const dist_int r = rec.mate >= 0 ? rec.rho - common_mass(rec, records_[rec.mate]) : rec.rho;
        w_star_ += r - rec.r;
        rec.r = r;
        touched_flag_[uid] = 0;
    }
    if (visited.size() != touched_.size())
        throw InvariantViolation("touched defects do not form whole regions");
    touched_.clear();
    std::sort(changed_.begin(), changed_.end());
}

// ---------------------------------------------------------------------------------------------
// Export

bool StreamMatcher::export_blocks(
    size_t first, size_t last, const StreamIndex::WindowMap& map, size_t rounds, DualState& out) {
    if (broken_)
        throw std::logic_error("StreamMatcher::export_blocks called before fuse");
    out.clear();
    export_index_.clear();
    export_blossom_.clear();
    export_uids_.clear();
    const auto& h_l = map.index->h_l;
    const auto& h_r = map.index->h_r;
    const int64_t begin = blocks_[first]->first_uid, end = blocks_[last]->end_uid;
    auto layer_of = [](const TowerNode* node) { return node->block->first_layer + node->layer; };

    for (int64_t uid = begin; uid < end; uid++) {
        const TowerNode* node = records_[uid].node;
        const uint32_t x = map.node(layer_of(node), node->local);
        if (is_inf(h_l[x]) || is_inf(h_r[x]))
            continue;  // the other check type (CLAUDE.md §10.5)
        export_uids_.push_back(uid);
        out.defects.push_back(x);
    }
    const size_t inside = export_uids_.size();
    bool provisional = false;
    for (size_t i = 0; i < inside; i++) {
        const int64_t m = records_[export_uids_[i]].mate;
        provisional |= m == MATE_SEAM;
        if (m < 0 || (m >= begin && m < end))
            continue;
        const TowerNode* node = records_[m].node;
        const size_t layer = layer_of(node);
        export_uids_.push_back(m);
        if (map.covers(layer)) {
            out.defects.push_back(map.node(layer, node->local));
        } else {
            const size_t k = out.defects.size();
            out.defects.push_back(0);
            out.detached.resize(k + 1, 0);
            out.detached_h_l.resize(k + 1, DIST_INF);
            out.detached_h_r.resize(k + 1, DIST_INF);
            out.detached[k] = 1;
            out.detached_h_l[k] = index_->side_distance(SIDE_L, layer, node->local, rounds);
            out.detached_h_r[k] = index_->side_distance(SIDE_R, layer, node->local, rounds);
        }
    }
    const size_t n = export_uids_.size();
    if (!out.detached.empty()) {
        out.detached.resize(n, 0);
        out.detached_h_l.resize(n, DIST_INF);
        out.detached_h_r.resize(n, DIST_INF);
    }
    for (size_t i = 0; i < n; i++)
        export_index_.emplace(export_uids_[i], (int32_t)i);
    for (size_t i = 0; i < n; i++) {
        const DefectRecord& rec = records_[export_uids_[i]];
        out.y_leaf.push_back(rec.y_leaf);
        out.rho.push_back(rec.rho);
        dist_int prefix = 0;
        for (size_t k = 0; k < rec.ancestors.size(); k++) {
            auto [it, inserted] = export_blossom_.emplace(rec.ancestors[k].first, (int32_t)out.y_blossom.size());
            if (inserted) {
                out.y_blossom.push_back(rec.ancestors[k].second);
                out.blossom_depth.push_back((int32_t)k);
            }
            prefix += rec.ancestors[k].second;
            out.anc_blossom.push_back(it->second);
            out.anc_prefix.push_back(prefix);
        }
        out.anc_offset.push_back((uint32_t)out.anc_blossom.size());
        out.mate.push_back(rec.mate >= 0 ? export_index_.at(rec.mate) : (int32_t)rec.mate);
    }
    out.w_star = w_star_;
    out.obs_mask = obs_mask_;
    return provisional;
}

void StreamMatcher::verify() const {
    if (broken_)
        throw std::logic_error("StreamMatcher::verify called on a broken tower");
    const auto now = mwpm_->flooder.queue.cur_time;
    for (const auto& block : blocks_) {
        for (const auto& node : block->nodes) {
            const auto* top = node.region_that_arrived_top;
            if (top != nullptr && (!top->radius.is_frozen() || top->alt_tree_node != nullptr))
                throw InvariantViolation("a region is still in a tree");
            const dist_int ru = node.local_radius().get_distance_at_time(now);
            if (ru < 0)
                throw InvariantViolation("negative local radius");
            for (size_t j = 0; j < node.neighbors.size(); j++) {
                const dist_int w = node.neighbor_weights[j];
                const auto* other = node.neighbors[j];
                if (other == nullptr) {
                    if (ru > w)
                        throw InvariantViolation("a region outgrew a boundary edge");
                } else if (top != other->region_that_arrived_top &&
                           ru + other->local_radius().get_distance_at_time(now) > w) {
                    throw InvariantViolation("two regions overlap on an edge");
                }
            }
        }
    }
    dist_int r = 0;
    for (const auto& rec : records_) {
        r += rec.r;
        for (const auto& a : rec.ancestors) {
            if (a.second < 0)
                throw InvariantViolation("negative blossom radius");
        }
        if (rec.mate >= 0 && records_[rec.mate].mate != rec.node->uid)
            throw InvariantViolation("mates are not mutual");
    }
    if (r != w_star_)
        throw InvariantViolation("the running W* is wrong");
}

}  // namespace fastgap
}  // namespace pm
