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

#ifndef PYMATCHING2_FASTGAP_STREAM_INDEX_H
#define PYMATCHING2_FASTGAP_STREAM_INDEX_H

#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "pymatching/fastgap/gap_index.h"

namespace pm {
namespace fastgap {

/// The detectors of one round, with every edge that touches this round and none above it. Nodes are
/// numbered within the layer, in detector order. Weights are internal integer units.
struct LayerTemplate {
    struct Edge {
        uint32_t a;  // node of this layer
        uint32_t b;  // `intra`: node of this layer; `down`: node of the layer below
        pm::weight_int weight;
        pm::obs_int obs;
        bool operator==(const Edge& o) const {
            return a == o.a && b == o.b && weight == o.weight && obs == o.obs;
        }
    };
    struct Boundary {
        bool present = false;
        pm::weight_int weight = 0;
        pm::obs_int obs = 0;
        bool operator==(const Boundary& o) const {
            return present == o.present && weight == o.weight && obs == o.obs;
        }
    };
    uint32_t num_nodes = 0;
    std::vector<Edge> intra;
    std::vector<Edge> down;
    std::vector<Boundary> boundary;
    std::vector<uint8_t> gauge;

    bool operator==(const LayerTemplate& o) const {
        return num_nodes == o.num_nodes && intra == o.intra && down == o.down && boundary == o.boundary &&
               gauge == o.gauge;
    }
};

/// A memory experiment of any number of rounds R, described by a few layers: R + 1 detector layers,
/// of which the first `bottom.size()` and the last `top.size()` are special and all others are
/// `bulk`. Extracted from one reference index, so everything built from it shares that index's
/// normalising constant (CLAUDE.md §10.5).
struct TowerTemplate {
    std::vector<LayerTemplate> bottom;
    LayerTemplate bulk;
    std::vector<LayerTemplate> top;  // top.back() is layer R
    double normalising_constant = 0;
    size_t observable = 0;
    size_t num_observables = 0;

    /// A seam cuts every edge between two bulk layers. Until it is fused, the lower part may cover
    /// `seam_low` of the edge and the upper part the rest, `weight - seam_low`, so the merged graph
    /// starts out dual feasible. Both shares are even, which keeps every collision time an integer.
    /// Entry v is the smallest share over the seam edges at node v (0 weight if `present` is false).
    std::vector<LayerTemplate::Boundary> seam_low;
    std::vector<LayerTemplate::Boundary> seam_high;

    /// `layer_of[d]` is the round of detector d; detectors must be sorted by round. Throws if an
    /// edge changes the round by more than one or if the bulk is not translation invariant.
    static TowerTemplate extract(const GapIndex& reference, const std::vector<uint32_t>& layer_of);

    size_t min_rounds() const {
        return bottom.size() + top.size();  // at least one bulk layer
    }
    /// Layer t of a tower whose end is far above.
    const LayerTemplate& layer(size_t t) const {
        return t < bottom.size() ? bottom[t] : bulk;
    }
    /// Layer t of a tower of `rounds` rounds (layers 0..rounds).
    const LayerTemplate& layer(size_t t, size_t rounds) const {
        return t + top.size() > rounds ? top[t + top.size() - rounds - 1] : layer(t);
    }
    /// Detector offset of each layer of a tower (size rounds + 2).
    std::vector<uint32_t> layer_offsets(size_t rounds) const;
    InteriorGraph graph(size_t rounds) const;
};

/// m(k) for k = 0..max_k (CLAUDE.md §10.4): the smallest distance between a detector in a round <= s
/// and one in a round >= s + k, minimised over s. Entries that no pair realises are DIST_INF.
std::vector<dist_int> crossing_costs(const InteriorGraph& graph, const std::vector<uint32_t>& layer_of, size_t max_k);

/// Extends m(1..a_max) to k = 1..max_k by m(k) = max_a [m(a) + m(k - a)], a valid lower bound.
std::vector<dist_int> extend_crossing_costs(const std::vector<dist_int>& m, size_t max_k);

/// eta(B) * D as an exact integer: min(D, 2 m(B+1) - D, m(2B+1) - D). eta(B) = 1 iff it equals D.
dist_int eta_numerator(const std::vector<dist_int>& m, dist_int d_lr, size_t block_rounds);

/// Precomputation for streaming decoding of `d x d x R` towers of any height R (CLAUDE.md §10).
/// Holds the matcher's layer template and the window variants. Build: `create`, then
/// `set_landmarks` on every variant, then `finalize`. Immutable afterwards, except for the cache of
/// short-tower variants, which is locked.
class StreamIndex {
   public:
    enum Variant : uint8_t { BOTTOM = 0, BULK = 1, TOP = 2 };

    TowerTemplate tower;
    size_t block_rounds = 0;  // B
    size_t halo_layers = 0;   // see `WindowMap`
    dist_int d_lr = DIST_INF;

    static std::shared_ptr<StreamIndex> create(
        const GapIndex& reference, const std::vector<uint32_t>& layer_of, size_t block_rounds, size_t halo_layers);

    /// Towers of at most 3B rounds are too short for the variants and get an index of their own.
    bool is_short(size_t rounds) const {
        return rounds <= 3 * block_rounds;
    }
    size_t num_blocks(size_t rounds) const {
        return rounds <= block_rounds ? 1 : (rounds + block_rounds - 1) / block_rounds;
    }
    size_t variant_rounds(Variant v) const;
    std::shared_ptr<GapIndex> variant(Variant v) const {
        return variants_[v];
    }
    /// The index of a whole tower: built (without landmarks) on first use, then cached. Used for
    /// short towers, and as the monolithic reference of §10.8.
    std::shared_ptr<GapIndex> make_tower_index(size_t rounds) const;
    void set_short_index(size_t rounds, std::shared_ptr<GapIndex> index);
    std::shared_ptr<const GapIndex> short_index(size_t rounds) const;

    /// Checks that the padding of every variant suffices (CLAUDE.md §10.5): doubling it changes no
    /// distance inside the window plus `halo_layers`. A path that leaves this zone does so through
    /// its outermost layers, so comparing all distances from those layers is enough.
    bool check_padding(size_t num_threads) const;

    void finalize();
    bool finalized() const {
        return finalized_;
    }

    /// How one window reads an index: tower layer t is layer t + shift of `index`. Layers in
    /// [lo, hi] (tower layers) have exact distances; halo defects outside it are detached.
    struct WindowMap {
        const GapIndex* index = nullptr;
        const std::vector<uint32_t>* offsets = nullptr;
        int64_t shift = 0;
        int64_t lo = 0;
        int64_t hi = 0;
        uint32_t node(size_t layer, uint32_t local) const {
            return (*offsets)[(size_t)((int64_t)layer + shift)] + local;
        }
        bool covers(size_t layer) const {
            return (int64_t)layer >= lo && (int64_t)layer <= hi;
        }
    };
    /// Map for window w = blocks (w, w + 1), counted from 0. `rounds` is 0 while the height of the
    /// tower is unknown; then block w + 2 must exist and must not be the last one.
    WindowMap window_map(size_t w, size_t rounds) const;

    /// Exact boundary distance of a detector (`rounds` = 0: height unknown and `layer` is not in
    /// the last block).
    dist_int side_distance(uint8_t side, size_t layer, uint32_t local, size_t rounds) const;

   private:
    std::shared_ptr<GapIndex> variants_[3];
    std::vector<uint32_t> variant_offsets_[3];
    struct Short {
        std::shared_ptr<const GapIndex> index;
        std::vector<uint32_t> offsets;
    };
    mutable std::mutex short_mutex_;
    std::map<size_t, Short> shorts_;
    bool finalized_ = false;

    const Short& short_entry(size_t rounds) const;
};

}  // namespace fastgap
}  // namespace pm

#endif  // PYMATCHING2_FASTGAP_STREAM_INDEX_H
