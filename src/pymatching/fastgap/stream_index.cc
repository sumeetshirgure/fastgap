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

#include "pymatching/fastgap/stream_index.h"

#include <algorithm>
#include <atomic>

#include "pymatching/fastgap/thread_pool.h"

namespace pm {
namespace fastgap {

namespace {

dist_int add_sat(dist_int a, dist_int b) {
    return (is_inf(a) || is_inf(b)) ? DIST_INF : a + b;
}

}  // namespace

TowerTemplate TowerTemplate::extract(const GapIndex& reference, const std::vector<uint32_t>& layer_of) {
    pm::Mwpm mwpm = reference.make_mwpm();
    const pm::MatchingGraph& g = mwpm.flooder.graph;
    const size_t n = reference.num_detectors();
    if (g.nodes.size() != n || layer_of.size() != n || n == 0)
        throw std::invalid_argument("streaming needs exactly one round index per detector of the reference DEM");
    const size_t rounds = layer_of.back();
    std::vector<uint32_t> offsets(rounds + 2, 0);
    for (size_t d = 0; d < n; d++) {
        if (layer_of[d] > rounds || (d > 0 && layer_of[d] < layer_of[d - 1]))
            throw std::invalid_argument("streaming needs detectors sorted by round");
        offsets[layer_of[d] + 1]++;
    }
    for (size_t t = 0; t <= rounds; t++) {
        if (offsets[t + 1] == 0)
            throw std::invalid_argument("round " + std::to_string(t) + " of the reference DEM has no detectors");
        offsets[t + 1] += offsets[t];
    }

    std::vector<LayerTemplate> layers(rounds + 1);
    const pm::DetectorNode* base = g.nodes.data();
    for (size_t t = 0; t <= rounds; t++) {
        auto& layer = layers[t];
        layer.num_nodes = offsets[t + 1] - offsets[t];
        layer.boundary.resize(layer.num_nodes);
        for (uint32_t a = 0; a < layer.num_nodes; a++) {
            const size_t d = offsets[t] + a;
            layer.gauge.push_back(reference.spec.gauge[d]);
            const auto& node = g.nodes[d];
            for (size_t j = 0; j < node.neighbors.size(); j++) {
                if (node.neighbors[j] == nullptr) {
                    layer.boundary[a] = {true, node.neighbor_weights[j], node.neighbor_observables[j]};
                    continue;
                }
                const size_t e = node.neighbors[j] - base;
                const int64_t dt = (int64_t)layer_of[e] - (int64_t)t;
                if (dt > 1 || dt < -1)
                    throw std::invalid_argument(
                        "the edge (D" + std::to_string(d) + ", D" + std::to_string(e) +
                        ") changes the round by more than one, which streaming does not support");
                if (dt == 0 && e > d)
                    layer.intra.push_back(
                        {a, (uint32_t)(e - offsets[t]), node.neighbor_weights[j], node.neighbor_observables[j]});
                else if (dt == -1)
                    layer.down.push_back(
                        {a, (uint32_t)(e - offsets[t - 1]), node.neighbor_weights[j], node.neighbor_observables[j]});
            }
        }
        auto by_nodes = [](const LayerTemplate::Edge& x, const LayerTemplate::Edge& y) {
            return x.a != y.a ? x.a < y.a : x.b < y.b;
        };
        std::sort(layer.intra.begin(), layer.intra.end(), by_nodes);
        std::sort(layer.down.begin(), layer.down.end(), by_nodes);
    }

    TowerTemplate out;
    out.normalising_constant = g.normalising_constant;
    out.observable = reference.spec.observable;
    out.num_observables = reference.spec.num_observables;
    if (out.num_observables > 62)
        throw std::invalid_argument("streaming supports at most 62 observables");  // two mask bits mark seams
    out.bulk = layers[rounds / 2];
    size_t lo = rounds / 2, hi = rounds / 2;
    while (lo > 0 && layers[lo - 1] == out.bulk)
        lo--;
    while (hi < rounds && layers[hi + 1] == out.bulk)
        hi++;
    if (hi - lo + 1 < 3)
        throw std::invalid_argument(
            "the reference DEM has no translation-invariant bulk: rounds " + std::to_string(lo) + ".." +
            std::to_string(hi) + " of " + std::to_string(rounds) +
            " are identical. Streaming needs the same noise and the same checks in every round, and a reference "
            "with enough rounds (2d).");
    out.bottom.assign(layers.begin(), layers.begin() + lo);
    out.top.assign(layers.begin() + hi + 1, layers.end());
    // The last block may hold as little as one round plus the readout layer, and the block below it
    // is decoded before we know that the tower ends.
    if (out.top.size() > 2)
        throw std::invalid_argument(
            "the end of the tower changes more than the last two detector rounds, which streaming does not support");
    if (out.top.size() == 2 &&
        (out.top[0].num_nodes != out.bulk.num_nodes || !(out.top[0].down == out.bulk.down)))
        throw std::invalid_argument("the second-to-last detector round is not attached like a bulk round");

    out.seam_low.resize(out.bulk.num_nodes);
    out.seam_high.resize(out.bulk.num_nodes);
    auto lower = [](LayerTemplate::Boundary& b, pm::weight_int w) {
        if (!b.present || w < b.weight)
            b = {true, w, 0};
    };
    for (const auto& e : out.bulk.down) {
        if (e.weight % 2 != 0)
            throw std::logic_error("odd internal edge weight");
        const pm::weight_int low = 2 * (e.weight / 4);
        lower(out.seam_low[e.b], low);
        lower(out.seam_high[e.a], e.weight - low);
    }
    return out;
}

std::vector<uint32_t> TowerTemplate::layer_offsets(size_t rounds) const {
    if (rounds < min_rounds())
        throw std::invalid_argument(
            "streaming needs at least " + std::to_string(min_rounds()) + " rounds, got " + std::to_string(rounds));
    std::vector<uint32_t> out(1, 0);
    for (size_t t = 0; t <= rounds; t++)
        out.push_back(out.back() + layer(t, rounds).num_nodes);
    return out;
}

InteriorGraph TowerTemplate::graph(size_t rounds) const {
    const auto offsets = layer_offsets(rounds);
    InteriorGraph g;
    g.num_nodes = offsets.back();
    g.normalising_constant = normalising_constant;
    g.boundary_weight.assign(g.num_nodes, DIST_INF);
    g.boundary_side.assign(g.num_nodes, SIDE_NONE);
    const pm::obs_int bit = (pm::obs_int)1 << observable;
    struct Arc {
        uint32_t from, to;
        dist_int weight;
    };
    std::vector<Arc> arcs;
    auto add = [&](uint32_t u, uint32_t v, const LayerTemplate::Edge& e) {
        if (e.obs & bit)
            throw std::logic_error("interior edge carries the gauge-fixed observable");
        arcs.push_back({u, v, (dist_int)e.weight});
        arcs.push_back({v, u, (dist_int)e.weight});
    };
    for (size_t t = 0; t <= rounds; t++) {
        const auto& l = layer(t, rounds);
        for (uint32_t a = 0; a < l.num_nodes; a++) {
            if (l.boundary[a].present) {
                g.boundary_weight[offsets[t] + a] = l.boundary[a].weight;
                g.boundary_side[offsets[t] + a] = (l.boundary[a].obs & bit) ? SIDE_L : SIDE_R;
            }
        }
        for (const auto& e : l.intra)
            add(offsets[t] + e.a, offsets[t] + e.b, e);
        if (t > 0) {
            for (const auto& e : l.down)
                add(offsets[t] + e.a, offsets[t - 1] + e.b, e);
        }
    }
    std::sort(arcs.begin(), arcs.end(), [](const Arc& x, const Arc& y) {
        return x.from != y.from ? x.from < y.from : x.to < y.to;
    });
    g.offsets.assign(g.num_nodes + 1, 0);
    for (const auto& a : arcs) {
        g.offsets[a.from + 1]++;
        g.neighbors.push_back(a.to);
        g.weights.push_back(a.weight);
    }
    for (size_t i = 0; i < g.num_nodes; i++)
        g.offsets[i + 1] += g.offsets[i];
    return g;
}

std::vector<dist_int> crossing_costs(const InteriorGraph& graph, const std::vector<uint32_t>& layer_of, size_t max_k) {
    std::vector<dist_int> m(max_k + 1, DIST_INF);
    m[0] = 0;
    const size_t rounds = layer_of.back();
    std::vector<std::pair<uint32_t, dist_int>> sources;
    size_t next = 0;
    for (size_t s = 0; s < rounds; s++) {
        while (next < layer_of.size() && layer_of[next] <= s)
            sources.push_back({(uint32_t)next++, 0});
        const auto dist = graph.dijkstra(sources);
        for (size_t x = next; x < layer_of.size(); x++) {
            const size_t k = std::min<size_t>(layer_of[x] - s, max_k);
            m[k] = std::min(m[k], dist[x]);
        }
    }
    // "Round >= s + k" includes everything higher.
    for (size_t k = max_k; k-- > 1;)
        m[k] = std::min(m[k], m[k + 1]);
    return m;
}

std::vector<dist_int> extend_crossing_costs(const std::vector<dist_int>& m, size_t max_k) {
    std::vector<dist_int> out = m;
    const size_t a_max = m.size() - 1;
    for (size_t k = m.size(); k <= max_k; k++) {
        dist_int best = 0;
        for (size_t a = 1; a <= a_max; a++)
            best = std::max(best, add_sat(m[a], out[k - a]));
        out.push_back(best);
    }
    return out;
}

dist_int eta_numerator(const std::vector<dist_int>& m, dist_int d_lr, size_t block_rounds) {
    if (2 * block_rounds + 1 >= m.size())
        throw std::invalid_argument("crossing costs do not reach 2B + 1 rounds");
    dist_int one = m[block_rounds + 1], two = m[2 * block_rounds + 1];
    dist_int out = d_lr;
    if (!is_inf(one))
        out = std::min(out, 2 * one - d_lr);
    if (!is_inf(two))
        out = std::min(out, two - d_lr);
    return out;
}

// ---------------------------------------------------------------------------------------------

std::shared_ptr<StreamIndex> StreamIndex::create(
    const GapIndex& reference, const std::vector<uint32_t>& layer_of, size_t block_rounds, size_t halo_layers) {
    auto out = std::make_shared<StreamIndex>();
    out->tower = TowerTemplate::extract(reference, layer_of);
    if (block_rounds < 2 || block_rounds < out->tower.bottom.size())
        throw std::invalid_argument(
            "block_rounds must be at least " + std::to_string(std::max<size_t>(2, out->tower.bottom.size())));
    if (block_rounds == out->tower.bottom.size() && out->tower.bottom.back().num_nodes != out->tower.bulk.num_nodes)
        throw std::invalid_argument("the first seam would touch a round that is not like the bulk; increase block_rounds");
    if (halo_layers >= block_rounds)
        throw std::invalid_argument("halo_layers must be smaller than block_rounds");
    out->block_rounds = block_rounds;
    out->halo_layers = halo_layers;
    out->d_lr = reference.d_lr;
    for (auto v : {BOTTOM, BULK, TOP}) {
        const size_t rounds = out->variant_rounds(v);
        out->variants_[v] = GapIndex::create_from_interior_graph(out->tower.graph(rounds), out->tower.observable);
        out->variant_offsets_[v] = out->tower.layer_offsets(rounds);
        if (out->variants_[v]->d_lr != out->d_lr)
            throw std::invalid_argument(
                "d_LR of a window variant (" + std::to_string(out->variants_[v]->d_lr) +
                ") differs from the reference DEM's (" + std::to_string(out->d_lr) + "); the reference is too short");
    }
    return out;
}

// Every variant is itself a tower, so its ends are real ends. One block of padding separates the
// window from any end that the real tower does not have there. The clearances in a tower of more than
// 3B rounds are never smaller than that: windows start on multiples of B, and a window that has at
// most B + 1 layers above it is one of the last two, which use the top variant.
size_t StreamIndex::variant_rounds(Variant v) const {
    switch (v) {
        case BOTTOM:
            return 3 * block_rounds + 1;  // window in blocks 0, 1
        case BULK:
            return 4 * block_rounds + 1;  // window in blocks 1, 2
        default:
            return 4 * block_rounds;  // the last two windows in the last 3B + 1 layers
    }
}

std::shared_ptr<GapIndex> StreamIndex::make_tower_index(size_t rounds) const {
    return GapIndex::create_from_interior_graph(tower.graph(rounds), tower.observable);
}

void StreamIndex::set_short_index(size_t rounds, std::shared_ptr<GapIndex> index) {
    if (!is_short(rounds))
        throw std::invalid_argument("not a short tower");
    if (!index->finalized || index->graph.fingerprint() != tower.graph(rounds).fingerprint())
        throw std::invalid_argument("not a finalized index of this tower");
    std::lock_guard<std::mutex> lock(short_mutex_);
    // Never replaced: running decoders may hold pointers into the entry.
    shorts_.emplace(rounds, Short{std::move(index), tower.layer_offsets(rounds)});
}

const StreamIndex::Short& StreamIndex::short_entry(size_t rounds) const {
    std::lock_guard<std::mutex> lock(short_mutex_);
    auto it = shorts_.find(rounds);
    if (it == shorts_.end())
        throw std::invalid_argument(
            "no index for a short tower of " + std::to_string(rounds) + " rounds; call prepare_short first");
    return it->second;  // std::map entries never move
}

std::shared_ptr<const GapIndex> StreamIndex::short_index(size_t rounds) const {
    std::lock_guard<std::mutex> lock(short_mutex_);
    auto it = shorts_.find(rounds);
    return it == shorts_.end() ? nullptr : it->second.index;
}

void StreamIndex::finalize() {
    for (auto& v : variants_) {
        if (!v->finalized)
            throw std::logic_error("every window variant needs landmarks before finalize");
    }
    finalized_ = true;
}

StreamIndex::WindowMap StreamIndex::window_map(size_t w, size_t rounds) const {
    const int64_t B = (int64_t)block_rounds, E = (int64_t)halo_layers, first = (int64_t)w * B;
    WindowMap out;
    if (rounds > 0 && is_short(rounds)) {
        const Short& s = short_entry(rounds);
        out.index = s.index.get();
        out.offsets = &s.offsets;
        out.hi = (int64_t)rounds;
        return out;
    }
    Variant v;
    if (rounds > 0 && w + 3 >= num_blocks(rounds)) {
        v = TOP;
        out.shift = (int64_t)variant_rounds(TOP) - (int64_t)rounds;
        out.lo = B - E - out.shift;
        out.hi = (int64_t)rounds;
    } else if (w == 0) {
        v = BOTTOM;
        out.hi = 2 * B - 1 + E;
    } else {
        v = BULK;
        out.shift = B - first;
        out.lo = first - E;
        out.hi = first + 2 * B - 1 + E;
    }
    out.index = variants_[v].get();
    out.offsets = &variant_offsets_[v];
    return out;
}

dist_int StreamIndex::side_distance(uint8_t side, size_t layer, uint32_t local, size_t rounds) const {
    const size_t blocks = rounds > 0 ? num_blocks(rounds) : 0;
    const size_t block = std::min(layer / block_rounds, blocks > 0 ? blocks - 1 : SIZE_MAX);
    // Any window that contains the layer will do: the padding check makes them agree.
    const WindowMap map = window_map(block > 0 ? block - 1 : 0, rounds);
    const auto& h = side == SIDE_L ? map.index->h_l : map.index->h_r;
    return h[map.node(layer, local)];
}

bool StreamIndex::check_padding(size_t num_threads) const {
    const size_t B = block_rounds, E = halo_layers;
    struct Case {
        Variant v;
        size_t rounds;  // the same variant with doubled padding
        size_t shift;   // layer t of the variant is layer t + shift of the padded one
        size_t lo, hi;  // zone, in variant layers
        std::vector<size_t> cuts;
    };
    const Case cases[] = {
        {BOTTOM, 4 * B + 1, 0, 0, 2 * B - 1 + E, {2 * B - 1 + E}},
        {BULK, 6 * B + 1, B, B - E, 3 * B - 1 + E, {B - E, 3 * B - 1 + E}},
        {TOP, 5 * B, B, B - E, 4 * B, {B - E}},
    };
    ThreadPool pool(num_threads);
    for (const auto& c : cases) {
        const GapIndex& small = *variants_[c.v];
        const auto& so = variant_offsets_[c.v];
        const InteriorGraph big = tower.graph(c.rounds);
        const auto bo = tower.layer_offsets(c.rounds);
        const uint32_t begin = so[c.lo], end = so[c.hi + 1];
        const uint32_t delta = bo[c.lo + c.shift] - begin;
        auto same = [&](const std::vector<dist_int>& a, const std::vector<dist_int>& b) {
            return std::equal(a.begin() + begin, a.begin() + end, b.begin() + begin + delta);
        };
        if (!same(small.h_l, big.side_potential(SIDE_L)) || !same(small.h_r, big.side_potential(SIDE_R)))
            return false;
        std::vector<uint32_t> sources;
        for (size_t cut : c.cuts) {
            for (uint32_t x = so[cut]; x < so[cut + 1]; x++)
                sources.push_back(x);
        }
        std::atomic<bool> ok{true};
        pool.run(sources.size(), [&](size_t, size_t i) {
            if (ok.load() && !same(small.graph.dijkstra({{sources[i], 0}}), big.dijkstra({{sources[i] + delta, 0}})))
                ok.store(false);
        });
        if (!ok.load())
            return false;
    }
    return true;
}

}  // namespace fastgap
}  // namespace pm
