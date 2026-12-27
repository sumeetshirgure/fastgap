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

#include "pymatching/fastgap/tower_windows.h"

#include <algorithm>
#include <queue>
#include <stdexcept>

namespace pm {
namespace fastgap {

InteriorGraph slice_graph(const InteriorGraph& graph, uint32_t begin, uint32_t end) {
    if (begin >= end || end > graph.num_nodes)
        throw std::invalid_argument("bad slice of an interior graph");
    InteriorGraph g;
    g.num_nodes = end - begin;
    g.normalising_constant = graph.normalising_constant;
    g.boundary_weight.assign(graph.boundary_weight.begin() + begin, graph.boundary_weight.begin() + end);
    g.boundary_side.assign(graph.boundary_side.begin() + begin, graph.boundary_side.begin() + end);
    g.offsets.push_back(0);
    for (uint32_t u = begin; u < end; u++) {
        for (uint32_t e = graph.offsets[u]; e < graph.offsets[u + 1]; e++) {
            const uint32_t v = graph.neighbors[e];
            if (v < begin || v >= end)
                continue;
            g.neighbors.push_back(v - begin);
            g.weights.push_back(graph.weights[e]);
        }
        g.offsets.push_back((uint32_t)g.neighbors.size());
    }
    return g;
}

TowerDecoder::TowerDecoder(
    std::shared_ptr<const GapIndex> tower, std::vector<TowerWindow> windows, std::vector<uint32_t> layer_begin,
    dist_int w_perp)
    : tower_(std::move(tower)), windows_(std::move(windows)), mwpm_(tower_->make_mwpm()), w_perp_(w_perp) {
    if (layer_begin.size() < 2 || layer_begin.front() != 0 || layer_begin.back() != tower_->num_detectors() ||
        !std::is_sorted(layer_begin.begin(), layer_begin.end()) || w_perp < 0)
        throw std::invalid_argument("bad layers");
    num_layers_ = layer_begin.size() - 1;
    for (size_t t = 0; t < num_layers_; t++)
        layer_of_.insert(layer_of_.end(), layer_begin[t + 1] - layer_begin[t], (uint32_t)t);
    // The bound w_perp is checked here, not trusted.
    const auto& g = tower_->graph;
    for (uint32_t u = 0; u < g.num_nodes; u++) {
        for (uint32_t e = g.offsets[u]; e < g.offsets[u + 1]; e++) {
            const int64_t dt = std::abs((int64_t)layer_of_[u] - (int64_t)layer_of_[g.neighbors[e]]);
            if (g.weights[e] < dt * w_perp_)
                throw std::invalid_argument("an edge crosses rounds for less than w_perp per round");
        }
    }
    defect_at_.assign(g.num_nodes, -1);
    ball_.assign(g.num_nodes, DIST_INF);
    uint32_t covered = 0;
    if (windows_.empty())
        throw std::invalid_argument("a tower needs at least one window");
    for (const auto& w : windows_) {
        const uint32_t slice_end = w.slice_begin + (uint32_t)w.index->num_detectors();
        if (!w.index->finalized)
            throw std::invalid_argument("every window index needs landmarks (possibly none)");
        if (w.index->graph.normalising_constant != tower_->graph.normalising_constant)
            throw std::invalid_argument("a window index has different internal units from the tower");
        if (!(w.slice_begin <= w.zone_begin && w.zone_begin <= w.begin && w.begin < w.end && w.end <= w.zone_end &&
              w.zone_end <= slice_end && slice_end <= tower_->num_detectors()))
            throw std::invalid_argument("window, zone and slice are not nested");
        if (w.begin > covered)
            throw std::invalid_argument("the windows leave a gap");
        covered = std::max(covered, w.end);
        for (uint32_t x = w.zone_begin; x < w.zone_end; x++) {
            if (w.index->h_l[x - w.slice_begin] != tower_->h_l[x] || w.index->h_r[x - w.slice_begin] != tower_->h_r[x])
                throw std::invalid_argument("a window slice is too short: its boundary distances are not the tower's");
        }
    }
    if (windows_.front().begin != 0 || covered != tower_->num_detectors())
        throw std::invalid_argument("the windows do not cover the tower");
}

/// The defects of the window that can carry a logical, then the halo: their mates outside it.
void TowerDecoder::export_window(const TowerWindow& w, DualState& out) {
    out.clear();
    picked_.clear();
    blossoms_.clear();
    auto pick = [&](int32_t i) {
        new_index_[i] = (int32_t)picked_.size();
        picked_.push_back(i);
    };
    const auto& defects = ds_.defects;
    const size_t first = std::lower_bound(defects.begin(), defects.end(), w.begin) - defects.begin();
    for (size_t i = first; i < defects.size() && defects[i] < w.end; i++) {
        if (!is_inf(tower_->h_l[defects[i]]) && !is_inf(tower_->h_r[defects[i]]))
            pick((int32_t)i);
    }
    const size_t inside = picked_.size();
    for (size_t k = 0; k < inside; k++) {
        const int32_t m = ds_.mate[picked_[k]];
        if (m >= 0 && new_index_[m] < 0)
            pick(m);
    }
    const size_t n = picked_.size();
    for (size_t k = 0; k < n; k++) {
        const int32_t i = picked_[k];
        const uint32_t x = defects[i];
        const bool detached = x < w.zone_begin || x >= w.zone_end;
        if (detached) {
            out.detached.resize(n, 0);
            out.detached_h_l.resize(n, DIST_INF);
            out.detached_h_r.resize(n, DIST_INF);
            out.detached[k] = 1;
            out.detached_h_l[k] = tower_->h_l[x];
            out.detached_h_r[k] = tower_->h_r[x];
        }
        out.defects.push_back(detached ? 0 : x - w.slice_begin);
        out.y_leaf.push_back(ds_.y_leaf[i]);
        out.rho.push_back(ds_.rho[i]);
        for (uint32_t a = ds_.anc_offset[i]; a < ds_.anc_offset[i + 1]; a++) {
            const int32_t b = ds_.anc_blossom[a];
            auto [it, inserted] = blossoms_.emplace(b, (int32_t)out.y_blossom.size());
            if (inserted) {
                out.y_blossom.push_back(ds_.y_blossom[b]);
                out.blossom_depth.push_back(ds_.blossom_depth[b]);
            }
            out.anc_blossom.push_back(it->second);
            out.anc_prefix.push_back(ds_.anc_prefix[a]);
        }
        out.anc_offset.push_back((uint32_t)out.anc_blossom.size());
        const int32_t m = ds_.mate[i];
        out.mate.push_back(m >= 0 ? new_index_[m] : m);
    }
    for (int32_t i : picked_)
        new_index_[i] = -1;
    out.w_star = ds_.w_star;
    out.obs_mask = ds_.obs_mask;
}

/// The search of §3.3 with exact prices, for walks cheaper than `limit`. The hops from a state come
/// from a Dijkstra ball around it that stops where no hop can beat `best`: a hop to u through node z
/// costs at least d(x,z) + w_perp * |rounds between z and u| - rho_x - rho_u, so only nodes with
/// d(x,z) - layer_reach(z) < best - label + rho_x matter. With `all_hops`, the limit does not shrink
/// and every hop that some walk cheaper than `limit` can use is recorded.
TowerDecoder::ExactWalk TowerDecoder::exact_search(dist_int limit, std::vector<ExactHop>* all_hops) {
    const DualState& ds = ds_;
    const auto& g = tower_->graph;
    const auto& h_l = tower_->h_l;
    const auto& h_r = tower_->h_r;
    const size_t n = ds.num_defects();
    auto relevant = [&](size_t i) { return !is_inf(h_l[ds.defects[i]]) && !is_inf(h_r[ds.defects[i]]); };

    layer_reach_.assign(num_layers_, -DIST_INF);
    for (size_t i = 0; i < n; i++) {
        if (relevant(i)) {
            defect_at_[ds.defects[i]] = (int32_t)i;
            auto& r = layer_reach_[layer_of_[ds.defects[i]]];
            r = std::max(r, ds.rho[i]);
        }
    }
    for (size_t t = 1; t < num_layers_; t++)
        layer_reach_[t] = std::max(layer_reach_[t], layer_reach_[t - 1] - w_perp_);
    for (size_t t = num_layers_ - 1; t-- > 0;)
        layer_reach_[t] = std::max(layer_reach_[t], layer_reach_[t + 1] - w_perp_);

    constexpr int32_t FROM_L = -1, FREE_RELAY = -2, TO_R = -3, NONE = -4;
    struct Pred {
        int32_t state = NONE;  // where the hop started: a defect or FROM_L; or FREE_RELAY
        int32_t hop = NONE;    // the defect it landed on, or TO_R
        dist_int dist = 0;
    };
    typedef std::pair<dist_int, uint32_t> Item;
    typedef std::priority_queue<Item, std::vector<Item>, std::greater<Item>> Queue;
    std::vector<dist_int> label(n, DIST_INF);
    std::vector<Pred> pred(n);
    std::vector<uint8_t> settled(n, 0);
    Pred last;
    dist_int best = limit;
    Queue open;
    // The hop state -> u of price c (from label 0 on), then the relay to mate(u).
    auto land = [&](int32_t state, int32_t u, dist_int c, dist_int d) {
        const int32_t m = ds.mate[u];
        if (c >= best || m == MATE_L)
            return;
        if (all_hops != nullptr)
            all_hops->push_back({state, u, c - (state >= 0 ? label[state] : 0), d});
        if (m == MATE_R) {
            if (all_hops == nullptr) {
                best = c;
                last = {state, u, d};
            }
        } else if (c < label[m]) {
            label[m] = c;
            pred[m] = {state, u, d};
            open.push({c, (uint32_t)m});
        }
    };
    for (size_t u = 0; u < n; u++) {
        if (!relevant(u))
            continue;
        if (ds.mate[u] == MATE_L) {
            label[u] = 0;
            pred[u] = {FREE_RELAY, NONE, 0};
            open.push({0, (uint32_t)u});
        } else {
            const dist_int d = h_l[ds.defects[u]];
            land(FROM_L, (int32_t)u, d - ds.rho[u], d);
        }
    }
    Queue ball;
    while (!open.empty()) {
        const auto [l, x] = open.top();
        open.pop();
        if (l >= best)
            break;
        if (settled[x])
            continue;
        settled[x] = 1;
        const uint32_t source = ds.defects[x];
        const dist_int to_r = h_r[source] - ds.rho[x];
        if (l + to_r < best && all_hops != nullptr) {
            all_hops->push_back({(int32_t)x, -1, to_r, h_r[source]});
        } else if (l + to_r < best) {
            best = l + to_r;
            last = {(int32_t)x, TO_R, h_r[source]};
        }
        ball = Queue();
        ball_[source] = 0;
        ball_touched_.assign(1, source);
        ball.push({0, source});
        while (!ball.empty()) {
            const auto [d, z] = ball.top();
            ball.pop();
            if (d > ball_[z] || d - layer_reach_[layer_of_[z]] >= best - l + ds.rho[x])
                continue;
            const int32_t u = defect_at_[z];
            if (u >= 0 && u != (int32_t)x && u != ds.mate[x])
                land((int32_t)x, u, l + d - ds.rho[x] - ds.rho[u] + 2 * ds.beta(x, u), d);
            for (uint32_t e = g.offsets[z]; e < g.offsets[z + 1]; e++) {
                const uint32_t v = g.neighbors[e];
                const dist_int c = d + g.weights[e];
                if (c < ball_[v]) {
                    if (is_inf(ball_[v]))
                        ball_touched_.push_back(v);
                    ball_[v] = c;
                    ball.push({c, v});
                }
            }
        }
        for (uint32_t z : ball_touched_)
            ball_[z] = DIST_INF;
    }
    for (size_t i = 0; i < n; i++)
        defect_at_[ds.defects[i]] = -1;
    if (last.hop == NONE)
        return {best, DIST_INF};

    // Evaluate the walk (§3.5): gap <= cost if no defect occurs twice.
    dist_int cost = 0;
    std::vector<uint8_t> visited(n, 0);
    auto visit = [&](int32_t i) { return visited[i]++ == 0; };
    bool simple = true;
    for (Pred p = last;;) {
        cost += p.dist;
        if (p.hop != TO_R) {
            cost -= ds.r(p.hop);
            simple &= visit(p.hop);
        }
        if (p.state == FROM_L)
            break;
        cost -= ds.r(p.state);
        if (!visit(p.state))
            return {best, DIST_INF};
        p = pred[p.state];
        if (p.state == FREE_RELAY)
            break;
    }
    return {best, simple ? cost : DIST_INF};
}

/// min(limit, cost(P) over simple walks made of `hops`), or -1 if the budget runs out.
dist_int TowerDecoder::best_simple_walk(dist_int limit, const std::vector<ExactHop>& hops) {
    const DualState& ds = ds_;
    const size_t n = ds.num_defects();
    const size_t at_l = n;  // the state "standing at L"
    auto state_of = [&](int32_t from) { return from >= 0 ? (size_t)from : at_l; };
    auto ends = [&](const ExactHop& h) { return h.to < 0 || ds.mate[h.to] == MATE_R; };

    // Reduced cost to go, by Dijkstra from R over the reversed hops.
    std::vector<std::vector<uint32_t>> out(n + 1), into(n);
    std::vector<dist_int> to_go(n + 1, DIST_INF);
    typedef std::pair<dist_int, uint32_t> Item;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> open;
    auto relax = [&](size_t s, dist_int c) {
        if (c < to_go[s]) {
            to_go[s] = c;
            open.push({c, (uint32_t)s});
        }
    };
    for (uint32_t i = 0; i < hops.size(); i++) {
        out[state_of(hops[i].from)].push_back(i);
        if (ends(hops[i]))
            relax(state_of(hops[i].from), hops[i].price);
        else
            into[ds.mate[hops[i].to]].push_back(i);
    }
    while (!open.empty()) {
        const auto [c, s] = open.top();
        open.pop();
        if (c > to_go[s] || s == at_l)
            continue;
        for (uint32_t i : into[s])
            relax(state_of(hops[i].from), c + hops[i].price);
    }
    auto bound = [&](uint32_t i) {
        return is_inf(to_go[ends(hops[i]) ? 0 : ds.mate[hops[i].to]]) && !ends(hops[i])
                   ? DIST_INF
                   : hops[i].price + (ends(hops[i]) ? 0 : to_go[ds.mate[hops[i].to]]);
    };
    for (auto& v : out)
        std::sort(v.begin(), v.end(), [&](uint32_t a, uint32_t b) { return bound(a) < bound(b); });

    // Depth-first over simple walks, most promising hop first.
    dist_int best = limit;
    size_t budget = 200000;
    std::vector<uint8_t> used(n, 0);
    struct Frame {
        size_t state;
        size_t next;
        dist_int price;  // reduced cost so far
        dist_int cost;   // true cost so far, with r of the current state already subtracted
        int32_t landed;  // the defect whose relay led here, or -1
    };
    std::vector<Frame> stack;
    auto run = [&](size_t start) {
        stack.assign(1, {start, 0, 0, start == at_l ? 0 : -ds.r(start), -1});
        if (start != at_l)
            used[start] = 1;
        while (!stack.empty()) {
            Frame& f = stack.back();
            if (f.next == out[f.state].size() || f.price + bound(out[f.state][f.next]) >= best) {
                if (f.state != at_l)
                    used[f.state] = 0;
                if (f.landed >= 0)
                    used[f.landed] = 0;
                stack.pop_back();
                continue;
            }
            if (budget-- == 0)
                return false;
            const ExactHop& h = hops[out[f.state][f.next++]];
            if (h.to < 0) {
                best = std::min(best, f.cost + h.dist);
                continue;
            }
            const int32_t m = ds.mate[h.to];
            if (used[h.to])
                continue;
            const dist_int cost = f.cost + h.dist - ds.r(h.to);
            if (m == MATE_R) {
                best = std::min(best, cost);
                continue;
            }
            if (used[m])
                continue;
            used[h.to] = used[m] = 1;
            stack.push_back({(size_t)m, 0, f.price + h.price, cost - ds.r(m), h.to});
        }
        return true;
    };
    std::vector<size_t> starts(1, at_l);
    for (size_t i = 0; i < n; i++) {
        if (ds.mate[i] == MATE_L && to_go[i] < best)
            starts.push_back(i);
    }
    std::sort(starts.begin(), starts.end(), [&](size_t a, size_t b) { return to_go[a] < to_go[b]; });
    for (size_t s : starts) {
        if (to_go[s] < best && !run(s))
            return -1;
    }
    return best;
}

/// The exact gap, or -1. `upper_bound` must be >= the gap, and the cost of some class change.
dist_int TowerDecoder::certified_gap(dist_int upper_bound) {
    const ExactWalk walk = exact_search(upper_bound, nullptr);
    if (walk.price == upper_bound || walk.cost == walk.price)
        return walk.price;  // Delta_sigma <= gap <= the same number
    const dist_int limit = std::min(upper_bound, walk.cost);
    std::vector<ExactHop> hops;
    exact_search(limit, &hops);
    return best_simple_walk(limit, hops);
}

TowerResult TowerDecoder::decode(
    const std::vector<uint64_t>& events, const DecodeOptions& options, bool certify_gap) {
    if (!std::is_sorted(events.begin(), events.end()))
        throw std::invalid_argument("detection events must be sorted");
    const size_t observable = tower_->spec.observable;
    extract_dual_state(mwpm_, events, observable, ds_, ds_scratch_);
    if (options.check)
        check_dual_invariants(*tower_, ds_);
    TowerResult out;
    out.prediction = ds_.obs_mask ^ ((pm::obs_int)gauge_shift(tower_->spec, events) << observable);
    out.w_star = ds_.w_star;
    out.num_defects = (uint32_t)ds_.num_defects();
    out.gap_win = tower_->d_lr;
    new_index_.assign(ds_.num_defects(), -1);
    dist_int upper = tower_->d_lr;  // the bare L-R chain
    DecodeOptions o = options;
    o.upper_bound = certify_gap;
    for (const auto& w : windows_) {
        export_window(w, window_ds_);
        if (window_ds_.num_defects() == 0)
            continue;  // only the bare L-R chain, already covered by d_LR
        if (options.check && window_ds_.detached.empty())
            check_dual_invariants(*w.index, window_ds_);
        GapResult r;
        search_gap(*w.index, window_ds_, o, team_, SIZE_MAX, search_, r);
        out.gap_win = std::min(out.gap_win, r.gap_lb);
        upper = std::min(upper, r.gap_ub);
    }
    if (certify_gap)
        out.gap_exact = certified_gap(upper);
    return out;
}

}  // namespace fastgap
}  // namespace pm
