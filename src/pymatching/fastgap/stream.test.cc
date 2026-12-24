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

// Tests of the streaming pipeline, in the order of CLAUDE.md §10.8.

#include <gtest/gtest.h>

#include <map>

#include "pymatching/fastgap/exact.h"
#include "pymatching/fastgap/fastgap_test_util.test.h"
#include "pymatching/fastgap/stream_decoder.h"
#include "pymatching/sparse_blossom/driver/mwpm_decoding.h"

using namespace pm::fastgap;

namespace {

/// Rounds of the detectors of a stim surface-code memory: (d^2 - 1) / 2 detectors in the first and
/// in the last layer, d^2 - 1 in the others.
std::vector<uint32_t> surface_layers(size_t d, size_t rounds) {
    std::vector<uint32_t> out((d * d - 1) / 2, 0);
    for (size_t t = 1; t < rounds; t++)
        out.insert(out.end(), d * d - 1, (uint32_t)t);
    out.insert(out.end(), (d * d - 1) / 2, (uint32_t)rounds);
    return out;
}

void add_landmarks(GapIndex& idx, size_t count) {
    std::vector<LandmarkSource> sources;
    for (size_t i = 0; i < count; i++)
        sources.push_back({"n" + std::to_string(i), {(uint32_t)((i * 7919 + 13) % idx.graph.num_nodes)}});
    idx.set_landmarks(sources, "test");
}

struct Fixture {
    size_t d;
    double p;
    std::string task;
    std::shared_ptr<GapIndex> reference;
    std::shared_ptr<StreamIndex> index;

    Fixture(size_t d, double p, size_t B, size_t halo, const std::string& task = "rotated_memory_x") : d(d), p(p), task(task) {
        reference = GapIndex::create_from_dem(dem(2 * d).str(), 0);
        index = StreamIndex::create(*reference, surface_layers(d, 2 * d), B, halo);
        for (auto v : {StreamIndex::BOTTOM, StreamIndex::BULK, StreamIndex::TOP})
            add_landmarks(*index->variant(v), 6);
        index->finalize();
        // Without this the variants' artificial ends are visible from the window, and nothing holds.
        if (!index->check_padding(1))
            throw std::logic_error("test fixture: insufficient padding");
    }
    stim::DetectorErrorModel dem(size_t rounds) const {
        return testutil::surface_code_dem((uint32_t)d, rounds, p, task);
    }
    void prepare_short(size_t rounds) const {
        if (!index->is_short(rounds))
            return;
        auto idx = index->make_tower_index(rounds);
        add_landmarks(*idx, 6);
        index->set_short_index(rounds, idx);
    }
    dist_int eta_times_d() const {
        auto m = crossing_costs(reference->graph, surface_layers(d, 2 * d), d);
        return eta_numerator(extend_crossing_costs(m, 2 * index->block_rounds + 1), index->d_lr, index->block_rounds);
    }
};

typedef std::map<std::pair<uint32_t, uint32_t>, dist_int> EdgeMap;
EdgeMap edges_of(const InteriorGraph& g) {
    EdgeMap out;
    for (uint32_t u = 0; u < g.num_nodes; u++) {
        for (uint32_t e = g.offsets[u]; e < g.offsets[u + 1]; e++)
            out[{u, g.neighbors[e]}] = g.weights[e];
        if (g.boundary_side[u] != SIDE_NONE)
            out[{u, UINT32_MAX - g.boundary_side[u]}] = g.boundary_weight[u];
    }
    return out;
}

/// Slow reference: the search of §3.3 over the whole tower. A hop costs the smallest estimate that
/// any window containing both ends uses, or the L/R bound if no window contains both.
dist_int reference_search(const StreamDecoder& dec, size_t rounds) {
    const auto& index = dec.index();
    const auto& recs = dec.matcher().records();
    const size_t H = dec.matcher().num_blocks(), n = recs.size();
    std::vector<StreamIndex::WindowMap> maps;
    for (size_t w = 0; w + 1 < std::max<size_t>(H, 2); w++)
        maps.push_back(index.window_map(w, rounds));
    auto layer = [&](size_t i) { return recs[i].node->block->first_layer + recs[i].node->layer; };
    auto local = [&](size_t i) { return recs[i].node->local; };
    auto h = [&](uint8_t side, size_t i) { return index.side_distance(side, layer(i), local(i), rounds); };
    auto beta = [&](size_t i, size_t j) {
        dist_int out = 0;
        for (size_t k = 0; k < std::min(recs[i].ancestors.size(), recs[j].ancestors.size()); k++) {
            if (recs[i].ancestors[k].first != recs[j].ancestors[k].first)
                break;
            out += recs[i].ancestors[k].second;
        }
        return out;
    };
    auto price = [&](size_t i, size_t j) {
        dist_int best = DIST_INF;
        for (size_t w = 0; w < maps.size(); w++) {
            if (maps[w].covers(layer(i)) && maps[w].covers(layer(j)))
                best = std::min(best, maps[w].index->lower_bound(maps[w].node(layer(i), local(i)), maps[w].node(layer(j), local(j))));
        }
        if (is_inf(best))
            best = std::max(std::abs(h(SIDE_L, i) - h(SIDE_L, j)), std::abs(h(SIDE_R, i) - h(SIDE_R, j)));
        return std::max<dist_int>(0, best - recs[i].rho - recs[j].rho + 2 * beta(i, j));
    };
    std::vector<dist_int> label(n, DIST_INF);
    std::vector<uint8_t> done(n, 0), live(n);
    dist_int best = index.d_lr;
    for (size_t i = 0; i < n; i++)
        live[i] = !is_inf(h(SIDE_L, i)) && !is_inf(h(SIDE_R, i));
    auto land = [&](size_t u, dist_int c) {
        if (recs[u].mate == MATE_R)
            best = std::min(best, c);
        else if (recs[u].mate >= 0)
            label[recs[u].mate] = std::min(label[recs[u].mate], c);
    };
    for (size_t i = 0; i < n; i++) {
        if (!live[i])
            continue;
        if (recs[i].mate == MATE_L)
            label[i] = 0;
        land(i, h(SIDE_L, i) - recs[i].rho);
    }
    while (true) {
        size_t x = SIZE_MAX;
        for (size_t i = 0; i < n; i++) {
            if (!done[i] && !is_inf(label[i]) && (x == SIZE_MAX || label[i] < label[x]))
                x = i;
        }
        if (x == SIZE_MAX || label[x] >= best)
            return best;
        done[x] = 1;
        best = std::min(best, label[x] + h(SIDE_R, x) - recs[x].rho);
        for (size_t u = 0; u < n; u++) {
            if (live[u] && u != x)  // a settled state u is still a target: landing on it leads to mate(u)
                land(u, label[x] + price(x, u));
        }
    }
}

}  // namespace

// §10.8 step 2 -----------------------------------------------------------------------------------

TEST(FastgapStream, NonDestructiveExtractionIsBitIdentical) {
    std::mt19937_64 rng(5);
    size_t blossoms = 0, nested = 0;
    auto run = [&](const stim::DetectorErrorModel& dem, size_t shots) {
        auto idx = GapIndex::create_from_dem(dem.str(), 0);
        auto a = idx->make_mwpm(), b = idx->make_mwpm();
        DualState da, db;
        DualStateScratch scratch;
        for (size_t s = 0; s < shots; s++) {
            auto events = testutil::sample_dem(dem, rng);
            extract_dual_state(a, events, 0, da, scratch);
            process_timeline_until_completion(b, events);
            for (int repeat = 0; repeat < 2; repeat++) {  // reading changes nothing
                read_dual_state(b, events, 0, db, scratch);
                ASSERT_EQ(da.defects, db.defects);
                ASSERT_EQ(da.y_leaf, db.y_leaf);
                ASSERT_EQ(da.rho, db.rho);
                ASSERT_EQ(da.anc_offset, db.anc_offset);
                ASSERT_EQ(da.anc_blossom, db.anc_blossom);
                ASSERT_EQ(da.anc_prefix, db.anc_prefix);
                ASSERT_EQ(da.y_blossom, db.y_blossom);
                ASSERT_EQ(da.mate, db.mate);
                ASSERT_EQ(da.w_star, db.w_star);
                ASSERT_EQ(da.obs_mask, db.obs_mask);
            }
            b.flooder.match_edges.clear();
            shatter_blossoms_for_all_detection_events_and_extract_match_edges(b, events);
            blossoms += da.num_blossoms();
            for (auto depth : da.blossom_depth)
                nested += depth > 0;
        }
    };
    for (int trial = 0; trial < 6; trial++)
        run(testutil::random_grid_dem(rng, 7, 6, 0.6, 0.05, 0.3), 100);
    run(testutil::surface_code_dem(5, 5, 0.015, "rotated_memory_x"), 100);
    EXPECT_GT(blossoms, 0u);
    EXPECT_GT(nested, 0u);
}

TEST(FastgapStream, ComponentFilterNeverChangesTheResult) {
    std::mt19937_64 rng(6);
    for (auto task : {"rotated_memory_x", "rotated_memory_z"}) {
        auto dem = testutil::surface_code_dem(5, 5, 0.01, task);
        auto idx = testutil::make_index(dem, 6);
        GapDecoder dec(idx, 1);
        for (size_t s = 0; s < 150; s++) {
            auto events = testutil::sample_dem(dem, rng);
            for (auto pricing : {Pricing::INDEX, Pricing::EXACT}) {
                DecodeOptions on, off;
                on.pricing = off.pricing = pricing;
                on.upper_bound = off.upper_bound = true;
                off.filter_component = false;
                auto a = dec.decode(events, on), b = dec.decode(events, off);
                ASSERT_EQ(a.gap_lb, b.gap_lb);
                ASSERT_EQ(a.gap_ub, b.gap_ub);
                ASSERT_EQ(a.num_hops, b.num_hops);
                ASSERT_EQ(a.w_star, b.w_star);
                ASSERT_EQ(a.prediction, b.prediction);
            }
        }
    }
}

// Index (§10.4, §10.5) ---------------------------------------------------------------------------

TEST(FastgapStream, TemplateReproducesTheRealTower) {
    for (auto task : {"rotated_memory_x", "rotated_memory_z"}) {
        Fixture f(3, 0.004, 3, 1, task);
        EXPECT_LE(f.index->tower.top.size(), 2u);
        for (size_t rounds : {f.index->tower.min_rounds(), (size_t)5, (size_t)9, (size_t)23}) {
            auto real = GapIndex::create_from_dem(f.dem(rounds).str(), 0);
            auto ours = f.index->make_tower_index(rounds);
            EXPECT_EQ(real->graph.normalising_constant, ours->graph.normalising_constant);
            EXPECT_EQ(edges_of(real->graph), edges_of(ours->graph));
            EXPECT_EQ(real->d_lr, ours->d_lr);
        }
    }
}

TEST(FastgapStream, BlockHeightMatchesTheSpecTable) {
    struct Row {
        size_t d;
        double p;
        double eta_at_d;
        size_t b_min;
    };
    for (auto row : {Row{5, 1e-3, 1, 5}, Row{7, 1e-3, 1, 7}, Row{5, 3e-3, 1, 5}, Row{7, 3e-3, 1, 7}, Row{9, 1e-3, 0.993, 10}, Row{9, 3e-3, 0.965, 10}}) {
        size_t found[2];
        for (size_t factor : {2, 6}) {
            const size_t rounds = factor * row.d;
            auto ref = GapIndex::create_from_dem(testutil::surface_code_dem(row.d, rounds, row.p, "rotated_memory_x").str(), 0);
            auto m = extend_crossing_costs(crossing_costs(ref->graph, surface_layers(row.d, rounds), row.d), 4 * row.d + 1);
            size_t b = 1;
            while (b < 2 * row.d && eta_numerator(m, ref->d_lr, b) < ref->d_lr)
                b++;
            found[factor == 6] = b;
            EXPECT_NEAR((double)eta_numerator(m, ref->d_lr, row.d) / (double)ref->d_lr, row.eta_at_d, 6e-4) << row.d << " " << row.p;
        }
        EXPECT_EQ(found[0], row.b_min) << row.d << " " << row.p;
        EXPECT_EQ(found[0], found[1]);
    }
}

TEST(FastgapStream, PaddingSuffices) {
    Fixture f(3, 0.004, 4, 2);
    EXPECT_TRUE(f.index->check_padding(4));
    // The halo eats into the padding, and the check notices: for these codes it needs
    // B - E >= (d + 1) / 2, at any noise strength.
    for (size_t d : {3, 5}) {
        for (size_t B = 2; B <= d; B++) {
            for (size_t E = 0; E < B; E++) {
                auto ref = GapIndex::create_from_dem(testutil::surface_code_dem(d, 2 * d, 0.004, "rotated_memory_x").str(), 0);
                auto index = StreamIndex::create(*ref, surface_layers(d, 2 * d), B, E);
                EXPECT_EQ(index->check_padding(2), B - E >= (d + 1) / 2) << "d=" << d << " B=" << B << " E=" << E;
            }
        }
    }
}

TEST(FastgapStream, RejectsTowersWithoutUniformBulk) {
    auto ref = GapIndex::create_from_dem(testutil::surface_code_dem(3, 6, 0.004, "rotated_memory_x").str(), 0);
    auto layers = surface_layers(3, 6);
    EXPECT_NO_THROW(TowerTemplate::extract(*ref, layers));
    auto merged = layers;
    for (auto& t : merged)
        t = t > 2 ? t - 1 : t;  // two rounds in one layer
    EXPECT_THROW(TowerTemplate::extract(*ref, merged), std::invalid_argument);
    auto stretched = layers;
    for (auto& t : stretched)
        t = t > 2 ? t + 1 : t;  // an empty round
    EXPECT_THROW(TowerTemplate::extract(*ref, stretched), std::invalid_argument);
}

// §10.8 step 3 -----------------------------------------------------------------------------------

TEST(FastgapStream, FusionEqualsMonolithicDecode) {
    std::mt19937_64 rng(7);
    size_t blossoms = 0, max_reach = 0, changed = 0;
    for (auto task : {"rotated_memory_x", "rotated_memory_z"}) {
        for (size_t B : {2, 3, 5}) {
            Fixture f(3, 0.02, B, B > 2 ? 1 : 0, task);
            StreamDecoder dec(f.index);
            for (size_t rounds : {(size_t)4, B, 2 * B, 2 * B + 1, 3 * B, 3 * B + 1, 4 * B, 7 * B + 2, 30 + B}) {
                if (rounds < f.index->tower.min_rounds())
                    continue;
                f.prepare_short(rounds);
                auto dem = f.dem(rounds);
                auto real = GapIndex::create_from_dem(dem.str(), 0);
                add_landmarks(*real, 2);
                auto upstream = pm::detector_error_model_to_mwpm(dem, pm::NUM_DISTINCT_WEIGHTS);
                ExactBaseline exact(real);
                for (size_t s = 0; s < 25; s++) {
                    auto events = testutil::sample_dem(dem, rng);
                    auto got = dec.decode(events, rounds, {});  // `check` is on: verifies every fusion
                    auto want = pm::decode_detection_events_for_up_to_64_observables(upstream, events, false);
                    ASSERT_EQ(got.w_star, want.weight) << task << " B=" << B << " R=" << rounds;
                    if (exact.decode(events).gap > 0)
                        ASSERT_EQ(got.prediction, want.obs_mask);
                    ASSERT_EQ(got.num_defects, events.size());
                    max_reach = std::max(max_reach, got.max_reach);
                    for (const auto& st : dec.block_stats())
                        changed += st.num_changed;
                    // The final dual state is optimal for the whole tower: tight relays, sigma >= 0.
                    DecodeOptions o;
                    o.check = true;
                    dec.monolithic(*real, o);
                    for (const auto& rec : dec.matcher().records())
                        blossoms += !rec.ancestors.empty();
                }
            }
        }
    }
    EXPECT_GT(blossoms, 0u);
    EXPECT_GT(changed, 0u);
    EXPECT_GT(max_reach, 1u);  // some fusions reach back over more than one block
}

TEST(FastgapStream, EveryPrefixIsVerifiedWithinMinimalShares) {
    // Without defects every block is empty, and with one defect per block all matches are to seams or
    // boundaries at some point.
    Fixture f(3, 0.004, 2, 0);
    StreamDecoder dec(f.index);
    std::vector<uint64_t> none;
    auto r = dec.decode(none, 20, {});
    EXPECT_EQ(r.w_star, 0);
    EXPECT_EQ(r.gap_win, f.index->d_lr);
    auto real = GapIndex::create_from_dem(f.dem(20).str(), 0);
    auto upstream = pm::detector_error_model_to_mwpm(f.dem(20), pm::NUM_DISTINCT_WEIGHTS);
    for (uint64_t x = 0; x < real->num_detectors(); x++)
        ASSERT_EQ(dec.decode({x}, 20, {}).w_star,
                  pm::decode_detection_events_for_up_to_64_observables(upstream, {x}, false).weight);
}

// §10.8 step 4 -----------------------------------------------------------------------------------

TEST(FastgapStream, WindowsAgainstMonolithicAndExactGap) {
    std::mt19937_64 rng(8);
    size_t missed = 0, above_exact = 0, fits = 0, detached = 0, shots = 0;
    for (size_t d : {3, 5}) {
        for (size_t B : {2, 3, 5}) {
            for (size_t halo : {0, 1}) {
                if (B < halo + (d + 1) / 2)
                    continue;  // not enough padding, see PaddingSuffices
                const double p = d == 3 ? 0.012 : 0.006;
                Fixture f(d, p, B, halo);
                const dist_int eta_d = f.eta_times_d();
                StreamDecoder dec(f.index);
                for (size_t rounds : {2 * B + 1, 4 * B, 5 * B + 1, 6 * B + 1}) {
                    f.prepare_short(rounds);
                    auto dem = f.dem(rounds);
                    auto real = GapIndex::create_from_dem(dem.str(), 0);
                    add_landmarks(*real, 6);
                    ExactBaseline baseline(real);
                    const auto offsets = f.index->tower.layer_offsets(rounds);
                    for (size_t s = 0; s < 25; s++) {
                        shots++;
                        auto events = testutil::sample_dem(dem, rng);
                        auto exact = baseline.decode(events);
                        StreamOptions so;
                        auto index_priced = dec.decode(events, rounds, so);
                        ASSERT_GE(index_priced.gap_win, reference_search(dec, rounds));
                        so.pricing = Pricing::EXACT;
                        auto win = dec.decode(events, rounds, so);
                        ASSERT_LE(index_priced.gap_win, win.gap_win);
                        ASSERT_EQ(win.w_star, exact.w_star);
                        ASSERT_EQ(win.certified, rounds <= 2 * B);

                        DecodeOptions o;
                        o.pricing = Pricing::EXACT;
                        o.keep_walk = true;
                        auto mono = dec.monolithic(*real, o);
                        ASSERT_LE(mono.gap_lb, exact.gap);
                        ASSERT_GE(win.gap_win, mono.gap_lb);
                        // The blocks the monolithic walk visits, relays included.
                        size_t lo = SIZE_MAX, hi = 0;
                        const size_t H = f.index->num_blocks(rounds);
                        std::map<uint32_t, int64_t> uid_of;
                        const auto& recs = dec.matcher().records();
                        auto layer = [&](const DefectRecord& r) { return r.node->block->first_layer + r.node->layer; };
                        for (const auto& r : recs)
                            uid_of[offsets[layer(r)] + r.node->local] = r.node->uid;
                        auto visit = [&](int64_t uid) {
                            size_t b = std::min(layer(recs[uid]) / B, H - 1);
                            lo = std::min(lo, b);
                            hi = std::max(hi, b);
                        };
                        for (const auto& hop : mono.walk) {
                            for (int64_t x : {hop.from, hop.to}) {
                                if (x < 0)
                                    continue;
                                int64_t uid = uid_of.at((uint32_t)x);
                                visit(uid);
                                if (recs[uid].mate >= 0)
                                    visit(recs[uid].mate);
                            }
                        }
                        if (lo == SIZE_MAX || hi <= lo + 1) {
                            fits++;
                            ASSERT_EQ(win.gap_win, mono.gap_lb);
                        }
                        missed += win.gap_win > mono.gap_lb;
                        above_exact += win.gap_win > exact.gap;
                        // The culprit inequality of §10.4: gap_win <= 2 W^c - eta d_LR.
                        const dist_int w_c = exact.w_star + exact.gap;
                        ASSERT_LE(win.gap_win, 2 * w_c - eta_d) << "d=" << d << " B=" << B << " R=" << rounds;
                        ASSERT_LE(index_priced.gap_win, 2 * w_c - eta_d);
                        // Count halo mates that needed the detached path.
                        for (size_t w = 0; w + 1 < H; w++) {
                            const auto map = f.index->window_map(w, rounds);
                            for (const auto& r : recs) {
                                const size_t b = std::min(layer(r) / B, H - 1);
                                if (r.mate >= 0 && b >= w && b <= w + 1 && !map.covers(layer(recs[r.mate])))
                                    detached++;
                            }
                        }
                    }
                }
            }
        }
    }
    EXPECT_GT(fits, 0u);
    EXPECT_GT(missed, 0u);    // the small B really exercises missed walks
    EXPECT_GT(detached, 0u);  // and the detached halo
    std::cout << "[   INFO   ] shots=" << shots << " missed=" << missed << " above_exact=" << above_exact
              << " fits=" << fits << " detached=" << detached << "\n";
}

TEST(FastgapStream, SingleWindowIsTheCertifiedBound) {
    std::mt19937_64 rng(9);
    Fixture f(3, 0.01, 5, 2);
    StreamDecoder dec(f.index);
    for (size_t rounds : {4, 5, 7, 10}) {
        f.prepare_short(rounds);
        auto dem = f.dem(rounds);
        auto real = GapIndex::create_from_dem(dem.str(), 0);
        add_landmarks(*real, 6);
        ExactBaseline baseline(real);
        for (size_t s = 0; s < 60; s++) {
            auto events = testutil::sample_dem(dem, rng);
            auto r = dec.decode(events, rounds, {});
            ASSERT_TRUE(r.certified);
            ASSERT_LE(r.gap_win, baseline.decode(events).gap);
        }
    }
}

// §10.8 step 5 and §10.6 -------------------------------------------------------------------------

TEST(FastgapStream, ThreadsRerunsAndPruningNeverChangeTheResult) {
    Fixture f(3, 0.015, 3, 1);
    const size_t rounds = 26;
    auto dem = f.dem(rounds);
    StreamDecoder serial(f.index, 0);
    std::vector<std::vector<uint64_t>> shots;
    std::mt19937_64 rng(10);
    for (size_t s = 0; s < 40; s++)
        shots.push_back(testutil::sample_dem(dem, rng));
    size_t censored_windows = 0, reruns = 0;
    for (size_t threads : {0, 1, 2, 4, 10, 11, 12}) {  // 10 + n: with a fusion core
        const size_t workers = threads % 10;
        StreamDecoder dec(f.index, workers, threads >= 10);
        for (size_t s = 0; s < shots.size(); s++) {
            auto want = serial.decode(shots[s], rounds, {});
            auto want_windows = serial.windows();
            reruns += want.num_reruns;
            for (int mode = 0; mode < 4; mode++) {
                StreamOptions o;
                o.debug_rerun_all = mode & 1;
                o.shared_pruning = mode & 2;
                o.debug_jitter_us = workers ? 60 : 0;
                o.round_ns = mode == 3 ? 500 : 0;
                auto got = dec.decode(shots[s], rounds, o);
                ASSERT_EQ(got.gap_win, want.gap_win) << "workers=" << workers << " mode=" << mode;
                ASSERT_FALSE(got.censored);
                ASSERT_EQ(got.w_star, want.w_star);
                ASSERT_EQ(got.prediction, want.prediction);
                auto windows = dec.windows();
                ASSERT_EQ(windows.size(), want_windows.size());
                for (size_t w = 0; w < windows.size(); w++) {
                    ASSERT_TRUE(windows[w].done);
                    ASSERT_FALSE(windows[w].provisional);
                    if (windows[w].censored) {
                        censored_windows++;
                        ASSERT_LE(windows[w].gap, want_windows[w].gap);
                    } else {
                        ASSERT_EQ(windows[w].gap, want_windows[w].gap);
                    }
                }
            }
            // Threshold: exact below tau, censored at tau otherwise.
            for (dist_int tau : {want.gap_win / 2, want.gap_win, want.gap_win + 1}) {
                for (bool prune : {false, true}) {
                    StreamOptions o;
                    o.threshold = tau;
                    o.shared_pruning = prune;
                    auto got = dec.decode(shots[s], rounds, o);
                    // As in the single-block search: a search that finishes anyway reports the exact
                    // value uncensored even if that is >= tau.
                    ASSERT_EQ(got.gap_win, got.censored ? tau : want.gap_win);
                    if (want.gap_win < tau)
                        ASSERT_FALSE(got.censored);
                    ASSERT_EQ(dec.prefix().discard, want.gap_win < tau && want.gap_win < f.index->d_lr);
                }
            }
        }
    }
    EXPECT_GT(censored_windows, 0u);
    EXPECT_GT(reruns, 0u);
}

TEST(FastgapStream, PrefixAdvancesWhileStreaming) {
    Fixture f(3, 0.01, 3, 1);
    std::mt19937_64 rng(11);
    const size_t rounds = 20;
    auto events = testutil::sample_dem(f.dem(rounds), rng);
    std::sort(events.begin(), events.end());
    const auto offsets = f.index->tower.layer_offsets(rounds);
    StreamDecoder dec(f.index);
    dec.begin({});
    for (size_t t = 0; t <= rounds; t++) {
        std::vector<uint32_t> local;
        for (auto e : events) {
            if (e >= offsets[t] && e < offsets[t + 1])
                local.push_back((uint32_t)(e - offsets[t]));
        }
        if (t == rounds) {
            auto r = dec.finish(local.data(), local.size());
            EXPECT_EQ(r.gap_win, dec.decode(events, rounds, {}).gap_win);
            EXPECT_EQ(dec.prefix().completed_windows, f.index->num_blocks(rounds) - 1);
            EXPECT_EQ(dec.prefix().gap, r.gap_win);
        } else {
            dec.push_round(local.data(), local.size());
            const size_t complete_blocks = t / 3;  // decoded so far
            EXPECT_EQ(dec.prefix().completed_windows, complete_blocks >= 2 ? complete_blocks - 2 : 0);
        }
    }
}

TEST(FastgapStream, BadInputLeavesTheDecoderUsable) {
    Fixture f(3, 0.01, 3, 1);
    for (bool fusion_core : {false, true}) {
        StreamDecoder dec(f.index, 2, fusion_core);
        std::mt19937_64 rng(12);
        const size_t rounds = 17;
        auto events = testutil::sample_dem(f.dem(rounds), rng);
        auto want = dec.decode(events, rounds, {});
        uint32_t bad = 1000, twice[] = {1, 1};
        EXPECT_THROW(dec.push_round(&bad, 1), std::logic_error);  // no begin
        dec.begin({});
        EXPECT_THROW(dec.push_round(&bad, 1), std::invalid_argument);
        EXPECT_THROW(dec.push_round(twice, 2), std::invalid_argument);
        dec.push_round(nullptr, 0);
        EXPECT_THROW(dec.finish(nullptr, 0), std::invalid_argument);  // too short
        for (int i = 0; i < 6; i++)
            dec.push_round(twice, 1);
        EXPECT_THROW(dec.finish(nullptr, 0), std::invalid_argument);  // no index for this short tower
        EXPECT_THROW(dec.decode({1u << 30}, rounds, {}), std::invalid_argument);
        EXPECT_THROW(dec.decode({3, 3}, rounds, {}), std::invalid_argument);
        for (int i = 0; i < 3; i++) {  // abandoned halfway, then reused
            dec.begin({});
            for (int t = 0; t < 11; t++)
                dec.push_round(twice, 1);
            auto got = dec.decode(events, rounds, {});
            EXPECT_EQ(got.gap_win, want.gap_win);
            EXPECT_EQ(got.w_star, want.w_star);
        }
    }
}
