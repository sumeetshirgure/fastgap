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

#include <gtest/gtest.h>

#include "pymatching/fastgap/exact.h"
#include "pymatching/fastgap/fastgap_test_util.test.h"

using namespace pm::fastgap;

namespace {

dist_int lightest_vertical_edge(const InteriorGraph& g, size_t w) {
    dist_int best = DIST_INF;
    for (uint32_t u = 0; u < g.num_nodes; u++) {
        for (uint32_t e = g.offsets[u]; e < g.offsets[u + 1]; e++) {
            if (g.neighbors[e] / w != u / w)
                best = std::min(best, g.weights[e]);
        }
    }
    return best;
}

}  // namespace

TEST(FastgapTowerWindows, SliceKeepsInnerEdges) {
    std::mt19937_64 rng(1);
    auto idx = testutil::make_index(testutil::random_grid_dem(rng, 4, 9));
    auto s = slice_graph(idx->graph, 8, 24);
    ASSERT_EQ(s.num_nodes, 16u);
    for (uint32_t u = 0; u < 16; u++) {
        ASSERT_EQ(s.boundary_weight[u], idx->graph.boundary_weight[u + 8]);
        size_t inside = 0;
        for (uint32_t e = idx->graph.offsets[u + 8]; e < idx->graph.offsets[u + 9]; e++)
            inside += idx->graph.neighbors[e] >= 8 && idx->graph.neighbors[e] < 24;
        ASSERT_EQ(s.offsets[u + 1] - s.offsets[u], inside);
    }
    ASSERT_THROW(slice_graph(idx->graph, 5, 5), std::invalid_argument);
    ASSERT_THROW(slice_graph(idx->graph, 0, 99), std::invalid_argument);
}

/// Random blossom-heavy grids: the certified gap must be the gap, and spreading the observable
/// detector must not change the baseline.
TEST(FastgapTowerWindows, CertifiedGapIsExactOnRandomGrids) {
    std::mt19937_64 rng(2);
    size_t blossoms = 0, open_brackets = 0, solved = 0, shots = 0;
    for (size_t rep = 0; rep < 60; rep++) {
        const size_t w = 3 + rep % 4, h = 14;
        auto idx = testutil::make_index(testutil::random_grid_dem(rng, w, h, 0.5));
        std::vector<uint32_t> layers;
        for (size_t t = 0; t <= h; t++)
            layers.push_back((uint32_t)(t * w));
        const uint32_t n = (uint32_t)(w * h);
        // Overlapping windows of 6 rows. Every window may see the whole tower.
        std::vector<TowerWindow> windows;
        for (uint32_t row = 0; row + 6 <= h; row += 4)
            windows.push_back({row * (uint32_t)w, row + 8 > h ? n : (row + 6) * (uint32_t)w, 0, n, 0, idx});
        TowerDecoder tower(idx, windows, layers, lightest_vertical_edge(idx->graph, w));
        GapDecoder mono(idx);
        ExactBaseline published(idx), spread(idx, 1, 2);
        auto dem = stim::DetectorErrorModel(idx->dem_text);
        for (size_t s = 0; s < 100; s++) {
            auto events = testutil::sample_dem(dem, rng);
            auto exact = published.decode(events);
            auto other = spread.decode(events);
            ASSERT_EQ(exact.w_even, other.w_even);
            ASSERT_EQ(exact.w_odd, other.w_odd);
            DecodeOptions o;
            auto r = tower.decode(events, o, true);
            ASSERT_EQ(r.w_star, exact.w_star);
            if (r.gap_exact >= 0) {
                ASSERT_EQ(r.gap_exact, exact.gap);
                solved++;
            }
            o.pricing = Pricing::EXACT;
            auto m = mono.decode(events, o);
            ASSERT_GE(tower.decode(events, o).gap_win, m.gap_lb);
            open_brackets += m.gap_lb < exact.gap;
            blossoms += m.num_blossoms > 0;
            shots++;
        }
    }
    // The interesting cases occur, and the budget is ample for them.
    ASSERT_GT(blossoms, shots / 10);
    ASSERT_GT(open_brackets, 20u);
    ASSERT_GT(solved, shots * 99 / 100);
}

TEST(FastgapTowerWindows, RejectsBadLayouts) {
    std::mt19937_64 rng(3);
    auto idx = testutil::make_index(testutil::random_grid_dem(rng, 3, 4));
    std::vector<uint32_t> layers{0, 3, 6, 9, 12};
    const dist_int w = lightest_vertical_edge(idx->graph, 3);
    ASSERT_NO_THROW(TowerDecoder(idx, {{0, 12, 0, 12, 0, idx}}, layers, w));
    ASSERT_THROW(TowerDecoder(idx, {}, layers, w), std::invalid_argument);
    ASSERT_THROW(TowerDecoder(idx, {{0, 6, 0, 12, 0, idx}}, layers, w), std::invalid_argument);  // not covered
    ASSERT_THROW(TowerDecoder(idx, {{0, 12, 0, 12, 0, idx}}, layers, w + 1), std::invalid_argument);
    ASSERT_THROW(TowerDecoder(idx, {{0, 12, 0, 12, 0, idx}}, {0, 3}, w), std::invalid_argument);
}
