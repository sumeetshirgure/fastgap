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

#ifndef PYMATCHING2_FASTGAP_STREAM_DECODER_H
#define PYMATCHING2_FASTGAP_STREAM_DECODER_H

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "pymatching/fastgap/gap_decoder.h"
#include "pymatching/fastgap/stream_index.h"
#include "pymatching/fastgap/stream_matcher.h"

namespace pm {
namespace fastgap {

struct StreamOptions {
    /// Early-termination threshold tau in internal units, per window (< 0: none).
    dist_int threshold = -1;
    Pricing pricing = Pricing::INDEX;
    /// Shared pruning (CLAUDE.md §10.6): searches stop at the current minimum over windows. The
    /// tower's value is unchanged, but single windows may only report a lower bound (censored).
    bool shared_pruning = false;
    /// Verify the matcher after every fusion and the dual invariants of every window. Slow.
    bool check = CHECKS_DEFAULT_ON;
    /// Real-time emulation: layer t becomes available (t + 1) * round_ns after `begin`, and the
    /// decoder waits for it. 0: every layer is available when it is pushed.
    int64_t round_ns = 0;
    /// Test hooks: after every fusion, rerun all windows; make workers finish in random order.
    bool debug_rerun_all = false;
    uint32_t debug_jitter_us = 0;
};

/// Latest result of one window (blocks w and w + 1; the only block if the tower has just one).
struct WindowResult {
    dist_int gap = DIST_INF;  // G_b
    bool censored = false;    // stopped at the threshold or at the pruning cap: the value is >= gap
    bool done = false;        // `gap` belongs to the latest snapshot
    bool provisional = false; // some mate was still matched to the open top end
    uint32_t num_defects = 0;
    uint32_t num_searches = 0;
    int64_t t_gap_ns = 0;
    int64_t lag_ns = 0;  // from the arrival of the round that made it searchable to its value
};

struct StreamResult {
    pm::obs_int prediction = 0;  // original (un-gauged) observable labels
    dist_int w_star = 0;
    /// min(d_LR, min_b G_b). With more than two blocks this is NOT a certified lower bound on the
    /// gap (CLAUDE.md §10.4).
    dist_int gap_win = 0;
    bool censored = false;
    /// One window covered the whole tower, so gap_win is the certified single-block bound.
    bool certified = false;
    size_t rounds = 0;
    size_t num_blocks = 0;
    size_t num_defects = 0;
    size_t num_reruns = 0;
    /// The largest number of blocks a fusion reached back: 1 if only the block below the seam
    /// changed, 0 if nothing older changed.
    size_t max_reach = 0;
    int64_t t_decode_ns = 0;   // sum of P_b
    int64_t t_fuse_ns = 0;     // sum of F_b, including the record update
    int64_t t_export_ns = 0;   // sum of the snapshot exports
    int64_t t_gap_ns = 0;      // sum of the window searches, reruns included
    int64_t t_finish_ns = 0;   // from the last round's arrival to the final value
};

/// Per-block timings and the reach of each fusion, for logging.
struct BlockStats {
    int64_t t_decode_ns = 0;
    int64_t t_fuse_ns = 0;
    int64_t t_export_ns = 0;
    uint32_t num_defects = 0;
    uint32_t num_changed = 0;  // older defects changed by this fusion
    uint32_t reach = 0;        // blocks between this one and the oldest changed one
    /// From the arrival of the round that completed the block (the first of the next one) to the end
    /// of its decode, and to the end of its fusion and exports. They grow if a stage cannot keep up.
    int64_t decode_lag_ns = 0;
    int64_t fuse_lag_ns = 0;
};

/// Value of the tower so far (CLAUDE.md §10.6): the minimum over the windows that are complete with
/// no gap below them. Provisional: a later fusion may still change these windows.
struct PrefixGap {
    size_t completed_windows = 0;
    dist_int gap = DIST_INF;  // min(d_LR, the completed windows)
    /// A completed window with settled mates has G_b < tau (only with a threshold).
    bool discard = false;
};

/// Streaming decoder for `d x d x R` memories (CLAUDE.md §10). The calling thread is core 0, the
/// matcher; `num_gap_workers` threads search windows (0: the caller searches them itself, in
/// order). With `fusion_core`, the caller only decodes blocks, and one more thread fuses them and
/// exports the windows. Results never depend on the threads or on the order in which they finish.
///
/// Usage per tower: `begin`, `push_round` for layers 0..R-1, `finish` with layer R (the detectors
/// closed by the final readout). A block is decoded when the next round shows that it is not the
/// last one. After an exception, call `begin` again.
class StreamDecoder {
   public:
    StreamDecoder(std::shared_ptr<const StreamIndex> index, size_t num_gap_workers = 0, bool fusion_core = false);
    ~StreamDecoder();
    StreamDecoder(const StreamDecoder&) = delete;

    void begin(const StreamOptions& options);
    void push_round(const uint32_t* events, size_t num_events);
    StreamResult finish(const uint32_t* events, size_t num_events);

    /// Decodes a complete tower given as detector ids of the R-round DEM, sorted or not.
    StreamResult decode(const std::vector<uint64_t>& detection_events, size_t rounds, const StreamOptions& options);

    PrefixGap prefix() const;
    size_t rounds_received() const {
        return next_layer_;
    }

    /// Of the current tower; complete after `finish`.
    std::vector<WindowResult> windows() const;
    std::vector<BlockStats> block_stats() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return stats_;
    }

    /// The monolithic search on the finished tower, from the same final dual state (the reference
    /// of §10.8). `tower_index` is a finalized index of exactly this tower.
    GapResult monolithic(const GapIndex& tower_index, const DecodeOptions& options);

    const StreamIndex& index() const {
        return *index_;
    }
    size_t num_gap_workers() const {
        return workers_.size();
    }
    bool has_fusion_core() const {
        return fusion_thread_.joinable();
    }
    /// Only while no tower is being decoded.
    const StreamMatcher& matcher() const {
        return matcher_;
    }

   private:
    typedef std::chrono::steady_clock Clock;
    struct FuseJob {
        std::unique_ptr<TowerBlock> block;
        size_t rounds = 0;
        BlockStats stats;
        Clock::time_point arrival;
    };
    struct Job {
        size_t window = 0;
        uint64_t version = 0;
        StreamIndex::WindowMap map;
        DualState ds;
        bool provisional = false;
        dist_int cap = DIST_INF;
        Clock::time_point arrival;
    };
    struct Slot {
        WindowResult result;
        uint64_t version = 0;  // of the latest snapshot
    };
    struct Searcher {
        SpinTeam team{1};
        SearchScratch scratch;
        uint64_t rng = 1;
    };

    void check_events(const uint32_t* events, size_t n, uint32_t num_nodes);
    void append_events(const uint32_t* events, size_t n);
    void process_block(size_t rounds);
    void await_arrival();
    void fuse_block(FuseJob& job);
    void fusion_loop();
    void wait_fused();
    void submit(size_t window, size_t rounds, Clock::time_point arrival, dist_int cap = DIST_INF);
    void search(Job& job, Searcher& searcher);
    void worker_loop(size_t id);
    void wait_idle();
    void cancel_jobs();
    dist_int current_min() const;  // requires mutex_
    std::unique_ptr<Job> take_job_buffer();

    std::shared_ptr<const StreamIndex> index_;
    StreamMatcher matcher_;
    StreamOptions options_;
    bool active_ = false;
    size_t next_layer_ = 0;
    size_t next_block_ = 0;
    Clock::time_point start_;
    Clock::time_point arrival_;  // of the latest layer
    size_t rounds_ = 0;  // 0 until finish
    std::vector<StreamMatcher::Event> buffer_;  // events of the current block
    std::vector<uint8_t> seen_;
    std::vector<BlockStats> stats_;
    size_t max_reach_ = 0;
    size_t num_reruns_ = 0;

    mutable std::mutex mutex_;
    std::condition_variable work_cv_;
    std::condition_variable idle_cv_;
    std::deque<std::unique_ptr<Job>> queue_;
    std::vector<std::unique_ptr<Job>> free_jobs_;
    std::vector<Slot> slots_;
    size_t running_ = 0;
    int64_t t_gap_total_ = 0;
    std::exception_ptr error_;
    std::atomic<size_t> queued_{0};  // lets idle workers spin briefly before they sleep
    std::atomic<bool> stop_{false};
    std::atomic<size_t> unsearched_{0};  // windows queued or running
    std::condition_variable fuse_cv_;
    std::condition_variable fused_cv_;
    std::deque<FuseJob> fuse_queue_;
    std::atomic<size_t> fuse_queued_{0};
    std::atomic<size_t> unfused_{0};  // blocks queued or being fused
    Searcher own_searcher_;           // for whoever searches without gap workers
    std::thread fusion_thread_;
    std::vector<std::thread> workers_;
};

}  // namespace fastgap
}  // namespace pm

#endif  // PYMATCHING2_FASTGAP_STREAM_DECODER_H
