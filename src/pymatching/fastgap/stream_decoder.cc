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

#include "pymatching/fastgap/stream_decoder.h"

#include <algorithm>
#include <chrono>
#include <utility>

namespace pm {
namespace fastgap {

namespace {

int64_t ns_between(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
}

void ask_for_fast_core() {
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

/// Spins until `count` is not 0 (`want_zero`: until it is 0), or for so long that the caller had
/// better sleep: waking a sleeping thread costs microseconds.
void spin_on(const std::atomic<size_t>& count, bool want_zero, const std::atomic<bool>* stop = nullptr) {
    const auto deadline = std::chrono::steady_clock::now() + SpinTeam::SPIN_BEFORE_SLEEP;
    do {
        for (int i = 0; i < 256; i++) {
            if ((count.load(std::memory_order_acquire) == 0) == want_zero || (stop && stop->load()))
                return;
            cpu_relax();
        }
    } while (std::chrono::steady_clock::now() < deadline);
}

}  // namespace

StreamDecoder::StreamDecoder(std::shared_ptr<const StreamIndex> index, size_t num_gap_workers, bool fusion_core)
    : index_(index), matcher_(index) {
    for (size_t i = 0; i < num_gap_workers; i++) {
        workers_.emplace_back([this, i] {
            ask_for_fast_core();
            worker_loop(i);
        });
    }
    if (fusion_core) {
        fusion_thread_ = std::thread([this] {
            ask_for_fast_core();
            fusion_loop();
        });
    }
}

StreamDecoder::~StreamDecoder() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_.store(true);
    }
    work_cv_.notify_all();
    fuse_cv_.notify_all();
    if (fusion_thread_.joinable())
        fusion_thread_.join();
    for (auto& t : workers_)
        t.join();
}

// ---------------------------------------------------------------------------------------------
// Matcher thread

void StreamDecoder::begin(const StreamOptions& options) {
    cancel_jobs();
    matcher_.reset();
    options_ = options;
    next_layer_ = 0;
    next_block_ = 0;
    rounds_ = 0;
    buffer_.clear();
    max_reach_ = 0;
    num_reruns_ = 0;
    std::lock_guard<std::mutex> lock(mutex_);
    stats_.clear();
    slots_.clear();
    t_gap_total_ = 0;
    error_ = nullptr;
    active_ = true;
    start_ = Clock::now();
}

/// Sets `arrival_` for the next layer, waiting for it in real-time emulation.
void StreamDecoder::await_arrival() {
    arrival_ = Clock::now();
    if (options_.round_ns <= 0)
        return;
    const auto due = start_ + std::chrono::nanoseconds(options_.round_ns * (int64_t)(next_layer_ + 1));
    while (Clock::now() < due)
        cpu_relax();
    arrival_ = due;  // also if the decoder is late: the data was there
}

void StreamDecoder::check_events(const uint32_t* events, size_t n, uint32_t num_nodes) {
    seen_.assign(num_nodes, 0);
    for (size_t i = 0; i < n; i++) {
        if (events[i] >= num_nodes)
            throw std::invalid_argument(
                "round " + std::to_string(next_layer_) + " has " + std::to_string(num_nodes) +
                " detectors, but got a detection event at position " + std::to_string(events[i]));
        if (seen_[events[i]]++)
            throw std::invalid_argument("duplicate detection event in round " + std::to_string(next_layer_));
    }
}

void StreamDecoder::append_events(const uint32_t* events, size_t n) {
    const uint32_t layer = (uint32_t)(next_layer_ - next_block_ * index_->block_rounds);
    for (size_t i = 0; i < n; i++)
        buffer_.push_back({layer, events[i]});
    next_layer_++;
}

void StreamDecoder::push_round(const uint32_t* events, size_t n) {
    if (!active_)
        throw std::logic_error("call begin before push_round");
    check_events(events, n, index_->tower.layer(next_layer_).num_nodes);  // a bad round changes nothing
    await_arrival();
    // This round shows that the full block below it is not the last one.
    if (next_layer_ > 0 && next_layer_ % index_->block_rounds == 0)
        process_block(0);
    append_events(events, n);
}

StreamResult StreamDecoder::finish(const uint32_t* events, size_t n) {
    if (!active_)
        throw std::logic_error("call begin before finish");
    const size_t rounds = next_layer_;
    if (rounds < index_->tower.min_rounds())
        throw std::invalid_argument(
            "streaming needs at least " + std::to_string(index_->tower.min_rounds()) + " rounds, got " +
            std::to_string(rounds));
    if (index_->is_short(rounds) && index_->short_index(rounds) == nullptr)
        throw std::invalid_argument(
            "no index for a short tower of " + std::to_string(rounds) + " rounds; call prepare_short first");
    check_events(events, n, index_->tower.layer(rounds, rounds).num_nodes);
    await_arrival();
    append_events(events, n);
    process_block(rounds);
    wait_fused();
    wait_idle();
    // Shared pruning: a window that was cut off below the final minimum has to be searched again,
    // because the window that set its cap has since been rerun to a higher value.
    while (options_.shared_pruning) {
        dist_int best = index_->is_short(rounds) ? index_->short_index(rounds)->d_lr : index_->d_lr;
        std::vector<size_t> again;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (const auto& s : slots_) {
                if (!s.result.censored)
                    best = std::min(best, s.result.gap);
            }
            const dist_int stop = options_.threshold >= 0 ? std::min(best, options_.threshold) : best;
            for (size_t w = 0; w < slots_.size(); w++) {
                if (slots_[w].result.censored && slots_[w].result.gap < stop)
                    again.push_back(w);
            }
        }
        if (again.empty())
            break;
        for (size_t w : again)
            submit(w, rounds, arrival_, best);
        wait_idle();
    }

    StreamResult res;
    res.rounds = rounds;
    res.num_blocks = matcher_.num_blocks();
    res.certified = res.num_blocks <= 2;
    res.w_star = matcher_.w_star();
    res.prediction =
        matcher_.obs_mask() ^ ((pm::obs_int)matcher_.gauge_shift() << index_->tower.observable);
    res.num_defects = matcher_.records().size();
    res.num_reruns = num_reruns_;
    res.max_reach = max_reach_;
    for (const auto& s : stats_) {
        res.t_decode_ns += s.t_decode_ns;
        res.t_fuse_ns += s.t_fuse_ns;
        res.t_export_ns += s.t_export_ns;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        // Every window's value is at most d_LR (the bare L-R chain) unless it was cut off.
        dist_int exact = index_->is_short(rounds) ? index_->short_index(rounds)->d_lr : index_->d_lr;
        dist_int cut = DIST_INF;
        for (const auto& s : slots_)
            (s.result.censored ? cut : exact) = std::min(s.result.censored ? cut : exact, s.result.gap);
        res.gap_win = std::min(exact, cut);
        res.censored = cut < exact;
        res.t_gap_ns = t_gap_total_;
    }
    active_ = false;
    res.t_finish_ns = ns_between(arrival_, Clock::now());
    return res;
}

StreamResult StreamDecoder::decode(
    const std::vector<uint64_t>& detection_events, size_t rounds, const StreamOptions& options) {
    const auto offsets = index_->tower.layer_offsets(rounds);
    std::vector<uint64_t> events = detection_events;
    std::sort(events.begin(), events.end());
    if (!events.empty() && events.back() >= offsets.back())
        throw std::invalid_argument(
            "detection event D" + std::to_string(events.back()) + " is outside a tower of " + std::to_string(rounds) +
            " rounds, which has " + std::to_string(offsets.back()) + " detectors");
    begin(options);
    std::vector<uint32_t> local;
    size_t next = 0;
    for (size_t t = 0;; t++) {
        local.clear();
        for (; next < events.size() && events[next] < offsets[t + 1]; next++)
            local.push_back((uint32_t)(events[next] - offsets[t]));
        if (t == rounds)
            return finish(local.data(), local.size());
        push_round(local.data(), local.size());
    }
}

void StreamDecoder::process_block(size_t rounds) {
    FuseJob job;
    job.rounds = rounds;
    job.arrival = arrival_;
    job.stats.num_defects = (uint32_t)buffer_.size();
    try {
        const auto t0 = Clock::now();
        job.block = matcher_.decode(next_block_, buffer_, rounds);
        const auto t1 = Clock::now();
        job.stats.t_decode_ns = ns_between(t0, t1);
        job.stats.decode_lag_ns = ns_between(arrival_, t1);
        buffer_.clear();
        next_block_++;
        rounds_ = rounds;
        if (!has_fusion_core()) {
            fuse_block(job);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (error_)
                std::rethrow_exception(error_);
            fuse_queue_.push_back(std::move(job));
            unfused_.fetch_add(1);
            fuse_queued_.fetch_add(1);
        }
        fuse_cv_.notify_one();
    } catch (...) {
        active_ = false;
        throw;
    }
}

/// F_b and everything that follows from it. Runs on the fusion core if there is one.
void StreamDecoder::fuse_block(FuseJob& job) {
    const size_t b = matcher_.num_blocks();
    const size_t rounds = job.rounds;
    BlockStats& st = job.stats;
    const auto t1 = Clock::now();
    matcher_.fuse(std::move(job.block));
    st.t_fuse_ns = ns_between(t1, Clock::now());
    if (options_.check)
        matcher_.verify();

    // Windows that changed since their last export (CLAUDE.md §10.6). A defect belongs to the
    // windows of its own block and, as a possible halo, to those of its mate's block. If its mate
    // changed, the old partner changed too and reports its own block.
    const size_t old_windows = slots_.size();
    std::vector<uint8_t> dirty(old_windows, options_.debug_rerun_all ? 1 : 0);
    size_t oldest = b;
    const size_t B = index_->block_rounds;
    auto mark = [&](const DefectRecord& rec) {
        const size_t block = rec.node->block->first_layer / B;
        if (block < old_windows)
            dirty[block] = 1;
        if (block >= 1 && block - 1 < old_windows)
            dirty[block - 1] = 1;
        return block;
    };
    for (int64_t uid : matcher_.changed()) {
        const DefectRecord& rec = matcher_.records()[uid];
        oldest = std::min(oldest, mark(rec));
        if (rec.mate >= 0)
            mark(matcher_.records()[rec.mate]);
    }
    st.num_changed = (uint32_t)matcher_.changed().size();
    st.reach = (uint32_t)(b - oldest);
    max_reach_ = std::max<size_t>(max_reach_, st.reach);

    // Window w needs block w + 2 to be fused, or the tower to have ended (CLAUDE.md §10.2).
    const size_t new_windows = rounds > 0 ? std::max<size_t>(b, 1) : (b >= 1 ? b - 1 : 0);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        slots_.resize(new_windows);
    }
    const auto t3 = Clock::now();
    for (size_t w = 0; w < old_windows; w++) {
        if (dirty[w]) {
            num_reruns_++;
            submit(w, rounds, job.arrival);
        }
    }
    for (size_t w = old_windows; w < new_windows; w++)
        submit(w, rounds, job.arrival);
    const auto t4 = Clock::now();
    st.t_export_ns = ns_between(t3, t4);
    st.fuse_lag_ns = ns_between(job.arrival, t4);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stats_.push_back(st);
    }
    if (workers_.empty()) {
        // The caller searches the windows itself; do not count that as export time.
        wait_idle();
    }
}

void StreamDecoder::fusion_loop() {
    while (true) {
        spin_on(fuse_queued_, false, &stop_);
        FuseJob job;
        bool failed;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            fuse_cv_.wait(lock, [&] { return stop_.load() || !fuse_queue_.empty(); });
            if (stop_.load())
                return;
            job = std::move(fuse_queue_.front());
            fuse_queue_.pop_front();
            fuse_queued_.fetch_sub(1);
            failed = error_ != nullptr;  // then the tower is lost; just drain the queue
        }
        std::exception_ptr error;
        if (!failed) {
            try {
                fuse_block(job);
            } catch (...) {
                error = std::current_exception();
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (error && !error_)
                error_ = error;
            unfused_.fetch_sub(1);
        }
        fused_cv_.notify_all();
    }
}

/// Returns once every decoded block has been fused and its windows are queued.
void StreamDecoder::wait_fused() {
    if (!has_fusion_core())
        return;
    spin_on(unfused_, true);
    std::unique_lock<std::mutex> lock(mutex_);
    fused_cv_.wait(lock, [&] { return unfused_.load() == 0; });
    if (error_ && workers_.empty()) {
        active_ = false;
        std::rethrow_exception(std::exchange(error_, nullptr));
    }
}


std::unique_ptr<StreamDecoder::Job> StreamDecoder::take_job_buffer() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (free_jobs_.empty())
        return std::make_unique<Job>();
    auto job = std::move(free_jobs_.back());
    free_jobs_.pop_back();
    return job;
}

void StreamDecoder::submit(size_t w, size_t rounds, Clock::time_point arrival, dist_int cap) {
    auto job = take_job_buffer();
    job->arrival = arrival;
    job->window = w;
    job->cap = cap;
    job->map = index_->window_map(w, rounds);
    const size_t last = std::min(w + 1, matcher_.num_blocks() - 1);
    job->provisional = matcher_.export_blocks(w, last, job->map, rounds, job->ds);
    if (options_.check && job->ds.detached.empty())
        check_dual_invariants(*job->map.index, job->ds);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        job->version = ++slots_[w].version;  // results of older snapshots are dropped from now on
        slots_[w].result.done = false;
        queue_.push_back(std::move(job));
        queued_.fetch_add(1);
        unsearched_.fetch_add(1);
    }
    work_cv_.notify_one();
}

// ---------------------------------------------------------------------------------------------
// Gap workers

dist_int StreamDecoder::current_min() const {
    dist_int out = DIST_INF;
    for (const auto& s : slots_) {
        // Never cap by a value that was itself cut off: two such windows could keep each other
        // censored below the true minimum.
        if (s.result.done && !s.result.censored)
            out = std::min(out, s.result.gap);
    }
    return out;
}

void StreamDecoder::search(Job& job, Searcher& searcher) {
    DecodeOptions o;
    o.threshold = options_.threshold;
    o.pricing = options_.pricing;
    o.check = options_.check;
    o.cap = job.cap;
    if (options_.shared_pruning) {
        std::lock_guard<std::mutex> lock(mutex_);
        o.cap = std::min(o.cap, current_min());
    }
    if (options_.debug_jitter_us > 0) {
        searcher.rng = searcher.rng * 6364136223846793005ULL + 1442695040888963407ULL;
        std::this_thread::sleep_for(std::chrono::microseconds((searcher.rng >> 33) % options_.debug_jitter_us));
    }
    GapResult r;
    const auto t0 = Clock::now();
    search_gap(*job.map.index, job.ds, o, searcher.team, SIZE_MAX, searcher.scratch, r);
    const auto t1 = Clock::now();
    const int64_t dt = ns_between(t0, t1);

    std::lock_guard<std::mutex> lock(mutex_);
    t_gap_total_ += dt;
    Slot& slot = slots_[job.window];
    slot.result.num_searches++;
    if (slot.version != job.version)
        return;  // a newer snapshot of this window is on its way
    slot.result.gap = r.gap_lb;
    slot.result.censored = r.censored;
    slot.result.provisional = job.provisional;
    slot.result.num_defects = (uint32_t)job.ds.num_defects();
    slot.result.t_gap_ns = dt;
    slot.result.lag_ns = ns_between(job.arrival, t1);
    slot.result.done = true;
}

void StreamDecoder::worker_loop(size_t id) {
    Searcher searcher;
    searcher.rng = 0x9E3779B97F4A7C15ULL * (id + 1);
    while (true) {
        spin_on(queued_, false, &stop_);
        std::unique_ptr<Job> job;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            work_cv_.wait(lock, [&] { return stop_.load() || !queue_.empty(); });
            if (stop_.load())
                return;
            job = std::move(queue_.front());
            queue_.pop_front();
            queued_.fetch_sub(1);
            running_++;
        }
        std::exception_ptr error;
        try {
            search(*job, searcher);
        } catch (...) {
            error = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (error && !error_)
                error_ = error;
            running_--;
            unsearched_.fetch_sub(1);
            free_jobs_.push_back(std::move(job));
        }
        idle_cv_.notify_all();
    }
}

/// Returns once every queued window has been searched. Without workers, searches them here.
void StreamDecoder::wait_idle() {
    if (workers_.empty()) {
        while (!queue_.empty()) {
            auto job = std::move(queue_.front());
            queue_.pop_front();
            queued_.fetch_sub(1);
            unsearched_.fetch_sub(1);
            search(*job, own_searcher_);
            free_jobs_.push_back(std::move(job));
        }
        return;
    }
    spin_on(unsearched_, true);
    std::unique_lock<std::mutex> lock(mutex_);
    idle_cv_.wait(lock, [&] { return queue_.empty() && running_ == 0; });
    if (error_) {
        active_ = false;
        std::rethrow_exception(std::exchange(error_, nullptr));
    }
}

/// Drops the queue and waits for running searches, whose snapshots belong to the old tower.
void StreamDecoder::cancel_jobs() {
    std::unique_lock<std::mutex> lock(mutex_);
    // First stop the fusion core, which queues searches.
    unfused_.fetch_sub(fuse_queue_.size());
    fuse_queued_.fetch_sub(fuse_queue_.size());
    fuse_queue_.clear();
    fused_cv_.wait(lock, [&] { return unfused_.load() == 0; });
    queued_.fetch_sub(queue_.size());
    unsearched_.fetch_sub(queue_.size());
    for (auto& job : queue_)
        free_jobs_.push_back(std::move(job));
    queue_.clear();
    idle_cv_.wait(lock, [&] { return running_ == 0; });
}

// ---------------------------------------------------------------------------------------------

PrefixGap StreamDecoder::prefix() const {
    std::lock_guard<std::mutex> lock(mutex_);
    PrefixGap out;
    out.gap = index_->d_lr;
    for (const auto& s : slots_) {
        if (!s.result.done)
            break;
        out.completed_windows++;
        out.gap = std::min(out.gap, s.result.gap);
    }
    for (const auto& s : slots_) {
        if (options_.threshold >= 0 && s.result.done && !s.result.provisional && s.result.gap < options_.threshold)
            out.discard = true;
    }
    return out;
}

std::vector<WindowResult> StreamDecoder::windows() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<WindowResult> out;
    for (const auto& s : slots_)
        out.push_back(s.result);
    return out;
}

GapResult StreamDecoder::monolithic(const GapIndex& tower_index, const DecodeOptions& options) {
    if (active_ || rounds_ == 0)
        throw std::logic_error("the monolithic search needs a finished tower");
    const auto offsets = index_->tower.layer_offsets(rounds_);
    if (tower_index.graph.num_nodes != offsets.back() ||
        tower_index.graph.normalising_constant != index_->tower.normalising_constant)
        throw std::invalid_argument("the index does not belong to this tower");
    StreamIndex::WindowMap map;
    map.index = &tower_index;
    map.offsets = &offsets;
    map.hi = (int64_t)rounds_;
    DualState ds;
    matcher_.export_blocks(0, matcher_.num_blocks() - 1, map, rounds_, ds);
    if (options.check)
        check_dual_invariants(tower_index, ds);
    GapResult res;
    res.w_star = matcher_.w_star();
    res.num_defects = (uint32_t)matcher_.records().size();
    search_gap(tower_index, ds, options, own_searcher_.team, SIZE_MAX, own_searcher_.scratch, res);
    return res;
}

}  // namespace fastgap
}  // namespace pm
