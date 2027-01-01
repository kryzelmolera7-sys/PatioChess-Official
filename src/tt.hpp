// PatioChess 12 — 64-byte cache-aligned 6-bucket lockless XOR-tagged Transposition Table & search options
#pragma once
#include "evaluate.hpp"

// ----------------------------------------------------------------------------
// Shared 64-Byte Cache-Aligned 6-Bucket Compact Lockless XOR-Tagged TT (+50% capacity)
// Cluster: 6 x (2B key16^fold16 + 8B data) + 4B pad = 64B exact
// Stores: move16(16) | score(16) | static_eval(16) | depth_off(8) | flag(2) | tt_pv(1) | gen(5)
// ----------------------------------------------------------------------------
enum TTFlag : uint8_t { TT_NONE = 0, TT_EXACT = 1, TT_LOWER = 2, TT_UPPER = 3 };

struct alignas(64) TTCluster {
    static constexpr int BUCKETS = 6;
    std::atomic<uint16_t> key[BUCKETS];
    uint32_t pad{0};
    std::atomic<U64> data[BUCKETS];

    TTCluster() {
        for (int i = 0; i < BUCKETS; ++i) {
            key[i].store(0, std::memory_order_relaxed);
            data[i].store(0, std::memory_order_relaxed);
        }
    }
};
static_assert(sizeof(TTCluster) == 64, "TTCluster must be 64 bytes");

inline uint16_t tt_fold16(U64 d) {
    return static_cast<uint16_t>(d ^ (d >> 16) ^ (d >> 32) ^ (d >> 48));
}

inline uint16_t tt_key16(U64 full_key) {
    // Low 16 bits are independent of tt_index() which multiplies using high bits
    return static_cast<uint16_t>(full_key);
}

inline U64 pack_tt_data(uint16_t m16, int score, int static_eval, int depth, TTFlag flag, bool tt_pv, uint8_t gen) {
    U64 um = static_cast<U64>(m16);
    U64 us = static_cast<U64>(static_cast<uint16_t>(static_cast<int16_t>(score)));
    U64 ue = static_cast<U64>(static_cast<uint16_t>(static_cast<int16_t>(std::clamp(static_eval, -32000, 32000))));
    U64 ud = static_cast<U64>(static_cast<uint8_t>(std::clamp(depth + 2, 0, 255)));
    U64 uf = static_cast<U64>(flag & 3);
    U64 up = static_cast<U64>(tt_pv ? 1 : 0);
    U64 ug = static_cast<U64>(gen & 31);
    return um | (us << 16) | (ue << 32) | (ud << 48) | (uf << 56) | (up << 58) | (ug << 59);
}

inline void unpack_tt_data(U64 data, uint16_t& m16, int& score, int& static_eval, int& depth, TTFlag& flag, bool& tt_pv, uint8_t& gen) {
    m16 = static_cast<uint16_t>(data & 0xFFFFu);
    score = static_cast<int>(static_cast<int16_t>(static_cast<uint16_t>((data >> 16) & 0xFFFFu)));
    static_eval = static_cast<int>(static_cast<int16_t>(static_cast<uint16_t>((data >> 32) & 0xFFFFu)));
    depth = static_cast<int>(static_cast<uint8_t>((data >> 48) & 0xFFu)) - 2;
    flag = static_cast<TTFlag>((data >> 56) & 3u);
    tt_pv = ((data >> 58) & 1u) != 0;
    gen = static_cast<uint8_t>((data >> 59) & 31u);
}

inline int score_to_tt(int score, int ply) {
    if (score >= MATE_BOUND) return score + ply;
    if (score <= -MATE_BOUND) return score - ply;
    return score;
}

inline int score_from_tt(int score, int ply) {
    if (score >= MATE_BOUND) return score - ply;
    if (score <= -MATE_BOUND) return score + ply;
    return score;
}

class TranspositionTable {
    std::unique_ptr<TTCluster[]> clusters;
    size_t num_clusters = 0;
    size_t current_mb = 0;
    uint8_t generation = 0;

    inline size_t tt_index(U64 key) const {
#if defined(__SIZEOF_INT128__)
        return static_cast<size_t>((static_cast<unsigned __int128>(key) * num_clusters) >> 64);
#else
        return static_cast<size_t>(key % num_clusters);
#endif
    }

public:
    TranspositionTable() { resize_mb(64); }

    void resize_mb(size_t mb, int threads = 4) {
        size_t clamped_mb = std::max<size_t>(1, std::min<size_t>(mb, 32768));
        if (clamped_mb == current_mb && clusters != nullptr) {
            clear(threads);
            return;
        }
        size_t bytes = clamped_mb * 1024ULL * 1024ULL;
        size_t target = std::max<size_t>(1, bytes / sizeof(TTCluster));
        clusters = std::make_unique<TTCluster[]>(target);
        num_clusters = target;
        current_mb = clamped_mb;
        clear(threads);
    }

    void clear(int threads = 4) {
        if (!clusters || num_clusters == 0) {
            generation = 0;
            return;
        }
        int n_thr = (num_clusters >= 262144) ? std::clamp(threads, 1, 16) : 1;
        if (n_thr <= 1) {
            for (size_t i = 0; i < num_clusters; ++i) {
                for (int j = 0; j < TTCluster::BUCKETS; ++j) {
                    clusters[i].key[j].store(0, std::memory_order_relaxed);
                    clusters[i].data[j].store(0, std::memory_order_relaxed);
                }
            }
        } else {
            std::vector<std::thread> workers;
            workers.reserve(n_thr);
            size_t chunk = (num_clusters + static_cast<size_t>(n_thr) - 1) / static_cast<size_t>(n_thr);
            for (int t = 0; t < n_thr; ++t) {
                size_t lo = static_cast<size_t>(t) * chunk;
                size_t hi = std::min(num_clusters, lo + chunk);
                if (lo >= hi) break;
                workers.emplace_back([this, lo, hi]() {
                    for (size_t i = lo; i < hi; ++i) {
                        for (int j = 0; j < TTCluster::BUCKETS; ++j) {
                            clusters[i].key[j].store(0, std::memory_order_relaxed);
                            clusters[i].data[j].store(0, std::memory_order_relaxed);
                        }
                    }
                });
            }
            for (auto& w : workers) w.join();
        }
        generation = 0;
    }

    void new_search() { generation = (generation + 1) & 31; }

    int hashfull() const {
        if (!clusters || num_clusters == 0) return 0;
        size_t sample_clusters = std::min<size_t>(167, num_clusters);
        size_t used = 0;
        size_t total = sample_clusters * TTCluster::BUCKETS;
        for (size_t i = 0; i < sample_clusters; ++i) {
            for (int j = 0; j < TTCluster::BUCKETS; ++j) {
                U64 d = clusters[i].data[j].load(std::memory_order_relaxed);
                if (d != 0 && static_cast<uint8_t>((d >> 59) & 31u) == generation) {
                    used++;
                }
            }
        }
        return static_cast<int>((used * 1000ULL) / total);
    }

    size_t cluster_count() const { return num_clusters; }

    inline void prefetch(U64 key) const {
        __builtin_prefetch(&clusters[tt_index(key)]);
    }

    inline bool probe(U64 key, uint16_t& m16, int& score, int& static_eval, int& depth, TTFlag& flag, bool& tt_pv) const {
        const TTCluster& cl = clusters[tt_index(key)];
        const uint16_t k16 = tt_key16(key);
        for (int i = 0; i < TTCluster::BUCKETS; ++i) {
            uint16_t k = cl.key[i].load(std::memory_order_relaxed);
            U64 d = cl.data[i].load(std::memory_order_relaxed);
            if (static_cast<uint16_t>(k ^ tt_fold16(d)) == k16 && d != 0) {
                uint8_t gen;
                unpack_tt_data(d, m16, score, static_eval, depth, flag, tt_pv, gen);
                return true;
            }
        }
        return false;
    }

    inline void store(U64 key, uint16_t m16, int score, int static_eval, int depth, TTFlag flag, bool tt_pv) {
        TTCluster& cl = clusters[tt_index(key)];
        const uint16_t k16 = tt_key16(key);
        int match_idx = -1;
        int empty_idx = -1;
        int victim_idx = 0;
        int worst_score = INF_SCORE;

        for (int i = 0; i < TTCluster::BUCKETS; ++i) {
            U64 old_d = cl.data[i].load(std::memory_order_relaxed);
            uint16_t old_k = cl.key[i].load(std::memory_order_relaxed);
            if (old_d == 0) {
                if (empty_idx == -1) empty_idx = i;
                continue;
            }
            uint16_t om; int os, oe, od; TTFlag of; bool opv; uint8_t og;
            unpack_tt_data(old_d, om, os, oe, od, of, opv, og);
            if (static_cast<uint16_t>(old_k ^ tt_fold16(old_d)) == k16) {
                bool only_missing_move = (om == 0 && m16 != 0);
                if (m16 == 0) m16 = om;
                tt_pv = tt_pv || opv;
                if (og == generation && flag != TT_EXACT && !only_missing_move &&
                    (od > depth + 1 || (of == TT_EXACT && od >= depth))) {
                    bool need_eval_fill = (oe <= -MATE_BOUND && static_eval > -MATE_BOUND && static_eval < MATE_BOUND);
                    if (need_eval_fill || (tt_pv && !opv)) {
                        int new_oe = need_eval_fill ? static_eval : oe;
                        U64 d_fill = pack_tt_data(om, os, new_oe, od, of, tt_pv, og);
                        cl.data[i].store(d_fill, std::memory_order_relaxed);
                        cl.key[i].store(static_cast<uint16_t>(k16 ^ tt_fold16(d_fill)), std::memory_order_relaxed);
                    }
                    return;
                }
                if (only_missing_move && (od > depth + 1 || (of == TT_EXACT && od >= depth))) {
                    score = os;
                    if (!(oe <= -MATE_BOUND && static_eval > -MATE_BOUND && static_eval < MATE_BOUND)) {
                        static_eval = oe;
                    }
                    depth = od;
                    flag = of;
                }
                match_idx = i;
                break;
            }
            int age_diff = static_cast<int>((generation - og) & 31);
            int val = od - age_diff * 8 + (opv ? 3 : 0) + (of == TT_EXACT ? 2 : 0);
            if (val < worst_score) {
                worst_score = val;
                victim_idx = i;
            }
        }

        int replace_idx = (match_idx != -1) ? match_idx : (empty_idx != -1 ? empty_idx : victim_idx);
        U64 d = pack_tt_data(m16, score, static_eval, depth, flag, tt_pv, generation);
        cl.data[replace_idx].store(d, std::memory_order_relaxed);
        cl.key[replace_idx].store(static_cast<uint16_t>(k16 ^ tt_fold16(d)), std::memory_order_relaxed);
    }
};

static TranspositionTable TT;

// ----------------------------------------------------------------------------
// ABDADA Shared-Work Deferral Table for Lazy SMP Multi-Core Scaling
// ----------------------------------------------------------------------------
static std::atomic<bool> STOP_SEARCH{false};
static int NUM_THREADS = 1;
static bool USE_ABDADA = true;
static bool USE_DFPN = true;
static bool USE_FORTRESS_DAMPENER = true;
static bool USE_PROPHYLAXIS = true;
static bool USE_MULTI_SINGULAR = true;

