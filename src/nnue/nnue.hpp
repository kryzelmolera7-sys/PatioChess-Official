#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#define PATIOCHESS_X86 1
#else
#define PATIOCHESS_X86 0
#endif

namespace PatioChessNNUE {

enum class SimdISA : int {
    AUTO = 0,
    SCALAR = 1,
    AVX2 = 2,
    AVX512_BW = 3,
    AVX512_VNNI = 4
};

inline SimdISA detect_cpu_isa() {
#if PATIOCHESS_X86 && (defined(__GNUC__) || defined(__clang__))
    static bool cpu_inited = false;
    if (!cpu_inited) {
        __builtin_cpu_init();
        cpu_inited = true;
    }
    if (__builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("avx512vnni")) {
        return SimdISA::AVX512_VNNI;
    }
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw")) {
        return SimdISA::AVX512_BW;
    }
    if (__builtin_cpu_supports("avx2")) {
        return SimdISA::AVX2;
    }
#endif
    return SimdISA::SCALAR;
}

inline const char* isa_name(SimdISA isa) {
    switch (isa) {
        case SimdISA::AVX512_VNNI: return "avx512_vnni";
        case SimdISA::AVX512_BW:   return "avx512_bw";
        case SimdISA::AVX2:        return "avx2";
        case SimdISA::SCALAR:      return "scalar";
        default:                   return "auto";
    }
}

inline SimdISA resolve_isa(SimdISA pref, SimdISA hw) {
    if (pref == SimdISA::SCALAR) return SimdISA::SCALAR;
    if (pref == SimdISA::AVX2 && hw >= SimdISA::AVX2) return SimdISA::AVX2;
    if (pref == SimdISA::AVX512_BW && hw >= SimdISA::AVX512_BW) return SimdISA::AVX512_BW;
    if (pref == SimdISA::AVX512_VNNI && hw == SimdISA::AVX512_VNNI) return SimdISA::AVX512_VNNI;
    return hw;
}

inline std::atomic<int>& cached_isa_storage() {
    static std::atomic<int> eff{static_cast<int>(detect_cpu_isa())};
    return eff;
}

inline SimdISA active_isa() {
    return static_cast<SimdISA>(cached_isa_storage().load(std::memory_order_relaxed));
}

inline void set_isa_preference(SimdISA pref) {
    static const SimdISA hw = detect_cpu_isa();
    cached_isa_storage().store(static_cast<int>(resolve_isa(pref, hw)), std::memory_order_relaxed);
}

// ============================================================================
// PatioChess 12 — Pairwise King-Bucket + Threat NNUE (gen4_1024t_16b.nnue)
// Topology:
//   ((768x10 + 66,864) -> 1024) x 2 [int16 accum, horizontal king-mirroring,
//     Pairwise 1024 -> 512/side] -> (1024 -> 1) x 16 [factorized virtual PSQ
//     baked into 10 buckets + int8 threat rows]
// Binary layout (little-endian, no header, 64-byte aligned trailing zero pad):
//   psq_weights    : [10][768][1024] int16_t   (offset 0,          15,728,640 B)
//   threat_weights : [66864][1024]   int8_t    (offset 15,728,640, 68,468,736 B)
//   feature_bias   : [1024]          int16_t   (offset 84,197,376,      2,048 B)
//   output_weights : [16][1024]      int16_t   (offset 84,199,424,     32,768 B)
//   output_bias    : [16]            int16_t   (offset 84,232,192,         32 B)
//   padding        : 32 zero bytes             (total              84,232,256 B)
// Activation: Pairwise SCReLU: clamp(a[i], 0, QA) * clamp(a[i + 512], 0, QA)
// Scaling: QA = 255, QB = 64, EVAL_SCALE = 400
// ============================================================================
static constexpr int INPUT_SIZE     = 768; // 2 colors * 6 piece types * 64 squares
static constexpr int KING_BUCKETS   = 10;
static constexpr int THREAT_COUNT   = 66864;
static constexpr int HALF_THR_COUNT = 33432;
static constexpr int L1             = 1024;
static constexpr int HALF_L1        = 512;
static constexpr int OUTPUT_BUCKETS = 16;
static constexpr int QA             = 255;
static constexpr int QB             = 64;
static constexpr int EVAL_SCALE     = 400;
static constexpr int MAX_DIRTY_THR  = 64;

static constexpr size_t PSQ_ELEMS = static_cast<size_t>(KING_BUCKETS) * INPUT_SIZE * L1;
static constexpr size_t THR_ELEMS = static_cast<size_t>(THREAT_COUNT) * L1;

static constexpr size_t EXPECTED_RAW_BYTES =
    (PSQ_ELEMS + L1 + static_cast<size_t>(OUTPUT_BUCKETS) * L1 + OUTPUT_BUCKETS) * sizeof(int16_t) +
    THR_ELEMS * sizeof(int8_t);
static constexpr size_t EXPECTED_PADDED_BYTES = ((EXPECTED_RAW_BYTES + 63) / 64) * 64;

static constexpr const char* DEFAULT_NET_NAME = "gen4_1024t_16b.nnue";
static constexpr const char* DEFAULT_NET_URL =
    "https://github.com/kryzelmolera7-sys/PatioChess-Official-Networks/releases/download/01012027/gen4_1024t_16b.nnue";

// 10-bucket king layout (perspective-relative, mirrored horizontally when file >= 4)
static constexpr uint8_t KING_BUCKET[64] = {
    0, 1, 2, 3, 3, 2, 1, 0,
    4, 4, 5, 5, 5, 5, 4, 4,
    6, 6, 6, 6, 6, 6, 6, 6,
    7, 7, 7, 7, 7, 7, 7, 7,
    8, 8, 8, 8, 8, 8, 8, 8,
    8, 8, 8, 8, 8, 8, 8, 8,
    9, 9, 9, 9, 9, 9, 9, 9,
    9, 9, 9, 9, 9, 9, 9, 9
};

inline constexpr int king_mirror(int persp, int ksq) {
    const int rk = (persp == 0) ? ksq : (ksq ^ 56);
    return ((rk & 7) >= 4) ? 7 : 0;
}

inline constexpr int king_bucket(int persp, int ksq) {
    const int rk = (persp == 0) ? ksq : (ksq ^ 56);
    return static_cast<int>(KING_BUCKET[rk]);
}

// Perspective PSQ feature index in [0, 768) (caller selects king bucket array)
inline constexpr uint16_t psq_feature_index(int persp, int mirror, int color, int pt, int sq) {
    const int rel_color = (color == persp) ? 0 : 1;
    const int rel_sq = ((persp == 0) ? sq : (sq ^ 56)) ^ mirror;
    return static_cast<uint16_t>((rel_color * 6 + pt) * 64 + rel_sq);
}

inline constexpr int output_bucket(int total_pieces) {
    return std::clamp((total_pieces - 2) / 2, 0, OUTPUT_BUCKETS - 1);
}

// Threat feature layout:
//   2 attacker colors x (P: 6*84, N: 10*336, B: 8*560, R: 8*896, Q: 10*1456, K: 8*420)
//   Targets per attacker:
//     P -> [P, N, B]         (3 per color)
//     N -> [P, N, B, R, Q]   (5 per color)
//     B -> [P, N, B, R]      (4 per color)
//     R -> [P, N, B, R]      (4 per color)
//     Q -> [P, N, B, R, Q]   (5 per color)
//     K -> [P, N, B, R]      (4 per color)
//   Semi-excluded symmetric pairs keep only (rel_from > rel_to), except same-color pawn defense.
static constexpr int ATT_OFF[6]    = { 0, 504, 3864, 8344, 15512, 30072 };
static constexpr int ATT_UNIT[6]   = { 84, 336, 560, 896, 1456, 420 };
static constexpr int TARGET_LEN[6] = { 3, 5, 4, 4, 5, 4 };
static constexpr int8_t TARGET_SLOT[6][6] = {
    { 0, 1, 2,-1,-1,-1 }, // P
    { 0, 1, 2, 3, 4,-1 }, // N
    { 0, 1, 2, 3,-1,-1 }, // B
    { 0, 1, 2, 3,-1,-1 }, // R
    { 0, 1, 2, 3, 4,-1 }, // Q
    { 0, 1, 2, 3,-1,-1 }  // K
};

struct ThreatTables {
    uint16_t pair_idx[2][6][64][64];
    int32_t  base[2][6][2][6];

    ThreatTables() {
        std::memset(pair_idx, 0xFF, sizeof(pair_idx));
        for (int ac = 0; ac < 2; ++ac) {
            for (int apt = 0; apt < 6; ++apt) {
                for (int tc = 0; tc < 2; ++tc) {
                    for (int tpt = 0; tpt < 6; ++tpt) {
                        int slot = TARGET_SLOT[apt][tpt];
                        if (slot < 0) {
                            base[ac][apt][tc][tpt] = -1;
                        } else {
                            int k = tc * TARGET_LEN[apt] + slot;
                            base[ac][apt][tc][tpt] = ac * HALF_THR_COUNT + ATT_OFF[apt] + k * ATT_UNIT[apt];
                        }
                    }
                }
            }
        }

        // Fill exact empty-board (from asc, to asc) pair indices
        for (int pt = 0; pt < 6; ++pt) {
            if (pt == 0) {
                for (int c = 0; c < 2; ++c) {
                    uint16_t idx = 0;
                    for (int fr = 8; fr < 56; ++fr) {
                        int r = fr >> 3, f = fr & 7;
                        int nr = r + (c == 0 ? 1 : -1);
                        if (f > 0) pair_idx[c][0][fr][nr * 8 + (f - 1)] = idx++;
                        if (f < 7) pair_idx[c][0][fr][nr * 8 + (f + 1)] = idx++;
                    }
                }
            } else {
                uint16_t idx = 0;
                for (int fr = 0; fr < 64; ++fr) {
                    int r = fr >> 3, f = fr & 7;
                    uint64_t mask = 0;
                    if (pt == 1) {
                        static constexpr int DR[8] = {-2,-2,-1,-1, 1, 1, 2, 2};
                        static constexpr int DF[8] = {-1, 1,-2, 2,-2, 2,-1, 1};
                        for (int d = 0; d < 8; ++d) {
                            int nr = r + DR[d], nf = f + DF[d];
                            if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) mask |= (1ULL << (nr * 8 + nf));
                        }
                    } else if (pt == 5) {
                        for (int dr = -1; dr <= 1; ++dr) {
                            for (int df = -1; df <= 1; ++df) {
                                if ((dr || df) && r + dr >= 0 && r + dr < 8 && f + df >= 0 && f + df < 8) {
                                    mask |= (1ULL << ((r + dr) * 8 + (f + df)));
                                }
                            }
                        }
                    } else {
                        if (pt == 2 || pt == 4) {
                            static constexpr int DR[4] = {-1,-1, 1, 1};
                            static constexpr int DF[4] = {-1, 1,-1, 1};
                            for (int d = 0; d < 4; ++d) {
                                for (int nr = r + DR[d], nf = f + DF[d]; nr >= 0 && nr < 8 && nf >= 0 && nf < 8; nr += DR[d], nf += DF[d]) {
                                    mask |= (1ULL << (nr * 8 + nf));
                                }
                            }
                        }
                        if (pt == 3 || pt == 4) {
                            static constexpr int DR[4] = {-1, 1, 0, 0};
                            static constexpr int DF[4] = { 0, 0,-1, 1};
                            for (int d = 0; d < 4; ++d) {
                                for (int nr = r + DR[d], nf = f + DF[d]; nr >= 0 && nr < 8 && nf >= 0 && nf < 8; nr += DR[d], nf += DF[d]) {
                                    mask |= (1ULL << (nr * 8 + nf));
                                }
                            }
                        }
                    }
                    while (mask) {
                        int to = __builtin_ctzll(mask);
                        mask &= mask - 1;
                        pair_idx[0][pt][fr][to] = idx;
                        pair_idx[1][pt][fr][to] = idx;
                        idx++;
                    }
                }
            }
        }
    }
};

inline const ThreatTables& threat_tables() {
    static const ThreatTables tables;
    return tables;
}

inline constexpr bool threat_pair_tracked(int apt, int tpt) {
    return TARGET_SLOT[apt][tpt] >= 0;
}

// Pack (ac, apt, fr, tc, tpt, to) into 20 bits of uint32_t
inline constexpr uint32_t pack_threat(int ac, int apt, int fr, int tc, int tpt, int to) {
    return (static_cast<uint32_t>(ac)  << 19) |
           (static_cast<uint32_t>(apt) << 16) |
           (static_cast<uint32_t>(fr)  << 10) |
           (static_cast<uint32_t>(tc)  <<  9) |
           (static_cast<uint32_t>(tpt) <<  6) |
            static_cast<uint32_t>(to);
}

inline int32_t threat_feature_index(int persp, int mirror, int ac, int apt, int fr, int tc, int tpt, int to) {
    const auto& tt = threat_tables();
    const int rac = ac ^ persp;
    const int rtc = tc ^ persp;
    const int32_t base = tt.base[rac][apt][rtc][tpt];
    if (base < 0) return -1;
    const int rfr = ((persp == 0) ? fr : (fr ^ 56)) ^ mirror;
    const int rto = ((persp == 0) ? to : (to ^ 56)) ^ mirror;
    if (apt == tpt && !(apt == 0 && rac == rtc) && rfr <= rto) return -1;
    const uint16_t pidx = tt.pair_idx[rac][apt][rfr][rto];
    if (pidx == 0xFFFF) return -1;
    return base + static_cast<int32_t>(pidx);
}

inline int32_t threat_feature_index_packed(int persp, int mirror, uint32_t p) {
    const int ac  = static_cast<int>((p >> 19) & 1U);
    const int apt = static_cast<int>((p >> 16) & 7U);
    const int fr  = static_cast<int>((p >> 10) & 63U);
    const int tc  = static_cast<int>((p >>  9) & 1U);
    const int tpt = static_cast<int>((p >>  6) & 7U);
    const int to  = static_cast<int>( p        & 63U);
    return threat_feature_index(persp, mirror, ac, apt, fr, tc, tpt, to);
}

// ============================================================================
// Incremental Move Delta Tracking (PSQ + packed threat edges)
// ============================================================================
struct DirtyPiece {
    uint8_t sq = 0;
    uint8_t c  = 0;
    uint8_t pt = 0;
};

struct DirtyUpdate {
    uint8_t valid = 0;        // 0 = null move / rejected move (copy parent)
    uint8_t refresh[2]{0, 0}; // 1 = perspective must be refreshed (via FinnyCache) due to king bucket/mirror change or overflow
    uint8_t threat_ready = 0; // 0 = threat diff deferred until ensure_accumulator actually evaluates this ply
    uint8_t rem_n = 0;
    uint8_t add_n = 0;
    int8_t  rem_psq_cnt = 0;
    int8_t  add_psq_cnt = 0;
    int8_t  rem_thr_cnt = 0;
    int8_t  add_thr_cnt = 0;
    int8_t  bucket[2]{0, 0};
    int8_t  mirror[2]{0, 0};
    DirtyPiece rem_list[2]{};
    DirtyPiece add_list[2]{};
    uint16_t rem_psq_w[2]{};
    uint16_t rem_psq_b[2]{};
    uint16_t add_psq_w[2]{};
    uint16_t add_psq_b[2]{};
    uint64_t old_bb[2][6]{};
    uint64_t old_occ[3]{};
    uint32_t rem_thr[MAX_DIRTY_THR]{};
    uint32_t add_thr[MAX_DIRTY_THR]{};

    inline void reset() {
        valid = 0;
        refresh[0] = refresh[1] = 0;
        threat_ready = 0;
        rem_n = add_n = 0;
        rem_psq_cnt = add_psq_cnt = 0;
        rem_thr_cnt = add_thr_cnt = 0;
    }

    inline void set_kings(int wksq, int bksq) {
        bucket[0] = static_cast<int8_t>(king_bucket(0, wksq));
        mirror[0] = static_cast<int8_t>(king_mirror(0, wksq));
        bucket[1] = static_cast<int8_t>(king_bucket(1, bksq));
        mirror[1] = static_cast<int8_t>(king_mirror(1, bksq));
    }

    inline void record_remove_psq(int color, int pt, int sq) {
        if (rem_psq_cnt < 2) {
            rem_psq_w[rem_psq_cnt] = psq_feature_index(0, mirror[0], color, pt, sq);
            rem_psq_b[rem_psq_cnt] = psq_feature_index(1, mirror[1], color, pt, sq);
            rem_psq_cnt++;
        }
    }

    inline void record_add_psq(int color, int pt, int sq) {
        if (add_psq_cnt < 2) {
            add_psq_w[add_psq_cnt] = psq_feature_index(0, mirror[0], color, pt, sq);
            add_psq_b[add_psq_cnt] = psq_feature_index(1, mirror[1], color, pt, sq);
            add_psq_cnt++;
        }
    }

    inline void record_remove_thr(int ac, int apt, int fr, int tc, int tpt, int to) {
        if (!threat_pair_tracked(apt, tpt)) return;
        if (rem_thr_cnt < MAX_DIRTY_THR) {
            rem_thr[rem_thr_cnt++] = pack_threat(ac, apt, fr, tc, tpt, to);
        } else {
            refresh[0] = refresh[1] = 1;
        }
    }

    inline void record_add_thr(int ac, int apt, int fr, int tc, int tpt, int to) {
        if (!threat_pair_tracked(apt, tpt)) return;
        if (add_thr_cnt < MAX_DIRTY_THR) {
            add_thr[add_thr_cnt++] = pack_threat(ac, apt, fr, tc, tpt, to);
        } else {
            refresh[0] = refresh[1] = 1;
        }
    }
};

struct alignas(64) FinnyEntry {
    alignas(64) int16_t acc[L1]{};
    uint64_t bb[2][6]{};
    uint64_t occ[3]{};
    bool valid = false;
};

struct FinnyCache {
    FinnyEntry entries[2][2][KING_BUCKETS]{};

    inline void reset() {
        for (int p = 0; p < 2; ++p)
            for (int m = 0; m < 2; ++m)
                for (int b = 0; b < KING_BUCKETS; ++b)
                    entries[p][m][b].valid = false;
    }

    inline FinnyEntry& get(int persp, int mirror, int bucket) {
        return entries[persp][mirror ? 1 : 0][bucket];
    }
};

struct alignas(64) Accumulator {
    alignas(64) int16_t acc[2][L1]{};
    bool computed[2]{false, false};
    DirtyUpdate dirty;
};

struct alignas(64) NetworkData {
    alignas(64) int16_t psq_weights[KING_BUCKETS][INPUT_SIZE * L1];
    alignas(64) int8_t  threat_weights[THREAT_COUNT * L1];
    alignas(64) int16_t feature_bias[L1];
    alignas(64) int16_t output_weights[OUTPUT_BUCKETS][L1];
    alignas(64) int16_t output_bias[OUTPUT_BUCKETS];
    std::string loaded_path;
    std::string description;
    bool loaded = false;
};

// ============================================================================
// PatioChess 12 Pairwise King-Bucket + Threat NNUE Evaluator
// ============================================================================
class Evaluator {
    std::unique_ptr<NetworkData> net;

public:
    bool is_loaded() const { return net && net->loaded; }

    const std::string& loaded_path() const {
        static const std::string empty;
        return net ? net->loaded_path : empty;
    }

    const std::string& description() const {
        static const std::string empty;
        return net ? net->description : empty;
    }

    const int16_t* get_biases() const {
        return (net && net->loaded) ? net->feature_bias : nullptr;
    }

    static bool file_valid_size(const std::string& path) {
        std::error_code ec;
        auto sz = std::filesystem::file_size(path, ec);
        return !ec && (sz == EXPECTED_RAW_BYTES || sz == EXPECTED_PADDED_BYTES);
    }

    bool load_file(const std::string& path) {
        if (!file_valid_size(path)) return false;
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs.is_open()) return false;

        // Warm threat tables on load
        (void)threat_tables();

        auto data = std::make_unique<NetworkData>();
        ifs.read(reinterpret_cast<char*>(data->psq_weights),
                 static_cast<std::streamsize>(sizeof(data->psq_weights)));
        ifs.read(reinterpret_cast<char*>(data->threat_weights),
                 static_cast<std::streamsize>(sizeof(data->threat_weights)));
        ifs.read(reinterpret_cast<char*>(data->feature_bias),
                 static_cast<std::streamsize>(sizeof(data->feature_bias)));
        ifs.read(reinterpret_cast<char*>(data->output_weights),
                 static_cast<std::streamsize>(sizeof(data->output_weights)));
        ifs.read(reinterpret_cast<char*>(data->output_bias),
                 static_cast<std::streamsize>(sizeof(data->output_bias)));
        if (ifs.fail()) return false;

        data->loaded_path = path;
        data->description = "PatioChess ((768x10+66864)->1024)x2 pairwise->16 (int8 threats, mirrored king buckets, QA=255, QB=64)";
        data->loaded = true;
        net = std::move(data);
        return true;
    }

    static std::string executable_dir() {
#if defined(__linux__)
        char buf[4096];
        ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
        if (n > 0) {
            buf[n] = '\0';
            std::error_code ec;
            auto p = std::filesystem::path(buf).parent_path();
            if (!p.empty() && std::filesystem::exists(p, ec)) return p.string();
        }
#endif
        return "";
    }

    bool auto_load(const std::string& preferred_path, bool /*allow_download*/) {
        namespace fs = std::filesystem;
        std::vector<std::string> candidates;
        std::string exe_dir = executable_dir();

        if (!preferred_path.empty() && preferred_path != DEFAULT_NET_NAME) {
            candidates.push_back(preferred_path);
            if (!exe_dir.empty() && fs::path(preferred_path).is_relative()) {
                candidates.push_back((fs::path(exe_dir) / preferred_path).string());
            }
        }
        candidates.push_back(DEFAULT_NET_NAME);
        candidates.push_back(std::string("public/nnue/") + DEFAULT_NET_NAME);
        candidates.push_back(std::string("../public/nnue/") + DEFAULT_NET_NAME);
        if (!exe_dir.empty()) {
            fs::path ed(exe_dir);
            candidates.push_back((ed / DEFAULT_NET_NAME).string());
            candidates.push_back((ed / "public/nnue" / DEFAULT_NET_NAME).string());
            candidates.push_back((ed / "../public/nnue" / DEFAULT_NET_NAME).string());
        }

        std::error_code ec;
        for (const auto& p : candidates) {
            if (fs::exists(p, ec) && !ec && load_file(p)) {
                return true;
            }
            ec.clear();
        }
        // Strictly offline: never spawn shell commands or download files at runtime (CCRL compatible).
        return false;
    }

    inline void init_biases(int16_t* dst) const {
        std::memcpy(dst, net->feature_bias, L1 * sizeof(int16_t));
    }

    inline void add_psq_scalar(int16_t* dst, int bucket, uint16_t feat) const {
        const int16_t* w = net->psq_weights[bucket] + static_cast<size_t>(feat) * L1;
        for (int i = 0; i < L1; ++i) dst[i] = static_cast<int16_t>(dst[i] + w[i]);
    }

    inline void add_threat_scalar(int16_t* dst, int32_t feat) const {
        const int8_t* w = net->threat_weights + static_cast<size_t>(feat) * L1;
        for (int i = 0; i < L1; ++i) dst[i] = static_cast<int16_t>(dst[i] + static_cast<int16_t>(w[i]));
    }

    inline void apply_delta_scalar(const int16_t* src, int16_t* dst, int bucket,
                                   const uint16_t* rem_p, int rem_p_cnt,
                                   const uint16_t* add_p, int add_p_cnt,
                                   const int32_t* rem_t, int rem_t_cnt,
                                   const int32_t* add_t, int add_t_cnt) const {
        if (src != dst) {
            std::memcpy(dst, src, L1 * sizeof(int16_t));
        }
        const int16_t* pw = net->psq_weights[bucket];
        const int8_t* tw = net->threat_weights;
        for (int k = 0; k < rem_p_cnt; ++k) {
            const int16_t* w = pw + static_cast<size_t>(rem_p[k]) * L1;
            for (int i = 0; i < L1; ++i) dst[i] = static_cast<int16_t>(dst[i] - w[i]);
        }
        for (int k = 0; k < add_p_cnt; ++k) {
            const int16_t* w = pw + static_cast<size_t>(add_p[k]) * L1;
            for (int i = 0; i < L1; ++i) dst[i] = static_cast<int16_t>(dst[i] + w[i]);
        }
        for (int k = 0; k < rem_t_cnt; ++k) {
            const int8_t* w = tw + static_cast<size_t>(rem_t[k]) * L1;
            for (int i = 0; i < L1; ++i) dst[i] = static_cast<int16_t>(dst[i] - static_cast<int16_t>(w[i]));
        }
        for (int k = 0; k < add_t_cnt; ++k) {
            const int8_t* w = tw + static_cast<size_t>(add_t[k]) * L1;
            for (int i = 0; i < L1; ++i) dst[i] = static_cast<int16_t>(dst[i] + static_cast<int16_t>(w[i]));
        }
    }

#if PATIOCHESS_X86 && (defined(__GNUC__) || defined(__clang__))
    __attribute__((noinline, target("avx2")))
    void add_psq_avx2(int16_t* dst, int bucket, uint16_t feat) const {
        const int16_t* w = net->psq_weights[bucket] + static_cast<size_t>(feat) * L1;
        for (int i = 0; i < L1; i += 64) {
            __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 0));
            __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 16));
            __m256i a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 32));
            __m256i a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 48));
            a0 = _mm256_add_epi16(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i + 0)));
            a1 = _mm256_add_epi16(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i + 16)));
            a2 = _mm256_add_epi16(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i + 32)));
            a3 = _mm256_add_epi16(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i + 48)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 0), a0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), a1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), a2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), a3);
        }
    }

    __attribute__((noinline, target("avx2")))
    void add_threat_avx2(int16_t* dst, int32_t feat) const {
        const int8_t* w = net->threat_weights + static_cast<size_t>(feat) * L1;
        for (int i = 0; i < L1; i += 64) {
            __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 0));
            __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 16));
            __m256i a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 32));
            __m256i a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 48));
            a0 = _mm256_add_epi16(a0, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 0))));
            a1 = _mm256_add_epi16(a1, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 16))));
            a2 = _mm256_add_epi16(a2, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 32))));
            a3 = _mm256_add_epi16(a3, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 48))));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 0), a0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), a1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), a2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), a3);
        }
    }

    __attribute__((noinline, target("avx2")))
    void refresh_avx2(int16_t* dst, int bucket,
                      const uint16_t* psq_feats, int psq_cnt,
                      const int32_t* thr_feats, int thr_cnt) const {
        const int16_t* pw = net->psq_weights[bucket];
        const int8_t* tw = net->threat_weights;
        const int16_t* fb = net->feature_bias;
        for (int i = 0; i < L1; i += 128) {
            __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(fb + i + 0));
            __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(fb + i + 16));
            __m256i a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(fb + i + 32));
            __m256i a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(fb + i + 48));
            __m256i a4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(fb + i + 64));
            __m256i a5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(fb + i + 80));
            __m256i a6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(fb + i + 96));
            __m256i a7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(fb + i + 112));
            for (int k = 0; k < psq_cnt; ++k) {
                const int16_t* w = pw + static_cast<size_t>(psq_feats[k]) * L1 + i;
                a0 = _mm256_add_epi16(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 0)));
                a1 = _mm256_add_epi16(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 16)));
                a2 = _mm256_add_epi16(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32)));
                a3 = _mm256_add_epi16(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 48)));
                a4 = _mm256_add_epi16(a4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 64)));
                a5 = _mm256_add_epi16(a5, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 80)));
                a6 = _mm256_add_epi16(a6, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 96)));
                a7 = _mm256_add_epi16(a7, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 112)));
            }
            for (int k = 0; k < thr_cnt; ++k) {
                if (k + 2 < thr_cnt) {
                    const int8_t* pf = tw + static_cast<size_t>(thr_feats[k + 2]) * L1 + i;
                    __builtin_prefetch(pf, 0, 1);
                    __builtin_prefetch(pf + 64, 0, 1);
                }
                const int8_t* w = tw + static_cast<size_t>(thr_feats[k]) * L1 + i;
                a0 = _mm256_add_epi16(a0, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 0))));
                a1 = _mm256_add_epi16(a1, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 16))));
                a2 = _mm256_add_epi16(a2, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 32))));
                a3 = _mm256_add_epi16(a3, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 48))));
                a4 = _mm256_add_epi16(a4, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 64))));
                a5 = _mm256_add_epi16(a5, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 80))));
                a6 = _mm256_add_epi16(a6, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 96))));
                a7 = _mm256_add_epi16(a7, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 112))));
            }
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 0), a0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), a1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), a2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), a3);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 64), a4);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 80), a5);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 96), a6);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 112), a7);
        }
    }

    __attribute__((noinline, target("avx2")))
    void apply_delta_avx2(const int16_t* src, int16_t* dst, int bucket,
                          const uint16_t* rem_p, int rem_p_cnt,
                          const uint16_t* add_p, int add_p_cnt,
                          const int32_t* rem_t, int rem_t_cnt,
                          const int32_t* add_t, int add_t_cnt) const {
        const int16_t* pw = net->psq_weights[bucket];
        const int8_t* tw = net->threat_weights;
        for (int i = 0; i < L1; i += 128) {
            __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 0));
            __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
            __m256i a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
            __m256i a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));
            __m256i a4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 64));
            __m256i a5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 80));
            __m256i a6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 96));
            __m256i a7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 112));
            for (int k = 0; k < rem_p_cnt; ++k) {
                const int16_t* w = pw + static_cast<size_t>(rem_p[k]) * L1 + i;
                a0 = _mm256_sub_epi16(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 0)));
                a1 = _mm256_sub_epi16(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 16)));
                a2 = _mm256_sub_epi16(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32)));
                a3 = _mm256_sub_epi16(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 48)));
                a4 = _mm256_sub_epi16(a4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 64)));
                a5 = _mm256_sub_epi16(a5, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 80)));
                a6 = _mm256_sub_epi16(a6, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 96)));
                a7 = _mm256_sub_epi16(a7, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 112)));
            }
            for (int k = 0; k < add_p_cnt; ++k) {
                const int16_t* w = pw + static_cast<size_t>(add_p[k]) * L1 + i;
                a0 = _mm256_add_epi16(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 0)));
                a1 = _mm256_add_epi16(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 16)));
                a2 = _mm256_add_epi16(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32)));
                a3 = _mm256_add_epi16(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 48)));
                a4 = _mm256_add_epi16(a4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 64)));
                a5 = _mm256_add_epi16(a5, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 80)));
                a6 = _mm256_add_epi16(a6, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 96)));
                a7 = _mm256_add_epi16(a7, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 112)));
            }
            for (int k = 0; k < rem_t_cnt; ++k) {
                if (k + 2 < rem_t_cnt) {
                    const int8_t* pf = tw + static_cast<size_t>(rem_t[k + 2]) * L1 + i;
                    __builtin_prefetch(pf, 0, 1);
                    __builtin_prefetch(pf + 64, 0, 1);
                }
                const int8_t* w = tw + static_cast<size_t>(rem_t[k]) * L1 + i;
                a0 = _mm256_sub_epi16(a0, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 0))));
                a1 = _mm256_sub_epi16(a1, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 16))));
                a2 = _mm256_sub_epi16(a2, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 32))));
                a3 = _mm256_sub_epi16(a3, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 48))));
                a4 = _mm256_sub_epi16(a4, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 64))));
                a5 = _mm256_sub_epi16(a5, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 80))));
                a6 = _mm256_sub_epi16(a6, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 96))));
                a7 = _mm256_sub_epi16(a7, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 112))));
            }
            for (int k = 0; k < add_t_cnt; ++k) {
                if (k + 2 < add_t_cnt) {
                    const int8_t* pf = tw + static_cast<size_t>(add_t[k + 2]) * L1 + i;
                    __builtin_prefetch(pf, 0, 1);
                    __builtin_prefetch(pf + 64, 0, 1);
                }
                const int8_t* w = tw + static_cast<size_t>(add_t[k]) * L1 + i;
                a0 = _mm256_add_epi16(a0, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 0))));
                a1 = _mm256_add_epi16(a1, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 16))));
                a2 = _mm256_add_epi16(a2, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 32))));
                a3 = _mm256_add_epi16(a3, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 48))));
                a4 = _mm256_add_epi16(a4, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 64))));
                a5 = _mm256_add_epi16(a5, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 80))));
                a6 = _mm256_add_epi16(a6, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 96))));
                a7 = _mm256_add_epi16(a7, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 112))));
            }
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 0), a0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), a1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), a2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), a3);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 64), a4);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 80), a5);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 96), a6);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 112), a7);
        }
    }

    __attribute__((noinline, target("avx512f,avx512bw")))
    void refresh_avx512bw(int16_t* dst, int bucket,
                          const uint16_t* psq_feats, int psq_cnt,
                          const int32_t* thr_feats, int thr_cnt) const {
        const int16_t* pw = net->psq_weights[bucket];
        const int8_t* tw = net->threat_weights;
        const int16_t* fb = net->feature_bias;
        for (int i = 0; i < L1; i += 256) {
            __m512i a0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(fb + i + 0));
            __m512i a1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(fb + i + 32));
            __m512i a2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(fb + i + 64));
            __m512i a3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(fb + i + 96));
            __m512i a4 = _mm512_load_si512(reinterpret_cast<const __m512i*>(fb + i + 128));
            __m512i a5 = _mm512_load_si512(reinterpret_cast<const __m512i*>(fb + i + 160));
            __m512i a6 = _mm512_load_si512(reinterpret_cast<const __m512i*>(fb + i + 192));
            __m512i a7 = _mm512_load_si512(reinterpret_cast<const __m512i*>(fb + i + 224));
            for (int k = 0; k < psq_cnt; ++k) {
                const int16_t* w = pw + static_cast<size_t>(psq_feats[k]) * L1 + i;
                a0 = _mm512_add_epi16(a0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + 0)));
                a1 = _mm512_add_epi16(a1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + 32)));
                a2 = _mm512_add_epi16(a2, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + 64)));
                a3 = _mm512_add_epi16(a3, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + 96)));
                a4 = _mm512_add_epi16(a4, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + 128)));
                a5 = _mm512_add_epi16(a5, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + 160)));
                a6 = _mm512_add_epi16(a6, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + 192)));
                a7 = _mm512_add_epi16(a7, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + 224)));
            }
            for (int k = 0; k < thr_cnt; ++k) {
                if (k + 2 < thr_cnt) {
                    const int8_t* pf = tw + static_cast<size_t>(thr_feats[k + 2]) * L1 + i;
                    __builtin_prefetch(pf, 0, 1);
                    __builtin_prefetch(pf + 64, 0, 1);
                    __builtin_prefetch(pf + 128, 0, 1);
                    __builtin_prefetch(pf + 192, 0, 1);
                }
                const int8_t* w = tw + static_cast<size_t>(thr_feats[k]) * L1 + i;
                a0 = _mm512_add_epi16(a0, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 0))));
                a1 = _mm512_add_epi16(a1, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32))));
                a2 = _mm512_add_epi16(a2, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 64))));
                a3 = _mm512_add_epi16(a3, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 96))));
                a4 = _mm512_add_epi16(a4, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 128))));
                a5 = _mm512_add_epi16(a5, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 160))));
                a6 = _mm512_add_epi16(a6, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 192))));
                a7 = _mm512_add_epi16(a7, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 224))));
            }
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i + 0), a0);
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i + 32), a1);
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i + 64), a2);
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i + 96), a3);
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i + 128), a4);
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i + 160), a5);
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i + 192), a6);
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i + 224), a7);
        }
    }

    __attribute__((noinline, target("avx512f,avx512bw")))
    void apply_delta_avx512bw(const int16_t* src, int16_t* dst, int bucket,
                              const uint16_t* rem_p, int rem_p_cnt,
                              const uint16_t* add_p, int add_p_cnt,
                              const int32_t* rem_t, int rem_t_cnt,
                              const int32_t* add_t, int add_t_cnt) const {
        const int16_t* pw = net->psq_weights[bucket];
        const int8_t* tw = net->threat_weights;
        // Kick off initial L2 prefetches for the first threat rows
        if (rem_t_cnt > 0) __builtin_prefetch(tw + static_cast<size_t>(rem_t[0]) * L1, 0, 1);
        if (add_t_cnt > 0) __builtin_prefetch(tw + static_cast<size_t>(add_t[0]) * L1, 0, 1);
        for (int i = 0; i < L1; i += 256) {
            __m512i a0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(src + i + 0));
            __m512i a1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(src + i + 32));
            __m512i a2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(src + i + 64));
            __m512i a3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(src + i + 96));
            __m512i a4 = _mm512_load_si512(reinterpret_cast<const __m512i*>(src + i + 128));
            __m512i a5 = _mm512_load_si512(reinterpret_cast<const __m512i*>(src + i + 160));
            __m512i a6 = _mm512_load_si512(reinterpret_cast<const __m512i*>(src + i + 192));
            __m512i a7 = _mm512_load_si512(reinterpret_cast<const __m512i*>(src + i + 224));
            for (int k = 0; k < rem_p_cnt; ++k) {
                const int16_t* w = pw + static_cast<size_t>(rem_p[k]) * L1 + i;
                a0 = _mm512_sub_epi16(a0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + 0)));
                a1 = _mm512_sub_epi16(a1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + 32)));
                a2 = _mm512_sub_epi16(a2, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + 64)));
                a3 = _mm512_sub_epi16(a3, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + 96)));
                a4 = _mm512_sub_epi16(a4, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + 128)));
                a5 = _mm512_sub_epi16(a5, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + 160)));
                a6 = _mm512_sub_epi16(a6, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + 192)));
                a7 = _mm512_sub_epi16(a7, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + 224)));
            }
            for (int k = 0; k < add_p_cnt; ++k) {
                const int16_t* w = pw + static_cast<size_t>(add_p[k]) * L1 + i;
                a0 = _mm512_add_epi16(a0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + 0)));
                a1 = _mm512_add_epi16(a1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + 32)));
                a2 = _mm512_add_epi16(a2, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + 64)));
                a3 = _mm512_add_epi16(a3, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + 96)));
                a4 = _mm512_add_epi16(a4, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + 128)));
                a5 = _mm512_add_epi16(a5, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + 160)));
                a6 = _mm512_add_epi16(a6, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + 192)));
                a7 = _mm512_add_epi16(a7, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + 224)));
            }
            for (int k = 0; k < rem_t_cnt; ++k) {
                if (k + 2 < rem_t_cnt) {
                    const int8_t* pf = tw + static_cast<size_t>(rem_t[k + 2]) * L1 + i;
                    __builtin_prefetch(pf, 0, 1);
                    __builtin_prefetch(pf + 64, 0, 1);
                    __builtin_prefetch(pf + 128, 0, 1);
                    __builtin_prefetch(pf + 192, 0, 1);
                }
                const int8_t* w = tw + static_cast<size_t>(rem_t[k]) * L1 + i;
                a0 = _mm512_sub_epi16(a0, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 0))));
                a1 = _mm512_sub_epi16(a1, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32))));
                a2 = _mm512_sub_epi16(a2, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 64))));
                a3 = _mm512_sub_epi16(a3, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 96))));
                a4 = _mm512_sub_epi16(a4, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 128))));
                a5 = _mm512_sub_epi16(a5, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 160))));
                a6 = _mm512_sub_epi16(a6, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 192))));
                a7 = _mm512_sub_epi16(a7, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 224))));
            }
            for (int k = 0; k < add_t_cnt; ++k) {
                if (k + 2 < add_t_cnt) {
                    const int8_t* pf = tw + static_cast<size_t>(add_t[k + 2]) * L1 + i;
                    __builtin_prefetch(pf, 0, 1);
                    __builtin_prefetch(pf + 64, 0, 1);
                    __builtin_prefetch(pf + 128, 0, 1);
                    __builtin_prefetch(pf + 192, 0, 1);
                }
                const int8_t* w = tw + static_cast<size_t>(add_t[k]) * L1 + i;
                a0 = _mm512_add_epi16(a0, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 0))));
                a1 = _mm512_add_epi16(a1, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32))));
                a2 = _mm512_add_epi16(a2, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 64))));
                a3 = _mm512_add_epi16(a3, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 96))));
                a4 = _mm512_add_epi16(a4, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 128))));
                a5 = _mm512_add_epi16(a5, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 160))));
                a6 = _mm512_add_epi16(a6, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 192))));
                a7 = _mm512_add_epi16(a7, _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 224))));
            }
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i + 0), a0);
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i + 32), a1);
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i + 64), a2);
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i + 96), a3);
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i + 128), a4);
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i + 160), a5);
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i + 192), a6);
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i + 224), a7);
        }
    }

    __attribute__((noinline, target("avx2")))
    int evaluate_avx2(const Accumulator& acc, int side, int bucket) const {
        const __m256i zero = _mm256_setzero_si256();
        const __m256i vqa = _mm256_set1_epi16(QA);
        const int16_t* us = acc.acc[side];
        const int16_t* them = acc.acc[side ^ 1];
        const int16_t* w_us = net->output_weights[bucket];
        const int16_t* w_them = w_us + HALF_L1;

        __m256i sum_us = _mm256_setzero_si256();
        __m256i sum_them = _mm256_setzero_si256();

        for (int i = 0; i < HALF_L1; i += 16) {
            __m256i a0 = _mm256_min_epi16(_mm256_max_epi16(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(us + i)), zero), vqa);
            __m256i a1 = _mm256_min_epi16(_mm256_max_epi16(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(us + HALF_L1 + i)), zero), vqa);
            __m256i wa = _mm256_load_si256(reinterpret_cast<const __m256i*>(w_us + i));
            sum_us = _mm256_add_epi32(sum_us, _mm256_madd_epi16(_mm256_mullo_epi16(a0, wa), a1));

            __m256i b0 = _mm256_min_epi16(_mm256_max_epi16(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(them + i)), zero), vqa);
            __m256i b1 = _mm256_min_epi16(_mm256_max_epi16(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(them + HALF_L1 + i)), zero), vqa);
            __m256i wb = _mm256_load_si256(reinterpret_cast<const __m256i*>(w_them + i));
            sum_them = _mm256_add_epi32(sum_them, _mm256_madd_epi16(_mm256_mullo_epi16(b0, wb), b1));
        }

        alignas(32) int32_t tmp_us[8], tmp_them[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp_us), sum_us);
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp_them), sum_them);
        int64_t total = 0;
        for (int i = 0; i < 8; ++i) {
            total += static_cast<int64_t>(tmp_us[i]) + static_cast<int64_t>(tmp_them[i]);
        }
        int64_t out = total / QA + static_cast<int64_t>(net->output_bias[bucket]);
        return static_cast<int>((out * EVAL_SCALE) / (QA * QB));
    }

    __attribute__((noinline, target("avx512f,avx512bw")))
    int evaluate_avx512(const Accumulator& acc, int side, int bucket) const {
        const __m512i zero = _mm512_setzero_si512();
        const __m512i vqa = _mm512_set1_epi16(QA);
        const int16_t* us = acc.acc[side];
        const int16_t* them = acc.acc[side ^ 1];
        const int16_t* w_us = net->output_weights[bucket];
        const int16_t* w_them = w_us + HALF_L1;

        __m512i sum_us = _mm512_setzero_si512();
        __m512i sum_them = _mm512_setzero_si512();

        for (int i = 0; i < HALF_L1; i += 32) {
            __m512i a0 = _mm512_min_epi16(_mm512_max_epi16(
                _mm512_load_si512(reinterpret_cast<const __m512i*>(us + i)), zero), vqa);
            __m512i a1 = _mm512_min_epi16(_mm512_max_epi16(
                _mm512_load_si512(reinterpret_cast<const __m512i*>(us + HALF_L1 + i)), zero), vqa);
            __m512i wa = _mm512_load_si512(reinterpret_cast<const __m512i*>(w_us + i));
            sum_us = _mm512_add_epi32(sum_us, _mm512_madd_epi16(_mm512_mullo_epi16(a0, wa), a1));

            __m512i b0 = _mm512_min_epi16(_mm512_max_epi16(
                _mm512_load_si512(reinterpret_cast<const __m512i*>(them + i)), zero), vqa);
            __m512i b1 = _mm512_min_epi16(_mm512_max_epi16(
                _mm512_load_si512(reinterpret_cast<const __m512i*>(them + HALF_L1 + i)), zero), vqa);
            __m512i wb = _mm512_load_si512(reinterpret_cast<const __m512i*>(w_them + i));
            sum_them = _mm512_add_epi32(sum_them, _mm512_madd_epi16(_mm512_mullo_epi16(b0, wb), b1));
        }

        alignas(64) int32_t tmp_us[16], tmp_them[16];
        _mm512_store_si512(reinterpret_cast<__m512i*>(tmp_us), sum_us);
        _mm512_store_si512(reinterpret_cast<__m512i*>(tmp_them), sum_them);
        int64_t total = 0;
        for (int i = 0; i < 16; ++i) {
            total += static_cast<int64_t>(tmp_us[i]) + static_cast<int64_t>(tmp_them[i]);
        }
        int64_t out = total / QA + static_cast<int64_t>(net->output_bias[bucket]);
        return static_cast<int>((out * EVAL_SCALE) / (QA * QB));
    }
#endif

    inline void refresh_batch(int16_t* dst, int bucket,
                              const uint16_t* psq_feats, int psq_cnt,
                              const int32_t* thr_feats, int thr_cnt) const {
#if PATIOCHESS_X86 && (defined(__GNUC__) || defined(__clang__))
        const SimdISA isa = active_isa();
        if (isa >= SimdISA::AVX512_BW) {
            refresh_avx512bw(dst, bucket, psq_feats, psq_cnt, thr_feats, thr_cnt);
            return;
        }
        if (isa >= SimdISA::AVX2) {
            refresh_avx2(dst, bucket, psq_feats, psq_cnt, thr_feats, thr_cnt);
            return;
        }
#endif
        init_biases(dst);
        for (int k = 0; k < psq_cnt; ++k) add_psq_scalar(dst, bucket, psq_feats[k]);
        for (int k = 0; k < thr_cnt; ++k) add_threat_scalar(dst, thr_feats[k]);
    }

    inline void apply_delta_copy(const int16_t* src, int16_t* dst, int bucket,
                                 const uint16_t* rem_p, int rem_p_cnt,
                                 const uint16_t* add_p, int add_p_cnt,
                                 const int32_t* rem_t, int rem_t_cnt,
                                 const int32_t* add_t, int add_t_cnt) const {
        if ((rem_p_cnt | add_p_cnt | rem_t_cnt | add_t_cnt) == 0) {
            if (src != dst) std::memcpy(dst, src, L1 * sizeof(int16_t));
            return;
        }
#if PATIOCHESS_X86 && (defined(__GNUC__) || defined(__clang__))
        const SimdISA isa = active_isa();
        if (isa >= SimdISA::AVX512_BW) {
            apply_delta_avx512bw(src, dst, bucket, rem_p, rem_p_cnt, add_p, add_p_cnt, rem_t, rem_t_cnt, add_t, add_t_cnt);
            return;
        }
        if (isa >= SimdISA::AVX2) {
            apply_delta_avx2(src, dst, bucket, rem_p, rem_p_cnt, add_p, add_p_cnt, rem_t, rem_t_cnt, add_t, add_t_cnt);
            return;
        }
#endif
        apply_delta_scalar(src, dst, bucket, rem_p, rem_p_cnt, add_p, add_p_cnt, rem_t, rem_t_cnt, add_t, add_t_cnt);
    }

    int evaluate_scalar_ref(const Accumulator& acc, int side, int bucket) const {
        const int16_t* us = acc.acc[side];
        const int16_t* them = acc.acc[side ^ 1];
        const int16_t* w_us = net->output_weights[bucket];
        const int16_t* w_them = w_us + HALF_L1;

        int64_t total = 0;
        for (int i = 0; i < HALF_L1; ++i) {
            int64_t a0 = std::clamp<int64_t>(us[i], 0, QA);
            int64_t a1 = std::clamp<int64_t>(us[HALF_L1 + i], 0, QA);
            int64_t b0 = std::clamp<int64_t>(them[i], 0, QA);
            int64_t b1 = std::clamp<int64_t>(them[HALF_L1 + i], 0, QA);
            total += a0 * a1 * static_cast<int64_t>(w_us[i]);
            total += b0 * b1 * static_cast<int64_t>(w_them[i]);
        }
        int64_t out = total / QA + static_cast<int64_t>(net->output_bias[bucket]);
        return static_cast<int>((out * EVAL_SCALE) / (QA * QB));
    }

    inline int evaluate(const Accumulator& acc, int side, int total_pieces) const {
        const int bucket = output_bucket(total_pieces);
#if PATIOCHESS_X86 && (defined(__GNUC__) || defined(__clang__))
        const SimdISA isa = active_isa();
        if (isa >= SimdISA::AVX512_BW) {
            return evaluate_avx512(acc, side, bucket);
        }
        if (isa >= SimdISA::AVX2) {
            return evaluate_avx2(acc, side, bucket);
        }
#endif
        return evaluate_scalar_ref(acc, side, bucket);
    }
};

} // namespace PatioChessNNUE
