// PatioChess 12 — ABDADA lockless Lazy SMP table/guard, KPK bitbase probe, material & fortress scaling
#pragma once
#include "dfpn.hpp"

class ABDADATable {
    static constexpr size_t TABLE_SIZE = 65536;
    static constexpr size_t MASK = TABLE_SIZE - 1;
    std::atomic<uint64_t> slots[TABLE_SIZE]{};

    static inline size_t slot_index(U64 key, uint16_t m16) {
        U64 h = key ^ (static_cast<U64>(m16) * 0x9E3779B97F4A7C15ULL);
        h ^= h >> 29;
        return static_cast<size_t>(h & MASK);
    }

    static inline U64 make_tag(U64 key, uint16_t m16) {
        U64 t = (key ^ (static_cast<U64>(m16) * 0xBF58476D1CE4E5B9ULL)) & ~0xFFULL;
        return t | 0x100ULL;
    }

public:
    void clear() {
        for (size_t i = 0; i < TABLE_SIZE; ++i) {
            slots[i].store(0, std::memory_order_relaxed);
        }
    }

    inline bool is_busy(U64 key, uint16_t m16) const {
        U64 cur = slots[slot_index(key, m16)].load(std::memory_order_relaxed);
        U64 tag = make_tag(key, m16);
        return ((cur & ~0xFFULL) == tag) && ((cur & 0xFFULL) > 0);
    }

    inline bool enter(U64 key, uint16_t m16, size_t& out_idx, U64& out_tag) {
        out_idx = slot_index(key, m16);
        out_tag = make_tag(key, m16);
        for (int tries = 0; tries < 4; ++tries) {
            U64 cur = slots[out_idx].load(std::memory_order_relaxed);
            if (cur == 0) {
                U64 desired = out_tag | 1ULL;
                if (slots[out_idx].compare_exchange_weak(cur, desired, std::memory_order_relaxed)) {
                    return true;
                }
            } else if ((cur & ~0xFFULL) == out_tag) {
                U64 cnt = cur & 0xFFULL;
                if (cnt >= 254ULL) return false;
                U64 desired = cur + 1ULL;
                if (slots[out_idx].compare_exchange_weak(cur, desired, std::memory_order_relaxed)) {
                    return true;
                }
            } else {
                return false;
            }
        }
        return false;
    }

    inline void leave(size_t idx, U64 tag) {
        for (int tries = 0; tries < 8; ++tries) {
            U64 cur = slots[idx].load(std::memory_order_relaxed);
            if ((cur & ~0xFFULL) != tag || (cur & 0xFFULL) == 0) return;
            U64 cnt = cur & 0xFFULL;
            U64 next = (cnt <= 1ULL) ? 0ULL : (cur - 1ULL);
            if (slots[idx].compare_exchange_weak(cur, next, std::memory_order_relaxed)) {
                return;
            }
        }
    }
};

static ABDADATable ABDADA;

struct ABDADAGuard {
    size_t idx = 0;
    U64 tag = 0;
    bool active = false;

    ABDADAGuard(U64 key, uint16_t m16, bool enable) {
        if (enable) {
            active = ABDADA.enter(key, m16, idx, tag);
        }
    }
    ~ABDADAGuard() {
        if (active) {
            ABDADA.leave(idx, tag);
        }
    }
    ABDADAGuard(const ABDADAGuard&) = delete;
    ABDADAGuard& operator=(const ABDADAGuard&) = delete;
};

inline KpkOutcome probe_kpk(const Board& b) {
    if (b.total_pieces != 3 || !b.bb[WHITE][KING] || !b.bb[BLACK][KING]) return KPK_UNKNOWN;
    U64 wp = b.bb[WHITE][PAWN], bp = b.bb[BLACK][PAWN];
    if ((wp | bp) == 0) return KPK_UNKNOWN;

    Color owner = wp ? WHITE : BLACK;
    int wk = lsb(b.bb[owner][KING]);
    int bk = lsb(b.bb[owner ^ 1][KING]);
    int psq = lsb(owner == WHITE ? wp : bp);

    if (owner == BLACK) {
        wk ^= 56;
        bk ^= 56;
        psq ^= 56;
    }
    if (file_of(psq) >= 4) {
        wk ^= 7;
        bk ^= 7;
        psq ^= 7;
    }
    int pr = rank_of(psq);
    if (pr < 1 || pr > 6) return KPK_UNKNOWN;
    int p24 = (pr - 1) * 4 + file_of(psq);
    int stm = (b.side == owner) ? 0 : 1;
    unsigned idx = kpk_state_index(stm, bk, wk, p24);
    bool win = (KPK_BITBASE[idx >> 5] & (1u << (idx & 31u))) != 0;
    if (!win) return KPK_DRAW;
    return (owner == WHITE) ? KPK_WIN_WHITE : KPK_WIN_BLACK;
}

inline int simple_material_eval(const Board& b) {
    static constexpr int PIECE_CP_VAL[7] = { 100, 320, 330, 500, 950, 0, 0 };
    Color us = b.side;
    Color them = static_cast<Color>(us ^ 1);
    int mat = 0;
    for (int pt = PAWN; pt <= QUEEN; ++pt) {
        mat += (popcount(b.bb[us][pt]) - popcount(b.bb[them][pt])) * PIECE_CP_VAL[pt];
    }
    return mat;
}

// ----------------------------------------------------------------------------
// Upgrade #4: Structural Fortress & Stalemate-Trap Dampener
// Returns scale multiplier [64..1024] (1024 = untouched) to prevent NNUE
// hallucinating +250..+450cp in theoretical fortresses & stalled endgames.
// ----------------------------------------------------------------------------
inline int compute_fortress_scale(const Board& b, int stm_eval) {
    if (!USE_FORTRESS_DAMPENER || std::abs(stm_eval) <= 35 || std::abs(stm_eval) >= 1200) {
        return 1024;
    }

    int scale = 1024;
    Color strong = (stm_eval >= 0) ? b.side : static_cast<Color>(b.side ^ 1);
    Color weak = static_cast<Color>(strong ^ 1);
    U64 sp_bb = b.bb[strong][PAWN];
    U64 wp_bb = b.bb[weak][PAWN];

    bool strong_has_adv_passed = false;
    {
        U64 tp = sp_bb;
        while (tp) {
            int sq = pop_lsb(tp);
            int rel_r = (strong == WHITE) ? rank_of(sq) : (7 - rank_of(sq));
            if (rel_r >= 5 && !(PASSED_MASKS[strong][sq] & wp_bb)) {
                strong_has_adv_passed = true;
                break;
            }
        }
    }

    bool no_queens = (!b.bb[WHITE][QUEEN] && !b.bb[BLACK][QUEEN]);

    if (no_queens) {
        int sn = popcount(b.bb[strong][KNIGHT]), sb = popcount(b.bb[strong][BISHOP]);
        int sr = popcount(b.bb[strong][ROOK]);
        int wn_cnt = popcount(b.bb[weak][KNIGHT]), wb_cnt = popcount(b.bb[weak][BISHOP]);
        int wr_cnt = popcount(b.bb[weak][ROOK]);

        // 1. Wrong Rook Pawn + Bishop fortress (K+B+R-pawns vs K)
        if (sn == 0 && sr == 0 && sb == 1 && wn_cnt == 0 && wr_cnt == 0 && wb_cnt <= 1 &&
            sp_bb != 0 && wp_bb == 0) {
            int f_idx = ((sp_bb & ~FILE_MASKS[0]) == 0) ? 0
                      : (((sp_bb & ~FILE_MASKS[7]) == 0) ? 7 : -1);
            if (f_idx != -1 && b.bb[weak][KING] != 0) {
                int promo_sq = (strong == WHITE) ? make_sq(f_idx, 7) : make_sq(f_idx, 0);
                bool promo_light = (LIGHT_SQUARES & bit(promo_sq)) != 0;
                bool b_light = (LIGHT_SQUARES & b.bb[strong][BISHOP]) != 0;
                if (promo_light != b_light) {
                    int wksq = lsb(b.bb[weak][KING]);
                    int dist = std::max(std::abs(file_of(wksq) - f_idx),
                                        std::abs(rank_of(wksq) - rank_of(promo_sq)));
                    if (dist <= 2) {
                        scale = std::min(scale, 90);
                    }
                }
            }
        }

        // 2. Two-Knight vs Lone King stalemate/insufficient mate material
        if ((sp_bb | wp_bb) == 0 && sr == 0 && wr_cnt == 0 && sb == 0 && wb_cnt == 0 &&
            sn == 2 && wn_cnt == 0) {
            scale = std::min(scale, 64);
        }

        // 3. Opposite-Colored Bishops endgame dampening (skip if strong side has unblocked 6th/7th rank passer)
        if (!strong_has_adv_passed && sn == 0 && wn_cnt == 0 && sb == 1 && wb_cnt == 1) {
            U64 all_b = b.bb[WHITE][BISHOP] | b.bb[BLACK][BISHOP];
            if ((all_b & LIGHT_SQUARES) != all_b && (all_b & ~LIGHT_SQUARES) != all_b) {
                int p_diff = std::abs(popcount(sp_bb) - popcount(wp_bb));
                int rams = popcount((b.bb[WHITE][PAWN] << 8) & b.bb[BLACK][PAWN]);
                if (sr == 0 && wr_cnt == 0) {
                    if (p_diff <= 1) {
                        scale = std::min(scale, (rams >= 2) ? 460 : 580);
                    } else if (p_diff == 2) {
                        scale = std::min(scale, (rams >= 3) ? 620 : 760);
                    }
                } else if (sr == 1 && wr_cnt == 1 && p_diff <= 1 && rams >= 3) {
                    scale = std::min(scale, 700);
                }
            }
        }

        // 4. Locked Pawn-Chain Fortress with equal non-queen pieces & <= 1 open file
        int wp_n = popcount(b.bb[WHITE][PAWN]);
        int bp_n = popcount(b.bb[BLACK][PAWN]);
        int rams = popcount((b.bb[WHITE][PAWN] << 8) & b.bb[BLACK][PAWN]);
        if (rams >= 3 && std::abs(wp_n - bp_n) <= 1 && sr == wr_cnt &&
            (sn + sb) == (wn_cnt + wb_cnt) && rams >= std::min(wp_n, bp_n) - 1) {
            bool any_passed = false;
            U64 t_w = b.bb[WHITE][PAWN];
            while (t_w) {
                int sq = pop_lsb(t_w);
                if (!(PASSED_MASKS[WHITE][sq] & b.bb[BLACK][PAWN])) { any_passed = true; break; }
            }
            if (!any_passed) {
                U64 t_b = b.bb[BLACK][PAWN];
                while (t_b) {
                    int sq = pop_lsb(t_b);
                    if (!(PASSED_MASKS[BLACK][sq] & b.bb[WHITE][PAWN])) { any_passed = true; break; }
                }
            }
            if (!any_passed) {
                U64 all_p = b.bb[WHITE][PAWN] | b.bb[BLACK][PAWN];
                int open_files = 0;
                for (int f = 0; f < 8; ++f) {
                    if (!(all_p & FILE_MASKS[f])) open_files++;
                }
                if (open_files <= 1) {
                    scale = std::min(scale, (b.halfmove_clock >= 24) ? 500 : 680);
                }
            }
        }

        // 4b. Pawnless Minor-Margin Endgame Scaling (skip lone-king mop-ups)
        if ((sp_bb | wp_bb) == 0 && b.bb[weak][KING] != 0 && b.occ[weak] != b.bb[weak][KING]) {
            int s_min = sn + sb;
            int w_min = wn_cnt + wb_cnt;
            if (sr == 1 && wr_cnt == 1 && s_min == 1 && w_min == 0) {
                scale = std::min(scale, 520);
            } else if ((sr == 1 && wr_cnt == 0 && s_min == 0 && w_min == 2) ||
                       (sr == 0 && wr_cnt == 1 && s_min == 2 && w_min == 0)) {
                scale = std::min(scale, 460);
            } else if (sr == 0 && wr_cnt == 0) {
                if (sn == 2 && sb == 0 && w_min == 1) {
                    scale = std::min(scale, 280);
                } else if (s_min == 2 && w_min == 1) {
                    scale = std::min(scale, 480);
                } else if (s_min == w_min) {
                    scale = std::min(scale, 420);
                }
            } else if (sr == wr_cnt && s_min == w_min) {
                scale = std::min(scale, 420);
            }
        }
    } else if ((sp_bb | wp_bb) == 0 && b.bb[weak][KING] != 0 && b.occ[weak] != b.bb[weak][KING]) {
        int sq_c = popcount(b.bb[strong][QUEEN]);
        int wq_c = popcount(b.bb[weak][QUEEN]);
        int sr_q = popcount(b.bb[strong][ROOK]);
        int wr_q = popcount(b.bb[weak][ROOK]);
        int s_min = popcount(b.bb[strong][KNIGHT]) + popcount(b.bb[strong][BISHOP]);
        int w_min = popcount(b.bb[weak][KNIGHT]) + popcount(b.bb[weak][BISHOP]);
        if (sq_c == 1 && wq_c == 1 && sr_q == 0 && wr_q == 0) {
            if (s_min == 1 && w_min == 0) scale = std::min(scale, 620);
            else if (s_min == w_min) scale = std::min(scale, 440);
        }
    }

    // 5. High-halfmove stall dampener ONLY in truly unclear/locked positions without advanced passers
    if (b.halfmove_clock >= 48 && std::abs(stm_eval) < 420 && !strong_has_adv_passed) {
        int stall = std::clamp(1024 - (b.halfmove_clock - 44) * 20, 420, 1024);
        scale = std::min(scale, stall);
    }

    return scale;
}

