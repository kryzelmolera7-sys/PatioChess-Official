// PatioChess 12 — Tapered HCE fallback, Bullet NNUE evaluation wrapper, incremental accumulator refresh, and X-Ray SEE
#pragma once
#include "movegen.hpp"

// ----------------------------------------------------------------------------
// Balanced Tapered HCE Fallback (when UseNNUE=false or offline with no cache)
// ----------------------------------------------------------------------------
static constexpr int MG_PST[6][64] = {
    { // PAWN
          0,   0,   0,   0,   0,   0,   0,   0,
         98, 134,  61,  95,  68, 126,  34, -11,
         -6,   7,  26,  31,  65,  56,  25, -20,
        -14,  13,   6,  21,  23,  12,  17, -23,
        -27,  -2,  -5,  12,  17,   6,  10, -25,
        -26,  -4,  -4, -10,   3,   3,  33, -12,
        -35,  -1, -20, -23, -15,  24,  38, -22,
          0,   0,   0,   0,   0,   0,   0,   0
    },
    { // KNIGHT
       -167, -89, -34, -49,  61, -97, -15,-107,
        -73, -41,  72,  36,  23,  62,   7, -17,
        -47,  60,  37,  65,  84, 129,  73,  44,
         -9,  17,  19,  53,  37,  69,  18,  22,
        -13,   4,  16,  13,  28,  19,  21,  -8,
        -23,  -9,  12,  10,  19,  17,  25, -16,
        -29, -53, -12,  -3,  -1,  18, -14, -19,
       -105, -21, -58, -33, -17, -28, -19, -23
    },
    { // BISHOP
        -29,   4, -82, -37, -25, -42,   7,  -8,
        -26,  16, -18, -13,  30,  59,  18, -47,
        -16,  37,  43,  40,  35,  50,  37,  -2,
         -4,   5,  19,  50,  37,  37,   7,  -2,
         -6,  13,  13,  26,  34,  12,  10,   4,
          0,  15,  15,  15,  14,  27,  18,  10,
          4,  15,  16,   0,   7,  21,  33,   1,
        -33,  -3, -14, -21, -13, -12, -39, -21
    },
    { // ROOK
         32,  42,  32,  51,  63,   9,  31,  43,
         27,  32,  58,  62,  80,  67,  26,  44,
         -5,  19,  26,  36,  17,  45,  61,  16,
        -24, -11,   7,  26,  24,  35,  -8, -20,
        -36, -26, -12,  -1,   9,  -7,   6, -23,
        -45, -25, -16, -17,   3,   0,  -5, -33,
        -44, -16, -20,  -9,  -1,  11,  -6, -71,
        -19, -13,   1,  17,  16,   7, -37, -26
    },
    { // QUEEN
        -28,   0,  29,  12,  59,  44,  43,  45,
        -24, -39,  -5,   1, -16,  57,  28,  54,
        -13, -17,   7,   8,  29,  56,  47,  57,
        -27, -27, -16, -16,  -1,  17,  -2,   1,
         -9, -26,  -9, -10,  -2,  -4,   3,  -3,
        -14,   2, -11,  -2,  -5,   2,  14,   5,
        -35,  -8,  11,   2,   8,  15,  -3,   1,
         -1, -18,  -9,  10, -15, -25, -31, -50
    },
    { // KING
        -65,  23,  16, -15, -56, -34,   2,  13,
         29,  -1, -20,  -7,  -8,  -4, -38, -29,
         -9,  24,   2, -16, -20,   6,  22, -22,
        -17, -20, -12, -27, -30, -25, -14, -36,
        -49,  -1, -27, -39, -46, -44, -33, -51,
        -14, -14, -22, -46, -44, -30, -15, -27,
          1,   7,  -8, -64, -43, -16,   9,   8,
        -15,  36,  12, -54,   8, -28,  24,  14
    }
};

static constexpr int EG_PST[6][64] = {
    { // PAWN
          0,   0,   0,   0,   0,   0,   0,   0,
        178, 173, 158, 134, 147, 132, 165, 187,
         94, 100,  85,  67,  56,  53,  82,  84,
         32,  24,  13,   5,  -2,   4,  17,  17,
         13,   9,  -3,  -7,  -7,  -8,   3,  -1,
          4,   7,  -6,   1,   0,  -5,  -1,  -8,
         13,   8,   8,  10,  13,   0,   2,  -7,
          0,   0,   0,   0,   0,   0,   0,   0
    },
    { // KNIGHT
        -58, -38, -13, -28, -31, -27, -63, -99,
        -25,  -8, -25,  -2,  -9, -25, -24, -52,
        -24, -20,  10,   9,  -1,  -9, -19, -41,
        -17,   3,  22,  22,  22,  11,   8, -18,
        -18,  -6,  16,  25,  16,  17,   4, -18,
        -23,  -3,  -1,  15,  10,  -3, -20, -22,
        -42, -20, -10,  -5,  -2, -20, -23, -44,
        -29, -51, -23, -15, -22, -18, -50, -64
    },
    { // BISHOP
        -14, -21, -11,  -8,  -7,  -9, -17, -24,
         -8,  -4,   7, -12,  -3, -13,  -4, -14,
          2,  -8,   0,  -1,  -2,   6,   0,   4,
         -3,   9,  12,   9,  14,  10,   3,   2,
         -6,   3,  13,  19,   7,  10,  -3,  -9,
        -12,  -3,   8,  10,  13,   3,  -7, -15,
        -14, -18,  -7,  -1,   4,  -9, -15, -27,
        -23,  -9, -23,  -5,  -9, -16,  -5, -17
    },
    { // ROOK
         13,  10,  18,  15,  12,  12,   8,   5,
         11,  13,  13,  11,  -3,   3,   8,   3,
          7,   7,   7,   5,   4,  -3,  -5,  -3,
          4,   3,  13,   1,   2,   1,  -1,   2,
          3,   5,   8,   4,  -5,  -6,  -8, -11,
         -4,   0,  -5,  -1,  -7, -12,  -8, -16,
         -6,  -6,   0,   2,  -9,  -9, -11,  -3,
         -9,   2,   3,  -1,  -5, -13,   4, -20
    },
    { // QUEEN
         -9,  22,  22,  27,  27,  19,  10,  20,
        -17,  20,  32,  41,  58,  25,  30,   0,
        -20,   6,   9,  49,  47,  35,  19,   9,
          3,  22,  24,  45,  57,  40,  57,  36,
        -18,  28,  19,  47,  31,  34,  39,  23,
        -16, -27,  15,   6,   9,  17,  10,   5,
        -22, -23, -30, -16, -16, -23, -36, -32,
        -33, -28, -22, -43,  -5, -32, -20, -41
    },
    { // KING
        -74, -35, -18, -18, -11,  15,   4, -17,
        -12,  17,  14,  17,  17,  38,  23,  11,
         10,  17,  23,  15,  20,  45,  44,  13,
         -8,  22,  24,  27,  26,  33,  26,   3,
        -18,  -4,  21,  24,  27,  23,   9, -11,
        -19,  -3,  11,  21,  23,  16,   7,  -9,
        -27, -11,   4,  13,  14,   4,  -5, -17,
        -53, -34, -21, -11, -28, -14, -24, -43
    }
};

static constexpr int PASSED_BONUS[8] = { 0, 10, 18, 30, 52, 86, 136, 0 };

int evaluate_hce(const Board& b) {
    int mg[2] = {0, 0};
    int eg[2] = {0, 0};
    int phase = 0;

    int wk_sq = b.bb[WHITE][KING] ? lsb(b.bb[WHITE][KING]) : E1;
    int bk_sq = b.bb[BLACK][KING] ? lsb(b.bb[BLACK][KING]) : E8;
    U64 wk_zone = KING_ZONE_MASKS[wk_sq];
    U64 bk_zone = KING_ZONE_MASKS[bk_sq];
    int attack_units[2] = {0, 0};

    for (int c = 0; c < 2; ++c) {
        U64 friendly_occ = b.occ[c];
        U64 enemy_pawns = b.bb[c ^ 1][PAWN];
        U64 enemy_kzone = (c == WHITE) ? bk_zone : wk_zone;
        int enemy_ksq = (c == WHITE) ? bk_sq : wk_sq;

        if (popcount(b.bb[c][BISHOP]) >= 2) {
            mg[c] += 28;
            eg[c] += 48;
        }

        U64 pawns = b.bb[c][PAWN];
        while (pawns) {
            int sq = pop_lsb(pawns);
            int pst_sq = (c == WHITE) ? (sq ^ 56) : sq;
            mg[c] += MG_VAL[PAWN] + MG_PST[PAWN][pst_sq];
            eg[c] += EG_VAL[PAWN] + EG_PST[PAWN][pst_sq];

            int f = file_of(sq);
            int rel_r = (c == WHITE) ? rank_of(sq) : (7 - rank_of(sq));
            if (!(b.bb[c][PAWN] & ISOLATED_MASKS[sq])) {
                mg[c] -= 14;
                eg[c] -= 18;
            }
            if (popcount(b.bb[c][PAWN] & FILE_MASKS[f]) > 1) {
                mg[c] -= 10;
                eg[c] -= 18;
            }
            if (!(PASSED_MASKS[c][sq] & enemy_pawns)) {
                int bonus = PASSED_BONUS[rel_r];
                int block_sq = sq + (c == WHITE ? 8 : -8);
                if (block_sq >= 0 && block_sq < 64 && (b.occ[2] & bit(block_sq))) {
                    bonus = (bonus * 2) / 3;
                }
                int k_dist_bonus = (7 - std::max(std::abs(file_of(sq) - file_of(enemy_ksq)),
                                                std::abs(rank_of(sq) - rank_of(enemy_ksq)))) * 3;
                mg[c] += bonus / 2;
                eg[c] += bonus + k_dist_bonus;
            }
        }

        U64 knights = b.bb[c][KNIGHT];
        while (knights) {
            int sq = pop_lsb(knights);
            int pst_sq = (c == WHITE) ? (sq ^ 56) : sq;
            mg[c] += MG_VAL[KNIGHT] + MG_PST[KNIGHT][pst_sq];
            eg[c] += EG_VAL[KNIGHT] + EG_PST[KNIGHT][pst_sq];
            phase += PHASE_WT[KNIGHT];

            U64 att = KNIGHT_ATTACKS[sq] & ~friendly_occ;
            int mob = popcount(att);
            mg[c] += (mob - 4) * 4;
            eg[c] += (mob - 4) * 4;
            if (att & enemy_kzone) attack_units[c] += popcount(att & enemy_kzone) * 4;
        }

        U64 bishops = b.bb[c][BISHOP];
        while (bishops) {
            int sq = pop_lsb(bishops);
            int pst_sq = (c == WHITE) ? (sq ^ 56) : sq;
            mg[c] += MG_VAL[BISHOP] + MG_PST[BISHOP][pst_sq];
            eg[c] += EG_VAL[BISHOP] + EG_PST[BISHOP][pst_sq];
            phase += PHASE_WT[BISHOP];

            U64 att = bishop_attacks(sq, b.occ[2]) & ~friendly_occ;
            int mob = popcount(att);
            mg[c] += (mob - 6) * 4;
            eg[c] += (mob - 6) * 5;
            if (att & enemy_kzone) attack_units[c] += popcount(att & enemy_kzone) * 4;
        }

        U64 rooks = b.bb[c][ROOK];
        while (rooks) {
            int sq = pop_lsb(rooks);
            int pst_sq = (c == WHITE) ? (sq ^ 56) : sq;
            mg[c] += MG_VAL[ROOK] + MG_PST[ROOK][pst_sq];
            eg[c] += EG_VAL[ROOK] + EG_PST[ROOK][pst_sq];
            phase += PHASE_WT[ROOK];

            int f = file_of(sq);
            if (!(b.bb[c][PAWN] & FILE_MASKS[f])) {
                bool fully_open = !(enemy_pawns & FILE_MASKS[f]);
                mg[c] += fully_open ? 24 : 12;
                eg[c] += fully_open ? 18 : 8;
            }
            U64 att = rook_attacks(sq, b.occ[2]) & ~friendly_occ;
            int mob = popcount(att);
            mg[c] += (mob - 7) * 2;
            eg[c] += (mob - 7) * 4;
            if (att & enemy_kzone) attack_units[c] += popcount(att & enemy_kzone) * 6;
        }

        U64 queens = b.bb[c][QUEEN];
        while (queens) {
            int sq = pop_lsb(queens);
            int pst_sq = (c == WHITE) ? (sq ^ 56) : sq;
            mg[c] += MG_VAL[QUEEN] + MG_PST[QUEEN][pst_sq];
            eg[c] += EG_VAL[QUEEN] + EG_PST[QUEEN][pst_sq];
            phase += PHASE_WT[QUEEN];

            U64 att = queen_attacks(sq, b.occ[2]) & ~friendly_occ;
            int mob = popcount(att);
            mg[c] += (mob - 14) * 1;
            eg[c] += (mob - 14) * 2;
            if (att & enemy_kzone) attack_units[c] += popcount(att & enemy_kzone) * 8;
        }

        int ksq = (c == WHITE) ? wk_sq : bk_sq;
        int kpst = (c == WHITE) ? (ksq ^ 56) : ksq;
        mg[c] += MG_PST[KING][kpst];
        eg[c] += EG_PST[KING][kpst];

        int shield_r = (c == WHITE) ? rank_of(ksq) + 1 : rank_of(ksq) - 1;
        int kf = file_of(ksq);
        if (shield_r >= 0 && shield_r < 8 && (kf <= 2 || kf >= 5)) {
            for (int df = -1; df <= 1; ++df) {
                int sf = kf + df;
                if (sf >= 0 && sf < 8 && (b.bb[c][PAWN] & bit(make_sq(sf, shield_r)))) {
                    mg[c] += 11;
                }
            }
        }
    }

    int au_w = std::min(50, attack_units[WHITE]);
    int au_b = std::min(50, attack_units[BLACK]);
    mg[WHITE] += (au_w * au_w) / 30;
    mg[BLACK] += (au_b * au_b) / 30;

    int mg_score = mg[WHITE] - mg[BLACK];
    int eg_score = eg[WHITE] - eg[BLACK];
    int clamped_phase = std::min(24, phase);
    int score = (mg_score * clamped_phase + eg_score * (24 - clamped_phase)) / 24;
    return (b.side == WHITE ? score : -score) + 12;
}

// ----------------------------------------------------------------------------
// Global PatioChess v2 Pairwise + Threat NNUE Evaluator & Options
// ----------------------------------------------------------------------------
static PatioChessNNUE::Evaluator NNUE;
static bool USE_NNUE = true;
static bool AUTO_DOWNLOAD_NNUE = false;
static std::string EVAL_FILE_OPT = PatioChessNNUE::DEFAULT_NET_NAME;
static int CONTEMPT_CP = 0;
static bool NNUE_INIT_ATTEMPTED = false;
static uint64_t NNUE_EPOCH = 0;

inline U64 piece_attacks_bb(int sq, int pt, int c, U64 occupied) {
    switch (pt) {
        case PAWN:   return PAWN_ATTACKS[c][sq];
        case KNIGHT: return KNIGHT_ATTACKS[sq];
        case BISHOP: return bishop_attacks(sq, occupied);
        case ROOK:   return rook_attacks(sq, occupied);
        case QUEEN:  return queen_attacks(sq, occupied);
        case KING:   return KING_ATTACKS[sq];
        default:     return 0ULL;
    }
}

void refresh_accumulator(const Board& b, PatioChessNNUE::Accumulator& acc, int persp) {
    const int ksq = b.bb[persp][KING] ? lsb(b.bb[persp][KING]) : (persp == WHITE ? E1 : E8);
    const int bucket = PatioChessNNUE::king_bucket(persp, ksq);
    const int mirror = PatioChessNNUE::king_mirror(persp, ksq);

    uint16_t psq_feats[64];
    int32_t thr_feats[256];
    int psq_cnt = 0;
    int thr_cnt = 0;

    const U64 all_occ = b.occ[2];
    U64 pcs = all_occ;
    while (pcs) {
        const int sq = pop_lsb(pcs);
        const int c = b.color_on[sq];
        const int pt = b.piece_on[sq];
        psq_feats[psq_cnt++] = PatioChessNNUE::psq_feature_index(persp, mirror, c, pt, sq);

        U64 att = piece_attacks_bb(sq, pt, c, all_occ) & all_occ;
        while (att) {
            const int tsq = pop_lsb(att);
            const int32_t idx = PatioChessNNUE::threat_feature_index(
                persp, mirror, c, pt, sq, b.color_on[tsq], b.piece_on[tsq], tsq);
            if (idx >= 0 && thr_cnt < 256) {
                thr_feats[thr_cnt++] = idx;
            }
        }
    }

    NNUE.refresh_batch(acc.acc[persp], bucket, psq_feats, psq_cnt, thr_feats, thr_cnt);
    acc.computed[persp] = true;
}

// Lazily compute exact threat delta for a DirtyUpdate recorded by make_move.
// Uses non-slider fast path (P/N/K attacks never change with occupancy).
inline void resolve_dirty_threats(PatioChessNNUE::DirtyUpdate& d) {
    if (d.threat_ready) return;
    d.threat_ready = 1;
    d.rem_thr_cnt = 0;
    d.add_thr_cnt = 0;

    const U64 old_occ = d.old_occ[2];
    U64 rem_mask = 0ULL, add_mask = 0ULL;
    for (int i = 0; i < d.rem_n; ++i) rem_mask |= bit(d.rem_list[i].sq);
    for (int i = 0; i < d.add_n; ++i) add_mask |= bit(d.add_list[i].sq);
    const U64 new_occ = (old_occ & ~rem_mask) | add_mask;
    const U64 chg_mask = rem_mask | add_mask;
    const U64 static_mask = old_occ & ~chg_mask;

    uint8_t old_pc[64];
    std::memset(old_pc, 0xFF, sizeof(old_pc));
    for (int c = 0; c < 2; ++c) {
        for (int pt = 0; pt < 6; ++pt) {
            U64 bb = d.old_bb[c][pt];
            uint8_t code = static_cast<uint8_t>((c << 3) | pt);
            while (bb) {
                old_pc[pop_lsb(bb)] = code;
            }
        }
    }

    auto new_piece_info = [&](int sq, int& c_out, int& pt_out) {
        if (add_mask & bit(sq)) {
            for (int i = 0; i < d.add_n; ++i) {
                if (d.add_list[i].sq == sq) {
                    c_out = d.add_list[i].c;
                    pt_out = d.add_list[i].pt;
                    return;
                }
            }
        }
        uint8_t code = old_pc[sq];
        c_out = code >> 3;
        pt_out = code & 7;
    };

    // 1) Outgoing attacks from removed pieces (old state)
    for (int i = 0; i < d.rem_n; ++i) {
        const auto& r = d.rem_list[i];
        U64 att = piece_attacks_bb(r.sq, r.pt, r.c, old_occ) & old_occ;
        while (att) {
            int t = pop_lsb(att);
            uint8_t tc = old_pc[t];
            d.record_remove_thr(r.c, r.pt, r.sq, tc >> 3, tc & 7, t);
        }
    }

    // 2) Outgoing attacks from added pieces (new state)
    for (int i = 0; i < d.add_n; ++i) {
        const auto& a = d.add_list[i];
        U64 att = piece_attacks_bb(a.sq, a.pt, a.c, new_occ) & new_occ;
        while (att) {
            int t = pop_lsb(att);
            int tc, tpt;
            new_piece_info(t, tc, tpt);
            d.record_add_thr(a.c, a.pt, a.sq, tc, tpt, t);
        }
    }

    // 3) Static non-sliders (P/N/K): attacks only change on removed/added target squares
    U64 rem_it = rem_mask;
    while (rem_it) {
        int t = pop_lsb(rem_it);
        uint8_t tc = old_pc[t];
        int t_c = tc >> 3, t_pt = tc & 7;
        U64 att = ((PAWN_ATTACKS[BLACK][t] & d.old_bb[WHITE][PAWN]) |
                   (PAWN_ATTACKS[WHITE][t] & d.old_bb[BLACK][PAWN]) |
                   (KNIGHT_ATTACKS[t] & (d.old_bb[WHITE][KNIGHT] | d.old_bb[BLACK][KNIGHT])) |
                   (KING_ATTACKS[t] & (d.old_bb[WHITE][KING] | d.old_bb[BLACK][KING]))) & static_mask;
        while (att) {
            int s = pop_lsb(att);
            uint8_t sc = old_pc[s];
            d.record_remove_thr(sc >> 3, sc & 7, s, t_c, t_pt, t);
        }
    }
    U64 add_it = add_mask;
    while (add_it) {
        int t = pop_lsb(add_it);
        int t_c, t_pt;
        new_piece_info(t, t_c, t_pt);
        U64 att = ((PAWN_ATTACKS[BLACK][t] & d.old_bb[WHITE][PAWN]) |
                   (PAWN_ATTACKS[WHITE][t] & d.old_bb[BLACK][PAWN]) |
                   (KNIGHT_ATTACKS[t] & (d.old_bb[WHITE][KNIGHT] | d.old_bb[BLACK][KNIGHT])) |
                   (KING_ATTACKS[t] & (d.old_bb[WHITE][KING] | d.old_bb[BLACK][KING]))) & static_mask;
        while (att) {
            int s = pop_lsb(att);
            uint8_t sc = old_pc[s];
            d.record_add_thr(sc >> 3, sc & 7, s, t_c, t_pt, t);
        }
    }

    // 4) Static sliders (B/R/Q): only those attacking any changed square in old or new occupancy
    const U64 diag_s = (d.old_bb[WHITE][BISHOP] | d.old_bb[BLACK][BISHOP] |
                        d.old_bb[WHITE][QUEEN]  | d.old_bb[BLACK][QUEEN]) & static_mask;
    const U64 orth_s = (d.old_bb[WHITE][ROOK]   | d.old_bb[BLACK][ROOK] |
                        d.old_bb[WHITE][QUEEN]  | d.old_bb[BLACK][QUEEN]) & static_mask;
    U64 affected_sliders = 0ULL;
    U64 chg = chg_mask;
    while (chg) {
        int sq = pop_lsb(chg);
        if (diag_s) {
            affected_sliders |= (bishop_attacks(sq, old_occ) | bishop_attacks(sq, new_occ)) & diag_s;
        }
        if (orth_s) {
            affected_sliders |= (rook_attacks(sq, old_occ) | rook_attacks(sq, new_occ)) & orth_s;
        }
    }
    while (affected_sliders) {
        int s = pop_lsb(affected_sliders);
        uint8_t sc_code = old_pc[s];
        int sc = sc_code >> 3, spt = sc_code & 7;
        U64 old_t = piece_attacks_bb(s, spt, sc, old_occ) & old_occ;
        U64 new_t = piece_attacks_bb(s, spt, sc, new_occ) & new_occ;
        U64 lost = old_t & (~new_t | rem_mask);
        U64 gain = new_t & (~old_t | add_mask);
        while (lost) {
            int t = pop_lsb(lost);
            uint8_t tc = old_pc[t];
            d.record_remove_thr(sc, spt, s, tc >> 3, tc & 7, t);
        }
        while (gain) {
            int t = pop_lsb(gain);
            int tc, tpt;
            new_piece_info(t, tc, tpt);
            d.record_add_thr(sc, spt, s, tc, tpt, t);
        }
    }
}

// Finny-table cached refresh for a single perspective:
// diffs against the last cached board snapshot for (persp, mirror, bucket) when cheaper than a full rebuild.
void refresh_accumulator_finny(const Board& b, PatioChessNNUE::Accumulator& acc,
                               int persp, PatioChessNNUE::FinnyCache& finny) {
    const int ksq = b.bb[persp][KING] ? lsb(b.bb[persp][KING]) : (persp == WHITE ? E1 : E8);
    const int bucket = PatioChessNNUE::king_bucket(persp, ksq);
    const int mirror = PatioChessNNUE::king_mirror(persp, ksq);
    PatioChessNNUE::FinnyEntry& entry = finny.get(persp, mirror, bucket);

    if (entry.valid) {
        U64 chg = 0ULL;
        for (int c = 0; c < 2; ++c) {
            for (int pt = 0; pt < 6; ++pt) {
                chg |= (entry.bb[c][pt] ^ b.bb[c][pt]);
            }
        }
        if (chg == 0ULL) {
            std::memcpy(acc.acc[persp], entry.acc, PatioChessNNUE::L1 * sizeof(int16_t));
            acc.computed[persp] = true;
            return;
        }
        if (popcount(chg) <= 8) {
            const U64 old_occ = entry.occ[2];
            const U64 new_occ = b.occ[2];
            const U64 rem_mask = chg & old_occ;
            const U64 add_mask = chg & new_occ;
            const U64 static_mask = old_occ & new_occ & ~chg;

            uint16_t rem_p[16], add_p[16];
            int32_t rem_t[64], add_t[64];
            int rem_p_cnt = 0, add_p_cnt = 0, rem_t_cnt = 0, add_t_cnt = 0;
            bool overflow = false;

            uint8_t old_pc[64];
            std::memset(old_pc, 0xFF, sizeof(old_pc));
            for (int c = 0; c < 2; ++c) {
                for (int pt = 0; pt < 6; ++pt) {
                    U64 bb = entry.bb[c][pt];
                    uint8_t code = static_cast<uint8_t>((c << 3) | pt);
                    while (bb) old_pc[pop_lsb(bb)] = code;
                }
            }

            auto push_rem_t = [&](int ac, int apt, int fr, int tc, int tpt, int to) {
                int32_t idx = PatioChessNNUE::threat_feature_index(persp, mirror, ac, apt, fr, tc, tpt, to);
                if (idx >= 0) {
                    if (rem_t_cnt < 64) rem_t[rem_t_cnt++] = idx;
                    else overflow = true;
                }
            };
            auto push_add_t = [&](int ac, int apt, int fr, int tc, int tpt, int to) {
                int32_t idx = PatioChessNNUE::threat_feature_index(persp, mirror, ac, apt, fr, tc, tpt, to);
                if (idx >= 0) {
                    if (add_t_cnt < 64) add_t[add_t_cnt++] = idx;
                    else overflow = true;
                }
            };

            U64 rm = rem_mask;
            while (rm && !overflow) {
                int sq = pop_lsb(rm);
                uint8_t code = old_pc[sq];
                int rc = code >> 3, rpt = code & 7;
                if (rem_p_cnt < 16) rem_p[rem_p_cnt++] = PatioChessNNUE::psq_feature_index(persp, mirror, rc, rpt, sq);
                else { overflow = true; break; }
                U64 att = piece_attacks_bb(sq, rpt, rc, old_occ) & old_occ;
                while (att) {
                    int t = pop_lsb(att);
                    uint8_t tc = old_pc[t];
                    push_rem_t(rc, rpt, sq, tc >> 3, tc & 7, t);
                }
            }
            U64 am = add_mask;
            while (am && !overflow) {
                int sq = pop_lsb(am);
                int ac = b.color_on[sq], apt = b.piece_on[sq];
                if (add_p_cnt < 16) add_p[add_p_cnt++] = PatioChessNNUE::psq_feature_index(persp, mirror, ac, apt, sq);
                else { overflow = true; break; }
                U64 att = piece_attacks_bb(sq, apt, ac, new_occ) & new_occ;
                while (att) {
                    int t = pop_lsb(att);
                    push_add_t(ac, apt, sq, b.color_on[t], b.piece_on[t], t);
                }
            }
            if (!overflow) {
                // Static non-sliders attacking changed squares
                rm = rem_mask;
                while (rm && !overflow) {
                    int t = pop_lsb(rm);
                    uint8_t tc = old_pc[t];
                    U64 att = ((PAWN_ATTACKS[BLACK][t] & entry.bb[WHITE][PAWN]) |
                               (PAWN_ATTACKS[WHITE][t] & entry.bb[BLACK][PAWN]) |
                               (KNIGHT_ATTACKS[t] & (entry.bb[WHITE][KNIGHT] | entry.bb[BLACK][KNIGHT])) |
                               (KING_ATTACKS[t] & (entry.bb[WHITE][KING] | entry.bb[BLACK][KING]))) & static_mask;
                    while (att) {
                        int s = pop_lsb(att);
                        uint8_t sc = old_pc[s];
                        push_rem_t(sc >> 3, sc & 7, s, tc >> 3, tc & 7, t);
                    }
                }
                am = add_mask;
                while (am && !overflow) {
                    int t = pop_lsb(am);
                    U64 att = ((PAWN_ATTACKS[BLACK][t] & b.bb[WHITE][PAWN]) |
                               (PAWN_ATTACKS[WHITE][t] & b.bb[BLACK][PAWN]) |
                               (KNIGHT_ATTACKS[t] & (b.bb[WHITE][KNIGHT] | b.bb[BLACK][KNIGHT])) |
                               (KING_ATTACKS[t] & (b.bb[WHITE][KING] | b.bb[BLACK][KING]))) & static_mask;
                    while (att) {
                        int s = pop_lsb(att);
                        push_add_t(b.color_on[s], b.piece_on[s], s, b.color_on[t], b.piece_on[t], t);
                    }
                }
            }
            if (!overflow) {
                const U64 diag_s = (entry.bb[WHITE][BISHOP] | entry.bb[BLACK][BISHOP] |
                                    entry.bb[WHITE][QUEEN]  | entry.bb[BLACK][QUEEN]) & static_mask;
                const U64 orth_s = (entry.bb[WHITE][ROOK]   | entry.bb[BLACK][ROOK] |
                                    entry.bb[WHITE][QUEEN]  | entry.bb[BLACK][QUEEN]) & static_mask;
                U64 affected = 0ULL;
                U64 c_it = chg;
                while (c_it) {
                    int sq = pop_lsb(c_it);
                    if (diag_s) affected |= (bishop_attacks(sq, old_occ) | bishop_attacks(sq, new_occ)) & diag_s;
                    if (orth_s) affected |= (rook_attacks(sq, old_occ) | rook_attacks(sq, new_occ)) & orth_s;
                }
                while (affected && !overflow) {
                    int s = pop_lsb(affected);
                    int sc = b.color_on[s], spt = b.piece_on[s];
                    U64 old_t = piece_attacks_bb(s, spt, sc, old_occ) & old_occ;
                    U64 new_t = piece_attacks_bb(s, spt, sc, new_occ) & new_occ;
                    U64 lost = old_t & (~new_t | rem_mask);
                    U64 gain = new_t & (~old_t | add_mask);
                    while (lost) {
                        int t = pop_lsb(lost);
                        uint8_t tc = old_pc[t];
                        push_rem_t(sc, spt, s, tc >> 3, tc & 7, t);
                    }
                    while (gain) {
                        int t = pop_lsb(gain);
                        push_add_t(sc, spt, s, b.color_on[t], b.piece_on[t], t);
                    }
                }
            }
            if (!overflow && (rem_t_cnt + add_t_cnt) <= 64) {
                NNUE.apply_delta_copy(entry.acc, entry.acc, bucket,
                                      rem_p, rem_p_cnt, add_p, add_p_cnt,
                                      rem_t, rem_t_cnt, add_t, add_t_cnt);
                std::memcpy(entry.bb, b.bb, sizeof(entry.bb));
                std::memcpy(entry.occ, b.occ, sizeof(entry.occ));
                std::memcpy(acc.acc[persp], entry.acc, PatioChessNNUE::L1 * sizeof(int16_t));
                acc.computed[persp] = true;
                return;
            }
        }
    }

    refresh_accumulator(b, acc, persp);
    std::memcpy(entry.acc, acc.acc[persp], PatioChessNNUE::L1 * sizeof(int16_t));
    std::memcpy(entry.bb, b.bb, sizeof(entry.bb));
    std::memcpy(entry.occ, b.occ, sizeof(entry.occ));
    entry.valid = true;
}

static std::mutex NNUE_MTX;
static std::mutex STDOUT_MTX;
static int MULTIPV_OPT = 1;
static int MOVE_OVERHEAD_MS = 10;

static std::atomic<bool> PONDERING{false};
static std::atomic<bool> INFINITE_MODE{false};
static std::atomic<int64_t> SEARCH_START_NS{0};
static std::thread SEARCH_DRIVER;

inline int64_t steady_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

void ensure_nnue_loaded() {
    std::lock_guard<std::mutex> lk(NNUE_MTX);
    if (NNUE_INIT_ATTEMPTED) return;
    NNUE_INIT_ATTEMPTED = true;
    if (USE_NNUE) {
        if (NNUE.auto_load(EVAL_FILE_OPT, AUTO_DOWNLOAD_NNUE)) {
            NNUE_EPOCH++;
        }
    }
}

inline int evaluate_nnue_to_cp(const Board& b, const PatioChessNNUE::Accumulator& acc) {
    return NNUE.evaluate(acc, b.side, b.total_pieces);
}

int evaluate_static_nnue(const Board& b) {
    ensure_nnue_loaded();
    if (!USE_NNUE || !NNUE.is_loaded()) {
        return evaluate_hce(b);
    }
    PatioChessNNUE::Accumulator acc;
    refresh_accumulator(b, acc, WHITE);
    refresh_accumulator(b, acc, BLACK);
    return evaluate_nnue_to_cp(b, acc);
}

// ----------------------------------------------------------------------------
// Static Exchange Evaluation (Bitboard X-Ray SEE)
// ----------------------------------------------------------------------------
int see(const Board& b, Move m) {
    if (move_is_ep(m) || move_is_castle(m)) return 0;
    int from = move_from(m);
    int to = move_to(m);
    int pt = move_piece(m);
    int cap = move_captured(m);
    int promo = move_promo(m);

    int gain[32];
    int d = 0;
    gain[0] = (cap != NO_PIECE ? SEE_VAL[cap] : 0) + (promo != NO_PIECE ? SEE_VAL[promo] - SEE_VAL[PAWN] : 0);

    U64 occupied = b.occ[2] ^ bit(from);
    U64 attackers = b.attackers_to(to, occupied) & occupied;
    Color stm = static_cast<Color>(b.side ^ 1);
    int last_val = (promo != NO_PIECE) ? SEE_VAL[promo] : SEE_VAL[pt];

    U64 diag_sliders = b.bb[WHITE][BISHOP] | b.bb[BLACK][BISHOP] | b.bb[WHITE][QUEEN] | b.bb[BLACK][QUEEN];
    U64 orth_sliders = b.bb[WHITE][ROOK] | b.bb[BLACK][ROOK] | b.bb[WHITE][QUEEN] | b.bb[BLACK][QUEEN];

    while (true) {
        U64 stm_att = attackers & b.occ[stm];
        if (!stm_att) break;

        int next_pt = NO_PIECE;
        U64 subset = 0;
        for (int p = PAWN; p <= KING; ++p) {
            subset = stm_att & b.bb[stm][p];
            if (subset) {
                next_pt = p;
                break;
            }
        }
        if (next_pt == NO_PIECE) break;

        d++;
        if (d >= 31) break;
        gain[d] = last_val - gain[d - 1];
        if (std::max(-gain[d - 1], gain[d]) < 0) break;

        int sq = lsb(subset);
        occupied ^= bit(sq);
        if (next_pt == PAWN || next_pt == BISHOP || next_pt == QUEEN)
            attackers |= bishop_attacks(to, occupied) & diag_sliders;
        if (next_pt == ROOK || next_pt == QUEEN)
            attackers |= rook_attacks(to, occupied) & orth_sliders;
        attackers &= occupied;

        last_val = SEE_VAL[next_pt];
        stm = static_cast<Color>(stm ^ 1);
    }

    while (d > 0) {
        gain[d - 1] = -std::max(-gain[d - 1], gain[d]);
        d--;
    }
    return gain[0];
}

