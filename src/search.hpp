// PatioChess 12 — SearchStack, StagedMovePicker, history/correction heuristics, PVS, QS, ProbCut, NMP, LMR, SE, Lazy SMP
#pragma once
#include "abdada.hpp"

struct SearchStack {
    int static_eval = -INF_SCORE;
    Move move = MOVE_NONE;
    Move excluded_move = MOVE_NONE;
    Move threat_move = MOVE_NONE;
    int moved_piece = 12; // 0..11 or 12 if none
    int moved_to = 0;
    bool tt_pv = false;
    bool improving = false;
    int double_extensions = 0;
    int cutoff_cnt = 0;
    int reduction = 0;
};

struct ContHistCache {
    const int16_t* p1 = nullptr;
    const int16_t* p2 = nullptr;
    const int16_t* p3 = nullptr;
    const int16_t* p4 = nullptr;
    const int16_t* p6 = nullptr;
};

struct PVLine {
    int score = 0;
    Move move = MOVE_NONE;
    std::vector<Move> pv;
};

struct alignas(64) SearchWorker {
    int thread_id = 0;
    Board board;
    Color root_side = WHITE;
    int root_game_ply = 0;
    int root_static_eval = 0;
    int root_avg_score = 0;
    U64 local_nodes = 0;
    std::atomic<U64> nodes{0};
    int seldepth = 0;
    int root_depth = 1;
    int root_legal_done = 0;
    bool root_failing_low = false;

    inline void bump_nodes() {
        ++local_nodes;
        if ((local_nodes & 255ULL) == 0) {
            nodes.store(local_nodes, std::memory_order_relaxed);
        }
    }

    inline void flush_nodes() {
        nodes.store(local_nodes, std::memory_order_relaxed);
    }

    std::chrono::steady_clock::time_point start_time;
    int64_t soft_limit_ms = 1000;
    int64_t eff_soft_ms = 1000;
    int64_t hard_limit_ms = 2000;
    int64_t eff_hard_ms = 1990;
    U64 stop_check_mask = 1023ULL;
    U64 node_limit = 0;
    bool tight_no_inc = false;

    int completed_depth = 0;
    Move completed_move = MOVE_NONE;
    int completed_score = 0;
    Move completed_pv[MAX_PLY]{};
    int completed_pv_len = 0;
    std::vector<PVLine> completed_multipv;

    Move allowed_root_moves[256]{};
    int allowed_root_count = 0;
    Move excluded_root_moves[64]{};
    int excluded_root_count = 0;
    U64 root_move_nodes[64][64]{};
    U64 prev_root_move_nodes[64][64]{};
    U64 prev_max_root_nodes = 0;

    Move killers[MAX_PLY + 4][2]{};
    int history[2][64][64]{};
    int16_t threat_hist[2][2][64][64]{};
    int16_t low_ply_hist[4][4096]{};
    Move countermove[64][64]{};
    int cap_history[6][64][6]{};
    int16_t conthist[12][64][12][64]{};
    int16_t pawn_hist[2048][12][64]{};

    int16_t pawn_corr[2][16384]{};
    int16_t nonpawn_corr[2][2][16384]{};
    int16_t minor_corr[2][16384]{};
    int16_t major_corr[2][16384]{};
    int16_t cont_corr[2][16384]{};

    uint64_t nnue_epoch = 0;

    PatioChessNNUE::Accumulator acc_stack[MAX_PLY + 8];
    PatioChessNNUE::FinnyCache finny;
    SearchStack ss[MAX_PLY + 8];

    Move pv_table[MAX_PLY][MAX_PLY]{};
    int pv_len[MAX_PLY]{};
    DfpnMateSolver dfpn;

    void clear_heuristics() {
        std::memset(killers, 0, sizeof(killers));
        std::memset(history, 0, sizeof(history));
        std::memset(threat_hist, 0, sizeof(threat_hist));
        std::memset(low_ply_hist, 0, sizeof(low_ply_hist));
        std::memset(countermove, 0, sizeof(countermove));
        std::memset(cap_history, 0, sizeof(cap_history));
        std::memset(conthist, 0, sizeof(conthist));
        std::memset(pawn_hist, 0, sizeof(pawn_hist));
        std::memset(pawn_corr, 0, sizeof(pawn_corr));
        std::memset(nonpawn_corr, 0, sizeof(nonpawn_corr));
        std::memset(minor_corr, 0, sizeof(minor_corr));
        std::memset(major_corr, 0, sizeof(major_corr));
        std::memset(cont_corr, 0, sizeof(cont_corr));
    }

    void age_heuristics() {
        std::memset(killers, 0, sizeof(killers));
        for (int c = 0; c < 2; ++c)
            for (int f = 0; f < 64; ++f)
                for (int t = 0; t < 64; ++t) {
                    history[c][f][t] = (history[c][f][t] * 3) / 4;
                    threat_hist[c][0][f][t] = static_cast<int16_t>((threat_hist[c][0][f][t] * 3) / 4);
                    threat_hist[c][1][f][t] = static_cast<int16_t>((threat_hist[c][1][f][t] * 3) / 4);
                }
        for (int p = 0; p < 4; ++p)
            for (int i = 0; i < 4096; ++i)
                low_ply_hist[p][i] = static_cast<int16_t>((low_ply_hist[p][i] * 3) / 4);
        for (int pt = 0; pt < 6; ++pt)
            for (int t = 0; t < 64; ++t)
                for (int cp = 0; cp < 6; ++cp)
                    cap_history[pt][t][cp] = (cap_history[pt][t][cp] * 3) / 4;
    }

    inline void ensure_nnue_epoch() {
        if (nnue_epoch != NNUE_EPOCH) {
            finny.reset();
            nnue_epoch = NNUE_EPOCH;
        }
    }

    static inline bool move_in_list(const Move* list, int count, Move m) {
        for (int i = 0; i < count; ++i) {
            if (list[i] == m) return true;
        }
        return false;
    }

    inline void check_stop() {
        if (thread_id != 0 || root_depth <= 1) return;
        if (STOP_SEARCH.load(std::memory_order_relaxed)) return;
        U64 cur_nodes = local_nodes;
        if (node_limit > 0 && cur_nodes >= node_limit) {
            STOP_SEARCH.store(true, std::memory_order_relaxed);
            return;
        }
        if (PONDERING.load(std::memory_order_acquire) || INFINITE_MODE.load(std::memory_order_relaxed)) {
            return;
        }
        if ((cur_nodes & stop_check_mask) == 0) {
            int64_t elapsed_ns = steady_ns() - SEARCH_START_NS.load(std::memory_order_relaxed);
            if (elapsed_ns >= eff_hard_ms * 1000000LL) {
                STOP_SEARCH.store(true, std::memory_order_relaxed);
                return;
            }
            if (soft_limit_ms < hard_limit_ms && completed_depth >= 4 &&
                root_legal_done >= 1 && !root_failing_low) {
                int64_t mid_mult_ns = tight_no_inc ? 1180000LL : 1750000LL;
                if (elapsed_ns >= eff_soft_ms * mid_mult_ns) {
                    STOP_SEARCH.store(true, std::memory_order_relaxed);
                }
            }
        }
    }

    void ensure_accumulator(int ply) {
        ensure_nnue_epoch();
        for (int persp = 0; persp < 2; ++persp) {
            if (acc_stack[ply].computed[persp]) continue;
            int cur = ply;
            int steps = 0;
            bool need_refresh = false;
            while (cur > 0 && !acc_stack[cur].computed[persp]) {
                if (acc_stack[cur].dirty.valid && acc_stack[cur].dirty.refresh[persp]) {
                    need_refresh = true;
                    break;
                }
                if (++steps > 12) {
                    need_refresh = true;
                    break;
                }
                cur--;
            }
            if (need_refresh || !acc_stack[cur].computed[persp]) {
                refresh_accumulator_finny(board, acc_stack[ply], persp, finny);
                continue;
            }
            for (int s = cur + 1; s <= ply; ++s) {
                auto& d = acc_stack[s].dirty;
                if (d.valid) {
                    if (!d.threat_ready) {
                        resolve_dirty_threats(d);
                    }
                    if (d.refresh[persp]) {
                        refresh_accumulator_finny(board, acc_stack[ply], persp, finny);
                        break;
                    }
                    const uint16_t* rem_p = (persp == WHITE) ? d.rem_psq_w : d.rem_psq_b;
                    const uint16_t* add_p = (persp == WHITE) ? d.add_psq_w : d.add_psq_b;
                    int32_t rem_t[PatioChessNNUE::MAX_DIRTY_THR];
                    int32_t add_t[PatioChessNNUE::MAX_DIRTY_THR];
                    int rem_t_cnt = 0, add_t_cnt = 0;
                    const int mirror = d.mirror[persp];
                    for (int k = 0; k < d.rem_thr_cnt; ++k) {
                        int32_t idx = PatioChessNNUE::threat_feature_index_packed(persp, mirror, d.rem_thr[k]);
                        if (idx >= 0) rem_t[rem_t_cnt++] = idx;
                    }
                    for (int k = 0; k < d.add_thr_cnt; ++k) {
                        int32_t idx = PatioChessNNUE::threat_feature_index_packed(persp, mirror, d.add_thr[k]);
                        if (idx >= 0) add_t[add_t_cnt++] = idx;
                    }
                    NNUE.apply_delta_copy(acc_stack[s - 1].acc[persp], acc_stack[s].acc[persp],
                                          d.bucket[persp],
                                          rem_p, d.rem_psq_cnt, add_p, d.add_psq_cnt,
                                          rem_t, rem_t_cnt, add_t, add_t_cnt);
                } else {
                    std::memcpy(acc_stack[s].acc[persp], acc_stack[s - 1].acc[persp],
                                PatioChessNNUE::L1 * sizeof(int16_t));
                }
                acc_stack[s].computed[persp] = true;
            }
        }
    }

    inline int raw_evaluate(int ply) {
        if (USE_NNUE && NNUE.is_loaded()) {
            ensure_accumulator(ply);
            return evaluate_nnue_to_cp(board, acc_stack[ply]);
        }
        return evaluate_hce(board);
    }

    inline uint32_t cont_corr_index(int ply) const {
        uint64_t p1 = (ply >= 1 && ss[ply - 1].moved_piece < 12)
                    ? static_cast<uint64_t>(ss[ply - 1].moved_piece * 64 + ss[ply - 1].moved_to + 1)
                    : 0x9E3779B97F4A7C15ULL;
        uint64_t p2 = (ply >= 2 && ss[ply - 2].moved_piece < 12)
                    ? static_cast<uint64_t>(ss[ply - 2].moved_piece * 64 + ss[ply - 2].moved_to + 1025)
                    : 0xBF58476D1CE4E5B9ULL;
        uint64_t h = (p1 * 0x9E3779B97F4A7C15ULL) ^ (p2 * 0x94D049BB133111EBULL);
        h ^= h >> 30;
        return static_cast<uint32_t>(h & 16383ULL);
    }

    inline int correction_value(int ply) const {
        int c_side = board.side;
        int sum = static_cast<int>(pawn_corr[c_side][board.pawn_key & 16383])
                + static_cast<int>(nonpawn_corr[c_side][0][board.nonpawn_key[0] & 16383])
                + static_cast<int>(nonpawn_corr[c_side][1][board.nonpawn_key[1] & 16383])
                + static_cast<int>(minor_corr[c_side][board.minor_key & 16383])
                + static_cast<int>(major_corr[c_side][board.major_key & 16383]);
        if (ply >= 1 && ss[ply - 1].moved_piece < 12) {
            sum += static_cast<int>(cont_corr[c_side][cont_corr_index(ply)]);
        }
        return sum / 320;
    }

    inline int draw_value() const {
        int ref_ev = (root_depth >= 3) ? root_avg_score : root_static_eval;
        if (ref_ev >= 80) {
            int pen = std::clamp(CONTEMPT_CP + 8, 8, 24);
            return (board.side == root_side) ? -pen : pen;
        }
        if (ref_ev <= -140) {
            return (board.side == root_side) ? 8 : -8;
        }
        if (CONTEMPT_CP != 0) {
            int pen = std::clamp(CONTEMPT_CP / 2, -12, 12);
            return (board.side == root_side) ? -pen : pen;
        }
        return (local_nodes & 2) ? 1 : -1;
    }

    // Feature E + KPK Bitbase + KBN Corner + Mop-Up + Dynamic Optimism + Contempt
    inline int adjust_eval_with_corr_and_contempt(int raw_eval, int ply,
                                                   int* out_obj_eval = nullptr,
                                                   int* out_fscale = nullptr) const {
        if (out_obj_eval) *out_obj_eval = -INF_SCORE;
        if (out_fscale) *out_fscale = 1024;
        if (board.total_pieces == 3) {
            KpkOutcome kpk = probe_kpk(board);
            if (kpk != KPK_UNKNOWN) {
                if (kpk == KPK_DRAW) return 0;
                Color winner = (kpk == KPK_WIN_WHITE) ? WHITE : BLACK;
                int psq = lsb(board.bb[winner][PAWN]);
                int wksq = lsb(board.bb[winner][KING]);
                int adv = (winner == WHITE) ? rank_of(psq) : (7 - rank_of(psq));
                int kdist = std::abs(file_of(wksq) - file_of(psq)) + std::abs(rank_of(wksq) - rank_of(psq));
                int kpk_score = 760 + adv * 28 - kdist * 4;
                if (board.halfmove_clock >= 32) {
                    int r50 = std::clamp(232 - board.halfmove_clock, 108, 200);
                    kpk_score = (kpk_score * r50) / 200;
                }
                return (board.side == winner) ? kpk_score : -kpk_score;
            }
        }

        int obj_eval = raw_eval + correction_value(ply);
        if (out_obj_eval) *out_obj_eval = std::clamp(obj_eval, -MATE_BOUND + 1, MATE_BOUND - 1);

        if (board.halfmove_clock >= 32) {
            int r50 = std::clamp(232 - board.halfmove_clock, 108, 200);
            obj_eval = (obj_eval * r50) / 200;
        }

        int f_scale = compute_fortress_scale(board, obj_eval);
        if (out_fscale) *out_fscale = f_scale;
        if (f_scale < 1024) {
            obj_eval = (obj_eval * f_scale) / 1024;
        }

        // Lone-King Mop-Up Gradient + KBN Corner Push
        if (board.total_pieces <= 6 && std::abs(obj_eval) >= 350 &&
            board.bb[WHITE][KING] && board.bb[BLACK][KING]) {
            Color strong = (obj_eval > 0) ? board.side : static_cast<Color>(board.side ^ 1);
            Color weak = static_cast<Color>(strong ^ 1);
            if (board.occ[weak] == board.bb[weak][KING]) {
                int wksq = lsb(board.bb[strong][KING]);
                int lksq = lsb(board.bb[weak][KING]);
                int kf = file_of(lksq), kr = rank_of(lksq);
                int cf = std::min(kf, 7 - kf), cr = std::min(kr, 7 - kr);
                int edge = (3 - cf) + (3 - cr); // 0 center .. 6 corner
                int kdist = std::abs(file_of(wksq) - kf) + std::abs(rank_of(wksq) - kr);
                int mop = std::min(48, edge * 5 + (14 - kdist) * 2);
                // Exact K+B+N vs K: steer weak king to corner matching Bishop color
                if ((board.bb[strong][PAWN] | board.bb[strong][ROOK] | board.bb[strong][QUEEN]) == 0 &&
                    popcount(board.bb[strong][BISHOP]) == 1 && popcount(board.bb[strong][KNIGHT]) == 1) {
                    bool b_light = (LIGHT_SQUARES & board.bb[strong][BISHOP]) != 0;
                    int d1 = b_light ? std::max(kf, 7 - kr) : std::max(kf, kr);
                    int d2 = b_light ? std::max(7 - kf, kr) : std::max(7 - kf, 7 - kr);
                    int corner_dist = std::min(d1, d2); // 0 = right corner .. 7 = wrong corner
                    mop += std::max(0, (7 - corner_dist) * 8);
                }
                obj_eval += (strong == board.side) ? mop : -mop;
            }
        }

        int total_npm = board.non_pawn_material[WHITE] + board.non_pawn_material[BLACK];
        int root_eval = (board.side == root_side) ? obj_eval : -obj_eval;

        // Dynamic Optimism (subtle middlegame score-trend pressure; skipped in simplified endgames)
        if (total_npm >= 2200 && std::abs(root_avg_score) < 350 && std::abs(root_eval) < 400) {
            int opt = std::clamp((root_avg_score * 6) / 200, -4, 6);
            int opt_scaled = (opt * std::min(6200, total_npm)) / 6200;
            obj_eval += (board.side == root_side) ? opt_scaled : -opt_scaled;
        }

        if (CONTEMPT_CP != 0) {
            int band_scale = 0;
            if (root_eval > -50 && root_eval < 500) {
                if (root_eval < 0) {
                    band_scale = ((root_eval + 50) * 1024) / 50;
                } else if (root_eval <= 120) {
                    band_scale = 1024;
                } else {
                    band_scale = ((500 - root_eval) * 1024) / 380;
                }
            }
            if (band_scale > 0) {
                int mat_scale = std::min(6200, total_npm);
                bool has_queens = (board.bb[WHITE][QUEEN] | board.bb[BLACK][QUEEN]) != 0;
                int minor_cnt = popcount(board.bb[WHITE][KNIGHT] | board.bb[BLACK][KNIGHT] |
                                         board.bb[WHITE][BISHOP] | board.bb[BLACK][BISHOP]);
                int sharp_num = (has_queens && minor_cnt >= 4) ? 5 : 4;
                int dyn_c = (CONTEMPT_CP * mat_scale * band_scale * sharp_num) / (6200LL * 1024LL * 4LL);
                if (CONTEMPT_CP > 0) dyn_c = std::min(dyn_c, CONTEMPT_CP);
                else dyn_c = std::max(dyn_c, CONTEMPT_CP);
                obj_eval += (board.side == root_side) ? dyn_c : -dyn_c;
            }
        }
        return std::clamp(obj_eval, -MATE_BOUND + 1, MATE_BOUND - 1);
    }

    inline void update_corr_hist(int ply, int depth, int diff) {
        int c_side = board.side;
        int weight = std::min(depth + 1, 16);
        int target = std::clamp(diff * 256, -8192, 8192);
        auto upd = [&](int16_t& slot, int w) {
            int cur = slot;
            int next = (cur * (256 - w) + target * w) / 256;
            slot = static_cast<int16_t>(std::clamp(next, -8192, 8192));
        };
        upd(pawn_corr[c_side][board.pawn_key & 16383], weight);
        upd(nonpawn_corr[c_side][0][board.nonpawn_key[0] & 16383], weight);
        upd(nonpawn_corr[c_side][1][board.nonpawn_key[1] & 16383], weight);
        upd(minor_corr[c_side][board.minor_key & 16383], weight);
        upd(major_corr[c_side][board.major_key & 16383], weight);
        if (ply >= 1 && ss[ply - 1].moved_piece < 12) {
            upd(cont_corr[c_side][cont_corr_index(ply)], std::max(1, (weight * 3) / 4));
        }
    }

    inline ContHistCache make_conthist_cache(int ply) const {
        static_assert(sizeof(conthist[0][0]) == 12 * 64 * sizeof(int16_t), "conthist slice layout must be contiguous");
        ContHistCache c;
        if (ply >= 1 && ss[ply - 1].moved_piece < 12) c.p1 = &conthist[ss[ply - 1].moved_piece][ss[ply - 1].moved_to][0][0];
        if (ply >= 2 && ss[ply - 2].moved_piece < 12) c.p2 = &conthist[ss[ply - 2].moved_piece][ss[ply - 2].moved_to][0][0];
        if (ply >= 3 && ss[ply - 3].moved_piece < 12) c.p3 = &conthist[ss[ply - 3].moved_piece][ss[ply - 3].moved_to][0][0];
        if (ply >= 4 && ss[ply - 4].moved_piece < 12) c.p4 = &conthist[ss[ply - 4].moved_piece][ss[ply - 4].moved_to][0][0];
        if (ply >= 6 && ss[ply - 6].moved_piece < 12) c.p6 = &conthist[ss[ply - 6].moved_piece][ss[ply - 6].moved_to][0][0];
        return c;
    }

    inline int get_quiet_history_cached(int ply, Move m, const ContHistCache& ch, bool from_threatened = false) const {
        Color us = board.side;
        int from = move_from(m);
        int to = move_to(m);
        int pc = us * 6 + ::move_piece(m);
        int pc_to = pc * 64 + to;
        int score = (history[us][from][to] + static_cast<int>(threat_hist[us][from_threatened ? 1 : 0][from][to])) / 2;
        if (ply < 4) {
            score += low_ply_hist[ply][m & 4095u];
        }
        score += pawn_hist[board.pawn_key & 2047][pc][to];
        if (ch.p1) score += ch.p1[pc_to];
        if (ch.p2) score += ch.p2[pc_to];
        if (ch.p3) score += ch.p3[pc_to] / 2;
        if (ch.p4) score += (ch.p4[pc_to] * 3) / 4;
        if (ch.p6) score += (ch.p6[pc_to] * 3) / 8;
        return score;
    }

    // Feature F + 1/2/3/4/6-ply Continuation History + Pawn-Structure History
    inline int get_quiet_history(int ply, Move m, bool from_threatened = false) const {
        return get_quiet_history_cached(ply, m, make_conthist_cache(ply), from_threatened);
    }

    inline void update_conthist_bonus(int ply, Color us, Move m, int bonus) {
        int to = move_to(m);
        int pc = us * 6 + ::move_piece(m);
        int clamped = std::clamp(bonus, -16384, 16384);
        auto upd_ch = [&](int p_idx, int b) {
            if (p_idx >= 0 && ss[p_idx].moved_piece < 12) {
                int16_t& ch = conthist[ss[p_idx].moved_piece][ss[p_idx].moved_to][pc][to];
                int cur = ch;
                int nxt = cur + b - (cur * std::abs(b)) / 16384;
                ch = static_cast<int16_t>(std::clamp(nxt, -16384, 16384));
            }
        };
        upd_ch(ply - 1, clamped);
        upd_ch(ply - 2, clamped);
        upd_ch(ply - 3, clamped / 2);
        upd_ch(ply - 4, (clamped * 3) / 4);
        upd_ch(ply - 6, (clamped * 3) / 8);
    }

    inline void update_quiet_histories(int ply, Move m, int bonus, bool from_threatened = false) {
        Color us = board.side;
        int from = move_from(m);
        int to = move_to(m);
        int pc = us * 6 + ::move_piece(m);
        int clamped = std::clamp(bonus, -16384, 16384);

        int& h = history[us][from][to];
        h += clamped - (h * std::abs(clamped)) / 16384;

        {
            int16_t& th = threat_hist[us][from_threatened ? 1 : 0][from][to];
            int cur = th;
            int nxt = cur + clamped - (cur * std::abs(clamped)) / 16384;
            th = static_cast<int16_t>(std::clamp(nxt, -16384, 16384));
        }

        if (ply < 4) {
            int16_t& lph = low_ply_hist[ply][m & 4095u];
            int cur = lph;
            int nxt = cur + clamped - (cur * std::abs(clamped)) / 16384;
            lph = static_cast<int16_t>(std::clamp(nxt, -16384, 16384));
        }

        {
            int16_t& ph = pawn_hist[board.pawn_key & 2047][pc][to];
            int cur = ph;
            int nxt = cur + clamped - (cur * std::abs(clamped)) / 16384;
            ph = static_cast<int16_t>(std::clamp(nxt, -16384, 16384));
        }

        update_conthist_bonus(ply, us, m, clamped);
    }

    // Upgrade #5: Fast high-signal check whether move m directly neutralizes extracted NMP threat_m
    static inline bool is_prophylactic_move(const Board& b, Move m, Move threat_m, int* out_bonus = nullptr) {
        if (threat_m == MOVE_NONE || m == MOVE_NONE) return false;
        int t_from = move_from(threat_m);
        int t_to = move_to(threat_m);
        int t_pt = ::move_piece(threat_m);
        int t_cap = move_captured(threat_m);
        int m_from = move_from(m);
        int m_to = move_to(m);

        // 1. Evacuate piece directly threatened at t_to
        if (m_from == t_to && m_to != t_to && (t_cap != NO_PIECE || b.piece_on[t_to] != NO_PIECE)) {
            if (out_bonus) *out_bonus = 1200;
            return true;
        }
        // 2. Interpose along slider threat ray t_from -> t_to
        if ((t_pt == BISHOP || t_pt == ROOK || t_pt == QUEEN) && (BETWEEN_BB[t_from][t_to] & bit(m_to))) {
            if (out_bonus) *out_bonus = 950;
            return true;
        }
        // 3. Defend a direct capture/check target square t_to with pawn or minor
        int ksq = b.bb[b.side][KING] ? lsb(b.bb[b.side][KING]) : SQ_NONE;
        bool king_zone_threat = (ksq != SQ_NONE) && ((KING_ZONE_MASKS[ksq] & bit(t_to)) != 0);
        if (t_cap != NO_PIECE || king_zone_threat) {
            int m_pt = ::move_piece(m);
            U64 tb = bit(t_to);
            bool guards = (m_pt == PAWN) ? ((PAWN_ATTACKS[b.side][m_to] & tb) != 0)
                        : (m_pt == KNIGHT) ? ((KNIGHT_ATTACKS[m_to] & tb) != 0)
                        : (m_pt == KING) ? ((KING_ATTACKS[m_to] & tb) != 0)
                        : false;
            if (guards) {
                if (out_bonus) *out_bonus = 850;
                return true;
            }
        }
        return false;
    }

    inline void score_captures_mvv(MoveList& list, Move threat_m = MOVE_NONE) const {
        int threat_from = (USE_PROPHYLAXIS && threat_m != MOVE_NONE) ? move_from(threat_m) : SQ_NONE;
        for (int i = 0; i < list.count; ++i) {
            Move m = list.moves[i];
            int cap = move_captured(m);
            int pt = ::move_piece(m);
            int mvv = (cap != NO_PIECE ? SEE_VAL[cap] * 12 : 0) - SEE_VAL[pt];
            int ch = (cap != NO_PIECE) ? cap_history[pt][move_to(m)][cap] / 2 : 0;
            int thr_bonus = (threat_from != SQ_NONE && move_to(m) == threat_from) ? 1600 : 0;
            list.scores[i] = mvv + (move_promo(m) == QUEEN ? 11000 : 0) + ch + thr_bonus;
        }
    }

    static inline Move pick_next_move(MoveList& list, int start_idx) {
        int best_i = start_idx;
        int best_s = list.scores[start_idx];
        for (int i = start_idx + 1; i < list.count; ++i) {
            if (list.scores[i] > best_s) {
                best_s = list.scores[i];
                best_i = i;
            }
        }
        std::swap(list.moves[start_idx], list.moves[best_i]);
        std::swap(list.scores[start_idx], list.scores[best_i]);
        return list.moves[start_idx];
    }

    struct StagedMovePicker {
        enum Stage : int {
            STAGE_TT = 0,
            STAGE_CAPTURES_INIT,
            STAGE_GOOD_CAPTURES,
            STAGE_QS_CHECKS_INIT,
            STAGE_QS_CHECKS,
            STAGE_KILLER_0,
            STAGE_KILLER_1,
            STAGE_COUNTERMOVE,
            STAGE_QUIETS_INIT,
            STAGE_QUIETS,
            STAGE_BAD_CAPTURES,
            STAGE_DONE
        };

        Stage stage = STAGE_TT;
        bool tactical_only = false;
        bool allow_qs_checks = false;
        int ply = 0;
        Move tt_move = MOVE_NONE;
        Move killer0 = MOVE_NONE;
        Move killer1 = MOVE_NONE;
        Move cm = MOVE_NONE;
        Move threat_move = MOVE_NONE;
        bool skip_k1 = false;
        bool skip_cm = false;

        MoveList cap_list;
        int cap_idx = 0;
        MoveList quiet_list;
        int quiet_raw_hist[256]{};
        uint8_t quiet_thr_flag[256]{};
        int quiet_idx = 0;
        int quiet_sort_end = 0;
        bool quiet_sorted = false;
        Move bad_caps[64];
        int bad_see[64];
        int bad_count = 0;
        int bad_idx = 0;

        Board::ThreatMasks threats;
        ContHistCache ch_cache;
        bool ch_ready = false;

        void init(const SearchWorker& w, int p, Move tt_m, Move prev_m, bool qs_tactical_only, bool qs_checks = false) {
            stage = STAGE_TT;
            tactical_only = qs_tactical_only;
            allow_qs_checks = qs_checks;
            ply = p;
            tt_move = tt_m;
            killer0 = qs_tactical_only ? MOVE_NONE : w.killers[p][0];
            killer1 = qs_tactical_only ? MOVE_NONE : w.killers[p][1];
            cm = (!qs_tactical_only && prev_m != MOVE_NONE)
                 ? w.countermove[move_from(prev_m)][move_to(prev_m)]
                 : MOVE_NONE;
            threat_move = (!qs_tactical_only && USE_PROPHYLAXIS) ? w.ss[p].threat_move : MOVE_NONE;
            skip_k1 = false;
            skip_cm = false;
            cap_idx = 0;
            quiet_idx = 0;
            quiet_sort_end = 0;
            quiet_sorted = false;
            bad_count = 0;
            bad_idx = 0;
            cap_list.count = 0;
            quiet_list.count = 0;
            threats.computed = false;
            ch_ready = false;
        }

        inline void ensure_ch_cache(const SearchWorker& w) {
            if (!ch_ready) {
                ch_cache = w.make_conthist_cache(ply);
                ch_ready = true;
            }
        }

        inline void ensure_threats(const Board& b) {
            if (!threats.computed) {
                b.compute_threat_masks(b.side, threats);
            }
        }

        inline void sort_good_quiets() {
            const int start = quiet_idx;
            int p_end = start;
            for (int i = start; i < quiet_list.count; ++i) {
                if (quiet_list.scores[i] >= -4500) {
                    Move mv = quiet_list.moves[i];
                    int sc = quiet_list.scores[i];
                    int rh = quiet_raw_hist[i];
                    uint8_t tf = quiet_thr_flag[i];
                    if (i != p_end) {
                        quiet_list.moves[i] = quiet_list.moves[p_end];
                        quiet_list.scores[i] = quiet_list.scores[p_end];
                        quiet_raw_hist[i] = quiet_raw_hist[p_end];
                        quiet_thr_flag[i] = quiet_thr_flag[p_end];
                    }
                    int j = p_end;
                    while (j > start && quiet_list.scores[j - 1] < sc) {
                        quiet_list.moves[j] = quiet_list.moves[j - 1];
                        quiet_list.scores[j] = quiet_list.scores[j - 1];
                        quiet_raw_hist[j] = quiet_raw_hist[j - 1];
                        quiet_thr_flag[j] = quiet_thr_flag[j - 1];
                        --j;
                    }
                    quiet_list.moves[j] = mv;
                    quiet_list.scores[j] = sc;
                    quiet_raw_hist[j] = rh;
                    quiet_thr_flag[j] = tf;
                    ++p_end;
                }
            }
            quiet_sort_end = p_end;
            quiet_sorted = true;
        }

        inline int pick_next_quiet_idx() {
            if (quiet_idx == 3 && !quiet_sorted && quiet_list.count - quiet_idx > 6) {
                sort_good_quiets();
            }
            if (!quiet_sorted || quiet_idx >= quiet_sort_end) {
                int best_i = quiet_idx;
                int best_s = quiet_list.scores[quiet_idx];
                for (int i = quiet_idx + 1; i < quiet_list.count; ++i) {
                    if (quiet_list.scores[i] > best_s) {
                        best_s = quiet_list.scores[i];
                        best_i = i;
                    }
                }
                if (best_i != quiet_idx) {
                    std::swap(quiet_list.moves[quiet_idx], quiet_list.moves[best_i]);
                    std::swap(quiet_list.scores[quiet_idx], quiet_list.scores[best_i]);
                    std::swap(quiet_raw_hist[quiet_idx], quiet_raw_hist[best_i]);
                    std::swap(quiet_thr_flag[quiet_idx], quiet_thr_flag[best_i]);
                }
            }
            return quiet_idx++;
        }

        inline Move next(const Board& b, const SearchWorker& w, bool& is_bad_capture,
                         int* out_bad_see = nullptr, int* out_qhist = nullptr,
                         bool* out_from_thr = nullptr, bool* out_has_qhist = nullptr) {
            is_bad_capture = false;
            if (out_bad_see) *out_bad_see = 0;
            if (out_has_qhist) *out_has_qhist = false;
            while (true) {
                switch (stage) {
                    case STAGE_TT: {
                        stage = STAGE_CAPTURES_INIT;
                        if (tt_move != MOVE_NONE) {
                            bool ok = !tactical_only || (move_is_capture(tt_move) || move_promo(tt_move) == QUEEN ||
                                (allow_qs_checks && b.gives_check(tt_move) && see(b, tt_move) >= 0));
                            if (ok && b.is_pseudo_legal(tt_move)) {
                                return tt_move;
                            }
                        }
                        break;
                    }
                    case STAGE_CAPTURES_INIT: {
                        generate_pseudo_moves<GEN_CAPTURES>(b, cap_list);
                        w.score_captures_mvv(cap_list, threat_move);
                        if (!tactical_only && ply == 0 && w.root_depth >= 2 && w.prev_max_root_nodes > 0) {
                            for (int i = 0; i < cap_list.count; ++i) {
                                Move m = cap_list.moves[i];
                                cap_list.scores[i] += static_cast<int>(
                                    (w.prev_root_move_nodes[move_from(m)][move_to(m)] * 1200ULL) / w.prev_max_root_nodes);
                            }
                        }
                        cap_idx = 0;
                        stage = STAGE_GOOD_CAPTURES;
                        break;
                    }
                    case STAGE_GOOD_CAPTURES: {
                        while (cap_idx < cap_list.count) {
                            Move m = pick_next_move(cap_list, cap_idx);
                            cap_idx++;
                            if (m == tt_move) continue;
                            int cap = move_captured(m);
                            int pt = ::move_piece(m);
                            if (move_promo(m) == NO_PIECE && cap != NO_PIECE &&
                                SEE_VAL[cap] - SEE_VAL[pt] >= 150) {
                                return m;
                            }
                            int sc = see(b, m);
                            if (sc >= 0) {
                                return m;
                            }
                            if (!tactical_only && bad_count < 64) {
                                bad_caps[bad_count] = m;
                                bad_see[bad_count] = sc;
                                bad_count++;
                            }
                        }
                        if (tactical_only) {
                            stage = allow_qs_checks ? STAGE_QS_CHECKS_INIT : STAGE_DONE;
                        } else {
                            stage = STAGE_KILLER_0;
                        }
                        break;
                    }
                    case STAGE_QS_CHECKS_INIT: {
                        ensure_ch_cache(w);
                        MoveList all_quiets;
                        generate_pseudo_moves<GEN_QUIETS>(b, all_quiets);
                        quiet_list.count = 0;
                        for (int i = 0; i < all_quiets.count; ++i) {
                            Move m = all_quiets.moves[i];
                            if (m == tt_move) continue;
                            if (b.gives_check(m) && see(b, m) >= 0) {
                                int idx = quiet_list.count;
                                quiet_list.moves[idx] = m;
                                quiet_list.scores[idx] = w.get_quiet_history_cached(ply, m, ch_cache);
                                quiet_list.count++;
                            }
                        }
                        quiet_idx = 0;
                        stage = STAGE_QS_CHECKS;
                        break;
                    }
                    case STAGE_QS_CHECKS: {
                        if (quiet_idx < quiet_list.count) {
                            Move m = pick_next_move(quiet_list, quiet_idx);
                            quiet_idx++;
                            return m;
                        }
                        stage = STAGE_DONE;
                        return MOVE_NONE;
                    }
                    case STAGE_KILLER_0: {
                        stage = STAGE_KILLER_1;
                        if (killer0 != MOVE_NONE && killer0 != tt_move &&
                            !move_is_tactical(killer0) && b.is_pseudo_legal(killer0)) {
                            return killer0;
                        }
                        break;
                    }
                    case STAGE_KILLER_1: {
                        stage = STAGE_COUNTERMOVE;
                        if (killer1 != MOVE_NONE && killer1 != tt_move && killer1 != killer0 &&
                            !move_is_tactical(killer1) && b.is_pseudo_legal(killer1)) {
                            ensure_ch_cache(w);
                            if (w.get_quiet_history_cached(ply, killer1, ch_cache, false) < -3000) {
                                skip_k1 = true;
                            } else {
                                return killer1;
                            }
                        }
                        break;
                    }
                    case STAGE_COUNTERMOVE: {
                        stage = STAGE_QUIETS_INIT;
                        if (cm != MOVE_NONE && cm != tt_move && cm != killer0 && cm != killer1 &&
                            !move_is_tactical(cm) && b.is_pseudo_legal(cm)) {
                            ensure_ch_cache(w);
                            if (w.get_quiet_history_cached(ply, cm, ch_cache, false) < -3000) {
                                skip_cm = true;
                            } else {
                                return cm;
                            }
                        }
                        break;
                    }
                    case STAGE_QUIETS_INIT: {
                        ensure_ch_cache(w);
                        generate_pseudo_moves<GEN_QUIETS>(b, quiet_list);
                        ensure_threats(b);
                        int t_to = SQ_NONE;
                        U64 ray_block = 0, p_att_to = 0;
                        bool urgent_threat = false;
                        if (threat_move != MOVE_NONE) {
                            int t_from = move_from(threat_move);
                            t_to = move_to(threat_move);
                            int t_pt = ::move_piece(threat_move);
                            if (t_pt == BISHOP || t_pt == ROOK || t_pt == QUEEN) ray_block = BETWEEN_BB[t_from][t_to];
                            p_att_to = PAWN_ATTACKS[b.side ^ 1][t_to];
                            int ksq = b.bb[b.side][KING] ? lsb(b.bb[b.side][KING]) : SQ_NONE;
                            urgent_threat = (move_captured(threat_move) != NO_PIECE) ||
                                            (ksq != SQ_NONE && (KING_ZONE_MASKS[ksq] & bit(t_to)));
                        }
                        for (int i = 0; i < quiet_list.count; ++i) {
                            Move m = quiet_list.moves[i];
                            if (move_is_tactical(m)) {
                                quiet_raw_hist[i] = 0;
                                quiet_thr_flag[i] = 0;
                                quiet_list.scores[i] = -50000 + see(b, m);
                                continue;
                            }
                            int from = move_from(m);
                            int pt = ::move_piece(m);
                            int to = move_to(m);
                            bool from_thr = (threats.threatened_by_lesser & bit(from)) != 0;
                            int s = w.get_quiet_history_cached(ply, m, ch_cache, from_thr);
                            quiet_raw_hist[i] = s;
                            quiet_thr_flag[i] = from_thr ? 1 : 0;
                            if (ply == 0 && w.root_depth >= 2 && w.prev_max_root_nodes > 0) {
                                s += static_cast<int>((w.prev_root_move_nodes[from][to] * 3500ULL) / w.prev_max_root_nodes);
                            }
                            if (pt == PAWN) {
                                int rel_r = (b.side == WHITE) ? rank_of(to) : (7 - rank_of(to));
                                if (rel_r >= 5 && !(PASSED_MASKS[b.side][to] & b.bb[b.side ^ 1][PAWN])) {
                                    s += (rel_r == 6) ? 4500 : 1800;
                                } else if (b.halfmove_clock >= 45 && !(threats.enemy_pawn_att & bit(to))) {
                                    s += 900;
                                }
                            } else if (pt != KING) {
                                if (from_thr && !(threats.lesser_att[pt] & bit(to))) {
                                    s += 2500;
                                }
                                if (threats.enemy_pawn_att & bit(to)) {
                                    s -= 2000;
                                }
                            }
                            if (t_to != SQ_NONE && (!(threats.enemy_pawn_att & bit(to)) || pt == PAWN)) {
                                U64 tb = bit(to);
                                if (from == t_to) s += 1200;
                                else if (ray_block & tb) s += 950;
                                else if (urgent_threat) {
                                    bool def = (pt == PAWN) ? ((p_att_to & tb) != 0)
                                             : (pt == KNIGHT) ? ((KNIGHT_ATTACKS[t_to] & tb) != 0)
                                             : (pt == KING) ? ((KING_ATTACKS[t_to] & tb) != 0)
                                             : false;
                                    if (def) s += 850;
                                }
                            }
                            quiet_list.scores[i] = s;
                        }
                        quiet_idx = 0;
                        quiet_sort_end = 0;
                        quiet_sorted = false;
                        stage = STAGE_QUIETS;
                        break;
                    }
                    case STAGE_QUIETS: {
                        while (quiet_idx < quiet_list.count) {
                            int cur_i = pick_next_quiet_idx();
                            Move m = quiet_list.moves[cur_i];
                            if (m == tt_move || m == killer0 ||
                                (m == killer1 && !skip_k1) || (m == cm && !skip_cm)) continue;
                            if (out_qhist) *out_qhist = quiet_raw_hist[cur_i];
                            if (out_from_thr) *out_from_thr = (quiet_thr_flag[cur_i] != 0);
                            if (out_has_qhist) *out_has_qhist = true;
                            return m;
                        }
                        stage = STAGE_BAD_CAPTURES;
                        break;
                    }
                    case STAGE_BAD_CAPTURES: {
                        if (bad_idx < bad_count) {
                            is_bad_capture = true;
                            if (out_bad_see) *out_bad_see = bad_see[bad_idx];
                            return bad_caps[bad_idx++];
                        }
                        stage = STAGE_DONE;
                        return MOVE_NONE;
                    }
                    case STAGE_DONE:
                        return MOVE_NONE;
                }
            }
        }
    };

    // Slim QS Tactical MovePicker (no quiet_list, no bad_caps/bad_see, no ThreatMasks, lazy ContHistCache)
    struct QsTacticalPicker {
        enum Stage : int {
            QS_TT = 0,
            QS_CAPS_INIT,
            QS_GOOD_CAPS,
            QS_CHECKS_INIT,
            QS_CHECKS,
            QS_DONE
        };

        Stage stage = QS_TT;
        bool allow_qs_checks = false;
        int ply = 0;
        Move tt_move = MOVE_NONE;
        MoveList cap_list;
        int cap_idx = 0;
        Move chk_moves[64];
        int chk_scores[64];
        int chk_count = 0;
        int chk_idx = 0;

        inline void init(int p, Move tt_m, bool qs_checks) {
            stage = QS_TT;
            allow_qs_checks = qs_checks;
            ply = p;
            tt_move = tt_m;
            cap_idx = 0;
            cap_list.count = 0;
            chk_count = 0;
            chk_idx = 0;
        }

        inline Move next(const Board& b, const SearchWorker& w) {
            while (true) {
                switch (stage) {
                    case QS_TT: {
                        stage = QS_CAPS_INIT;
                        if (tt_move != MOVE_NONE) {
                            bool ok = move_is_capture(tt_move) || move_promo(tt_move) == QUEEN ||
                                      (allow_qs_checks && b.gives_check(tt_move) && see(b, tt_move) >= 0);
                            if (ok && b.is_pseudo_legal(tt_move)) {
                                return tt_move;
                            }
                        }
                        break;
                    }
                    case QS_CAPS_INIT: {
                        generate_pseudo_moves<GEN_CAPTURES>(b, cap_list);
                        w.score_captures_mvv(cap_list, MOVE_NONE);
                        cap_idx = 0;
                        stage = QS_GOOD_CAPS;
                        break;
                    }
                    case QS_GOOD_CAPS: {
                        while (cap_idx < cap_list.count) {
                            Move m = pick_next_move(cap_list, cap_idx);
                            cap_idx++;
                            if (m == tt_move) continue;
                            int cap = move_captured(m);
                            int pt = ::move_piece(m);
                            if (move_promo(m) == NO_PIECE && cap != NO_PIECE &&
                                SEE_VAL[cap] - SEE_VAL[pt] >= 150) {
                                return m;
                            }
                            if (see(b, m) >= 0) {
                                return m;
                            }
                        }
                        stage = allow_qs_checks ? QS_CHECKS_INIT : QS_DONE;
                        break;
                    }
                    case QS_CHECKS_INIT: {
                        MoveList all_quiets;
                        generate_pseudo_moves<GEN_QUIETS>(b, all_quiets);
                        ContHistCache ch = w.make_conthist_cache(ply);
                        chk_count = 0;
                        for (int i = 0; i < all_quiets.count && chk_count < 64; ++i) {
                            Move m = all_quiets.moves[i];
                            if (m == tt_move) continue;
                            if (b.gives_check(m) && see(b, m) >= 0) {
                                chk_moves[chk_count] = m;
                                chk_scores[chk_count] = w.get_quiet_history_cached(ply, m, ch);
                                chk_count++;
                            }
                        }
                        chk_idx = 0;
                        stage = QS_CHECKS;
                        break;
                    }
                    case QS_CHECKS: {
                        if (chk_idx < chk_count) {
                            int best_i = chk_idx;
                            int best_s = chk_scores[chk_idx];
                            for (int i = chk_idx + 1; i < chk_count; ++i) {
                                if (chk_scores[i] > best_s) {
                                    best_s = chk_scores[i];
                                    best_i = i;
                                }
                            }
                            std::swap(chk_moves[chk_idx], chk_moves[best_i]);
                            std::swap(chk_scores[chk_idx], chk_scores[best_i]);
                            return chk_moves[chk_idx++];
                        }
                        stage = QS_DONE;
                        return MOVE_NONE;
                    }
                    case QS_DONE:
                        return MOVE_NONE;
                }
            }
        }
    };

    int quiescence(int ply, int alpha, int beta, bool qs_checks = false) {
        check_stop();
        if (STOP_SEARCH.load(std::memory_order_relaxed)) return 0;

        if (board.is_repetition(root_game_ply) || board.is_insufficient_material())
            return draw_value();

        bump_nodes();
        if (ply > seldepth) seldepth = ply;

        bool in_chk = board.in_check(board.side);
        if (board.halfmove_clock >= 100) {
            if (!in_chk) return draw_value();
            if (!has_any_legal_move(board)) return -MATE_SCORE + ply;
            return draw_value();
        }

        if (ply >= MAX_PLY - 1) return adjust_eval_with_corr_and_contempt(raw_evaluate(ply), ply);

        alpha = std::max(alpha, -MATE_SCORE + ply);
        beta = std::min(beta, MATE_SCORE - ply - 1);
        if (alpha >= beta) return alpha;

        bool is_pv = (beta - alpha > 1);
        bool allow_qs_checks = (!in_chk && qs_checks);
        int qs_depth = in_chk ? 0 : (allow_qs_checks ? -1 : -2);

        uint16_t tt_m16 = 0;
        int tt_score = 0;
        int tt_eval = -INF_SCORE;
        int tt_depth = -2;
        TTFlag tt_flag = TT_NONE;
        bool tt_pv = false;
        bool tt_hit = TT.probe(board.zobrist_key, tt_m16, tt_score, tt_eval, tt_depth, tt_flag, tt_pv);

        if (tt_hit && !is_pv && tt_depth >= qs_depth) {
            int adj = score_from_tt(tt_score, ply);
            if (tt_flag == TT_EXACT) return adj;
            if (tt_flag == TT_LOWER && adj >= beta) return adj;
            if (tt_flag == TT_UPPER && adj <= alpha) return adj;
        }

        Move tt_move = tt_hit ? board.to_full_move(tt_m16) : MOVE_NONE;
        int best_score = -INF_SCORE;
        int raw_eval = -INF_SCORE;
        int orig_alpha = alpha;

        if (!in_chk) {
            if (tt_hit && tt_eval > -MATE_BOUND && tt_eval < MATE_BOUND) {
                raw_eval = tt_eval;
            } else {
                raw_eval = raw_evaluate(ply);
            }
            int stand_pat = adjust_eval_with_corr_and_contempt(raw_eval, ply);
            best_score = stand_pat;
            if (best_score >= beta) {
                TT.store(board.zobrist_key, 0, score_to_tt(best_score, ply), raw_eval, qs_depth, TT_LOWER, tt_pv);
                return best_score;
            }
            if (best_score > alpha) alpha = best_score;
            if (!allow_qs_checks) {
                U64 promo_pawns = board.bb[board.side][PAWN] & (board.side == WHITE ? 0x00FF000000000000ULL : 0x000000000000FF00ULL);
                int delta_margin = promo_pawns ? 1500 : 1200;
                if (stand_pat + delta_margin < alpha) return stand_pat;
            }
        }

        bool run_qs_checks = allow_qs_checks && (best_score <= -MATE_BOUND || best_score + 200 >= alpha);

        int legal = 0;
        Move best_move = MOVE_NONE;
        Move qs_caps[16];
        int qs_caps_cnt = 0;
        int promo_rank = (board.side == WHITE) ? 7 : 0;
        static constexpr int QS_DELTA_VAL[7] = { 240, 540, 560, 760, 1150, 20000, 0 };

        auto search_qs_move = [&](Move m) -> bool {
            if (!in_chk) {
                if (m == tt_move && !board.gives_check(m) && see(board, m) < 0) return false;
                if (!move_is_tactical(m)) {
                    if (best_score > -MATE_BOUND && best_score + 200 < alpha) return false;
                } else if (rank_of(move_to(m)) != promo_rank && move_promo(m) == NO_PIECE) {
                    int cap = move_captured(m);
                    int gain = (cap != NO_PIECE ? QS_DELTA_VAL[cap] : 0) + 240;
                    if (best_score + gain < alpha) return false;
                }
            }

            UndoInfo u;
            PatioChessNNUE::DirtyUpdate& child_dirty = acc_stack[ply + 1].dirty;
            if (!board.make_move(m, u, &child_dirty, !in_chk)) return false;
            TT.prefetch(board.zobrist_key);
            legal++;
            acc_stack[ply + 1].computed[0] = acc_stack[ply + 1].computed[1] = false;

            int score = -quiescence(ply + 1, -beta, -alpha, false);
            board.make_move_commit_undo(m, u);

            if (STOP_SEARCH.load(std::memory_order_relaxed)) return true;
            if (move_is_capture(m) && qs_caps_cnt < 16) {
                qs_caps[qs_caps_cnt++] = m;
            }
            if (score > best_score) {
                best_score = score;
                best_move = m;
                if (score > alpha) {
                    alpha = score;
                    if (alpha >= beta) {
                        if (move_is_capture(m)) {
                            int& ch = cap_history[::move_piece(m)][move_to(m)][move_captured(m)];
                            ch += 320 - (ch * 320) / 16384;
                            for (int q = 0; q < qs_caps_cnt - 1; ++q) {
                                Move cm = qs_caps[q];
                                int& fch = cap_history[::move_piece(cm)][move_to(cm)][move_captured(cm)];
                                fch += -160 - (fch * 160) / 16384;
                            }
                        }
                        return true;
                    }
                }
            }
            return false;
        };

        if (!in_chk) {
            QsTacticalPicker qpicker;
            qpicker.init(ply, tt_move, run_qs_checks);
            while (true) {
                Move m = qpicker.next(board, *this);
                if (m == MOVE_NONE) break;
                if (search_qs_move(m)) {
                    if (STOP_SEARCH.load(std::memory_order_relaxed)) return 0;
                    break;
                }
            }
        } else {
            StagedMovePicker picker;
            picker.init(*this, ply, tt_move, MOVE_NONE, false, false);
            while (true) {
                bool is_bad_cap = false;
                Move m = picker.next(board, *this, is_bad_cap);
                if (m == MOVE_NONE) break;
                if (search_qs_move(m)) {
                    if (STOP_SEARCH.load(std::memory_order_relaxed)) return 0;
                    break;
                }
            }
        }

        if (in_chk && legal == 0) return -MATE_SCORE + ply;

        TTFlag store_flag = (best_score >= beta) ? TT_LOWER : (best_score > orig_alpha ? TT_EXACT : TT_UPPER);
        if (raw_eval == -INF_SCORE && !in_chk) raw_eval = raw_evaluate(ply);
        TT.store(board.zobrist_key, pack_move16(best_move), score_to_tt(best_score, ply),
                 in_chk ? -INF_SCORE : raw_eval, qs_depth, store_flag, tt_pv);
        return best_score;
    }

    int pvs(int depth, int ply, int alpha, int beta, Move prev_move, bool allow_null, bool cut_node) {
        pv_len[ply] = 0;
        if (depth <= 0) {
            return quiescence(ply, alpha, beta, true);
        }

        check_stop();
        if (STOP_SEARCH.load(std::memory_order_relaxed)) return 0;

        bool is_root = (ply == 0);
        bool is_pv = (beta - alpha > 1);
        int orig_alpha = alpha;

        if (!is_root) {
            if (board.is_repetition(root_game_ply) || board.is_insufficient_material())
                return draw_value();
        }

        bool in_chk = board.in_check(board.side);
        if (!is_root) {
            if (board.halfmove_clock >= 100) {
                if (!in_chk) return draw_value();
                if (!has_any_legal_move(board)) return -MATE_SCORE + ply;
                return draw_value();
            }
            if (ply >= MAX_PLY - 1)
                return adjust_eval_with_corr_and_contempt(raw_evaluate(ply), ply);

            alpha = std::max(alpha, -MATE_SCORE + ply);
            beta = std::min(beta, MATE_SCORE - ply - 1);
            if (alpha >= beta) return alpha;
        }

        Move excluded = ss[ply].excluded_move;
        uint16_t tt_m16 = 0;
        int tt_score = 0;
        int tt_eval = -INF_SCORE;
        int tt_depth = -2;
        TTFlag tt_flag = TT_NONE;
        bool tt_pv_flag = is_pv;
        bool tt_hit = false;

        if (excluded == MOVE_NONE) {
            tt_hit = TT.probe(board.zobrist_key, tt_m16, tt_score, tt_eval, tt_depth, tt_flag, tt_pv_flag);
            tt_pv_flag = tt_pv_flag || is_pv;
            ss[ply].tt_pv = tt_pv_flag;

            if (tt_hit && !is_root && !is_pv && tt_depth >= depth) {
                int adj = score_from_tt(tt_score, ply);
                if (tt_flag == TT_EXACT) return adj;
                if (tt_flag == TT_LOWER && adj >= beta) return adj;
                if (tt_flag == TT_UPPER && adj <= alpha) return adj;
            }
        }

        bump_nodes();
        if (ply > seldepth) seldepth = ply;

        Move tt_move = (excluded == MOVE_NONE && tt_hit) ? board.to_full_move(tt_m16) : MOVE_NONE;
        if (is_root && excluded_root_count > 0 && move_in_list(excluded_root_moves, excluded_root_count, tt_move)) {
            tt_move = MOVE_NONE;
        }
        bool tt_capture = (tt_move != MOVE_NONE && move_is_capture(tt_move));

        int raw_eval = -INF_SCORE;
        int obj_static_eval = -INF_SCORE;
        int static_eval = -INF_SCORE;
        int eval = -INF_SCORE;
        int static_fscale = 1024;
        if (!in_chk) {
            raw_eval = (tt_hit && tt_eval > -MATE_BOUND && tt_eval < MATE_BOUND)
                       ? tt_eval
                       : raw_evaluate(ply);
            static_eval = adjust_eval_with_corr_and_contempt(raw_eval, ply, &obj_static_eval, &static_fscale);
            eval = static_eval;
            if (tt_hit && std::abs(tt_score) < MATE_BOUND) {
                int adj_tt = score_from_tt(tt_score, ply);
                if (tt_flag == TT_EXACT ||
                    (tt_flag == TT_LOWER && adj_tt > eval) ||
                    (tt_flag == TT_UPPER && adj_tt < eval)) {
                    eval = adj_tt;
                }
            }
        }
        ss[ply].static_eval = static_eval;

        // Hindsight LMR Extension / Reduction: correct prior over- or under-reduction
        if (!is_root && !in_chk && ply >= 1 && excluded == MOVE_NONE && depth >= 2 &&
            ss[ply - 1].static_eval > -MATE_BOUND && static_eval > -MATE_BOUND) {
            int eval_diff = static_eval + ss[ply - 1].static_eval;
            if (ss[ply - 1].reduction >= 3 && eval_diff <= -1) {
                depth++;
            } else if (ss[ply - 1].reduction >= 1 && eval_diff > 170) {
                depth--;
            }
        }

        bool improving = false;
        if (!in_chk) {
            if (ply >= 2 && ss[ply - 2].static_eval > -MATE_BOUND)
                improving = static_eval > ss[ply - 2].static_eval;
            else if (ply >= 4 && ss[ply - 4].static_eval > -MATE_BOUND)
                improving = static_eval > ss[ply - 4].static_eval;
            else if (ply >= 2)
                improving = ss[ply - 2].improving;
        } else if (ply >= 2) {
            improving = ss[ply - 2].improving;
        }
        ss[ply].improving = improving;

        // Reverse Futility Pruning (RFP)
        if (!is_pv && !in_chk && excluded == MOVE_NONE && depth <= 9 && std::abs(beta) < MATE_BOUND) {
            int margin = std::max(30, 72 * depth - 62 * (improving ? 1 : 0) - 15 * (cut_node ? 1 : 0) + (tt_hit ? 0 : 10));
            if (eval - margin >= beta) {
                return (eval + beta) / 2;
            }
        }

        // Razoring
        if (!is_pv && !in_chk && excluded == MOVE_NONE && depth <= 3 &&
            eval + 195 * depth + 55 * (improving ? 1 : 0) <= alpha) {
            int q = quiescence(ply, alpha, beta, false);
            if (q <= alpha) return q;
        }

        if (excluded == MOVE_NONE) {
            ss[ply].threat_move = MOVE_NONE;
        }

        // Endgame-Safe Null Move Pruning + Lazy Accumulator + Threat Extraction
        if (allow_null && !is_pv && !in_chk && excluded == MOVE_NONE && depth >= 3 &&
            eval >= beta && board.non_pawn_material[board.side] > 0 &&
            !(tt_hit && tt_depth >= depth - 3 && tt_flag == TT_UPPER && score_from_tt(tt_score, ply) < beta)) {
            UndoInfo u;
            board.make_null_move(u);
            TT.prefetch(board.zobrist_key);
            acc_stack[ply + 1].computed[0] = false;
            acc_stack[ply + 1].computed[1] = false;
            acc_stack[ply + 1].dirty.reset();

            ss[ply].move = MOVE_NONE;
            ss[ply].moved_piece = 12;
            ss[ply].moved_to = 0;
            ss[ply + 1].excluded_move = MOVE_NONE;
            ss[ply + 1].double_extensions = ss[ply].double_extensions;
            ss[ply + 1].reduction = 0;

            int R = 3 + depth / 4 + std::min(3, std::max(0, eval - beta) / 170);
            int null_score = -pvs(depth - 1 - R, ply + 1, -beta, -beta + 1, MOVE_NONE, false, !cut_node);

            Move ref_threat = MOVE_NONE;
            if (USE_PROPHYLAXIS && null_score < beta && !STOP_SEARCH.load(std::memory_order_relaxed)) {
                if (pv_len[ply + 1] > 0 && pv_table[ply + 1][0] != MOVE_NONE) {
                    ref_threat = pv_table[ply + 1][0];
                } else {
                    uint16_t tm16 = 0; int ts = 0, te = 0, td = 0; TTFlag tf = TT_NONE; bool tpv = false;
                    if (TT.probe(board.zobrist_key, tm16, ts, te, td, tf, tpv) && tm16 != 0) {
                        ref_threat = board.to_full_move(tm16);
                    }
                }
            }

            board.unmake_null_move(u);
            if (STOP_SEARCH.load(std::memory_order_relaxed)) return 0;
            if (ref_threat != MOVE_NONE) {
                ss[ply].threat_move = ref_threat;
            }

            if (null_score >= beta) {
                if (null_score >= MATE_BOUND) null_score = beta;
                bool zug_risk = (board.non_pawn_material[board.side] <= 550 && popcount(board.occ[board.side]) <= 5);
                bool need_verif = (depth >= 12) || (depth >= 6 && zug_risk);
                if (!need_verif && std::abs(beta) < MATE_BOUND) return null_score;

                int verif = pvs(depth - 1 - R, ply, beta - 1, beta, prev_move, false, false);
                if (STOP_SEARCH.load(std::memory_order_relaxed)) return 0;
                if (verif >= beta) return null_score;
            } else if (null_score >= beta - 57 && std::abs(beta) < MATE_BOUND) {
                depth--;
            }
        }

        // ProbCut with TT Upper/Exact Gate + Zero-Cost Tactical TT Fast-Path
        if (!is_pv && !in_chk && excluded == MOVE_NONE && depth >= 5 && std::abs(beta) < MATE_BOUND) {
            int pb_beta = beta + 175 - 45 * (improving ? 1 : 0) - 15 * (cut_node ? 1 : 0);
            bool tt_blocks_probcut = tt_hit && tt_depth >= depth - 3 &&
                                     (tt_flag == TT_UPPER || tt_flag == TT_EXACT) &&
                                     score_from_tt(tt_score, ply) < pb_beta;
            if (pb_beta < MATE_BOUND && !tt_blocks_probcut) {
                int pb_depth = depth - 4;
                auto try_pb_move = [&](Move m, bool& aborted) -> int {
                    aborted = false;
                    if (m == excluded || see(board, m) < pb_beta - eval) return -INF_SCORE;
                    UndoInfo u;
                    PatioChessNNUE::DirtyUpdate& child_dirty = acc_stack[ply + 1].dirty;
                    if (!board.make_move(m, u, &child_dirty, true)) return -INF_SCORE;
                    TT.prefetch(board.zobrist_key);
                    acc_stack[ply + 1].computed[0] = acc_stack[ply + 1].computed[1] = false;
                    ss[ply].move = m;
                    ss[ply].moved_piece = (board.side ^ 1) * 6 + ::move_piece(m);
                    ss[ply].moved_to = move_to(m);
                    ss[ply + 1].excluded_move = MOVE_NONE;
                    ss[ply + 1].double_extensions = ss[ply].double_extensions;

                    int pb_score = -quiescence(ply + 1, -pb_beta, -pb_beta + 1, false);
                    if (pb_score >= pb_beta) {
                        pb_score = -pvs(pb_depth, ply + 1, -pb_beta, -pb_beta + 1, m, true, !cut_node);
                    }
                    board.make_move_commit_undo(m, u);
                    if (STOP_SEARCH.load(std::memory_order_relaxed)) {
                        aborted = true;
                        return 0;
                    }
                    return (pb_score >= pb_beta) ? pb_score : -INF_SCORE;
                };

                bool tested_tt_pb = false;
                if (tt_move != MOVE_NONE && tt_move != excluded &&
                    (move_is_capture(tt_move) || move_promo(tt_move) == QUEEN) &&
                    board.is_pseudo_legal(tt_move)) {
                    tested_tt_pb = true;
                    bool aborted = false;
                    int pb_score = try_pb_move(tt_move, aborted);
                    if (aborted) return 0;
                    if (pb_score >= pb_beta) {
                        TT.store(board.zobrist_key, pack_move16(tt_move), score_to_tt(pb_score, ply),
                                 raw_eval, pb_depth + 1, TT_LOWER, tt_pv_flag);
                        return pb_score;
                    }
                }

                MoveList pb_list;
                generate_pseudo_moves<GEN_CAPTURES>(board, pb_list);
                score_captures_mvv(pb_list);
                for (int i = 0; i < pb_list.count; ++i) {
                    Move m = pick_next_move(pb_list, i);
                    if (tested_tt_pb && m == tt_move) continue;
                    bool aborted = false;
                    int pb_score = try_pb_move(m, aborted);
                    if (aborted) return 0;
                    if (pb_score >= pb_beta) {
                        TT.store(board.zobrist_key, pack_move16(m), score_to_tt(pb_score, ply),
                                 raw_eval, pb_depth + 1, TT_LOWER, tt_pv_flag);
                        return pb_score;
                    }
                }
            }
        }

        // Internal Iterative Reduction (IIR)
        if (!is_root && excluded == MOVE_NONE &&
            ((depth >= 3 && tt_move == MOVE_NONE) || (cut_node && depth >= 6 && tt_depth + 4 <= depth))) {
            depth--;
        }

        if (excluded == MOVE_NONE) {
            ss[ply].cutoff_cnt = 0;
            if (ply + 1 < MAX_PLY) {
                killers[ply + 1][0] = MOVE_NONE;
                killers[ply + 1][1] = MOVE_NONE;
            }
        }

        StagedMovePicker picker;
        picker.init(*this, ply, tt_move, prev_move, false);

        const U64 node_key = board.zobrist_key;
        const bool use_abdada = USE_ABDADA && (NUM_THREADS > 1) && (depth >= 5) && (excluded == MOVE_NONE);

        if (is_root) root_legal_done = 0;

        int legal = 0;
        int best_score = -INF_SCORE;
        Move best_move = MOVE_NONE;
        Move quiets_tried[64];
        bool quiets_thr[64]{};
        int quiets_count = 0;
        Move caps_tried[32];
        int caps_count = 0;

        Move def_moves[64]{};
        bool def_bad[64]{};
        int def_bad_see[64]{};
        int def_qhist[64]{};
        bool def_from_thr[64]{};
        int def_count = 0;
        int def_idx = 0;
        bool in_deferred_pass = false;

        while (true) {
            bool is_bad_cap = false;
            int cur_bad_see = 0;
            int move_see = INF_SCORE;
            Move m = MOVE_NONE;
            int q_hist = 0;
            bool tactical = false;
            bool from_thr = false;
            int mv_gives_chk = -1;
            auto get_gives_check = [&]() -> bool {
                if (mv_gives_chk < 0) mv_gives_chk = board.gives_check(m) ? 1 : 0;
                return mv_gives_chk != 0;
            };

            if (!in_deferred_pass) {
                int cached_qhist = 0;
                bool cached_from_thr = false;
                bool has_cached_qhist = false;
                m = picker.next(board, *this, is_bad_cap, &cur_bad_see,
                                &cached_qhist, &cached_from_thr, &has_cached_qhist);
                if (m == MOVE_NONE) {
                    if (def_count > 0) {
                        if (!is_root && !is_pv && excluded == MOVE_NONE && !STOP_SEARCH.load(std::memory_order_relaxed)) {
                            uint16_t re_m16 = 0;
                            int re_score = 0, re_eval = -INF_SCORE, re_depth = -2;
                            TTFlag re_flag = TT_NONE;
                            bool re_pv = false;
                            if (TT.probe(node_key, re_m16, re_score, re_eval, re_depth, re_flag, re_pv) && re_depth >= depth) {
                                int adj = score_from_tt(re_score, ply);
                                if (re_flag == TT_EXACT ||
                                    (re_flag == TT_LOWER && adj >= beta) ||
                                    (re_flag == TT_UPPER && adj <= alpha)) {
                                    return adj;
                                }
                            }
                        }
                        in_deferred_pass = true;
                        def_idx = 0;
                        continue;
                    }
                    break;
                }
                if (m == excluded) continue;
                if (is_root) {
                    if (allowed_root_count > 0 && !move_in_list(allowed_root_moves, allowed_root_count, m)) continue;
                    if (excluded_root_count > 0 && move_in_list(excluded_root_moves, excluded_root_count, m)) continue;
                }
                if (is_bad_cap) move_see = cur_bad_see;

                tactical = move_is_tactical(m);
                if (!tactical) {
                    if (has_cached_qhist) {
                        from_thr = cached_from_thr;
                        q_hist = cached_qhist;
                    } else {
                        if (depth >= 3 && legal >= 1) picker.ensure_threats(board);
                        from_thr = picker.threats.computed && ((picker.threats.threatened_by_lesser & bit(move_from(m))) != 0);
                        picker.ensure_ch_cache(*this);
                        q_hist = get_quiet_history_cached(ply, m, picker.ch_cache, from_thr);
                    }
                } else {
                    q_hist = 0;
                }

                int m_rel_r = -1;
                bool is_adv_passed = false;
                if (!tactical && ::move_piece(m) == PAWN) {
                    int m_to = move_to(m);
                    m_rel_r = (board.side == WHITE) ? rank_of(m_to) : (7 - rank_of(m_to));
                    if (m_rel_r >= 5 && !(PASSED_MASKS[board.side][m_to] & board.bb[board.side ^ 1][PAWN])) {
                        is_adv_passed = true;
                    }
                }

                int lmr_depth = depth;
                if (!tactical && depth >= 3 && legal >= 2) {
                    int lmr_est = (LMR_TABLE[std::min(depth, MAX_PLY - 1)][std::min(legal, 63)] +
                                   (improving ? 0 : 900) - std::clamp((q_hist * 1024) / 9600, -2560, 2048)) / 1024;
                    lmr_depth = std::max(0, depth - std::clamp(lmr_est, 0, std::max(0, depth - 1)));
                }

                // lmr_depth-calibrated quiet pruning before SEE (never prune 6th/7th rank passers)
                if (!is_root && !is_pv && !in_chk && !tactical && !is_adv_passed && legal >= 1 && best_score > -MATE_BOUND) {
                    int lmp_limit = (3 + depth * depth) / (improving ? 1 : 2);
                    int fut_margin = 105 + 94 * lmr_depth + std::clamp(q_hist / 96, -150, 200);
                    bool hmc_pawn_shield = (board.halfmove_clock >= 45 && ::move_piece(m) == PAWN && q_hist >= -1500);
                    bool prune_cand = (depth <= 5 && legal + 1 >= lmp_limit) ||
                                      (lmr_depth <= 7 && eval + fut_margin <= alpha && !hmc_pawn_shield) ||
                                      (lmr_depth <= 4 && q_hist < -3400 * std::max(1, lmr_depth));
                    if (prune_cand && !get_gives_check()) {
                        continue;
                    }
                }

                // Cached bad_see & Capture-History pruning at shallow/medium depths
                if (!is_root && !in_chk && legal > 0 && best_score > -MATE_BOUND) {
                    if (tactical && depth <= 4) {
                        if (is_bad_cap && cur_bad_see < -70 * depth) continue;
                        if (!is_pv && depth <= 3 && move_is_capture(m) && m != tt_move) {
                            int cap_hist = cap_history[::move_piece(m)][move_to(m)][move_captured(m)];
                            if (cap_hist < -3000 * depth && (is_bad_cap || see(board, m) <= 0) && !get_gives_check()) continue;
                        }
                    }
                    int see_d = (!is_pv) ? lmr_depth : depth;
                    if (!tactical && see_d <= 5) {
                        move_see = see(board, m);
                        if (move_see < -24 * see_d * see_d - (see_d == 0 ? 30 : 0)) continue;
                    }
                }

                // ABDADA Shared-Work Deferral: skip moves currently searched by sibling threads
                if (use_abdada && legal >= 1 && m != tt_move && def_count < 64 &&
                    ABDADA.is_busy(node_key, pack_move16(m))) {
                    def_moves[def_count] = m;
                    def_bad[def_count] = is_bad_cap;
                    def_bad_see[def_count] = cur_bad_see;
                    def_qhist[def_count] = q_hist;
                    def_from_thr[def_count] = from_thr;
                    def_count++;
                    continue;
                }
            } else {
                if (def_idx >= def_count) break;
                m = def_moves[def_idx];
                is_bad_cap = def_bad[def_idx];
                cur_bad_see = def_bad_see[def_idx];
                if (is_bad_cap) move_see = cur_bad_see;
                q_hist = def_qhist[def_idx];
                from_thr = def_from_thr[def_idx];
                def_idx++;
                tactical = move_is_tactical(m);
            }

            // Ensure threat masks before make_move if non-tactical LMR might consult them
            bool is_prophy = false;
            if (!tactical && depth >= 3 && legal >= 1) {
                picker.ensure_threats(board);
                if (USE_PROPHYLAXIS && ss[ply].threat_move != MOVE_NONE) {
                    is_prophy = is_prophylactic_move(board, m, ss[ply].threat_move) &&
                                (!(picker.threats.enemy_pawn_att & bit(move_to(m))) || ::move_piece(m) == PAWN);
                }
            }

            // Quad/Multi-Trigger Singular Extensions + Multi-Cut + Negative Extensions
            int extension = 0;
            if (!is_root && !in_deferred_pass && excluded == MOVE_NONE && depth >= 6 && tt_hit && m == tt_move &&
                std::abs(tt_score) < MATE_BOUND &&
                (tt_flag == TT_LOWER || tt_flag == TT_EXACT) && tt_depth >= depth - 3) {
                int tt_sc = score_from_tt(tt_score, ply);
                int singular_beta = tt_sc - (3 + ((tt_pv_flag && !is_pv) ? 2 : 0)) * depth / 2;
                int singular_depth = (depth - 1) / 2;

                ss[ply].excluded_move = m;
                int sig_score = pvs(singular_depth, ply, singular_beta - 1, singular_beta, prev_move, false, cut_node);
                ss[ply].excluded_move = MOVE_NONE;

                if (STOP_SEARCH.load(std::memory_order_relaxed)) return 0;

                if (sig_score < singular_beta) {
                    extension = 1;
                    if (USE_MULTI_SINGULAR) {
                        bool dbl_nonpv = (!is_pv && sig_score < singular_beta - 25);
                        bool dbl_pv = (is_pv && sig_score < singular_beta - 85 && ss[ply].double_extensions <= 3);
                        bool dbl_tac = (!is_pv && sig_score < singular_beta - 16 &&
                                        move_is_capture(m) && get_gives_check());
                        if ((dbl_nonpv || dbl_pv || dbl_tac) && ss[ply].double_extensions <= 5) {
                            extension = 2;
                        }
                        if (depth >= 10 && sig_score < singular_beta - 135 - 4 * depth && ss[ply].double_extensions <= 2) {
                            extension = 3;
                        }
                    } else if (!is_pv && sig_score < singular_beta - 25 && ss[ply].double_extensions <= 6) {
                        extension = 2;
                    }
                } else if (singular_beta >= beta) {
                    return singular_beta; // Multi-Cut
                } else if (tt_sc >= beta) {
                    extension = -1; // Negative extension when TT move isn't singular & node already fails high
                } else if (USE_MULTI_SINGULAR && !is_pv && cut_node) {
                    extension = -1; // Cut-node negative extension when TT move isn't singular
                }
            }

            // Conditional Check Extension: extend PV or non-losing checks cleanly without deep losing check explosions
            bool bad_chk = false;
            if (extension == 0 && ply < MAX_PLY - 4 && get_gives_check()) {
                if (is_pv) {
                    extension = 1;
                } else {
                    if (move_see == INF_SCORE) move_see = see(board, m);
                    if (move_see >= 0) {
                        extension = 1;
                    } else if (!in_chk && depth >= 5 && legal >= 1 && (!tactical || !tt_pv_flag) && move_see < -100) {
                        bad_chk = true;
                    }
                }
            }

            // Recapture Extension: surgical extension on non-pawn piece recaptures along PV
            if (is_pv && extension == 0 && ply < MAX_PLY - 4 && depth >= 6 && prev_move != MOVE_NONE &&
                move_is_capture(m) && move_captured(m) != PAWN && move_to(m) == move_to(prev_move) &&
                ss[ply].double_extensions <= 3) {
                if (move_see == INF_SCORE) move_see = see(board, m);
                if (move_see >= 0) extension = 1;
            }

            // Endgame Passed-Pawn-to-7th Extension
            if (extension == 0 && ply < MAX_PLY - 4 && depth >= 4 && !tactical && ::move_piece(m) == PAWN &&
                board.total_pieces <= 14 && ss[ply].double_extensions <= 4) {
                int m_to = move_to(m);
                int rel_r = (board.side == WHITE) ? rank_of(m_to) : (7 - rank_of(m_to));
                if (rel_r == 6 &&
                    !(PASSED_MASKS[board.side][m_to] & board.bb[board.side ^ 1][PAWN]) &&
                    !(board.occ[2] & bit(board.side == WHITE ? (m_to + 8) : (m_to - 8)))) {
                    if (!is_pv && move_see == INF_SCORE) move_see = see(board, m);
                    if (is_pv || move_see >= 0) {
                        extension = 1;
                    }
                }
            }

            UndoInfo u;
            PatioChessNNUE::DirtyUpdate& child_dirty = acc_stack[ply + 1].dirty;
            if (!board.make_move(m, u, &child_dirty, !in_chk)) continue;
            TT.prefetch(board.zobrist_key);
            legal++;
            acc_stack[ply + 1].computed[0] = acc_stack[ply + 1].computed[1] = false;
            bool gives_check = (mv_gives_chk >= 0) ? (mv_gives_chk != 0) : board.in_check(board.side);

            ss[ply].move = m;
            ss[ply].moved_piece = (board.side ^ 1) * 6 + ::move_piece(m);
            ss[ply].moved_to = move_to(m);
            ss[ply + 1].excluded_move = MOVE_NONE;
            ss[ply + 1].double_extensions = ss[ply].double_extensions + std::max(0, extension - 1);
            ss[ply + 1].reduction = 0;

            int new_depth = depth - 1 + extension;
            int score = 0;
            U64 nodes_before = is_root ? local_nodes : 0;

            {
                ABDADAGuard abdada_guard(node_key, pack_move16(m), use_abdada && !in_deferred_pass);
                if (legal == 1) {
                    score = -pvs(new_depth, ply + 1, -beta, -alpha, m, true, false);
                } else {
                    int reduction = 0;
                    bool seventh_passer = false;
                    if (depth >= 3 && legal >= 2 && (!tactical || !tt_pv_flag)) {
                        if (!gives_check) {
                            int r = LMR_TABLE[std::min(depth, MAX_PLY - 1)][std::min(legal, 63)];
                            if (tt_pv_flag && !cut_node) r -= 192;
                            if (!tactical) {
                                if (!is_pv && !tt_pv_flag) r += 1024;
                                if (!is_pv && !tt_hit) r += 1024;
                                if (!improving) r += 900;
                                if (tt_capture) r += 900;
                                if (cut_node) r += 1024;
                                if (ss[ply].cutoff_cnt >= 3) r += 420 + 220 * std::min(3, ss[ply].cutoff_cnt - 2);
                                if (m == killers[ply][0] || m == killers[ply][1] ||
                                    (prev_move != MOVE_NONE && m == countermove[move_from(prev_move)][move_to(prev_move)])) {
                                    r -= 1024;
                                }
                                if (is_prophy) r -= 850;
                                r -= std::clamp((q_hist * 1024) / 9600, -2560, 2048);

                                Color us = static_cast<Color>(board.side ^ 1);
                                int pt = ::move_piece(m);
                                int from = move_from(m);
                                int to = move_to(m);
                                if (picker.threats.threatened_by_lesser & bit(from)) {
                                    r -= 950;
                                } else if (pt == PAWN) {
                                    int rel_r = (us == WHITE) ? rank_of(to) : (7 - rank_of(to));
                                    if (rel_r >= 5 && !(PASSED_MASKS[us][to] & board.bb[board.side][PAWN])) {
                                        r -= (rel_r == 6) ? 2200 : 1400;
                                        if (rel_r == 6) seventh_passer = true;
                                    }
                                }
                                if (pt != PAWN && pt != KING && (picker.threats.enemy_pawn_att & bit(to))) {
                                    r += 950;
                                }
                            } else {
                                if (!is_pv) r += 1024;
                                if (move_is_capture(m)) {
                                    int ch = cap_history[::move_piece(m)][move_to(m)][move_captured(m)];
                                    r -= std::clamp((ch * 1024) / 6000, -900, 900);
                                }
                                r = std::min(r, 2048);
                            }
                            if (in_chk) r -= 1024;
                            reduction = std::clamp((r >= 0 ? (r + 512) / 1024 : 0), 0, std::max(0, new_depth - 1));
                            if (seventh_passer) reduction = std::min(reduction, 1);
                        } else if (bad_chk) {
                            // Mildly reduce blatantly losing checks outside PV
                            reduction = std::clamp(LMR_TABLE[std::min(depth, MAX_PLY - 1)][std::min(legal, 63)] / 2048,
                                                   1, std::max(1, new_depth - 2));
                        }
                    }

                    ss[ply + 1].reduction = reduction;
                    score = -pvs(new_depth - reduction, ply + 1, -alpha - 1, -alpha, m, true, true);
                    ss[ply + 1].reduction = 0;
                    if (score > alpha && reduction > 0) {
                        if (!tactical) {
                            update_conthist_bonus(ply, static_cast<Color>(board.side ^ 1), m, std::min(480, depth * 32));
                        }
                        bool do_deeper = (best_score > -MATE_BOUND) && (score > best_score + 48 + 2 * new_depth);
                        bool do_shallower = (reduction >= 2) && (best_score > -MATE_BOUND) && !do_deeper && (score < best_score + 8);
                        int research_depth = new_depth + (do_deeper ? 1 : 0) - (do_shallower ? 1 : 0);
                        if (new_depth - reduction < research_depth) {
                            score = -pvs(research_depth, ply + 1, -alpha - 1, -alpha, m, true, !cut_node);
                        }
                    }
                    if (score > alpha && score < beta) {
                        score = -pvs(new_depth, ply + 1, -beta, -alpha, m, true, false);
                    }
                }
            }

            if (is_root) {
                root_move_nodes[move_from(m)][move_to(m)] += local_nodes - nodes_before;
                root_legal_done++;
            }

            board.make_move_commit_undo(m, u);
            if (STOP_SEARCH.load(std::memory_order_relaxed)) return 0;

            if (!tactical && quiets_count < 64) {
                quiets_tried[quiets_count] = m;
                quiets_thr[quiets_count] = from_thr;
                quiets_count++;
            } else if (move_is_capture(m) && caps_count < 32) {
                caps_tried[caps_count++] = m;
            }

            if (score > best_score) {
                best_score = score;
                best_move = m;
            }

            if (score > alpha) {
                alpha = score;
                pv_table[ply][0] = m;
                if (is_pv) {
                    int child_len = pv_len[ply + 1];
                    for (int k = 0; k < child_len && k + 1 < MAX_PLY; ++k) {
                        pv_table[ply][k + 1] = pv_table[ply + 1][k];
                    }
                    pv_len[ply] = std::min(MAX_PLY - 1, child_len + 1);
                } else {
                    pv_len[ply] = 1;
                }

                if (alpha >= beta) {
                    if (ply > 0 && excluded == MOVE_NONE) {
                        ss[ply - 1].cutoff_cnt++;
                    }
                    int extra = (score - beta >= 80 || (!in_chk && static_eval > -MATE_BOUND && static_eval <= orig_alpha - 30)) ? depth * 20 : 0;
                    int bonus = std::min(2400, depth * depth * 20 + depth * 12 + extra);
                    if (!tactical) {
                        if (killers[ply][0] != m) {
                            killers[ply][1] = killers[ply][0];
                            killers[ply][0] = m;
                        }
                        update_quiet_histories(ply, m, bonus, from_thr);
                        if (prev_move != MOVE_NONE) {
                            countermove[move_from(prev_move)][move_to(prev_move)] = m;
                        }
                        int malus = -(bonus * 3) / 4;
                        for (int q = 0; q < quiets_count - 1; ++q) {
                            update_quiet_histories(ply, quiets_tried[q], malus, quiets_thr[q]);
                        }
                    } else if (move_is_capture(m)) {
                        int& ch = cap_history[::move_piece(m)][move_to(m)][move_captured(m)];
                        ch += bonus - (ch * std::abs(bonus)) / 16384;
                    }
                    for (int c = 0; c < caps_count; ++c) {
                        Move cm_tried = caps_tried[c];
                        if (cm_tried != m) {
                            int& ch = cap_history[::move_piece(cm_tried)][move_to(cm_tried)][move_captured(cm_tried)];
                            int malus = -(bonus * 3) / 4;
                            ch += malus - (ch * std::abs(malus)) / 16384;
                        }
                    }
                    if (tt_move != MOVE_NONE && m != tt_move) {
                        int tt_malus = -std::min(550, depth * depth * 6);
                        if (!move_is_tactical(tt_move)) {
                            picker.ensure_threats(board);
                            bool tt_thr = (picker.threats.threatened_by_lesser & bit(move_from(tt_move))) != 0;
                            update_quiet_histories(ply, tt_move, tt_malus, tt_thr);
                        } else if (move_is_capture(tt_move)) {
                            int& tch = cap_history[::move_piece(tt_move)][move_to(tt_move)][move_captured(tt_move)];
                            tch += tt_malus - (tch * std::abs(tt_malus)) / 16384;
                        }
                    }
                    break;
                }
            }
        }

        if (legal == 0) {
            if (excluded != MOVE_NONE) return alpha;
            if (is_root && (allowed_root_count > 0 || excluded_root_count > 0)) return alpha;
            return in_chk ? (-MATE_SCORE + ply) : 0;
        }

        if (excluded == MOVE_NONE && (!is_root || (excluded_root_count == 0 && allowed_root_count == 0))) {
            TTFlag store_flag = TT_EXACT;
            if (best_score <= orig_alpha) store_flag = TT_UPPER;
            else if (best_score >= beta) store_flag = TT_LOWER;

            TT.store(board.zobrist_key, pack_move16(best_move), score_to_tt(best_score, ply),
                     in_chk ? -INF_SCORE : raw_eval, depth, store_flag, tt_pv_flag);

            if (!in_chk && (best_move == MOVE_NONE || !move_is_tactical(best_move)) &&
                board.total_pieces > 3 && board.halfmove_clock < 20 && static_fscale == 1024 &&
                std::abs(best_score) < MATE_BOUND && std::abs(obj_static_eval) < MATE_BOUND) {
                if ((store_flag == TT_EXACT) ||
                    (store_flag == TT_LOWER && best_score > obj_static_eval) ||
                    (store_flag == TT_UPPER && best_score < obj_static_eval)) {
                    update_corr_hist(ply, depth, best_score - obj_static_eval);
                }
            }
        }

        return best_score;
    }

};

static std::unique_ptr<SearchWorker[]> WORKERS;
static int WORKERS_COUNT = 0;

void ensure_workers(int count) {
    int clamped = std::max(1, std::min(192, count));
    NUM_THREADS = clamped;
    if (WORKERS_COUNT != clamped) {
        WORKERS = std::make_unique<SearchWorker[]>(clamped);
        WORKERS_COUNT = clamped;
        for (int i = 0; i < clamped; ++i) {
            WORKERS[i].thread_id = i;
            WORKERS[i].clear_heuristics();
        }
    }
}

void search_worker_loop(SearchWorker* w, int max_depth, int num_pv, bool emit_uci, int64_t wall_start_ns) {
    if (USE_NNUE && NNUE.is_loaded()) {
        w->ensure_nnue_epoch();
        refresh_accumulator_finny(w->board, w->acc_stack[0], WHITE, w->finny);
        refresh_accumulator_finny(w->board, w->acc_stack[0], BLACK, w->finny);
        int raw0 = evaluate_nnue_to_cp(w->board, w->acc_stack[0]);
        w->root_static_eval = w->adjust_eval_with_corr_and_contempt(raw0, 0);
    } else {
        w->root_static_eval = evaluate_hce(w->board);
    }

    w->root_avg_score = w->root_static_eval;
    w->eff_soft_ms = w->soft_limit_ms;
    w->root_legal_done = 0;
    w->root_failing_low = false;

    Move best_move = MOVE_NONE;
    int best_score = 0;
    int prev_score = 0;
    int stability_streak = 0;
    int best_move_changes = 0;
    std::vector<int> prev_mv_scores;
    prev_mv_scores.reserve(num_pv);
    std::vector<PVLine> iter_lines;
    iter_lines.reserve(num_pv);

    for (int d = 1; d <= max_depth; ++d) {
        if (STOP_SEARCH.load(std::memory_order_relaxed)) break;
        if (w->thread_id > 0 && d > 3 && ((d + w->thread_id) & 3) == 0) continue;
        if (d >= 2) {
            std::memcpy(w->prev_root_move_nodes, w->root_move_nodes, sizeof(w->root_move_nodes));
            U64 mx = 0;
            for (int f = 0; f < 64; ++f) {
                for (int t = 0; t < 64; ++t) {
                    if (w->prev_root_move_nodes[f][t] > mx) mx = w->prev_root_move_nodes[f][t];
                }
            }
            w->prev_max_root_nodes = mx;
        }
        w->root_depth = d;

        iter_lines.clear();
        w->excluded_root_count = 0;
        bool aborted_iter = false;

        for (int pv_idx = 0; pv_idx < num_pv; ++pv_idx) {
            if (STOP_SEARCH.load(std::memory_order_relaxed) && d > 1) {
                aborted_iter = true;
                break;
            }

            int base_score = (pv_idx < static_cast<int>(prev_mv_scores.size())) ? prev_mv_scores[pv_idx] : 0;
            int bsc = std::clamp(base_score, -3000, 3000);
            int tid_off = (w->thread_id > 0) ? ((w->thread_id & 3) * 2) : 0;
            int delta = (num_pv > 1) ? 28 : std::clamp(11 + tid_off + (bsc * bsc) / 14000, 11, 46);
            int alpha = -INF_SCORE;
            int beta = INF_SCORE;
            int score = 0;
            int research_depth = d;
            int fail_high_cnt = 0;

            if (d >= 4 && pv_idx < static_cast<int>(prev_mv_scores.size()) && std::abs(base_score) < MATE_BOUND) {
                alpha = std::max(-INF_SCORE, base_score - delta);
                beta = std::min(INF_SCORE, base_score + delta);
            }

            while (true) {
                score = w->pvs(research_depth, 0, alpha, beta, MOVE_NONE, true, false);
                if (STOP_SEARCH.load(std::memory_order_relaxed)) break;
                if (score <= alpha) {
                    if (pv_idx == 0) w->root_failing_low = true;
                    beta = (alpha + beta) / 2;
                    alpha = std::max(-INF_SCORE, alpha - delta);
                    delta += delta / 2 + 6;
                    if (alpha <= -MATE_BOUND) alpha = -INF_SCORE;
                    fail_high_cnt = 0;
                    research_depth = d;
                } else if (score >= beta) {
                    if (pv_idx == 0) w->root_failing_low = false;
                    if (pv_idx == 0 && w->pv_len[0] > 0 && w->pv_table[0][0] != MOVE_NONE) {
                        w->completed_depth = d;
                        w->completed_move = w->pv_table[0][0];
                        w->completed_score = score;
                        w->completed_pv_len = w->pv_len[0];
                        for (int k = 0; k < w->completed_pv_len && k < MAX_PLY; ++k) {
                            w->completed_pv[k] = w->pv_table[0][k];
                        }
                    }
                    beta = std::min(INF_SCORE, beta + delta);
                    delta += delta / 2 + 6;
                    if (beta >= MATE_BOUND) beta = INF_SCORE;
                    fail_high_cnt++;
                    if (fail_high_cnt <= 2 && research_depth >= 6 && std::abs(score) < MATE_BOUND) {
                        research_depth = std::max(std::max(1, d - 2), research_depth - 1);
                    }
                } else {
                    if (pv_idx == 0) w->root_failing_low = false;
                    break;
                }
            }
            if (pv_idx == 0) w->root_failing_low = false;

            if (STOP_SEARCH.load(std::memory_order_relaxed) && d > 1) {
                aborted_iter = true;
                break;
            }

            if (w->pv_len[0] > 0 && w->pv_table[0][0] != MOVE_NONE) {
                PVLine line;
                line.score = score;
                line.move = w->pv_table[0][0];
                line.pv.assign(w->pv_table[0], w->pv_table[0] + w->pv_len[0]);
                iter_lines.push_back(std::move(line));
                if (w->excluded_root_count < 64) {
                    w->excluded_root_moves[w->excluded_root_count++] = w->pv_table[0][0];
                }
            } else {
                break;
            }
        }
        w->excluded_root_count = 0;
        w->root_failing_low = false;

        if (aborted_iter && d > 1) break;
        if (iter_lines.empty()) continue;

        if (iter_lines.size() > 1) {
            std::stable_sort(iter_lines.begin(), iter_lines.end(), [](const PVLine& a, const PVLine& b) {
                return a.score > b.score;
            });
        }

        prev_mv_scores.clear();
        for (const auto& l : iter_lines) prev_mv_scores.push_back(l.score);

        Move iter_move = iter_lines[0].move;
        int iter_score = iter_lines[0].score;

        // Root Score-Flip / Tactical Blind-Spot Re-Verification
        if (USE_MULTI_SINGULAR && w->thread_id == 0 && num_pv == 1 && d >= 7 &&
            best_move != MOVE_NONE && iter_move != best_move &&
            !STOP_SEARCH.load(std::memory_order_relaxed) &&
            std::abs(iter_score) < MATE_BOUND && std::abs(best_score) < MATE_BOUND) {
            bool abrupt_flip = (best_score - iter_score >= 45) || (std::abs(iter_score - best_score) >= 120);
            if (abrupt_flip) {
                int64_t rem_ms = 80;
                if (!PONDERING.load(std::memory_order_acquire) && !INFINITE_MODE.load(std::memory_order_relaxed)) {
                    int64_t elapsed_ms = (steady_ns() - SEARCH_START_NS.load(std::memory_order_relaxed)) / 1000000LL;
                    rem_ms = w->eff_hard_ms - elapsed_ms;
                }
                if (rem_ms >= 60) {
                    Move saved_allowed[256];
                    int saved_allowed_cnt = w->allowed_root_count;
                    for (int k = 0; k < saved_allowed_cnt; ++k) saved_allowed[k] = w->allowed_root_moves[k];
                    Move saved_excluded[64];
                    int saved_excluded_cnt = w->excluded_root_count;
                    for (int k = 0; k < saved_excluded_cnt; ++k) saved_excluded[k] = w->excluded_root_moves[k];

                    int lo = std::max(-INF_SCORE, std::min(iter_score, best_score) - 45);
                    int hi = std::min(INF_SCORE, std::max(iter_score, best_score) + 45);
                    Move cand0 = iter_move;
                    Move cand1 = best_move;
                    w->allowed_root_moves[0] = cand0;
                    w->allowed_root_moves[1] = cand1;
                    w->allowed_root_count = 2;
                    w->excluded_root_count = 0;

                    int ver_score = w->pvs(d, 0, lo, hi, MOVE_NONE, true, false);
                    if (!STOP_SEARCH.load(std::memory_order_relaxed) &&
                        w->pv_len[0] > 0 && w->pv_table[0][0] != MOVE_NONE &&
                        (w->pv_table[0][0] == cand0 || w->pv_table[0][0] == cand1)) {
                        iter_move = w->pv_table[0][0];
                        iter_score = ver_score;
                        iter_lines[0].move = iter_move;
                        iter_lines[0].score = iter_score;
                        iter_lines[0].pv.assign(w->pv_table[0], w->pv_table[0] + w->pv_len[0]);
                        prev_mv_scores[0] = iter_score;
                    }

                    w->allowed_root_count = saved_allowed_cnt;
                    for (int k = 0; k < saved_allowed_cnt; ++k) w->allowed_root_moves[k] = saved_allowed[k];
                    w->excluded_root_count = saved_excluded_cnt;
                    for (int k = 0; k < saved_excluded_cnt; ++k) w->excluded_root_moves[k] = saved_excluded[k];
                }
            }
        }

        if (iter_move == best_move) {
            stability_streak++;
        } else {
            if (d >= 4 && best_move != MOVE_NONE) best_move_changes++;
            stability_streak = 0;
        }

        best_move = iter_move;
        best_score = iter_score;
        if (std::abs(best_score) < MATE_BOUND) {
            w->root_avg_score = (w->root_avg_score * 3 + best_score) / 4;
        }

        w->completed_depth = d;
        w->completed_move = best_move;
        w->completed_score = best_score;
        w->completed_pv_len = static_cast<int>(iter_lines[0].pv.size());
        for (int k = 0; k < w->completed_pv_len && k < MAX_PLY; ++k) {
            w->completed_pv[k] = iter_lines[0].pv[k];
        }
        w->completed_multipv = iter_lines;

        if (w->thread_id == 0) {
            // Bounded df-pn Mate Solver Escalation (only verify proven mates in bullet, speculative check >= 150ms)
            if (USE_DFPN && num_pv == 1 && !STOP_SEARCH.load(std::memory_order_relaxed) &&
                (d == 6 || d == 8 || (d >= 5 && best_score >= MATE_BOUND))) {
                int64_t rem_ms = 200;
                if (!PONDERING.load(std::memory_order_acquire) && !INFINITE_MODE.load(std::memory_order_relaxed)) {
                    int64_t elapsed_ms = (steady_ns() - SEARCH_START_NS.load(std::memory_order_relaxed)) / 1000000LL;
                    rem_ms = w->eff_hard_ms - elapsed_ms;
                }

                bool verify_mate = (best_score >= MATE_BOUND);
                int enemy_ksq = w->board.bb[w->board.side ^ 1][KING] ? lsb(w->board.bb[w->board.side ^ 1][KING]) : SQ_NONE;
                bool sharp_king_attack = false;
                if (!verify_mate && enemy_ksq != SQ_NONE && rem_ms >= 150) {
                    U64 kzone = KING_ZONE_MASKS[enemy_ksq];
                    U64 occ = w->board.occ[2];
                    int k_attackers = 0;
                    U64 our_knights = w->board.bb[w->board.side][KNIGHT];
                    while (our_knights) {
                        if (KNIGHT_ATTACKS[pop_lsb(our_knights)] & kzone) k_attackers++;
                    }
                    U64 our_bishops = w->board.bb[w->board.side][BISHOP];
                    while (our_bishops) {
                        if (bishop_attacks(pop_lsb(our_bishops), occ) & kzone) k_attackers++;
                    }
                    U64 our_rooks = w->board.bb[w->board.side][ROOK];
                    while (our_rooks) {
                        if (rook_attacks(pop_lsb(our_rooks), occ) & kzone) k_attackers++;
                    }
                    U64 our_queens = w->board.bb[w->board.side][QUEEN];
                    while (our_queens) {
                        if (queen_attacks(pop_lsb(our_queens), occ) & kzone) k_attackers++;
                    }
                    sharp_king_attack = (k_attackers >= 2);
                }

                if ((verify_mate && rem_ms >= 20) || sharp_king_attack) {
                    int target_plies = verify_mate
                        ? std::clamp(MATE_SCORE - best_score, 1, 15)
                        : 11;
                    U64 budget = verify_mate ? 5000ULL : 2500ULL;
                    int64_t df_ms = std::min<int64_t>(8, std::max<int64_t>(2, rem_ms / 4));
                    std::vector<Move> dfpn_pv;
                    U64 dfpn_nodes = 0;
                    if (w->dfpn.solve(w->board, target_plies, budget, df_ms, false,
                                      w->allowed_root_moves, w->allowed_root_count,
                                      dfpn_pv, dfpn_nodes, false) && !dfpn_pv.empty()) {
                        int proven_score = MATE_SCORE - static_cast<int>(dfpn_pv.size());
                        if (proven_score > best_score || best_move == MOVE_NONE) {
                            best_score = proven_score;
                            best_move = dfpn_pv[0];
                            iter_lines[0].score = proven_score;
                            iter_lines[0].move = dfpn_pv[0];
                            iter_lines[0].pv = dfpn_pv;
                            prev_mv_scores[0] = proven_score;
                            w->completed_move = best_move;
                            w->completed_score = best_score;
                            w->completed_pv_len = std::min<int>(MAX_PLY, static_cast<int>(dfpn_pv.size()));
                            for (int k = 0; k < w->completed_pv_len; ++k) {
                                w->completed_pv[k] = dfpn_pv[k];
                            }
                            w->completed_multipv = iter_lines;
                        }
                    }
                    w->local_nodes += dfpn_nodes;
                }
            }

            w->flush_nodes();
            int64_t wall_elapsed = std::max<int64_t>(1, (steady_ns() - wall_start_ns) / 1000000LL);
            U64 total_nodes = 0;
            for (int i = 0; i < NUM_THREADS; ++i) {
                total_nodes += WORKERS[i].nodes.load(std::memory_order_relaxed);
            }
            U64 nps = (total_nodes * 1000ULL) / static_cast<U64>(wall_elapsed);

            int hfull = TT.hashfull();
            if (emit_uci) {
                std::lock_guard<std::mutex> lk(STDOUT_MTX);
                for (size_t idx = 0; idx < iter_lines.size(); ++idx) {
                    const PVLine& line = iter_lines[idx];
                    std::cout << "info depth " << d << " seldepth " << w->seldepth;
                    if (num_pv > 1) std::cout << " multipv " << (idx + 1);
                    std::cout << " score ";
                    if (std::abs(line.score) >= MATE_BOUND) {
                        int plies = MATE_SCORE - std::abs(line.score);
                        int mate_moves = (plies + 1) / 2;
                        std::cout << "mate " << (line.score > 0 ? mate_moves : -mate_moves);
                    } else {
                        std::cout << "cp " << line.score;
                    }
                    if (UCI_SHOW_WDL) {
                        int w_p = 0, d_p = 0, l_p = 0;
                        if (line.score >= MATE_BOUND) {
                            w_p = 1000;
                        } else if (line.score <= -MATE_BOUND) {
                            l_p = 1000;
                        } else {
                            double a = 90.0 + std::clamp(w->board.wdl_mat, 17, 78) * 1.15;
                            double b_spread = 52.0;
                            double x = static_cast<double>(line.score);
                            double win_prob = 1.0 / (1.0 + std::exp((a - x) / b_spread));
                            double loss_prob = 1.0 / (1.0 + std::exp((a + x) / b_spread));
                            w_p = std::clamp(static_cast<int>(std::llround(win_prob * 1000.0)), 0, 1000);
                            l_p = std::clamp(static_cast<int>(std::llround(loss_prob * 1000.0)), 0, 1000 - w_p);
                            d_p = 1000 - w_p - l_p;
                        }
                        std::cout << " wdl " << w_p << " " << d_p << " " << l_p;
                    }
                    std::cout << " nodes " << total_nodes << " nps " << nps
                              << " hashfull " << hfull
                              << " time " << wall_elapsed << " pv";
                    for (Move pm : line.pv) {
                        std::cout << " " << move_to_uci(pm);
                    }
                    std::cout << "\n";
                }
                std::cout << std::flush;
            }

            // Node-Fraction + Falling-Eval + Best-Move Stability Time Management (active from d >= 5)
            if (!PONDERING.load(std::memory_order_acquire) && !INFINITE_MODE.load(std::memory_order_relaxed)) {
                int64_t tm_elapsed = std::max<int64_t>(1, (steady_ns() - SEARCH_START_NS.load(std::memory_order_relaxed)) / 1000000LL);
                int64_t eff_soft = w->soft_limit_ms;
                if (w->soft_limit_ms == w->hard_limit_ms) {
                    eff_soft = w->eff_hard_ms;
                } else if (d >= 4 && w->soft_limit_ms < w->eff_hard_ms) {
                    U64 w_nodes = std::max<U64>(1, w->nodes.load(std::memory_order_relaxed));
                    U64 bm_nodes = (best_move != MOVE_NONE) ? w->root_move_nodes[move_from(best_move)][move_to(best_move)] : 0;
                    double best_frac = static_cast<double>(bm_nodes) / static_cast<double>(w_nodes);
                    double node_floor = (d == 4) ? 0.72 : 0.55;
                    double node_factor = std::clamp(1.52 - 1.15 * best_frac, node_floor, 1.45);
                    double instab_factor = 1.0 + std::min(0.45, 0.12 * best_move_changes);
                    double stab_factor = (stability_streak >= 4 && std::abs(best_score - prev_score) <= 12) ? 0.78 :
                                         (stability_streak == 0 ? 1.16 : 1.0);
                    double fall_factor = 1.0;
                    if (best_score < prev_score - 12) {
                        fall_factor = std::clamp(1.0 + static_cast<double>(prev_score - best_score) / 140.0, 1.0, 1.65);
                    } else if (best_score > prev_score + 30 && stability_streak >= 2) {
                        fall_factor = 0.90;
                    }
                    int64_t scaled = static_cast<int64_t>(static_cast<double>(w->soft_limit_ms) * node_factor * stab_factor * fall_factor * instab_factor);
                    int64_t min_soft = std::max<int64_t>(4, (w->soft_limit_ms * 40) / 100);
                    eff_soft = std::clamp(scaled, min_soft, w->eff_hard_ms);
                }
                w->eff_soft_ms = eff_soft;
                prev_score = best_score;

                if (tm_elapsed >= eff_soft) {
                    STOP_SEARCH.store(true, std::memory_order_relaxed);
                    break;
                }
            } else {
                prev_score = best_score;
            }
        }
    }
    w->flush_nodes();
}

struct SearchResult {
    Move best_move = MOVE_NONE;
    Move ponder_move = MOVE_NONE;
    int score = 0;
    int depth = 1;
    U64 nodes = 0;
    U64 nps = 0;
    std::vector<Move> pv;
};

SearchResult run_search(const Board& root_board, int max_depth, int64_t soft_ms, int64_t hard_ms, U64 node_limit,
                        bool emit_uci = true, const std::vector<Move>& allowed_moves = {}, int mate_target = 0,
                        bool tight_no_inc = false) {
    ensure_nnue_loaded();
    TT.new_search();
    ABDADA.clear();
    int64_t wall_start_ns = steady_ns();

    // Generate legal root moves
    std::vector<Move> legal_root;
    {
        Board tmp = root_board;
        MoveList ml;
        generate_pseudo_moves<GEN_ALL>(tmp, ml);
        for (int i = 0; i < ml.count; ++i) {
            UndoInfo u;
            if (tmp.make_move(ml.moves[i], u)) {
                tmp.make_move_commit_undo(ml.moves[i], u);
                legal_root.push_back(ml.moves[i]);
            }
        }
    }

    std::vector<Move> effective_allowed = allowed_moves;

    int candidate_count = effective_allowed.empty() ? static_cast<int>(legal_root.size()) : static_cast<int>(effective_allowed.size());
    int num_pv = std::clamp(MULTIPV_OPT, 1, std::max(1, std::min(64, candidate_count)));

    // Forced single-legal-move fast exit: do shallow eval/ponder pass instead of wasting clock
    if (candidate_count == 1 && !PONDERING.load(std::memory_order_acquire) &&
        !INFINITE_MODE.load(std::memory_order_relaxed) && mate_target == 0 && node_limit == 0) {
        max_depth = std::min(max_depth, 4);
        soft_ms = std::min<int64_t>(soft_ms, 8);
        hard_ms = std::min<int64_t>(hard_ms, 10);
    }

    // Explicit UCI "go mate N": try guaranteed-shortest bounded df-pn solver upfront
    if (mate_target > 0 && num_pv == 1 && !legal_root.empty()) {
        std::vector<Move> dfpn_pv;
        U64 dfpn_nodes = 0;
        int target_plies = std::clamp(2 * mate_target - 1, 1, 31);
        int64_t df_ms = std::clamp<int64_t>(hard_ms, 50, 5000);
        const Move* allow_ptr = effective_allowed.empty() ? nullptr : effective_allowed.data();
        int allow_cnt = static_cast<int>(effective_allowed.size());
        if (WORKERS[0].dfpn.solve(root_board, target_plies, 250000ULL, df_ms, true,
                                   allow_ptr, allow_cnt, dfpn_pv, dfpn_nodes, true) && !dfpn_pv.empty()) {
            SearchResult mres;
            mres.best_move = dfpn_pv[0];
            mres.ponder_move = (dfpn_pv.size() >= 2) ? dfpn_pv[1] : MOVE_NONE;
            int plies = static_cast<int>(dfpn_pv.size());
            mres.score = MATE_SCORE - plies;
            mres.depth = plies;
            mres.nodes = dfpn_nodes;
            mres.pv = std::move(dfpn_pv);
            int64_t elapsed = std::max<int64_t>(1, (steady_ns() - wall_start_ns) / 1000000LL);
            mres.nps = (mres.nodes * 1000ULL) / static_cast<U64>(elapsed);
            if (emit_uci) {
                std::lock_guard<std::mutex> lk(STDOUT_MTX);
                std::cout << "info depth " << mres.depth << " seldepth " << plies
                          << " score mate " << ((plies + 1) / 2)
                          << " nodes " << mres.nodes << " nps " << mres.nps
                          << " time " << elapsed << " pv";
                for (Move pm : mres.pv) std::cout << " " << move_to_uci(pm);
                std::cout << "\nbestmove " << move_to_uci(mres.best_move);
                if (mres.ponder_move != MOVE_NONE) std::cout << " ponder " << move_to_uci(mres.ponder_move);
                std::cout << "\n" << std::flush;
            }
            return mres;
        }
    }

    int64_t stop_margin = (hard_ms <= 80) ? 4 : ((hard_ms <= 250) ? 5 : 8);
    int64_t eff_hard = std::max<int64_t>(2, hard_ms - stop_margin);
    U64 stop_mask = (hard_ms <= 80) ? 63ULL : ((hard_ms <= 300) ? 255ULL : 1023ULL);

    for (int i = 0; i < NUM_THREADS; ++i) {
        WORKERS[i].board = root_board;
        WORKERS[i].root_side = root_board.side;
        WORKERS[i].root_game_ply = root_board.game_ply;
        WORKERS[i].root_static_eval = 0;
        WORKERS[i].root_avg_score = 0;
        WORKERS[i].root_legal_done = 0;
        WORKERS[i].root_failing_low = false;
        WORKERS[i].local_nodes = 0;
        WORKERS[i].nodes.store(0, std::memory_order_relaxed);
        WORKERS[i].seldepth = 0;
        WORKERS[i].root_depth = 1;
        WORKERS[i].start_time = std::chrono::steady_clock::now();
        WORKERS[i].soft_limit_ms = soft_ms;
        WORKERS[i].eff_soft_ms = soft_ms;
        WORKERS[i].hard_limit_ms = hard_ms;
        WORKERS[i].eff_hard_ms = eff_hard;
        WORKERS[i].stop_check_mask = stop_mask;
        WORKERS[i].node_limit = node_limit;
        WORKERS[i].tight_no_inc = tight_no_inc;
        WORKERS[i].completed_depth = 0;
        WORKERS[i].completed_move = MOVE_NONE;
        WORKERS[i].completed_score = 0;
        WORKERS[i].completed_pv_len = 0;
        WORKERS[i].completed_multipv.clear();
        WORKERS[i].excluded_root_count = 0;
        WORKERS[i].allowed_root_count = std::min(256, static_cast<int>(effective_allowed.size()));
        for (int k = 0; k < WORKERS[i].allowed_root_count; ++k) {
            WORKERS[i].allowed_root_moves[k] = effective_allowed[k];
        }
        std::memset(WORKERS[i].root_move_nodes, 0, sizeof(WORKERS[i].root_move_nodes));
        std::memset(WORKERS[i].prev_root_move_nodes, 0, sizeof(WORKERS[i].prev_root_move_nodes));
        WORKERS[i].prev_max_root_nodes = 0;
        WORKERS[i].ss[0] = SearchStack{};
        if (emit_uci) WORKERS[i].age_heuristics();
    }

    if (NUM_THREADS > 1) {
        for (int i = 1; i < NUM_THREADS; ++i) {
            std::memcpy(WORKERS[i].pawn_corr, WORKERS[0].pawn_corr, sizeof(WORKERS[0].pawn_corr));
            std::memcpy(WORKERS[i].nonpawn_corr, WORKERS[0].nonpawn_corr, sizeof(WORKERS[0].nonpawn_corr));
            std::memcpy(WORKERS[i].minor_corr, WORKERS[0].minor_corr, sizeof(WORKERS[0].minor_corr));
            std::memcpy(WORKERS[i].major_corr, WORKERS[0].major_corr, sizeof(WORKERS[0].major_corr));
            std::memcpy(WORKERS[i].cont_corr, WORKERS[0].cont_corr, sizeof(WORKERS[0].cont_corr));
        }
    }

    std::vector<std::thread> helpers;
    for (int i = 1; i < NUM_THREADS; ++i) {
        helpers.emplace_back(search_worker_loop, &WORKERS[i], max_depth, num_pv, false, wall_start_ns);
    }

    search_worker_loop(&WORKERS[0], max_depth, num_pv, emit_uci, wall_start_ns);

    if (emit_uci) {
        while (!STOP_SEARCH.load(std::memory_order_acquire) &&
               (INFINITE_MODE.load(std::memory_order_acquire) || PONDERING.load(std::memory_order_acquire))) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    STOP_SEARCH.store(true, std::memory_order_relaxed);
    for (auto& t : helpers) {
        if (t.joinable()) t.join();
    }

    // Score+Depth Consensus Best-Thread Voting (when MultiPV == 1)
    int best_idx = 0;
    if (num_pv == 1 && NUM_THREADS > 1) {
        int min_score = INF_SCORE;
        int mate_idx = -1;
        for (int i = 0; i < NUM_THREADS; ++i) {
            if (WORKERS[i].completed_move == MOVE_NONE) continue;
            if (WORKERS[i].completed_score >= MATE_BOUND) {
                if (mate_idx < 0 || WORKERS[i].completed_score > WORKERS[mate_idx].completed_score ||
                    (WORKERS[i].completed_score == WORKERS[mate_idx].completed_score &&
                     WORKERS[i].completed_depth > WORKERS[mate_idx].completed_depth)) {
                    mate_idx = i;
                }
            }
            if (WORKERS[i].completed_score < min_score) {
                min_score = WORKERS[i].completed_score;
            }
        }
        if (mate_idx >= 0) {
            best_idx = mate_idx;
        } else if (min_score < INF_SCORE) {
            int64_t best_vote = -1;
            for (int i = 0; i < NUM_THREADS; ++i) {
                Move cm = WORKERS[i].completed_move;
                if (cm == MOVE_NONE) continue;
                int64_t vote = 0;
                for (int j = 0; j < NUM_THREADS; ++j) {
                    if (WORKERS[j].completed_move == cm) {
                        int64_t s = static_cast<int64_t>(WORKERS[j].completed_score) - min_score + 14;
                        vote += std::max<int64_t>(1, s) * std::max(1, WORKERS[j].completed_depth);
                    }
                }
                if (vote > best_vote ||
                    (vote == best_vote &&
                     (WORKERS[i].completed_score > WORKERS[best_idx].completed_score ||
                      (WORKERS[i].completed_score == WORKERS[best_idx].completed_score &&
                       WORKERS[i].completed_depth > WORKERS[best_idx].completed_depth)))) {
                    best_vote = vote;
                    best_idx = i;
                }
            }
        }
    }

    if (num_pv == 1 && NUM_THREADS > 1 && best_idx != 0) {
        std::memcpy(WORKERS[0].pawn_corr, WORKERS[best_idx].pawn_corr, sizeof(WORKERS[0].pawn_corr));
        std::memcpy(WORKERS[0].nonpawn_corr, WORKERS[best_idx].nonpawn_corr, sizeof(WORKERS[0].nonpawn_corr));
        std::memcpy(WORKERS[0].minor_corr, WORKERS[best_idx].minor_corr, sizeof(WORKERS[0].minor_corr));
        std::memcpy(WORKERS[0].major_corr, WORKERS[best_idx].major_corr, sizeof(WORKERS[0].major_corr));
        std::memcpy(WORKERS[0].cont_corr, WORKERS[best_idx].cont_corr, sizeof(WORKERS[0].cont_corr));
    }

    SearchResult res;
    res.best_move = WORKERS[best_idx].completed_move;
    res.score = WORKERS[best_idx].completed_score;
    res.depth = std::max(1, WORKERS[best_idx].completed_depth);
    for (int k = 0; k < WORKERS[best_idx].completed_pv_len; ++k) {
        res.pv.push_back(WORKERS[best_idx].completed_pv[k]);
    }
    if (res.pv.size() >= 2) res.ponder_move = res.pv[1];

    if (res.best_move == MOVE_NONE) {
        if (!effective_allowed.empty()) {
            res.best_move = effective_allowed[0];
            res.pv.push_back(res.best_move);
        } else if (!legal_root.empty()) {
            res.best_move = legal_root[0];
            res.pv.push_back(res.best_move);
        }
    }

    int64_t elapsed = std::max<int64_t>(1, (steady_ns() - wall_start_ns) / 1000000LL);
    for (int i = 0; i < NUM_THREADS; ++i) res.nodes += WORKERS[i].nodes.load(std::memory_order_relaxed);
    res.nps = (res.nodes * 1000ULL) / static_cast<U64>(elapsed);

    if (emit_uci) {
        std::lock_guard<std::mutex> lk(STDOUT_MTX);
        if (best_idx != 0 && res.best_move != MOVE_NONE) {
            std::cout << "info depth " << res.depth << " score cp " << res.score
                      << " nodes " << res.nodes << " nps " << res.nps
                      << " hashfull " << TT.hashfull() << " pv";
            for (Move m : res.pv) std::cout << " " << move_to_uci(m);
            std::cout << "\n";
        }
        std::cout << "bestmove " << move_to_uci(res.best_move);
        if (res.ponder_move != MOVE_NONE) {
            std::cout << " ponder " << move_to_uci(res.ponder_move);
        }
        std::cout << "\n" << std::flush;
    }

    return res;
}

// ----------------------------------------------------------------------------
// Perft & Move Parsing Helpers
// ----------------------------------------------------------------------------
