// PatioChess 12 — Bounded depth-first proof-number (df-pn) forced mate solver
#pragma once
#include "tt.hpp"

// ----------------------------------------------------------------------------
// Bounded Depth-First Proof-Number (df-pn) Forced Mate Solver
// Attacker (OR) proves mate against ALL legal Defender (AND) replies.
// Encodes ply into TT keys + guards path repetition to eliminate GHI cycles.
// ----------------------------------------------------------------------------
class DfpnMateSolver {
    static constexpr uint32_t INF_PN = 100000000U;
    static constexpr size_t TT_SIZE = 65536;
    static constexpr size_t TT_MASK = TT_SIZE - 1;

    struct TTEntry {
        U64 key = 0;
        uint32_t phi = 1;
        uint32_t delta = 1;
        Move best_move = MOVE_NONE;
        uint8_t mate_dist = 250;
    };

    struct Child {
        Move m = MOVE_NONE;
        U64 key = 0;
        uint32_t phi = 1;
        uint32_t delta = 1;
        uint8_t mate_dist = 250;
    };

    std::vector<TTEntry> tt;
    U64 path_keys[64]{};
    Board work_board;
    int max_plies = 9;
    bool allow_quiet_or = false;
    const Move* allowed_root = nullptr;
    int allowed_root_cnt = 0;

    U64 nodes_searched = 0;
    U64 node_budget = 2500;
    int64_t start_ns = 0;
    int64_t time_budget_ns = 10000000LL;
    bool aborted = false;

    static inline U64 ply_salt(int ply) {
        U64 z = 0xD1B54A32D192ED03ULL + static_cast<U64>(ply) * 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    inline bool tt_probe(U64 key, uint32_t& phi, uint32_t& delta, Move& best_m, uint8_t& mdist) const {
        size_t idx = static_cast<size_t>(key & TT_MASK);
        for (int probe = 0; probe < 2; ++probe) {
            const TTEntry& e = tt[(idx ^ static_cast<size_t>(probe)) & TT_MASK];
            if (e.key == key) {
                phi = e.phi;
                delta = e.delta;
                best_m = e.best_move;
                mdist = e.mate_dist;
                return true;
            }
        }
        return false;
    }

    inline void tt_put(U64 key, uint32_t phi, uint32_t delta, Move best_m, uint8_t mdist = 250) {
        if (aborted) return;
        size_t i0 = static_cast<size_t>(key & TT_MASK);
        size_t i1 = i0 ^ 1ULL;
        if (tt[i0].key == key || tt[i0].key == 0) {
            tt[i0] = TTEntry{key, phi, delta, best_m, mdist};
            return;
        }
        if (tt[i1].key == key || tt[i1].key == 0) {
            tt[i1] = TTEntry{key, phi, delta, best_m, mdist};
            return;
        }
        size_t target = (tt[i0].phi == 0 && tt[i1].phi != 0) ? i1 : i0;
        tt[target] = TTEntry{key, phi, delta, best_m, mdist};
    }

    static inline int count_legal_moves(Board& b) {
        MoveList ml;
        generate_pseudo_moves<GEN_ALL>(b, ml);
        int cnt = 0;
        for (int i = 0; i < ml.count; ++i) {
            UndoInfo u;
            if (b.make_move(ml.moves[i], u)) {
                b.make_move_commit_undo(ml.moves[i], u);
                cnt++;
            }
        }
        return cnt;
    }

    static inline bool allowed_contains(const Move* list, int cnt, Move m) {
        for (int i = 0; i < cnt; ++i) {
            if (list[i] == m) return true;
        }
        return false;
    }

    inline bool is_draw_or_cycle(int ply) const {
        if (work_board.halfmove_clock >= 100 || work_board.is_insufficient_material()) return true;
        for (int i = 0; i < ply; ++i) {
            if (path_keys[i] == work_board.zobrist_key) return true;
        }
        int hist_lim = std::max(0, work_board.game_ply - work_board.halfmove_clock);
        for (int i = work_board.game_ply - 2; i >= hist_lim; i -= 2) {
            if (work_board.rep_history[i] == work_board.zobrist_key) return true;
        }
        return false;
    }

    struct PnPair { uint32_t phi; uint32_t delta; uint8_t mate_dist; };

    PnPair mid(int ply, uint32_t th_phi, uint32_t th_delta) {
        if (aborted) return {1U, 1U, 250};
        if ((nodes_searched & 255ULL) == 0) {
            if (nodes_searched >= node_budget ||
                STOP_SEARCH.load(std::memory_order_relaxed) ||
                (steady_ns() - start_ns) >= time_budget_ns) {
                aborted = true;
                return {1U, 1U, 250};
            }
        }
        nodes_searched++;

        const U64 cur_key = work_board.zobrist_key ^ ply_salt(ply);
        if (ply > 0 && is_draw_or_cycle(ply)) {
            return {INF_PN, 0U, 250};
        }

        const bool is_or = ((ply & 1) == 0);
        const bool in_chk = work_board.in_check(work_board.side);

        MoveList ml;
        generate_pseudo_moves<GEN_ALL>(work_board, ml);

        Child children[256];
        int child_cnt = 0;

        if (!is_or) {
            for (int i = 0; i < ml.count; ++i) {
                Move m = ml.moves[i];
                UndoInfo u;
                if (!work_board.make_move(m, u)) continue;
                work_board.make_move_commit_undo(m, u);
                children[child_cnt++].m = m;
            }
            if (child_cnt == 0) {
                PnPair res = in_chk ? PnPair{0U, INF_PN, 0} : PnPair{INF_PN, 0U, 250};
                tt_put(cur_key, res.phi, res.delta, MOVE_NONE, res.mate_dist);
                return res;
            }
            if (ply >= max_plies) {
                tt_put(cur_key, INF_PN, 0U, MOVE_NONE, 250);
                return {INF_PN, 0U, 250};
            }
        } else {
            if (ply >= max_plies) {
                tt_put(cur_key, INF_PN, 0U, MOVE_NONE, 250);
                return {INF_PN, 0U, 250};
            }

            Move checks[256]{};
            int check_cnt = 0;
            Move others[256]{};
            int other_cnt = 0;
            int total_legal = 0;

            for (int i = 0; i < ml.count; ++i) {
                Move m = ml.moves[i];
                if (ply == 0 && allowed_root != nullptr && allowed_root_cnt > 0 &&
                    !allowed_contains(allowed_root, allowed_root_cnt, m)) {
                    continue;
                }
                UndoInfo u;
                if (!work_board.make_move(m, u)) continue;
                total_legal++;
                bool gc = work_board.in_check(work_board.side);
                if (gc && ply + 1 == max_plies && !has_any_legal_move(work_board)) {
                    work_board.make_move_commit_undo(m, u);
                    tt_put(cur_key, 0U, INF_PN, m, 1);
                    return {0U, INF_PN, 1};
                }
                work_board.make_move_commit_undo(m, u);
                if (gc) {
                    checks[check_cnt++] = m;
                } else if (allow_quiet_or && (max_plies - ply) <= 5) {
                    others[other_cnt++] = m;
                }
            }

            if (total_legal == 0 || ply + 1 == max_plies) {
                tt_put(cur_key, INF_PN, 0U, MOVE_NONE, 250);
                return {INF_PN, 0U, 250};
            }

            for (int i = 0; i < check_cnt; ++i) {
                children[child_cnt++].m = checks[i];
            }
            if (allow_quiet_or && (max_plies - ply) <= 5) {
                for (int i = 0; i < other_cnt && child_cnt < 48; ++i) {
                    if (move_is_tactical(others[i])) children[child_cnt++].m = others[i];
                }
                for (int i = 0; i < other_cnt && child_cnt < 48; ++i) {
                    if (!move_is_tactical(others[i])) children[child_cnt++].m = others[i];
                }
            }

            if (child_cnt == 0) {
                tt_put(cur_key, INF_PN, 0U, MOVE_NONE, 250);
                return {INF_PN, 0U, 250};
            }
        }

        for (int i = 0; i < child_cnt; ++i) {
            UndoInfo u;
            work_board.make_move(children[i].m, u);
            U64 c_key = work_board.zobrist_key ^ ply_salt(ply + 1);
            children[i].key = c_key;
            path_keys[ply + 1] = work_board.zobrist_key;

            uint32_t c_phi = 1U, c_delta = 1U;
            Move dummy = MOVE_NONE;
            uint8_t c_dist = 250;
            if (is_draw_or_cycle(ply + 1)) {
                c_phi = INF_PN;
                c_delta = 0U;
            } else if (tt_probe(c_key, c_phi, c_delta, dummy, c_dist)) {
                // Loaded from TT
            } else if (is_or) {
                int ev = count_legal_moves(work_board);
                if (ev == 0) {
                    if (work_board.in_check(work_board.side)) {
                        work_board.make_move_commit_undo(children[i].m, u);
                        tt_put(c_key, 0U, INF_PN, MOVE_NONE, 0);
                        tt_put(cur_key, 0U, INF_PN, children[i].m, 1);
                        return {0U, INF_PN, 1};
                    }
                    c_phi = INF_PN;
                    c_delta = 0U;
                } else if (ply + 1 >= max_plies) {
                    c_phi = INF_PN;
                    c_delta = 0U;
                } else {
                    c_phi = static_cast<uint32_t>(ev);
                    c_delta = 1U;
                }
            } else {
                if (ply + 1 >= max_plies) {
                    c_phi = INF_PN;
                    c_delta = 0U;
                } else {
                    c_phi = 1U;
                    c_delta = 1U;
                }
            }

            work_board.make_move_commit_undo(children[i].m, u);
            children[i].phi = c_phi;
            children[i].delta = c_delta;
            children[i].mate_dist = c_dist;
        }

        while (!aborted) {
            uint32_t phi_node = is_or ? INF_PN : 0U;
            uint32_t delta_node = is_or ? 0U : INF_PN;
            uint64_t sum_vals = 0;
            int best_i = 0;
            uint32_t best_val = INF_PN;
            uint32_t second_val = INF_PN;

            if (is_or) {
                for (int i = 0; i < child_cnt; ++i) {
                    if (children[i].phi < phi_node) phi_node = children[i].phi;
                    sum_vals += children[i].delta;
                    if (children[i].phi < best_val) {
                        second_val = best_val;
                        best_val = children[i].phi;
                        best_i = i;
                    } else if (children[i].phi < second_val) {
                        second_val = children[i].phi;
                    }
                }
                delta_node = static_cast<uint32_t>(std::min<uint64_t>(INF_PN, sum_vals));
            } else {
                for (int i = 0; i < child_cnt; ++i) {
                    sum_vals += children[i].phi;
                    if (children[i].delta < delta_node) delta_node = children[i].delta;
                    if (children[i].delta < best_val) {
                        second_val = best_val;
                        best_val = children[i].delta;
                        best_i = i;
                    } else if (children[i].delta < second_val) {
                        second_val = children[i].delta;
                    }
                }
                phi_node = static_cast<uint32_t>(std::min<uint64_t>(INF_PN, sum_vals));
            }

            uint8_t node_dist = 250;
            if (phi_node == 0U) {
                if (is_or) {
                    uint8_t min_d = 250;
                    for (int i = 0; i < child_cnt; ++i) {
                        if (children[i].phi == 0U && children[i].mate_dist < min_d) {
                            min_d = children[i].mate_dist;
                            best_i = i;
                        }
                    }
                    node_dist = static_cast<uint8_t>(std::min<int>(250, min_d + 1));
                } else {
                    uint8_t max_d = 0;
                    for (int i = 0; i < child_cnt; ++i) {
                        if (children[i].mate_dist >= max_d) {
                            max_d = children[i].mate_dist;
                            best_i = i;
                        }
                    }
                    node_dist = static_cast<uint8_t>(std::min<int>(250, max_d + 1));
                }
            }

            tt_put(cur_key, phi_node, delta_node, children[best_i].m, node_dist);

            if (phi_node == 0U || delta_node == 0U || phi_node >= th_phi || delta_node >= th_delta) {
                return {phi_node, delta_node, node_dist};
            }

            uint32_t c_th_phi = INF_PN;
            uint32_t c_th_delta = INF_PN;
            if (is_or) {
                uint32_t cap2 = (second_val >= INF_PN) ? INF_PN : (second_val + 1U);
                c_th_phi = std::min(th_phi, cap2);
                uint64_t other_d = sum_vals - children[best_i].delta;
                c_th_delta = (th_delta == INF_PN) ? INF_PN :
                    ((th_delta > other_d) ? static_cast<uint32_t>(std::min<uint64_t>(INF_PN, th_delta - other_d)) : 1U);
            } else {
                uint64_t other_p = sum_vals - children[best_i].phi;
                c_th_phi = (th_phi == INF_PN) ? INF_PN :
                    ((th_phi > other_p) ? static_cast<uint32_t>(std::min<uint64_t>(INF_PN, th_phi - other_p)) : 1U);
                uint32_t cap2 = (second_val >= INF_PN) ? INF_PN : (second_val + 1U);
                c_th_delta = std::min(th_delta, cap2);
            }

            UndoInfo u;
            work_board.make_move(children[best_i].m, u);
            path_keys[ply + 1] = work_board.zobrist_key;
            PnPair res = mid(ply + 1, c_th_phi, c_th_delta);
            work_board.make_move_commit_undo(children[best_i].m, u);

            children[best_i].phi = res.phi;
            children[best_i].delta = res.delta;
            children[best_i].mate_dist = res.mate_dist;
        }

        return {1U, 1U, 250};
    }

    bool extract_pv(const Board& root_board, int lim_plies, std::vector<Move>& out_pv) const {
        out_pv.clear();
        Board b = root_board;
        for (int ply = 0; ply < lim_plies; ++ply) {
            uint32_t p = 1, d = 1;
            Move bm = MOVE_NONE;
            uint8_t md = 250;
            if (!tt_probe(b.zobrist_key ^ ply_salt(ply), p, d, bm, md) || p != 0U || bm == MOVE_NONE) {
                break;
            }
            UndoInfo u;
            if (!b.make_move(bm, u)) break;
            out_pv.push_back(bm);
            if (b.in_check(b.side) && !has_any_legal_move(b)) {
                return true;
            }
        }
        out_pv.clear();
        return false;
    }

    bool run_pass(const Board& root_board, int target_plies, U64 rem_budget, int64_t rem_time_ns,
                  bool allow_quiet, const Move* allowed, int allowed_cnt,
                  std::vector<Move>& out_pv, U64& out_nodes) {
        if (tt.size() != TT_SIZE) tt.resize(TT_SIZE);
        std::fill(tt.begin(), tt.end(), TTEntry{});
        work_board = root_board;
        path_keys[0] = work_board.zobrist_key;
        max_plies = target_plies;
        allow_quiet_or = allow_quiet;
        allowed_root = allowed;
        allowed_root_cnt = allowed_cnt;
        nodes_searched = 0;
        node_budget = rem_budget;
        start_ns = steady_ns();
        time_budget_ns = rem_time_ns;
        aborted = false;

        PnPair res = mid(0, INF_PN, INF_PN);
        out_nodes += nodes_searched;
        if (!aborted && res.phi == 0U) {
            return extract_pv(root_board, target_plies, out_pv);
        }
        return false;
    }

public:
    bool solve(const Board& root_board, int target_max_plies, U64 total_budget, int64_t time_budget_ms,
               bool allow_quiet, const Move* allowed, int allowed_cnt,
               std::vector<Move>& out_pv, U64& out_nodes, bool guarantee_shortest = false) {
        out_pv.clear();
        out_nodes = 0;
        int capped_plies = std::clamp(target_max_plies, 1, 31);
        if ((capped_plies & 1) == 0) capped_plies = std::max(1, capped_plies - 1);

        int64_t deadline_ns = steady_ns() + std::max<int64_t>(1, time_budget_ms) * 1000000LL;

        if (guarantee_shortest) {
            for (int p = 1; p <= capped_plies; p += 2) {
                int64_t rem_ns = deadline_ns - steady_ns();
                if (rem_ns <= 100000LL || out_nodes >= total_budget || STOP_SEARCH.load(std::memory_order_relaxed)) {
                    break;
                }
                std::vector<Move> cand_pv;
                if (run_pass(root_board, p, total_budget - out_nodes, rem_ns, allow_quiet,
                             allowed, allowed_cnt, cand_pv, out_nodes)) {
                    out_pv = std::move(cand_pv);
                    return true;
                }
            }
            return false;
        }

        if (!run_pass(root_board, capped_plies, total_budget, std::max<int64_t>(1, time_budget_ms) * 1000000LL,
                      allow_quiet, allowed, allowed_cnt, out_pv, out_nodes)) {
            return false;
        }

        // Tighten any discovered mate down to the shortest proven forced mate
        for (int p = static_cast<int>(out_pv.size()) - 2; p >= 1; p -= 2) {
            int64_t rem_ns = deadline_ns - steady_ns();
            if (rem_ns <= 100000LL || out_nodes >= total_budget || STOP_SEARCH.load(std::memory_order_relaxed)) {
                break;
            }
            std::vector<Move> shorter_pv;
            if (run_pass(root_board, p, std::min<U64>(total_budget - out_nodes, 4000), rem_ns, allow_quiet,
                         allowed, allowed_cnt, shorter_pv, out_nodes)) {
                out_pv = std::move(shorter_pv);
            } else {
                break;
            }
        }
        return true;
    }
};

