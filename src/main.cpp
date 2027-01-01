/**
 * ============================================================================
 * PATIOCHESS 12: PURE ALPHA-BETA C++17 BITBOARD + BULLET SCReLU NNUE ENGINE
 * ============================================================================
 * Architecture:
 * - Native C++17 Bitboard UCI Chess Engine with BMI2 PEXT / Magic Bitboards (O(1) sliders)
 * - Auto-loading Pairwise King-Bucket + Threat NNUE
 *   (((768x10 + 66,864) -> 1024) x 2 -> 16, gen4_1024t_16b.nnue) with horizontal
 *   king-mirroring, int8 threat rows, AVX-512/AVX2/Scalar SIMD, incremental
 *   dual-perspective PSQ+threat accumulator updates, and HCE fallback
 * - Objective truth-seeking eval + Eval-Band & Sharpness Dynamic Contempt
 * - Search: 100% Pure Iterative Deepening PVS + Tight Aspiration Windows +
 *   Lazy SMP (ABDADA) Best-Thread Selection
 * - Modern Pruning & Extensions: Safe Check Extensions, Bad-Check LMR, IIR,
 *   CutNode/Improving RFP, Razoring, Verified NMP (lazy acc), ProbCut,
 *   Multi-Trigger Singular/Double/Negative Extensions + Multi-Cut, Futility,
 *   LMP, SEE & Capture-History Pruning, Tuned LMR, 1-Ply QS Checks
 * - Move Ordering & Learning: 64-byte 6-Bucket Cache-Aligned Lockless TT
 *   with Prefetching, Lazy Staged MovePicker, MVV-LVA + Capture History +
 *   X-Ray SEE, Killers, Countermove, Low-Ply History, 1/2/3/4/6-ply
 *   Continuation History, Pawn History, Threat-Evasion Bonuses, and Multi-Source
 *   Correction History
 * - Tournament UCI: High-res Move Overhead & phase-aware bullet/blitz/rapid
 *   time control, single-legal-move fast exit, MultiPV, UCI_Chess960, WDL
 * ============================================================================
 */


#include "selftest.hpp"

int main(int argc, char* argv[]) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    init_tables();
    ensure_workers(1);

    if (argc >= 2) {
        std::string arg1 = argv[1];
        if (arg1 == "--verify-nnue") {
            return run_verify_nnue();
        }
        if (arg1 == "--eval" && argc >= 3) {
            Board b;
            b.setup_fen(argv[2]);
            std::string mode = (argc >= 4) ? argv[3] : "nnue";
            if (mode == "hce") {
                std::cout << evaluate_hce(b) << "\n";
            } else {
                std::cout << evaluate_static_nnue(b) << "\n";
            }
            return 0;
        }
        if (arg1 == "--search" && argc >= 5) {
            Board b;
            b.setup_fen(argv[2]);
            int depth = std::clamp(safe_stoi(argv[3], 6), 1, MAX_PLY - 2);
            int64_t movetime = std::max<int64_t>(5, safe_stoll(argv[4], 100));
            if (argc >= 6) ensure_workers(safe_stoi(argv[5], 1));
            PONDERING.store(false, std::memory_order_relaxed);
            INFINITE_MODE.store(false, std::memory_order_relaxed);
            STOP_SEARCH.store(false, std::memory_order_relaxed);
            SEARCH_START_NS.store(steady_ns(), std::memory_order_relaxed);
            SearchResult res = run_search(b, depth, movetime, movetime, 0, false);
            std::cout << "BESTMOVE " << move_to_uci(res.best_move)
                      << " SCORE " << res.score
                      << " DEPTH " << res.depth
                      << " NODES " << res.nodes
                      << " NPS " << res.nps
                      << " PV";
            for (Move m : res.pv) std::cout << " " << move_to_uci(m);
            std::cout << "\n";
            return 0;
        }
    }

    Board board;
    board.setup_startpos();

    auto stop_and_join_search = [&]() {
        STOP_SEARCH.store(true, std::memory_order_release);
        if (SEARCH_DRIVER.joinable()) SEARCH_DRIVER.join();
    };

    auto finish_or_join_search = [&]() {
        if (INFINITE_MODE.load(std::memory_order_acquire) || PONDERING.load(std::memory_order_acquire)) {
            STOP_SEARCH.store(true, std::memory_order_release);
        }
        if (SEARCH_DRIVER.joinable()) SEARCH_DRIVER.join();
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream is(line);
        std::string cmd;
        if (!(is >> cmd)) continue;

        if (cmd == "uci") {
            stop_and_join_search();
            std::lock_guard<std::mutex> lk(STDOUT_MTX);
            std::cout << "id name PatioChess 12\n"
                      << "id author PatioChess Engine Team\n"
                      << "option name Hash type spin default 64 min 1 max 32768\n"
                      << "option name Clear Hash type button\n"
                      << "option name Threads type spin default 1 min 1 max 192\n"
                      << "option name MultiPV type spin default 1 min 1 max 64\n"
                      << "option name Ponder type check default true\n"
                      << "option name Move Overhead type spin default 10 min 0 max 2000\n"
                      << "option name Contempt type spin default 0 min -100 max 100\n"
                      << "option name UCI_Chess960 type check default false\n"
                      << "option name UCI_ShowWDL type check default false\n"
                      << "option name UCI_AnalyseMode type check default false\n"
                      << "option name UseNNUE type check default true\n"
                      << "option name AutoDownloadNNUE type check default false\n"
                      << "option name EvalFile type string default " << PatioChessNNUE::DEFAULT_NET_NAME << "\n"
                      << "option name SimdISA type combo default auto var auto var avx512_vnni var avx2 var scalar\n"
                      << "option name UseABDADA type check default true\n"
                      << "option name UseDfpn type check default true\n"
                      << "option name UseFortressDampener type check default true\n"
                      << "option name UseProphylaxis type check default true\n"
                      << "option name UseMultiSingular type check default true\n"
                      << "uciok\n" << std::flush;
        } else if (cmd == "debug") {
            std::string sub;
            is >> sub;
            UCI_DEBUG = (sub == "on" || sub == "true" || sub == "1");
            if (UCI_DEBUG) {
                std::lock_guard<std::mutex> lk(STDOUT_MTX);
                std::cout << "info string debug mode on\n" << std::flush;
            }
        } else if (cmd == "isready") {
            ensure_nnue_loaded();
            std::lock_guard<std::mutex> lk(STDOUT_MTX);
            std::cout << "readyok\n" << std::flush;
        } else if (cmd == "stop") {
            stop_and_join_search();
        } else if (cmd == "ponderhit") {
            if (PONDERING.load(std::memory_order_acquire)) {
                SEARCH_START_NS.store(steady_ns(), std::memory_order_release);
                PONDERING.store(false, std::memory_order_release);
            }
        } else if (cmd == "setoption") {
            stop_and_join_search();
            auto to_lower = [](std::string s) {
                for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                return s;
            };
            std::string tok, name, val;
            while (is >> tok) {
                if (to_lower(tok) == "name") {
                    name.clear();
                    while (is >> tok && to_lower(tok) != "value") {
                        if (!name.empty()) name += " ";
                        name += tok;
                    }
                    std::string lname = to_lower(name);
                    if (lname == "clear hash") {
                        TT.clear(std::max(1, NUM_THREADS));
                        ABDADA.clear();
                        if (UCI_DEBUG) {
                            std::lock_guard<std::mutex> lk(STDOUT_MTX);
                            std::cout << "info string hash cleared\n" << std::flush;
                        }
                    } else if (to_lower(tok) == "value") {
                        std::getline(is, val);
                        size_t first = val.find_first_not_of(" \t\r\n");
                        size_t last = val.find_last_not_of(" \t\r\n");
                        val = (first == std::string::npos) ? "" : val.substr(first, last - first + 1);
                        std::string lval = to_lower(val);
                        if (lname == "hash" && !val.empty()) {
                            TT.resize_mb(static_cast<size_t>(safe_stoull(val, 64)), std::max(1, NUM_THREADS));
                        } else if (lname == "threads" && !val.empty()) {
                            ensure_workers(safe_stoi(val, 1));
                        } else if (lname == "multipv" && !val.empty()) {
                            MULTIPV_OPT = std::clamp(safe_stoi(val, 1), 1, 64);
                        } else if (lname == "ponder") {
                            UCI_PONDER_OPT = (lval == "true" || lval == "1");
                        } else if (lname == "move overhead" && !val.empty()) {
                            MOVE_OVERHEAD_MS = std::clamp(safe_stoi(val, 10), 0, 2000);
                        } else if (lname == "contempt" && !val.empty()) {
                            CONTEMPT_CP = std::clamp(safe_stoi(val, 0), -100, 100);
                        } else if (lname == "uci_chess960") {
                            UCI_CHESS960 = (lval == "true" || lval == "1");
                        } else if (lname == "uci_showwdl") {
                            UCI_SHOW_WDL = (lval == "true" || lval == "1");
                        } else if (lname == "uci_analysemode") {
                            UCI_ANALYSE_MODE = (lval == "true" || lval == "1");
                        } else if (lname == "usennue") {
                            USE_NNUE = (lval == "true" || lval == "1");
                        } else if (lname == "autodownloadnnue") {
                            AUTO_DOWNLOAD_NNUE = false; // Strictly offline (CCRL compatible)
                        } else if (lname == "evalfile" && !val.empty()) {
                            std::lock_guard<std::mutex> lk(NNUE_MTX);
                            EVAL_FILE_OPT = val;
                            NNUE_INIT_ATTEMPTED = false;
                        } else if (lname == "simdisa") {
                            if (lval == "scalar") PatioChessNNUE::set_isa_preference(PatioChessNNUE::SimdISA::SCALAR);
                            else if (lval == "avx2") PatioChessNNUE::set_isa_preference(PatioChessNNUE::SimdISA::AVX2);
                            else if (lval == "avx512_vnni") PatioChessNNUE::set_isa_preference(PatioChessNNUE::SimdISA::AVX512_VNNI);
                            else PatioChessNNUE::set_isa_preference(PatioChessNNUE::SimdISA::AUTO);
                        } else if (lname == "useabdada") {
                            USE_ABDADA = (lval == "true" || lval == "1");
                        } else if (lname == "usedfpn") {
                            USE_DFPN = (lval == "true" || lval == "1");
                        } else if (lname == "usefortressdampener") {
                            USE_FORTRESS_DAMPENER = (lval == "true" || lval == "1");
                        } else if (lname == "useprophylaxis") {
                            USE_PROPHYLAXIS = (lval == "true" || lval == "1");
                        } else if (lname == "usemultisingular") {
                            USE_MULTI_SINGULAR = (lval == "true" || lval == "1");
                        }
                    }
                    break;
                }
            }
        } else if (cmd == "ucinewgame") {
            stop_and_join_search();
            TT.clear(std::max(1, NUM_THREADS));
            ABDADA.clear();
            for (int i = 0; i < WORKERS_COUNT; ++i) WORKERS[i].clear_heuristics();
            board.setup_startpos();
        } else if (cmd == "position") {
            stop_and_join_search();
            std::string sub;
            is >> sub;
            if (sub == "startpos") {
                board.setup_startpos();
                std::string tok;
                if (is >> tok && tok == "moves") {
                    std::string m_str;
                    while (is >> m_str) apply_uci_move(board, m_str);
                }
            } else if (sub == "fen") {
                std::string fen, tok;
                while (is >> tok && tok != "moves") {
                    if (!fen.empty()) fen += " ";
                    fen += tok;
                }
                board.setup_fen(fen);
                if (tok == "moves") {
                    std::string m_str;
                    while (is >> m_str) apply_uci_move(board, m_str);
                }
            }
        } else if (cmd == "go") {
            stop_and_join_search();

            int depth = 64;
            int mate_target = 0;
            int64_t movetime = -1;
            int64_t wtime = -1, btime = -1, winc = 0, binc = 0;
            int movestogo = 0;
            bool has_mtg = false;
            U64 nodes = 0;
            bool infinite = false;
            bool ponder = false;
            std::vector<Move> allowed_moves;

            auto is_go_kw = [](const std::string& t) {
                return t == "searchmoves" || t == "ponder" || t == "wtime" || t == "btime" ||
                       t == "winc" || t == "binc" || t == "movestogo" || t == "depth" ||
                       t == "nodes" || t == "mate" || t == "movetime" || t == "infinite";
            };

            std::string tok;
            bool reading_searchmoves = false;
            while (is >> tok) {
                if (reading_searchmoves) {
                    if (is_go_kw(tok)) {
                        reading_searchmoves = false;
                    } else {
                        Move parsed = parse_uci_move(board, tok);
                        if (parsed != MOVE_NONE) allowed_moves.push_back(parsed);
                        continue;
                    }
                }
                if (tok == "searchmoves") {
                    reading_searchmoves = true;
                } else if (tok == "ponder") {
                    ponder = true;
                } else if (tok == "depth") {
                    std::string v; if (is >> v) depth = std::clamp(safe_stoi(v, 64), 1, MAX_PLY - 2);
                } else if (tok == "mate") {
                    std::string v; if (is >> v) mate_target = std::clamp(safe_stoi(v, 0), 1, 15);
                } else if (tok == "movetime") {
                    std::string v; if (is >> v) movetime = safe_stoll(v, -1);
                } else if (tok == "wtime") {
                    std::string v; if (is >> v) wtime = safe_stoll(v, -1);
                } else if (tok == "btime") {
                    std::string v; if (is >> v) btime = safe_stoll(v, -1);
                } else if (tok == "winc") {
                    std::string v; if (is >> v) winc = safe_stoll(v, 0);
                } else if (tok == "binc") {
                    std::string v; if (is >> v) binc = safe_stoll(v, 0);
                } else if (tok == "movestogo") {
                    std::string v; if (is >> v) { movestogo = safe_stoi(v, 30); has_mtg = true; }
                } else if (tok == "nodes") {
                    std::string v; if (is >> v) nodes = safe_stoull(v, 0);
                } else if (tok == "infinite") {
                    infinite = true;
                }
            }

            int64_t soft_ms = 60000;
            int64_t hard_ms = 60000;
            if (infinite || ((depth < 64 || mate_target > 0) && movetime < 0 && wtime < 0 && btime < 0 && !ponder)) {
                soft_ms = 3600000;
                hard_ms = 3600000;
            } else if (movetime >= 0) {
                soft_ms = std::max<int64_t>(2, movetime);
                hard_ms = std::max<int64_t>(2, movetime);
            } else if (wtime >= 0 || btime >= 0) {
                int64_t my_time = (board.side == WHITE) ? wtime : btime;
                int64_t my_inc = (board.side == WHITE) ? winc : binc;
                int64_t overhead = std::min<int64_t>(MOVE_OVERHEAD_MS, std::max<int64_t>(0, my_time / 4));
                int64_t rem = std::max<int64_t>(2, my_time - overhead);
                if (my_time <= 0) {
                    soft_ms = 4;
                    hard_ms = 8;
                } else if (has_mtg) {
                    int64_t mtg = std::max(1, movestogo);
                    int64_t opt = rem / std::max<int64_t>(2, mtg + 1) + (my_inc * 7) / 10;
                    soft_ms = std::max<int64_t>(4, std::min(opt, (rem * 55) / 100));
                    hard_ms = std::max<int64_t>(8, std::min(soft_ms * 2, (rem * 75) / 100));
                } else {
                    int base_mtg = (my_inc == 0)
                        ? std::clamp(36 - std::min(10, board.fullmove_number / 4), 26, 38)
                        : std::clamp(28 - std::min(12, board.fullmove_number / 3) - (32 - board.total_pieces) / 5, 16, 28);
                    int64_t base = rem / base_mtg + (my_inc * 78) / 100;
                    if (board.fullmove_number <= 8 && rem > 1000) base = (base * 78) / 100;
                    else if (rem >= 60000 && board.fullmove_number >= 10 && board.fullmove_number <= 34) base = (base * 116) / 100;
                    else if (board.fullmove_number >= 10 && board.fullmove_number <= 28 && rem > 15000) base = (base * 112) / 100;
                    if (board.halfmove_clock >= 55 && board.total_pieces <= 10 && rem > 3000) base = (base * 118) / 100;
                    if (my_inc == 0 && rem < 5000) {
                        base = std::min(base, rem / 32);
                        soft_ms = std::max<int64_t>(3, std::min(base, (rem * 12) / 100));
                        hard_ms = std::max<int64_t>(6, std::min(soft_ms * 2, (rem * 20) / 100));
                    } else {
                        soft_ms = std::max<int64_t>(4, std::min(base, (rem * 26) / 100));
                        hard_ms = std::max<int64_t>(8, std::min((soft_ms * 5) / 2, (rem * 45) / 100));
                    }
                    if (hard_ms < soft_ms) hard_ms = soft_ms;
                }
            } else {
                soft_ms = 1000;
                hard_ms = 1000;
            }

            int64_t inc_for_side = (wtime >= 0 || btime >= 0) ? ((board.side == WHITE) ? winc : binc) : 0;
            bool tight_no_inc = (wtime >= 0 || btime >= 0) && !has_mtg && (inc_for_side == 0) && (hard_ms < 2500);

            int max_d = std::clamp(depth, 1, MAX_PLY - 2);
            PONDERING.store(ponder, std::memory_order_release);
            INFINITE_MODE.store(infinite, std::memory_order_release);
            STOP_SEARCH.store(false, std::memory_order_release);
            SEARCH_START_NS.store(steady_ns(), std::memory_order_release);

            SEARCH_DRIVER = std::thread([root_b = board, max_d, soft_ms, hard_ms, nodes, allowed_moves = std::move(allowed_moves), mate_target, tight_no_inc]() {
                run_search(root_b, max_d, soft_ms, hard_ms, nodes, true, allowed_moves, mate_target, tight_no_inc);
            });
        } else if (cmd == "d") {
            stop_and_join_search();
            std::lock_guard<std::mutex> lk(STDOUT_MTX);
            print_board_ascii(board);
            std::cout << std::flush;
        } else if (cmd == "flip") {
            stop_and_join_search();
            std::string fen = board_to_fen(board);
            size_t sp1 = fen.find(' ');
            if (sp1 != std::string::npos && sp1 + 1 < fen.size()) {
                fen[sp1 + 1] = (fen[sp1 + 1] == 'w') ? 'b' : 'w';
                // Clear en passant square after flipping side to move
                size_t sp2 = fen.find(' ', sp1 + 2);
                size_t sp3 = (sp2 != std::string::npos) ? fen.find(' ', sp2 + 1) : std::string::npos;
                size_t sp4 = (sp3 != std::string::npos) ? fen.find(' ', sp3 + 1) : std::string::npos;
                if (sp3 != std::string::npos && sp4 != std::string::npos) {
                    fen.replace(sp3 + 1, sp4 - sp3 - 1, "-");
                }
                board.setup_fen(fen);
            }
            std::lock_guard<std::mutex> lk(STDOUT_MTX);
            std::cout << "info string side flipped to " << (board.side == WHITE ? "white" : "black") << "\n" << std::flush;
        } else if (cmd == "legal" || cmd == "moves") {
            stop_and_join_search();
            MoveList list;
            generate_pseudo_moves<GEN_ALL>(board, list);
            std::lock_guard<std::mutex> lk(STDOUT_MTX);
            int cnt = 0;
            for (int i = 0; i < list.count; ++i) {
                UndoInfo u;
                if (board.make_move(list.moves[i], u)) {
                    board.make_move_commit_undo(list.moves[i], u);
                    if (cnt > 0) std::cout << ' ';
                    std::cout << move_to_uci(list.moves[i]);
                    cnt++;
                }
            }
            std::cout << "\nlegal count " << cnt << "\n" << std::flush;
        } else if (cmd == "perft") {
            stop_and_join_search();
            int d = 4;
            is >> d;
            d = std::clamp(d, 0, 7);
            auto t0 = std::chrono::steady_clock::now();
            U64 cnt = perft(board, d);
            auto ms = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count());
            std::lock_guard<std::mutex> lk(STDOUT_MTX);
            std::cout << "perft(" << d << ") = " << cnt << " nodes in " << ms << " ms ("
                      << (cnt * 1000ULL / static_cast<U64>(ms)) << " nps)\n" << std::flush;
        } else if (cmd == "divide") {
            stop_and_join_search();
            int d = 3;
            is >> d;
            std::lock_guard<std::mutex> lk(STDOUT_MTX);
            run_perft_divide(board, d);
        } else if (cmd == "eval") {
            stop_and_join_search();
            ensure_nnue_loaded();
            int nn_cp = evaluate_static_nnue(board);
            int hc_cp = evaluate_hce(board);
            int w_p = 0, d_p = 0, l_p = 0;
            compute_wdl_tuple(nn_cp, board.wdl_mat, w_p, d_p, l_p);
            std::lock_guard<std::mutex> lk(STDOUT_MTX);
            std::cout << "eval " << nn_cp << " cp (nnue=" << (NNUE.is_loaded() ? NNUE.loaded_path() : "fallback")
                      << ", hce=" << hc_cp << " cp, contempt=" << CONTEMPT_CP << " cp"
                      << ", wdl=" << w_p << "/" << d_p << "/" << l_p
                      << ", side=" << (board.side == WHITE ? "w" : "b")
                      << ", isa=" << PatioChessNNUE::isa_name(PatioChessNNUE::active_isa()) << ")\n" << std::flush;
        } else if (cmd == "bench") {
            stop_and_join_search();
            ensure_nnue_loaded();
            int bench_depth = 10;
            if (is >> bench_depth) bench_depth = std::clamp(bench_depth, 1, 16);
            static const char* BENCH_FENS[] = {
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 4 4",
                "r1b2rk1/pp1n1ppp/2p5/4q3/2P5/3B4/PP1QNPPP/R4RK1 w - - 0 15",
                "8/5k2/8/8/8/4P3/4K3/8 w - - 0 50"
            };
            PONDERING.store(false, std::memory_order_relaxed);
            INFINITE_MODE.store(false, std::memory_order_relaxed);
            U64 total = 0;
            auto t0 = std::chrono::steady_clock::now();
            for (const char* f : BENCH_FENS) {
                Board b;
                b.setup_fen(f);
                STOP_SEARCH.store(false, std::memory_order_relaxed);
                SEARCH_START_NS.store(steady_ns(), std::memory_order_relaxed);
                SearchResult sr = run_search(b, bench_depth, 5000, 5000, 0, true);
                total += sr.nodes;
            }
            auto ms = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count());
            std::lock_guard<std::mutex> lk(STDOUT_MTX);
            std::cout << "bench total nodes " << total << " in " << ms << " ms ("
                      << (total * 1000ULL / static_cast<U64>(ms)) << " nps, hashfull " << TT.hashfull() << ")\n" << std::flush;
        } else if (cmd == "help") {
            std::lock_guard<std::mutex> lk(STDOUT_MTX);
            std::cout << "PatioChess 12 UCI Toolkit Commands:\n"
                      << "  uci, debug [on|off], isready, setoption name <N> [value <V>], ucinewgame\n"
                      << "  position [startpos|fen <FEN>] [moves <m1> ...]\n"
                      << "  go [searchmoves ...|ponder|wtime|btime|winc|binc|movestogo|depth|nodes|mate|movetime|infinite]\n"
                      << "  stop, ponderhit, quit\n"
                      << "  d, eval, flip, legal, perft <d>, divide <d>, bench [d], help\n" << std::flush;
        } else if (cmd == "quit") {
            stop_and_join_search();
            break;
        }
    }

    finish_or_join_search();
    return 0;
}

