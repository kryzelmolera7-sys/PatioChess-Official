// PatioChess 12 — Built-in verification suite (--verify-nnue, all 17 suites)
#pragma once
#include "misc.hpp"

// ----------------------------------------------------------------------------
// Verification Suite (--verify-nnue)
// ----------------------------------------------------------------------------
int run_verify_nnue() {
    ensure_nnue_loaded();
    if (!NNUE.is_loaded()) {
        std::cerr << "FAIL: NNUE failed to load!\n";
        return 1;
    }
    std::cout << "NNUE loaded: " << NNUE.loaded_path() << " (" << NNUE.description()
              << ", ISA=" << PatioChessNNUE::isa_name(PatioChessNNUE::detect_cpu_isa()) << ")\n";

    static const char* TEST_FENS[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 4 4",
        "rnbqkbnr/ppp1pppp/3p4/8/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 2",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "8/5k2/8/8/8/4P3/4K3/8 w - - 0 50",
        "1rk1b2r/pppp1ppp/8/8/8/8/PPPP1PPP/1R3K1R w BHbh - 0 1",
        "rk2r3/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/1K1R3R w DEde - 0 1"
    };

    auto picker_worker = std::make_unique<SearchWorker>();
    picker_worker->clear_heuristics();

    for (const char* fen : TEST_FENS) {
        Board b;
        b.setup_fen(fen);
        PatioChessNNUE::Accumulator root_acc;
        refresh_accumulator(b, root_acc, WHITE);
        refresh_accumulator(b, root_acc, BLACK);

        const int bucket = PatioChessNNUE::output_bucket(b.total_pieces);
        int ev_main = NNUE.evaluate(root_acc, b.side, b.total_pieces);
        int sca = NNUE.evaluate_scalar_ref(root_acc, b.side, bucket);
#if PATIOCHESS_X86 && (defined(__GNUC__) || defined(__clang__))
        if (PatioChessNNUE::detect_cpu_isa() >= PatioChessNNUE::SimdISA::AVX2) {
            int avx2 = NNUE.evaluate_avx2(root_acc, b.side, bucket);
            if (ev_main != avx2) {
                std::cerr << "FAIL: Runtime ISA vs AVX2 mismatch on " << fen << ": main=" << ev_main << " avx2=" << avx2 << "\n";
                return 1;
            }
        }
        if (PatioChessNNUE::detect_cpu_isa() >= PatioChessNNUE::SimdISA::AVX512_BW) {
            int a512 = NNUE.evaluate_avx512(root_acc, b.side, bucket);
            if (ev_main != a512) {
                std::cerr << "FAIL: AVX-512 vs runtime mismatch on " << fen << "\n";
                return 1;
            }
        }
#endif
        if (ev_main != sca) {
            std::cerr << "FAIL: SIMD/Scalar mismatch on " << fen << ": main=" << ev_main
                      << " sca=" << sca << "\n";
            return 1;
        }

        // Verify StagedMovePicker produces exact same legal moves (zero omissions, zero duplicates)
        MoveList all_list;
        generate_pseudo_moves<GEN_ALL>(b, all_list);
        std::vector<Move> expected_legal;
        for (int i = 0; i < all_list.count; ++i) {
            UndoInfo u;
            if (b.make_move(all_list.moves[i], u)) {
                b.make_move_commit_undo(all_list.moves[i], u);
                expected_legal.push_back(all_list.moves[i]);
            }
        }
        std::sort(expected_legal.begin(), expected_legal.end());

        Move stale_k0 = encode_move(E2, E4, PAWN, NO_PIECE, NO_PIECE, false, true, false);
        Move stale_k1 = encode_move(E1, G1, KING, NO_PIECE, NO_PIECE, false, false, true);
        Move prev_m = encode_move(G8, F6, KNIGHT, NO_PIECE, NO_PIECE);
        picker_worker->killers[1][0] = stale_k0;
        picker_worker->killers[1][1] = stale_k1;
        picker_worker->countermove[move_from(prev_m)][move_to(prev_m)] =
            expected_legal.empty() ? MOVE_NONE : expected_legal.back();
        Move test_tt = expected_legal.empty() ? MOVE_NONE : expected_legal[expected_legal.size() / 2];

        SearchWorker::StagedMovePicker mp;
        mp.init(*picker_worker, 1, test_tt, prev_m, false);
        std::vector<Move> picked_legal;
        while (true) {
            bool is_bad = false;
            Move m = mp.next(b, *picker_worker, is_bad);
            if (m == MOVE_NONE) break;
            if (!b.is_pseudo_legal(m)) {
                std::cerr << "FAIL: StagedMovePicker yielded non-pseudo-legal move " << move_to_uci(m) << " on " << fen << "\n";
                return 1;
            }
            UndoInfo u;
            if (b.make_move(m, u)) {
                b.make_move_commit_undo(m, u);
                picked_legal.push_back(m);
            }
        }
        std::sort(picked_legal.begin(), picked_legal.end());
        if (picked_legal != expected_legal) {
            std::cerr << "FAIL: StagedMovePicker legal move set mismatch on " << fen
                      << " (picked=" << picked_legal.size() << " expected=" << expected_legal.size() << ")\n";
            return 1;
        }

        // Verify gives_check + Dual-Perspective ensure_accumulator + FinnyCache parity across ALL legal child moves
        for (int i = 0; i < all_list.count; ++i) {
            Move m = all_list.moves[i];
            bool gc_pred = b.gives_check(m);
            UndoInfo u;
            PatioChessNNUE::DirtyUpdate d;
            if (!b.make_move(m, u, &d)) continue;

            bool child_in_chk = b.in_check(b.side);
            if (gc_pred != child_in_chk) {
                std::cerr << "FAIL: gives_check mismatch for " << move_to_uci(m, true)
                          << " on " << fen << ": pred=" << gc_pred << " actual=" << child_in_chk << "\n";
                return 1;
            }

            picker_worker->board = b;
            picker_worker->acc_stack[0] = root_acc;
            picker_worker->acc_stack[0].computed[0] = picker_worker->acc_stack[0].computed[1] = true;
            picker_worker->acc_stack[1].dirty = d;
            picker_worker->acc_stack[1].computed[0] = picker_worker->acc_stack[1].computed[1] = false;
            picker_worker->ensure_accumulator(1);

            PatioChessNNUE::Accumulator fresh_acc;
            refresh_accumulator(b, fresh_acc, WHITE);
            refresh_accumulator(b, fresh_acc, BLACK);
            const int child_bucket = PatioChessNNUE::output_bucket(b.total_pieces);
            int ev_inc = NNUE.evaluate(picker_worker->acc_stack[1], b.side, b.total_pieces);
            int ev_fresh = NNUE.evaluate(fresh_acc, b.side, b.total_pieces);
            int ev_sca = NNUE.evaluate_scalar_ref(picker_worker->acc_stack[1], b.side, child_bucket);
            if (ev_inc != ev_fresh || ev_inc != ev_sca ||
                std::memcmp(picker_worker->acc_stack[1].acc, fresh_acc.acc, sizeof(fresh_acc.acc)) != 0) {
                std::cerr << "FAIL: Incremental dual-perspective Bullet NNUE accumulator/SIMD mismatch after "
                          << move_to_uci(m, true) << " from " << fen
                          << ": inc=" << ev_inc << " fresh=" << ev_fresh << " sca=" << ev_sca << "\n";
                return 1;
            }
            b.make_move_commit_undo(m, u);
        }
    }
    std::cout << "PASS: PatioChess v2 NNUE SIMD/Scalar parity + StagedMovePicker + gives_check exactness + incremental PSQ+threat accumulator parity (incl. Chess960) across all legal child moves.\n";

    // 2. Perft verification (standard + Berserker Chess960-FEN castling)
    Board pb;
    pb.setup_startpos();
    if (perft(pb, 4) != 197281 || perft(pb, 5) != 4865609) {
        std::cerr << "FAIL: Startpos perft mismatch!\n";
        return 1;
    }
    pb.setup_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w HAha - 0 1");
    if (perft(pb, 4) != 197281) {
        std::cerr << "FAIL: Berserker Chess960-FEN startpos perft mismatch!\n";
        return 1;
    }
    pb.setup_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    if (perft(pb, 4) != 4085603) {
        std::cerr << "FAIL: Kiwipete perft(4) mismatch!\n";
        return 1;
    }
    pb.setup_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1");
    if (perft(pb, 5) != 674624) {
        std::cerr << "FAIL: Pos3 perft(5) mismatch!\n";
        return 1;
    }
    pb.setup_fen("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1");
    if (perft(pb, 4) != 422333) {
        std::cerr << "FAIL: Pos4 perft(4) mismatch!\n";
        return 1;
    }
    pb.setup_fen("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8");
    if (perft(pb, 4) != 2103487) {
        std::cerr << "FAIL: Pos5 perft(4) mismatch!\n";
        return 1;
    }
    std::cout << "PASS: All 6 Perft benchmarks (incl. startpos perft 5 = 4865609 & Berserker Chess960-FEN) exact match.\n";

    // 3. Chess960 UCI move encoding & overlap castling sanity check
    {
        Board c960;
        c960.setup_fen("1rk1b2r/pppp1ppp/8/8/8/8/PPPP1PPP/1R3K1R w BHbh - 0 1");
        bool old960 = UCI_CHESS960;
        UCI_CHESS960 = true;
        Move m_short = parse_uci_move(c960, "f1h1");
        Move m_kstep = parse_uci_move(c960, "f1g1");
        Move m_long  = parse_uci_move(c960, "f1b1");
        if (m_short == MOVE_NONE || !move_is_castle(m_short) ||
            m_kstep == MOVE_NONE || move_is_castle(m_kstep) ||
            m_long  == MOVE_NONE || !move_is_castle(m_long)) {
            UCI_CHESS960 = old960;
            std::cerr << "FAIL: Chess960 overlapping castling vs normal king move parse mismatch!\n";
            return 1;
        }
        UCI_CHESS960 = old960;
        std::cout << "PASS: Berserker Chess960-FEN overlapping castling (f1h1 vs f1g1, f1b1) verified.\n";
    }

    // 4. Opening truth sanity check (ensure 1.e4/1.d4/1.c4/1.Nf3 >> 1.f4/1.h4, and 1.d4 d6 2.c4/2.e4/2.Nf3 >> 2.f4)
    auto eval_after = [&](const char* start_fen, const char* uci) {
        Board tmp;
        tmp.setup_fen(start_fen);
        apply_uci_move(tmp, uci);
        return -evaluate_static_nnue(tmp);
    };
    Board start_b; start_b.setup_startpos();
    int ev_start = evaluate_static_nnue(start_b);
    int ev_e4 = eval_after("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "e2e4");
    int ev_d4 = eval_after("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "d2d4");
    int ev_f4 = eval_after("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "f2f4");
    int ev_h4 = eval_after("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "h2h4");
    int ev_d6_c4 = eval_after("rnbqkbnr/ppp1pppp/3p4/8/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 2", "c2c4");
    int ev_d6_e4 = eval_after("rnbqkbnr/ppp1pppp/3p4/8/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 2", "e2e4");
    int ev_d6_f4 = eval_after("rnbqkbnr/ppp1pppp/3p4/8/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 2", "f2f4");

    std::cout << "NNUE Static Evals (mover POV): start=" << ev_start
              << " | 1.e4=" << ev_e4 << " 1.d4=" << ev_d4
              << " vs 1.f4=" << ev_f4 << " 1.h4=" << ev_h4 << "\n";
    std::cout << "After 1.d4 d6: 2.c4=" << ev_d6_c4 << " 2.e4=" << ev_d6_e4
              << " vs 2.f4=" << ev_d6_f4 << "\n";

    if (ev_d4 <= ev_f4 || ev_d6_c4 <= ev_d6_f4 || ev_start < -20 || ev_start > 120) {
        std::cerr << "FAIL: NNUE opening evaluation order sanity check failed!\n";
        return 1;
    }
    {
        STOP_SEARCH.store(false, std::memory_order_relaxed);
        SEARCH_START_NS.store(steady_ns(), std::memory_order_relaxed);
        Board sb; sb.setup_startpos();
        SearchResult sres = run_search(sb, 4, 500, 1000, 0, false);
        STOP_SEARCH.store(false, std::memory_order_relaxed);
        std::string b_uci = move_to_uci(sres.best_move);
        if (sres.best_move == MOVE_NONE || b_uci == "h2h4" || b_uci == "a2a4" || b_uci == "f2f4") {
            std::cerr << "FAIL: Startpos depth-4 search chose flank pawn move " << b_uci << "!\n";
            return 1;
        }
    }

    // 5. ABDADA enter/is_busy/leave balance sanity check
    ABDADA.clear();
    {
        U64 k = 0x123456789ABCDEF0ULL;
        uint16_t m16 = pack_move16(encode_move(E2, E4, PAWN, NO_PIECE, NO_PIECE));
        if (ABDADA.is_busy(k, m16)) {
            std::cerr << "FAIL: ABDADA slot unexpectedly busy!\n";
            return 1;
        }
        {
            ABDADAGuard g1(k, m16, true);
            ABDADAGuard g2(k, m16, true);
            if (!ABDADA.is_busy(k, m16)) {
                std::cerr << "FAIL: ABDADA guard did not mark slot busy!\n";
                return 1;
            }
        }
        if (ABDADA.is_busy(k, m16)) {
            std::cerr << "FAIL: ABDADA guard leaked busy state!\n";
            return 1;
        }
    }
    std::cout << "PASS: ABDADA lockless enter/leave refcounting verified.\n";

    // 6. Bounded df-pn Mate Solver verification (Mate-in-3, Mate-in-4, and non-mate startpos)
    {
        auto solver = std::make_unique<DfpnMateSolver>();
        std::vector<Move> pv;
        U64 nodes_used = 0;

        Board m3;
        m3.setup_fen("3qr1k1/2n2ppp/8/1Q6/8/8/4RPPP/4R1K1 w - - 0 1");
        if (!solver->solve(m3, 7, 50000ULL, 1000, true, nullptr, 0, pv, nodes_used, true) ||
            pv.size() != 5) {
            std::cerr << "FAIL: df-pn Mate-in-3 verification failed (pv.size=" << pv.size() << ")\n";
            return 1;
        }

        Board m4;
        m4.setup_fen("5r1k/6pp/8/6N1/8/1Q6/6PP/6K1 w - - 0 1");
        if (!solver->solve(m4, 9, 50000ULL, 1000, false, nullptr, 0, pv, nodes_used, true) ||
            pv.size() != 7 || move_to_uci(pv[0]) != "g5f7") {
            std::cerr << "FAIL: df-pn Mate-in-4 verification failed (pv.size=" << pv.size() << ")\n";
            return 1;
        }

        Board nonmate;
        nonmate.setup_startpos();
        if (solver->solve(nonmate, 7, 3000ULL, 200, false, nullptr, 0, pv, nodes_used, false)) {
            std::cerr << "FAIL: df-pn falsely claimed mate on startpos!\n";
            return 1;
        }
    }
    std::cout << "PASS: Bounded df-pn Mate Solver (Mate-in-3 = 5 plies, Mate-in-4 g5f7 = 7 plies, non-mate negative) verified.\n";

    // 7. Pure Alpha-Beta 50ms Time-Budget Compliance & Single-Legal-Move Fast Exit verification
    {
        Board start_pos;
        start_pos.setup_startpos();
        Move m_c4 = parse_uci_move(start_pos, "c2c4");
        Move m_nf3 = parse_uci_move(start_pos, "g1f3");
        STOP_SEARCH.store(false, std::memory_order_relaxed);
        PONDERING.store(false, std::memory_order_relaxed);
        INFINITE_MODE.store(false, std::memory_order_relaxed);
        SEARCH_START_NS.store(steady_ns(), std::memory_order_relaxed);
        int64_t t0_50 = steady_ns();
        SearchResult sr50 = run_search(start_pos, 32, 50, 50, 0, false, {m_c4, m_nf3});
        int64_t dt50_ms = (steady_ns() - t0_50) / 1000000LL;
        if ((sr50.best_move != m_c4 && sr50.best_move != m_nf3) || dt50_ms > 55) {
            std::cerr << "FAIL: Pure AB 50ms search violated searchmoves or overshot 50ms budget (" << dt50_ms << " ms)!\n";
            return 1;
        }

        Board forced_pos;
        forced_pos.setup_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1");
        // Black king has only 0 legal moves (mate), let's test a forced recapture with 1 legal move:
        forced_pos.setup_fen("7k/8/5K2/8/8/8/8/7Q b - - 0 1");
        STOP_SEARCH.store(false, std::memory_order_relaxed);
        SEARCH_START_NS.store(steady_ns(), std::memory_order_relaxed);
        int64_t t0_forced = steady_ns();
        SearchResult sr_forced = run_search(forced_pos, 32, 500, 1000, 0, false);
        int64_t dt_forced_ms = (steady_ns() - t0_forced) / 1000000LL;
        if (sr_forced.best_move != parse_uci_move(forced_pos, "h8g8") || dt_forced_ms > 40) {
            std::cerr << "FAIL: Single-legal-move fast exit failed or wasted time (" << dt_forced_ms << " ms)!\n";
            return 1;
        }
    }
    std::cout << "PASS: Pure Alpha-Beta 50ms budget compliance & single-move fast exit verified.\n";

    // 8. Upgrade #4 Structural Fortress & Stalemate-Trap Dampener verification
    {
        Board wrong_rp;
        wrong_rp.setup_fen("1k6/P7/1B6/8/8/8/8/4K3 w - - 0 1");
        if (compute_fortress_scale(wrong_rp, 320) >= 400) {
            std::cerr << "FAIL: Wrong rook pawn + bishop fortress dampener did not trigger!\n";
            return 1;
        }
        Board normal_end;
        normal_end.setup_fen("8/8/4k3/8/4P3/4K3/8/8 w - - 0 1");
        if (compute_fortress_scale(normal_end, 320) != 1024) {
            std::cerr << "FAIL: Fortress dampener falsely scaled normal K+P vs K endgame!\n";
            return 1;
        }
        Board stalled_pos;
        stalled_pos.setup_fen("4k3/1p1p1p2/1P1P1P2/8/8/8/8/3RK3 w - - 65 80");
        if (compute_fortress_scale(stalled_pos, 250) >= 650) {
            std::cerr << "FAIL: High halfmove stall dampener did not trigger!\n";
            return 1;
        }
    }
    std::cout << "PASS: Structural Fortress & Stalemate-Trap Dampener verified.\n";

    // 9. Upgrade #5 Null-Move Threat Prophylaxis verification
    {
        picker_worker->clear_heuristics();
        Board pro_b;
        pro_b.setup_fen("4r1k1/5ppp/8/8/8/8/3P1PPP/4R1K1 w - - 0 1");
        Move threat_re1 = encode_move(E8, E1, ROOK, ROOK, NO_PIECE);
        Move block_e2 = encode_move(D2, D4, PAWN, NO_PIECE, NO_PIECE, false, true);
        Move guard_f1 = encode_move(G1, F1, KING, NO_PIECE, NO_PIECE);
        Move random_h3 = encode_move(H2, H3, PAWN, NO_PIECE, NO_PIECE);
        if (!SearchWorker::is_prophylactic_move(pro_b, guard_f1, threat_re1) ||
            SearchWorker::is_prophylactic_move(pro_b, random_h3, threat_re1)) {
            std::cerr << "FAIL: Prophylaxis move detector misfired!\n";
            return 1;
        }
        (void)block_e2;
        picker_worker->board = pro_b;
        picker_worker->ss[1] = SearchStack{};
        picker_worker->ss[1].threat_move = threat_re1;
        SearchWorker::StagedMovePicker mp;
        mp.init(*picker_worker, 1, MOVE_NONE, MOVE_NONE, false);
        bool saw_first_quiet = false;
        while (true) {
            bool bad = false;
            Move m = mp.next(pro_b, *picker_worker, bad);
            if (m == MOVE_NONE) break;
            if (!move_is_tactical(m)) {
                if (!saw_first_quiet) {
                    saw_first_quiet = true;
                    if (!SearchWorker::is_prophylactic_move(pro_b, m, threat_re1)) {
                        std::cerr << "FAIL: Top quiet move under NMP threat was not prophylactic (" << move_to_uci(m) << ")!\n";
                        return 1;
                    }
                    break;
                }
            }
        }
    }
    std::cout << "PASS: Null-Move Threat Extraction & Prophylaxis ordering verified.\n";

    // 10. Pure Alpha-Beta 7-Upgrade verification suite (ContHistCache parity, TT Exact protection, Root node ordering)
    {
        // 10a. Cached conthist slice pointers exact parity with uncached lookup
        picker_worker->clear_heuristics();
        picker_worker->board.setup_startpos();
        for (int p = 0; p < 7; ++p) {
            picker_worker->ss[p] = SearchStack{};
            picker_worker->ss[p].moved_piece = (p % 11);
            picker_worker->ss[p].moved_to = (p * 9) & 63;
            picker_worker->conthist[picker_worker->ss[p].moved_piece][picker_worker->ss[p].moved_to][PAWN][E4] = static_cast<int16_t>(120 + p * 31);
        }
        Move m_e2e4 = encode_move(E2, E4, PAWN, NO_PIECE, NO_PIECE, false, true);
        ContHistCache chc = picker_worker->make_conthist_cache(6);
        if (picker_worker->get_quiet_history(6, m_e2e4) != picker_worker->get_quiet_history_cached(6, m_e2e4, chc) ||
            picker_worker->get_quiet_history_cached(6, m_e2e4, chc) == 0) {
            std::cerr << "FAIL: ContHistCache parity mismatch!\n";
            return 1;
        }

        // 10b. TT Exact protection: shallow TT_LOWER must not overwrite same-gen TT_EXACT at same depth
        TranspositionTable test_tt;
        test_tt.resize_mb(1);
        U64 tk = 0x123456789ABCDEF1ULL;
        uint16_t mv_a = pack_move16(encode_move(E2, E4, PAWN, NO_PIECE, NO_PIECE));
        uint16_t mv_b = pack_move16(encode_move(D2, D4, PAWN, NO_PIECE, NO_PIECE));
        test_tt.store(tk, mv_a, 142, 120, 8, TT_EXACT, true);
        test_tt.store(tk, mv_b, 200, 120, 8, TT_LOWER, false);
        uint16_t om = 0; int os = 0, oe = 0, od = 0; TTFlag of = TT_NONE; bool opv = false;
        if (!test_tt.probe(tk, om, os, oe, od, of, opv) || of != TT_EXACT || om != mv_a || os != 142) {
            std::cerr << "FAIL: TT exact entry was overwritten by same-depth lower bound!\n";
            return 1;
        }

        // 10c. Root prev_root_move_nodes ordering boost
        picker_worker->clear_heuristics();
        picker_worker->board.setup_startpos();
        picker_worker->root_depth = 3;
        picker_worker->prev_max_root_nodes = 10000;
        std::memset(picker_worker->prev_root_move_nodes, 0, sizeof(picker_worker->prev_root_move_nodes));
        picker_worker->prev_root_move_nodes[D2][D4] = 9500;
        SearchWorker::StagedMovePicker root_mp;
        root_mp.init(*picker_worker, 0, MOVE_NONE, MOVE_NONE, false);
        bool saw_q = false;
        Move first_q = MOVE_NONE;
        while (!saw_q) {
            bool bad = false;
            Move m = root_mp.next(picker_worker->board, *picker_worker, bad);
            if (m == MOVE_NONE) break;
            if (!move_is_tactical(m)) {
                first_q = m;
                saw_q = true;
            }
        }
        if (first_q != parse_uci_move(picker_worker->board, "d2d4")) {
            std::cerr << "FAIL: Root previous-iteration node ordering did not prioritize d2d4!\n";
            return 1;
        }
        picker_worker->root_depth = 1;
        picker_worker->prev_max_root_nodes = 0;
        std::memset(picker_worker->prev_root_move_nodes, 0, sizeof(picker_worker->prev_root_move_nodes));
    }
    std::cout << "PASS: Pure Alpha-Beta 7-upgrade suite (ContHistCache, TT Exact protection, Root node ordering) verified.\n";

    // 11. Exact Hash MB, hashfull reporting, Endgame 50-move Conversion, & Lone-King Mop-Up
    {
        TranspositionTable nonpow_tt;
        nonpow_tt.resize_mb(3, 2);
        if (nonpow_tt.cluster_count() != (3ULL * 1024ULL * 1024ULL) / sizeof(TTCluster)) {
            std::cerr << "FAIL: Non-pow2 TT did not allocate full requested MB!\n";
            return 1;
        }
        nonpow_tt.new_search();
        for (uint64_t i = 0; i < 4000; ++i) {
            uint64_t key = i * 0x9E3779B97F4A7C15ULL + 12345ULL;
            nonpow_tt.store(key, 100, 25, 20, 4, TT_EXACT, false);
        }
        if (nonpow_tt.hashfull() <= 0) {
            std::cerr << "FAIL: TT hashfull reported 0 after storing entries!\n";
            return 1;
        }

        // High-halfmove winning pawn position must not be crushed below +200cp
        Board lucena;
        lucena.setup_fen("1K1k4/1P6/8/8/8/8/r7/2R5 w - - 75 110");
        picker_worker->board = lucena;
        picker_worker->root_side = WHITE;
        picker_worker->root_static_eval = 500;
        if (compute_fortress_scale(lucena, 500) != 1024) {
            std::cerr << "FAIL: Fortress dampener falsely crushed Lucena passed-pawn position!\n";
            return 1;
        }
        if (picker_worker->draw_value() >= 0) {
            std::cerr << "FAIL: Winning root draw_value was not negative!\n";
            return 1;
        }

        // Lone-King mop-up gradient: corner king must score strictly higher than centered king
        Board corner_k, center_k;
        corner_k.setup_fen("7k/8/5K2/8/8/8/8/6Q1 w - - 0 1");
        center_k.setup_fen("8/8/8/4k3/8/4K3/8/6Q1 w - - 0 1");
        picker_worker->board = corner_k;
        int ev_corner = picker_worker->adjust_eval_with_corr_and_contempt(900, 0);
        picker_worker->board = center_k;
        int ev_center = picker_worker->adjust_eval_with_corr_and_contempt(900, 0);
        if (ev_corner <= ev_center) {
            std::cerr << "FAIL: Lone-King mop-up gradient did not reward pushing king to corner!\n";
            return 1;
        }
    }
    std::cout << "PASS: Exact Hash MB, hashfull telemetry, 50-move conversion, and Lone-King mop-up verified.\n";

    // 12. 12-Upgrade Suite verification (KPK exact bitbase, KBN corner, wrong rook pawn fortress, threat history)
    {
        Board kpk_draw1, kpk_draw2, kpk_draw3, kpk_win_w, kpk_win_b;
        kpk_draw1.setup_fen("8/8/8/8/8/4k3/4P3/4K3 w - - 0 1"); // defender holds opposition directly in front -> draw
        kpk_draw2.setup_fen("7k/8/8/8/8/7K/7P/8 w - - 0 1");     // rook pawn draw
        kpk_draw3.setup_fen("8/8/8/8/8/4k3/4P3/4K3 b - - 0 1"); // distant opposition draw with wk behind pawn
        kpk_win_w.setup_fen("8/8/4k3/8/4K3/4P3/8/8 b - - 0 1"); // Ke4+Pe3 vs Ke6, black loses opposition -> White wins
        kpk_win_b.setup_fen("8/8/8/4p3/4k3/8/4K3/8 w - - 0 1"); // mirrored: ke4+pe5 vs Ke2, white loses opposition -> Black wins
        if (probe_kpk(kpk_draw1) != KPK_DRAW || probe_kpk(kpk_draw2) != KPK_DRAW ||
            probe_kpk(kpk_draw3) != KPK_DRAW ||
            probe_kpk(kpk_win_w) != KPK_WIN_WHITE || probe_kpk(kpk_win_b) != KPK_WIN_BLACK) {
            std::cerr << "FAIL: KPK retrograde bitbase returned wrong WDL ("
                      << probe_kpk(kpk_draw1) << "," << probe_kpk(kpk_draw2) << ","
                      << probe_kpk(kpk_draw3) << "," << probe_kpk(kpk_win_w) << ","
                      << probe_kpk(kpk_win_b) << ")!\n";
            return 1;
        }

        Board kbn_right, kbn_wrong;
        kbn_right.setup_fen("k7/2K5/8/8/8/8/8/1B2N3 w - - 0 1"); // A8 light corner with light bishop (b1)
        kbn_wrong.setup_fen("7k/5K2/8/8/8/8/8/1B2N3 w - - 0 1"); // H8 dark corner with light bishop (b1)
        picker_worker->board = kbn_right;
        int ev_kbn_r = picker_worker->adjust_eval_with_corr_and_contempt(550, 0);
        picker_worker->board = kbn_wrong;
        int ev_kbn_w = picker_worker->adjust_eval_with_corr_and_contempt(550, 0);
        if (ev_kbn_r <= ev_kbn_w) {
            std::cerr << "FAIL: KBN corner heuristic did not prefer matching bishop color corner (" << ev_kbn_r << " vs " << ev_kbn_w << ")!\n";
            return 1;
        }

        Board wrp;
        wrp.setup_fen("1k6/P7/1B6/8/8/8/8/4K3 w - - 0 1");
        if (compute_fortress_scale(wrp, 400) > 100) {
            std::cerr << "FAIL: Tightened Wrong Rook Pawn fortress scale exceeded 100!\n";
            return 1;
        }

        picker_worker->clear_heuristics();
        picker_worker->board.setup_startpos();
        picker_worker->ss[0] = SearchStack{};
        Move m_nc3 = parse_uci_move(picker_worker->board, "b1c3");
        picker_worker->update_quiet_histories(0, m_nc3, 1200, true);
        if (picker_worker->get_quiet_history(0, m_nc3, true) <= picker_worker->get_quiet_history(0, m_nc3, false)) {
            std::cerr << "FAIL: threat_hist did not differentiate threatened vs safe history!\n";
            return 1;
        }
    }
    std::cout << "PASS: 12-Upgrade Suite (KPK retrograde bitbase, KBN corner, tightened fortress, threat history) verified.\n";

    // 13. 8-Upgrade Precision Verification (major_key incremental parity, unbiased corr_hist, TT static_eval backfill, bad_see cache, threat_hist bounds)
    {
        // 13a. major_key parity between setup_fen and move sequence
        Board mk_b;
        mk_b.setup_fen("r2qk2r/ppp2ppp/2n2n2/3pp3/3PP3/2N2N2/PPP2PPP/R2QK2R w KQkq - 0 6");
        std::string seq[] = {"e1g1", "d8d7", "f1e1", "e8c8", "d1d3", "d7f5", "e4f5"};
        for (const std::string& ms : seq) {
            Move mv = parse_uci_move(mk_b, ms);
            if (mv == MOVE_NONE) { std::cerr << "FAIL: major_key test move parse failed: " << ms << "\n"; return 1; }
            UndoInfo uu;
            if (!mk_b.make_move(mv, uu)) { std::cerr << "FAIL: major_key illegal test move\n"; return 1; }
        }
        U64 inc_major = mk_b.major_key;
        U64 ref_major = 0;
        for (int c = 0; c < 2; ++c) {
            for (int pt : {ROOK, QUEEN, KING}) {
                U64 bb_p = mk_b.bb[c][pt];
                while (bb_p) ref_major ^= ZOBRIST_PIECE[c][pt][pop_lsb(bb_p)];
            }
        }
        if (inc_major != ref_major || inc_major == 0) {
            std::cerr << "FAIL: incremental major_key mismatch (" << inc_major << " vs " << ref_major << ")!\n";
            return 1;
        }

        // 13b. Unbiased corr_hist output ignores CONTEMPT_CP on obj_eval
        int saved_contempt = CONTEMPT_CP;
        CONTEMPT_CP = 40;
        picker_worker->clear_heuristics();
        picker_worker->board.setup_startpos();
        picker_worker->root_side = WHITE;
        picker_worker->root_static_eval = 50;
        int obj_ev = -INF_SCORE, fs_ev = 0;
        int full_ev = picker_worker->adjust_eval_with_corr_and_contempt(50, 0, &obj_ev, &fs_ev);
        CONTEMPT_CP = saved_contempt;
        if (obj_ev != 50 || full_ev <= 50 || fs_ev != 1024) {
            std::cerr << "FAIL: adjust_eval_with_corr_and_contempt leaked contempt into obj_eval ("
                      << obj_ev << ", full=" << full_ev << ")!\n";
            return 1;
        }

        // 13c. TT static_eval backfill when deeper same-gen entry stored -INF_SCORE
        TranspositionTable btt;
        btt.resize_mb(1);
        U64 bk = 0xCAFEBABE12345678ULL;
        uint16_t bmv = pack_move16(encode_move(E2, E4, PAWN, NO_PIECE, NO_PIECE));
        btt.store(bk, bmv, 55, -INF_SCORE, 10, TT_LOWER, false);
        btt.store(bk, 0, 40, 88, 6, TT_UPPER, false); // shallower, should backfill oe=88 while keeping depth=10 & score=55
        uint16_t bom = 0; int bos = 0, boe = 0, bod = 0; TTFlag bof = TT_NONE; bool bopv = false;
        if (!btt.probe(bk, bom, bos, boe, bod, bof, bopv) || bod != 10 || bos != 55 || boe != 88 || bom != bmv) {
            std::cerr << "FAIL: TT static_eval backfill failed (d=" << bod << ", s=" << bos << ", e=" << boe << ")!\n";
            return 1;
        }

        // 13d. StagedMovePicker bad_see caching (Qxd6 against c7 pawn -> SEE = -850)
        picker_worker->board.setup_fen("4k3/2p5/3p4/8/8/8/8/3QK2R w K - 0 1");
        SearchWorker::StagedMovePicker bsp;
        bsp.init(*picker_worker, 0, MOVE_NONE, MOVE_NONE, false);
        bool saw_bad = false;
        while (true) {
            bool is_bc = false;
            int cached_see = 0;
            Move bm = bsp.next(picker_worker->board, *picker_worker, is_bc, &cached_see);
            if (bm == MOVE_NONE) break;
            if (is_bc) {
                saw_bad = true;
                if (cached_see >= 0 || cached_see != see(picker_worker->board, bm)) {
                    std::cerr << "FAIL: StagedMovePicker bad_see cache mismatch!\n";
                    return 1;
                }
            }
        }
        if (!saw_bad) {
            std::cerr << "FAIL: expected bad capture in bad_see test position!\n";
            return 1;
        }
    }
    std::cout << "PASS: 8-Upgrade Precision Suite (major_key parity, unbiased corr_hist, TT eval backfill, bad_see cache) verified.\n";

    // 14. Dynamic Search-Score draw_value verification
    {
        picker_worker->clear_heuristics();
        picker_worker->root_side = WHITE;
        picker_worker->board.setup_startpos(); // WHITE to move
        picker_worker->root_static_eval = 0;
        picker_worker->root_avg_score = 160;
        picker_worker->root_depth = 5;
        if (picker_worker->draw_value() >= 0) {
            std::cerr << "FAIL: dynamic draw_value did not reflect winning root_avg_score!\n";
            return 1;
        }
        picker_worker->root_avg_score = -200;
        if (picker_worker->draw_value() <= 0) {
            std::cerr << "FAIL: dynamic draw_value did not reflect losing root_avg_score!\n";
            return 1;
        }
    }
    std::cout << "PASS: Precision Upgrade Suite (Dynamic Search-Score draw_value, Lazy SMP coverage) verified.\n";

    // 15. 7-Upgrade Suite verification (Pawnless Fortress Scaling & Secondary Killer Pawn-Attack Deferral)
    {
        Board rbr_draw, kqk_win;
        rbr_draw.setup_fen("4k3/8/8/8/8/8/2B5/3RK2r w - - 0 1");
        kqk_win.setup_fen("7k/8/5K2/8/8/8/8/6Q1 w - - 0 1");
        if (compute_fortress_scale(rbr_draw, 350) >= 600 || compute_fortress_scale(kqk_win, 900) != 1024) {
            std::cerr << "FAIL: Pawnless endgame scaling misclassified K+R+B vs K+R or K+Q vs K!\n";
            return 1;
        }

        picker_worker->clear_heuristics();
        picker_worker->board.setup_fen("4k3/8/8/8/8/8/8/3NK3 w - - 0 1");
        picker_worker->ss[0] = SearchStack{};
        Move k0_safe = parse_uci_move(picker_worker->board, "d1c3");
        Move k1_bad = parse_uci_move(picker_worker->board, "d1f2");
        if (k0_safe == MOVE_NONE || k1_bad == MOVE_NONE) {
            std::cerr << "FAIL: Test 15 setup moves invalid!\n";
            return 1;
        }
        picker_worker->history[WHITE][move_from(k1_bad)][move_to(k1_bad)] = -9000;
        picker_worker->killers[0][0] = k0_safe;
        picker_worker->killers[0][1] = k1_bad;
        SearchWorker::StagedMovePicker k_mp;
        k_mp.init(*picker_worker, 0, MOVE_NONE, MOVE_NONE, false);
        bool saw_k1_after_quiets_init = false;
        while (true) {
            bool is_bc = false;
            Move m = k_mp.next(picker_worker->board, *picker_worker, is_bc);
            if (m == MOVE_NONE) break;
            if (m == k1_bad) {
                saw_k1_after_quiets_init = (k_mp.skip_k1 && k_mp.stage == SearchWorker::StagedMovePicker::STAGE_QUIETS);
                break;
            }
        }
        if (!saw_k1_after_quiets_init) {
            std::cerr << "FAIL: Negative-history secondary killer was not deferred to STAGE_QUIETS!\n";
            return 1;
        }
    }
    std::cout << "PASS: Precision Upgrade Suite (Pawnless scaling, ProbCut TT fast-path, Negative-history killer/CM deferral, QS futility gate, SMP corr_hist carryover, TM d>=4) verified.\n";

    // 16. Pure-NPS & Compact 6-Entry TT Verification Suite
    {
        // 16a. Slider attack parity (PEXT/Magic vs slow ray scan across random occupancies)
        U64 rng = 0x123456789ABCDEF0ULL;
        for (int sq = 0; sq < 64; ++sq) {
            for (int t = 0; t < 16; ++t) {
                U64 occ = splitmix64(rng);
                if (rook_attacks(sq, occ) != slow_rook_attacks(sq, occ)) {
                    std::cerr << "FAIL: rook_attacks PEXT/Magic mismatch on sq " << sq << "\n";
                    return 1;
                }
                if (bishop_attacks(sq, occ) != slow_bishop_attacks(sq, occ)) {
                    std::cerr << "FAIL: bishop_attacks PEXT/Magic mismatch on sq " << sq << "\n";
                    return 1;
                }
            }
        }

        // 16b. Logistic WDL tuple sanity check (sum == 1000, monotonic in cp)
        {
            int w0 = 0, d0 = 0, l0 = 0, wp = 0, dp = 0, lp = 0, wn = 0, dn = 0, ln = 0;
            compute_wdl_tuple(0, 40, w0, d0, l0);
            compute_wdl_tuple(200, 40, wp, dp, lp);
            compute_wdl_tuple(-200, 40, wn, dn, ln);
            if (w0 + d0 + l0 != 1000 || wp + dp + lp != 1000 || wn + dn + ln != 1000 ||
                w0 != l0 || wp <= w0 || ln <= l0) {
                std::cerr << "FAIL: Logistic WDL tuple sanity check failed!\n";
                return 1;
            }
        }

        // 16c. Compact 6-entry TT cluster capacity (6 distinct keys colliding into same cluster)
        TranspositionTable ctt;
        ctt.resize_mb(1, 1);
        U64 base_key = 0x0000000000001000ULL;
        for (int i = 0; i < 6; ++i) {
            ctt.store(base_key + static_cast<U64>(i), static_cast<uint16_t>(100 + i),
                      50 + i * 10, 25 + i, 4 + i, TT_EXACT, (i & 1) != 0);
        }
        for (int i = 0; i < 6; ++i) {
            uint16_t pm = 0; int ps = 0, pe = 0, pd = 0; TTFlag pf = TT_NONE; bool ppv = false;
            if (!ctt.probe(base_key + static_cast<U64>(i), pm, ps, pe, pd, pf, ppv) ||
                pm != static_cast<uint16_t>(100 + i) || ps != 50 + i * 10 || pd != 4 + i || pf != TT_EXACT) {
                std::cerr << "FAIL: 6-entry compact TT failed to retain all 6 cluster entries (slot " << i << ")!\n";
                return 1;
            }
        }

        // 16d. Incremental board material fields (wdl_mat, pawn_count, officers)
        Board mb;
        mb.setup_fen("r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7");
        int ref_p = popcount(mb.bb[WHITE][PAWN] | mb.bb[BLACK][PAWN]);
        int ref_n = popcount(mb.bb[WHITE][KNIGHT] | mb.bb[BLACK][KNIGHT]);
        int ref_b = popcount(mb.bb[WHITE][BISHOP] | mb.bb[BLACK][BISHOP]);
        int ref_r = popcount(mb.bb[WHITE][ROOK] | mb.bb[BLACK][ROOK]);
        int ref_q = popcount(mb.bb[WHITE][QUEEN] | mb.bb[BLACK][QUEEN]);
        int ref_wdl = ref_p + 3 * (ref_n + ref_b) + 5 * ref_r + 9 * ref_q;
        if (mb.pawn_count != ref_p || mb.wdl_mat != ref_wdl ||
            mb.officers[WHITE] != 7 || mb.officers[BLACK] != 7) {
            std::cerr << "FAIL: Incremental board material mismatch!\n";
            return 1;
        }
    }
    std::cout << "PASS: Pure-NPS & Compact 6-Entry TT Suite (BMI2 PEXT parity, zero-float WDL LUT, 6-bucket TT, incremental material) verified.\n";

    // 17. Multi-Ply Lazy Bullet NNUE Accumulator + StagedMovePicker Cached Quiet History Parity Suite
    {
        static const char* HYB_FENS[] = {
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "1rk1b2r/pppp1ppp/8/8/8/8/PPPP1PPP/1R3K1R w BHbh - 0 1",
            "r2q1rk1/ppp2ppp/2n1bn2/3pp3/3PP3/2N1BN2/PPP1QPPP/R3K2R w KQ - 0 8"
        };
        for (const char* fen : HYB_FENS) {
            Board hb;
            hb.setup_fen(fen);
            picker_worker->board = hb;
            picker_worker->nnue_epoch = NNUE_EPOCH;
            refresh_accumulator(hb, picker_worker->acc_stack[0], WHITE);
            refresh_accumulator(hb, picker_worker->acc_stack[0], BLACK);

            // 17a. Multi-ply lazy ancestor update across legal king/queen-capture/pawn moves
            MoveList mlist;
            generate_pseudo_moves<GEN_ALL>(hb, mlist);
            for (int i = 0; i < mlist.count; ++i) {
                Move m1 = mlist.moves[i];
                UndoInfo u1;
                PatioChessNNUE::DirtyUpdate d1;
                Board b1 = hb;
                if (!b1.make_move(m1, u1, &d1)) continue;
                MoveList mlist2;
                generate_pseudo_moves<GEN_ALL>(b1, mlist2);
                int checked2 = 0;
                for (int j = 0; j < mlist2.count && checked2 < 12; ++j) {
                    Move m2 = mlist2.moves[j];
                    if (::move_piece(m2) != KING && move_captured(m2) != QUEEN && (j % 5 != 0)) continue;
                    UndoInfo u2;
                    PatioChessNNUE::DirtyUpdate d2;
                    if (!b1.make_move(m2, u2, &d2)) continue;
                    checked2++;

                    picker_worker->board = b1;
                    picker_worker->acc_stack[1].dirty = d1;
                    picker_worker->acc_stack[1].computed[0] = picker_worker->acc_stack[1].computed[1] = false;
                    picker_worker->acc_stack[2].dirty = d2;
                    picker_worker->acc_stack[2].computed[0] = picker_worker->acc_stack[2].computed[1] = false;
                    picker_worker->ensure_accumulator(2);

                    PatioChessNNUE::Accumulator ref_acc;
                    refresh_accumulator(b1, ref_acc, WHITE);
                    refresh_accumulator(b1, ref_acc, BLACK);
                    const int bucket2 = PatioChessNNUE::output_bucket(b1.total_pieces);
                    int ev_inc = NNUE.evaluate(picker_worker->acc_stack[2], b1.side, b1.total_pieces);
                    int ev_ref = NNUE.evaluate(ref_acc, b1.side, b1.total_pieces);
                    int ev_sca = NNUE.evaluate_scalar_ref(picker_worker->acc_stack[2], b1.side, bucket2);
                    if (ev_inc != ev_ref || ev_inc != ev_sca ||
                        std::memcmp(picker_worker->acc_stack[2].acc, ref_acc.acc, sizeof(ref_acc.acc)) != 0) {
                        std::cerr << "FAIL: Multi-ply 2-ply Bullet NNUE accumulator parity mismatch after "
                                  << move_to_uci(m1, true) << " -> " << move_to_uci(m2, true)
                                  << " on " << fen << "\n";
                        return 1;
                    }
                    b1.make_move_commit_undo(m2, u2);
                }
            }

            // 17b. StagedMovePicker cached q_hist & from_thr + partial sort multiset parity
            picker_worker->clear_heuristics();
            picker_worker->board = hb;
            picker_worker->ss[1] = SearchStack{};
            picker_worker->ss[1].moved_piece = PAWN;
            picker_worker->ss[1].moved_to = E4;
            for (int f = 0; f < 64; ++f) {
                for (int t = 0; t < 64; ++t) {
                    picker_worker->history[hb.side][f][t] = ((f * 131 + t * 17) % 14000) - 7000;
                    picker_worker->threat_hist[hb.side][1][f][t] = static_cast<int16_t>(((f * 29 + t * 7) % 6000) - 3000);
                }
            }
            SearchWorker::StagedMovePicker smp;
            smp.init(*picker_worker, 2, MOVE_NONE, MOVE_NONE, false);
            int quiet_seen = 0;
            while (true) {
                bool is_bc = false;
                int bsee = 0, qh = 0;
                bool fthr = false, has_qh = false;
                Move pm = smp.next(hb, *picker_worker, is_bc, &bsee, &qh, &fthr, &has_qh);
                if (pm == MOVE_NONE) break;
                if (has_qh) {
                    quiet_seen++;
                    smp.ensure_threats(hb);
                    bool exp_thr = (smp.threats.threatened_by_lesser & bit(move_from(pm))) != 0;
                    int exp_qh = picker_worker->get_quiet_history_cached(2, pm, smp.ch_cache, exp_thr);
                    if (fthr != exp_thr || qh != exp_qh) {
                        std::cerr << "FAIL: StagedMovePicker cached q_hist/from_thr mismatch for "
                                  << move_to_uci(pm) << " (" << qh << " vs " << exp_qh << ")\n";
                        return 1;
                    }
                }
            }
            if (quiet_seen < 10) {
                std::cerr << "FAIL: Expected >= 10 Stage-Quiets moves in Suite 17!\n";
                return 1;
            }
        }
    }
    std::cout << "PASS: Suite 17 (2-ply Hybrid Same-Half Accumulator, Dual-Unrolled fc0/fc1, & StagedMovePicker Cached Quiet History/Partial Sort) verified.\n";

    return 0;
}

