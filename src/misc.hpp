// PatioChess 12 — Perft, divide, FEN/ASCII board printing, WDL tuple, and safe parsing helpers
#pragma once
#include "search.hpp"

U64 perft(Board& b, int depth) {
    if (depth == 0) return 1;
    MoveList list;
    generate_pseudo_moves<GEN_ALL>(b, list);
    if (depth == 1) {
        U64 cnt = 0;
        for (int i = 0; i < list.count; ++i) {
            UndoInfo u;
            if (b.make_move(list.moves[i], u)) {
                b.make_move_commit_undo(list.moves[i], u);
                cnt++;
            }
        }
        return cnt;
    }
    U64 nodes = 0;
    for (int i = 0; i < list.count; ++i) {
        UndoInfo u;
        if (b.make_move(list.moves[i], u)) {
            nodes += perft(b, depth - 1);
            b.make_move_commit_undo(list.moves[i], u);
        }
    }
    return nodes;
}

Move parse_uci_move(Board& b, const std::string& m_str) {
    MoveList list;
    generate_pseudo_moves<GEN_ALL>(b, list);
    for (int i = 0; i < list.count; ++i) {
        Move m = list.moves[i];
        if (move_to_uci(m, UCI_CHESS960) == m_str) {
            UndoInfo u;
            if (b.make_move(m, u)) {
                b.make_move_commit_undo(m, u);
                return m;
            }
        }
    }
    for (int i = 0; i < list.count; ++i) {
        Move m = list.moves[i];
        if (move_is_castle(m) && (move_to_uci(m, true) == m_str || move_to_uci(m, false) == m_str)) {
            UndoInfo u;
            if (b.make_move(m, u)) {
                b.make_move_commit_undo(m, u);
                return m;
            }
        }
    }
    return MOVE_NONE;
}

bool apply_uci_move(Board& b, const std::string& m_str) {
    Move m = parse_uci_move(b, m_str);
    if (m == MOVE_NONE) return false;
    UndoInfo u;
    return b.make_move(m, u);
}

static std::string board_to_fen(const Board& b) {
    static constexpr char PC_CHAR[2][6] = {
        {'P', 'N', 'B', 'R', 'Q', 'K'},
        {'p', 'n', 'b', 'r', 'q', 'k'}
    };
    std::string fen;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            int sq = make_sq(f, r);
            int pt = b.piece_on[sq];
            int c = b.color_on[sq];
            if (pt == NO_PIECE || c < 0) {
                empty++;
            } else {
                if (empty > 0) { fen += static_cast<char>('0' + empty); empty = 0; }
                fen += PC_CHAR[c][pt];
            }
        }
        if (empty > 0) fen += static_cast<char>('0' + empty);
        if (r > 0) fen += '/';
    }
    fen += (b.side == WHITE) ? " w " : " b ";
    std::string cs;
    if (UCI_CHESS960) {
        if (b.castling & 1) cs += static_cast<char>('A' + file_of(b.castling_rooks[0]));
        if (b.castling & 2) cs += static_cast<char>('A' + file_of(b.castling_rooks[1]));
        if (b.castling & 4) cs += static_cast<char>('a' + file_of(b.castling_rooks[2]));
        if (b.castling & 8) cs += static_cast<char>('a' + file_of(b.castling_rooks[3]));
    } else {
        if (b.castling & 1) cs += 'K';
        if (b.castling & 2) cs += 'Q';
        if (b.castling & 4) cs += 'k';
        if (b.castling & 8) cs += 'q';
    }
    fen += cs.empty() ? "-" : cs;
    fen += ' ';
    fen += (b.ep_square != SQ_NONE) ? square_to_str(b.ep_square) : "-";
    fen += ' ';
    fen += std::to_string(b.halfmove_clock);
    fen += ' ';
    fen += std::to_string(b.fullmove_number);
    return fen;
}

static void print_board_ascii(const Board& b) {
    static constexpr char PC_CHAR[2][6] = {
        {'P', 'N', 'B', 'R', 'Q', 'K'},
        {'p', 'n', 'b', 'r', 'q', 'k'}
    };
    std::cout << "\n +---+---+---+---+---+---+---+---+\n";
    for (int r = 7; r >= 0; --r) {
        std::cout << " |";
        for (int f = 0; f < 8; ++f) {
            int sq = make_sq(f, r);
            int pt = b.piece_on[sq];
            int c = b.color_on[sq];
            char ch = (pt == NO_PIECE || c < 0) ? ' ' : PC_CHAR[c][pt];
            std::cout << ' ' << ch << " |";
        }
        std::cout << ' ' << (r + 1) << "\n +---+---+---+---+---+---+---+---+\n";
    }
    std::cout << "   a   b   c   d   e   f   g   h\n\n";
    std::cout << "Fen: " << board_to_fen(b) << "\n";
    std::cout << "Key: " << std::hex << std::uppercase << b.zobrist_key << std::dec << "\n";
    std::cout << "Side: " << (b.side == WHITE ? "white" : "black")
              << " | Pieces: " << b.total_pieces
              << " | WDLMat: " << b.wdl_mat << "\n";
}

static void compute_wdl_tuple(int score, int wdl_mat, int& w_p, int& d_p, int& l_p) {
    if (score >= MATE_BOUND) { w_p = 1000; d_p = 0; l_p = 0; return; }
    if (score <= -MATE_BOUND) { w_p = 0; d_p = 0; l_p = 1000; return; }
    double a = 90.0 + std::clamp(wdl_mat, 17, 78) * 1.15;
    double b_spread = 52.0;
    double x = static_cast<double>(score);
    double win_prob = 1.0 / (1.0 + std::exp((a - x) / b_spread));
    double loss_prob = 1.0 / (1.0 + std::exp((a + x) / b_spread));
    w_p = std::clamp(static_cast<int>(std::llround(win_prob * 1000.0)), 0, 1000);
    l_p = std::clamp(static_cast<int>(std::llround(loss_prob * 1000.0)), 0, 1000 - w_p);
    d_p = 1000 - w_p - l_p;
}

static void run_perft_divide(Board& b, int depth) {
    depth = std::clamp(depth, 1, 7);
    MoveList list;
    generate_pseudo_moves<GEN_ALL>(b, list);
    U64 total = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < list.count; ++i) {
        UndoInfo u;
        if (!b.make_move(list.moves[i], u)) continue;
        U64 nodes = (depth <= 1) ? 1ULL : perft(b, depth - 1);
        b.make_move_commit_undo(list.moves[i], u);
        std::cout << move_to_uci(list.moves[i]) << ": " << nodes << "\n";
        total += nodes;
    }
    auto ms = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count());
    std::cout << "\nNodes searched: " << total << " in " << ms << " ms ("
              << (total * 1000ULL / static_cast<U64>(ms)) << " nps)\n" << std::flush;
}


static inline int safe_stoi(const std::string& s, int fallback) {
    try { return std::stoi(s); } catch (...) { return fallback; }
}

static inline int64_t safe_stoll(const std::string& s, int64_t fallback) {
    try { return std::stoll(s); } catch (...) { return fallback; }
}

static inline uint64_t safe_stoull(const std::string& s, uint64_t fallback) {
    try { return std::stoull(s); } catch (...) { return fallback; }
}

