// PatioChess 12 — Core types, constants, move encoding, and MoveList
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include "nnue/nnue.hpp"

using U64 = uint64_t;

static constexpr int MAX_PLY = 128;
static constexpr int INF_SCORE = 32000;
static constexpr int MATE_SCORE = 30000;
static constexpr int MATE_BOUND = 29000;

enum Color : int { WHITE = 0, BLACK = 1 };
enum PieceType : int { PAWN = 0, KNIGHT = 1, BISHOP = 2, ROOK = 3, QUEEN = 4, KING = 5, NO_PIECE = 6 };
enum Square : int {
    A1, B1, C1, D1, E1, F1, G1, H1,
    A2, B2, C2, D2, E2, F2, G2, H2,
    A3, B3, C3, D3, E3, F3, G3, H3,
    A4, B4, C4, D4, E4, F4, G4, H4,
    A5, B5, C5, D5, E5, F5, G5, H5,
    A6, B6, C6, D6, E6, F6, G6, H6,
    A7, B7, C7, D7, E7, F7, G7, H7,
    A8, B8, C8, D8, E8, F8, G8, H8,
    SQ_NONE = 64
};

inline int file_of(int sq) { return sq & 7; }
inline int rank_of(int sq) { return sq >> 3; }
inline int make_sq(int f, int r) { return (r << 3) | f; }
inline U64 bit(int sq) { return 1ULL << sq; }
inline int popcount(U64 b) { return __builtin_popcountll(b); }
inline int lsb(U64 b) { return __builtin_ctzll(b); }
inline int msb(U64 b) { return 63 - __builtin_clzll(b); }
inline int pop_lsb(U64& b) {
    int s = lsb(b);
    b &= b - 1;
    return s;
}

// ----------------------------------------------------------------------------
// Move Encoding (32-bit packed)
// bits 0..5: from, 6..11: to, 12..14: piece, 15..17: captured,
// 18..20: promo, 21: ep, 22: double_push, 23: castle
// ----------------------------------------------------------------------------
using Move = uint32_t;
static constexpr Move MOVE_NONE = 0;

inline Move encode_move(int from, int to, int piece, int captured, int promo,
                        bool ep = false, bool dp = false, bool castle = false) {
    return static_cast<Move>(from) |
           (static_cast<Move>(to) << 6) |
           (static_cast<Move>(piece) << 12) |
           (static_cast<Move>(captured) << 15) |
           (static_cast<Move>(promo) << 18) |
           (static_cast<Move>(ep ? 1 : 0) << 21) |
           (static_cast<Move>(dp ? 1 : 0) << 22) |
           (static_cast<Move>(castle ? 1 : 0) << 23);
}

inline int move_from(Move m) { return m & 63; }
inline int move_to(Move m) { return (m >> 6) & 63; }
inline int move_piece(Move m) { return (m >> 12) & 7; }
inline int move_captured(Move m) { return (m >> 15) & 7; }
inline int move_promo(Move m) { return (m >> 18) & 7; }
inline bool move_is_ep(Move m) { return (m >> 21) & 1; }
inline bool move_is_dp(Move m) { return (m >> 22) & 1; }
inline bool move_is_castle(Move m) { return (m >> 23) & 1; }
inline bool move_is_capture(Move m) { return move_captured(m) != NO_PIECE; }
inline bool move_is_tactical(Move m) { return move_is_capture(m) || move_promo(m) != NO_PIECE; }

inline uint16_t pack_move16(Move m) {
    if (m == MOVE_NONE) return 0;
    return static_cast<uint16_t>(move_from(m) | (move_to(m) << 6) | (move_promo(m) << 12));
}

inline std::string square_to_str(int sq) {
    if (sq < 0 || sq >= 64) return "-";
    return std::string{static_cast<char>('a' + file_of(sq)), static_cast<char>('1' + rank_of(sq))};
}

inline int str_to_square(const std::string& s) {
    if (s.size() < 2) return SQ_NONE;
    int f = s[0] - 'a';
    int r = s[1] - '1';
    if (f < 0 || f > 7 || r < 0 || r > 7) return SQ_NONE;
    return make_sq(f, r);
}

static bool UCI_CHESS960 = false;
static bool UCI_DEBUG = false;
static bool UCI_PONDER_OPT = true;
static bool UCI_SHOW_WDL = false;
static bool UCI_ANALYSE_MODE = false;

inline std::string move_to_uci(Move m, bool chess960 = UCI_CHESS960) {
    if (m == MOVE_NONE) return "0000";
    int from = move_from(m);
    int to = move_to(m);
    if (move_is_castle(m)) {
        if (chess960) {
            return square_to_str(from) + square_to_str(to);
        }
        int r = rank_of(from);
        int k_to = (to > from) ? make_sq(6, r) : make_sq(2, r);
        return square_to_str(from) + square_to_str(k_to);
    }
    std::string s = square_to_str(from) + square_to_str(to);
    int p = move_promo(m);
    if (p == KNIGHT) s += 'n';
    else if (p == BISHOP) s += 'b';
    else if (p == ROOK) s += 'r';
    else if (p == QUEEN) s += 'q';
    return s;
}

struct MoveList {
    Move moves[256];
    int scores[256];
    int count = 0;
    inline void push(Move m) { moves[count++] = m; }
};

