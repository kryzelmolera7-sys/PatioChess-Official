// PatioChess 12 — Pseudo-legal and legal move generation (All / Captures+QPromo / Quiets)
#pragma once
#include "position.hpp"

// ----------------------------------------------------------------------------
// Pseudo-Legal Move Generation & Validation (All / Captures+QPromo / Quiets)
// ----------------------------------------------------------------------------
enum GenMode : int { GEN_ALL = 0, GEN_CAPTURES = 1, GEN_QUIETS = 2 };

template <GenMode MODE>
void generate_pseudo_moves(const Board& b, MoveList& list) {
    list.count = 0;
    Color us = b.side;
    Color them = static_cast<Color>(us ^ 1);
    U64 enemy = b.occ[them];
    U64 empty = ~b.occ[2];

    U64 pawns = b.bb[us][PAWN];
    int push_dir = (us == WHITE) ? 8 : -8;
    int start_rank = (us == WHITE) ? 1 : 6;
    int promo_rank = (us == WHITE) ? 7 : 0;

    while (pawns) {
        int from = pop_lsb(pawns);
        int r = rank_of(from);

        U64 att = PAWN_ATTACKS[us][from] & enemy;
        while (att) {
            int to = pop_lsb(att);
            int cap = b.piece_on[to];
            if (rank_of(to) == promo_rank) {
                if constexpr (MODE == GEN_CAPTURES) {
                    list.push(encode_move(from, to, PAWN, cap, QUEEN));
                } else if constexpr (MODE == GEN_QUIETS) {
                    for (int p : {ROOK, BISHOP, KNIGHT})
                        list.push(encode_move(from, to, PAWN, cap, p));
                } else {
                    for (int p : {QUEEN, ROOK, BISHOP, KNIGHT})
                        list.push(encode_move(from, to, PAWN, cap, p));
                }
            } else if constexpr (MODE != GEN_QUIETS) {
                list.push(encode_move(from, to, PAWN, cap, NO_PIECE));
            }
        }

        if constexpr (MODE != GEN_QUIETS) {
            if (b.ep_square != SQ_NONE && (PAWN_ATTACKS[us][from] & bit(b.ep_square))) {
                list.push(encode_move(from, b.ep_square, PAWN, PAWN, NO_PIECE, true));
            }
        }

        int to1 = from + push_dir;
        if (empty & bit(to1)) {
            if (rank_of(to1) == promo_rank) {
                if constexpr (MODE == GEN_CAPTURES) {
                    list.push(encode_move(from, to1, PAWN, NO_PIECE, QUEEN));
                } else if constexpr (MODE == GEN_QUIETS) {
                    for (int p : {ROOK, BISHOP, KNIGHT})
                        list.push(encode_move(from, to1, PAWN, NO_PIECE, p));
                } else {
                    for (int p : {QUEEN, ROOK, BISHOP, KNIGHT})
                        list.push(encode_move(from, to1, PAWN, NO_PIECE, p));
                }
            } else if constexpr (MODE != GEN_CAPTURES) {
                list.push(encode_move(from, to1, PAWN, NO_PIECE, NO_PIECE));
                if (r == start_rank) {
                    int to2 = to1 + push_dir;
                    if (empty & bit(to2)) {
                        list.push(encode_move(from, to2, PAWN, NO_PIECE, NO_PIECE, false, true));
                    }
                }
            }
        }
    }

    U64 targets = (MODE == GEN_CAPTURES) ? enemy : (MODE == GEN_QUIETS ? empty : ~b.occ[us]);

    U64 knights = b.bb[us][KNIGHT];
    while (knights) {
        int from = pop_lsb(knights);
        U64 moves = KNIGHT_ATTACKS[from] & targets;
        while (moves) {
            int to = pop_lsb(moves);
            list.push(encode_move(from, to, KNIGHT, b.piece_on[to], NO_PIECE));
        }
    }

    U64 bishops = b.bb[us][BISHOP];
    while (bishops) {
        int from = pop_lsb(bishops);
        U64 moves = bishop_attacks(from, b.occ[2]) & targets;
        while (moves) {
            int to = pop_lsb(moves);
            list.push(encode_move(from, to, BISHOP, b.piece_on[to], NO_PIECE));
        }
    }

    U64 rooks = b.bb[us][ROOK];
    while (rooks) {
        int from = pop_lsb(rooks);
        U64 moves = rook_attacks(from, b.occ[2]) & targets;
        while (moves) {
            int to = pop_lsb(moves);
            list.push(encode_move(from, to, ROOK, b.piece_on[to], NO_PIECE));
        }
    }

    U64 queens = b.bb[us][QUEEN];
    while (queens) {
        int from = pop_lsb(queens);
        U64 moves = queen_attacks(from, b.occ[2]) & targets;
        while (moves) {
            int to = pop_lsb(moves);
            list.push(encode_move(from, to, QUEEN, b.piece_on[to], NO_PIECE));
        }
    }

    if (b.bb[us][KING]) {
        int ksq = lsb(b.bb[us][KING]);
        U64 moves = KING_ATTACKS[ksq] & targets;
        while (moves) {
            int to = pop_lsb(moves);
            list.push(encode_move(ksq, to, KING, b.piece_on[to], NO_PIECE));
        }

        if constexpr (MODE != GEN_CAPTURES) {
            int base = (us == WHITE) ? 0 : 2;
            for (int idx = base; idx <= base + 1; ++idx) {
                if (b.can_castle_rook(us, idx, ksq)) {
                    list.push(encode_move(ksq, b.castling_rooks[idx], KING, NO_PIECE, NO_PIECE, false, false, true));
                }
            }
        }
    }
}

static bool has_any_legal_move(Board& b) {
    MoveList list;
    generate_pseudo_moves<GEN_ALL>(b, list);
    for (int i = 0; i < list.count; ++i) {
        UndoInfo u;
        if (b.make_move(list.moves[i], u)) {
            b.make_move_commit_undo(list.moves[i], u);
            return true;
        }
    }
    return false;
}

