// PatioChess 12 — Board state, FEN/Chess960 parser, incremental make/unmake, gives_check, and attack detection
#pragma once
#include "bitboard.hpp"

// ----------------------------------------------------------------------------
// Board State + Incremental Make/Unmake + Pawn/Non-Pawn Keys
// ----------------------------------------------------------------------------
struct UndoInfo {
    int castling = 0;
    int ep_square = SQ_NONE;
    int halfmove_clock = 0;
    U64 zobrist_key = 0;
};

struct Board {
    U64 bb[2][6]{};
    U64 occ[3]{};
    int piece_on[64]{};
    int color_on[64]{};
    Color side = WHITE;
    int castling = 0;
    int castling_rooks[4]{H1, A1, H8, A8};
    int castling_mask[64]{};
    int ep_square = SQ_NONE;
    int halfmove_clock = 0;
    int fullmove_number = 1;
    int total_pieces = 0;
    int non_pawn_material[2]{};
    int officers[2]{};
    int wdl_mat = 0;
    int pawn_count = 0;
    U64 zobrist_key = 0;
    U64 pawn_key = 0;
    U64 nonpawn_key[2]{};
    U64 minor_key = 0;
    U64 major_key = 0;
    U64 rep_history[2048]{};
    int game_ply = 0;

    Board() { setup_startpos(); }

    void clear() {
        std::memset(bb, 0, sizeof(bb));
        std::memset(occ, 0, sizeof(occ));
        for (int i = 0; i < 64; ++i) {
            piece_on[i] = NO_PIECE;
            color_on[i] = -1;
            castling_mask[i] = 15;
        }
        castling_rooks[0] = H1;
        castling_rooks[1] = A1;
        castling_rooks[2] = H8;
        castling_rooks[3] = A8;
        side = WHITE;
        castling = 0;
        ep_square = SQ_NONE;
        halfmove_clock = 0;
        fullmove_number = 1;
        total_pieces = 0;
        non_pawn_material[0] = non_pawn_material[1] = 0;
        officers[0] = officers[1] = 0;
        wdl_mat = 0;
        pawn_count = 0;
        zobrist_key = 0;
        pawn_key = 0;
        nonpawn_key[0] = nonpawn_key[1] = 0;
        minor_key = 0;
        major_key = 0;
        game_ply = 0;
    }

    inline void put_piece(Color c, int pt, int sq) {
        static constexpr int WDL_MAT_INC[6] = { 1, 3, 3, 5, 9, 0 };
        U64 m = bit(sq);
        bb[c][pt] |= m;
        occ[c] |= m;
        occ[2] |= m;
        piece_on[sq] = pt;
        color_on[sq] = c;
        total_pieces++;
        wdl_mat += WDL_MAT_INC[pt];
        zobrist_key ^= ZOBRIST_PIECE[c][pt][sq];
        if (pt == PAWN) {
            pawn_count++;
            pawn_key ^= ZOBRIST_PIECE[c][PAWN][sq];
        } else {
            if (pt != KING) {
                officers[c]++;
                non_pawn_material[c] += SEE_VAL[pt];
                nonpawn_key[c] ^= ZOBRIST_PIECE[c][pt][sq];
            }
            if (pt == KNIGHT || pt == BISHOP || pt == KING) {
                minor_key ^= ZOBRIST_PIECE[c][pt][sq];
            }
            if (pt == ROOK || pt == QUEEN || pt == KING) {
                major_key ^= ZOBRIST_PIECE[c][pt][sq];
            }
        }
    }

    inline void remove_piece(Color c, int pt, int sq) {
        static constexpr int WDL_MAT_INC[6] = { 1, 3, 3, 5, 9, 0 };
        U64 m = bit(sq);
        bb[c][pt] ^= m;
        occ[c] ^= m;
        occ[2] ^= m;
        piece_on[sq] = NO_PIECE;
        color_on[sq] = -1;
        total_pieces--;
        wdl_mat -= WDL_MAT_INC[pt];
        zobrist_key ^= ZOBRIST_PIECE[c][pt][sq];
        if (pt == PAWN) {
            pawn_count--;
            pawn_key ^= ZOBRIST_PIECE[c][PAWN][sq];
        } else {
            if (pt != KING) {
                officers[c]--;
                non_pawn_material[c] -= SEE_VAL[pt];
                nonpawn_key[c] ^= ZOBRIST_PIECE[c][pt][sq];
            }
            if (pt == KNIGHT || pt == BISHOP || pt == KING) {
                minor_key ^= ZOBRIST_PIECE[c][pt][sq];
            }
            if (pt == ROOK || pt == QUEEN || pt == KING) {
                major_key ^= ZOBRIST_PIECE[c][pt][sq];
            }
        }
    }

    inline void move_piece(Color c, int pt, int from, int to) {
        U64 m = bit(from) | bit(to);
        bb[c][pt] ^= m;
        occ[c] ^= m;
        occ[2] ^= m;
        piece_on[from] = NO_PIECE;
        color_on[from] = -1;
        piece_on[to] = pt;
        color_on[to] = c;
        U64 delta = ZOBRIST_PIECE[c][pt][from] ^ ZOBRIST_PIECE[c][pt][to];
        zobrist_key ^= delta;
        if (pt == PAWN) {
            pawn_key ^= delta;
        } else {
            if (pt != KING) {
                nonpawn_key[c] ^= delta;
            }
            if (pt == KNIGHT || pt == BISHOP || pt == KING) {
                minor_key ^= delta;
            }
            if (pt == ROOK || pt == QUEEN || pt == KING) {
                major_key ^= delta;
            }
        }
    }

    void setup_startpos() {
        setup_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    }

    void setup_fen(const std::string& fen) {
        clear();
        std::istringstream ss(fen);
        std::string ranks, active, cast, ep;
        ss >> ranks >> active >> cast >> ep >> halfmove_clock >> fullmove_number;

        int sq = 56;
        for (char ch : ranks) {
            if (ch == '/') {
                sq -= 16;
            } else if (ch >= '1' && ch <= '8') {
                sq += (ch - '0');
            } else {
                Color c = std::isupper(static_cast<unsigned char>(ch)) ? WHITE : BLACK;
                char lc = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                int pt = NO_PIECE;
                if (lc == 'p') pt = PAWN;
                else if (lc == 'n') pt = KNIGHT;
                else if (lc == 'b') pt = BISHOP;
                else if (lc == 'r') pt = ROOK;
                else if (lc == 'q') pt = QUEEN;
                else if (lc == 'k') pt = KING;
                if (pt != NO_PIECE && sq >= 0 && sq < 64) {
                    put_piece(c, pt, sq);
                }
                sq++;
            }
        }

        side = (active == "b") ? BLACK : WHITE;
        if (side == BLACK) zobrist_key ^= ZOBRIST_SIDE;

        int wksq = bb[WHITE][KING] ? lsb(bb[WHITE][KING]) : SQ_NONE;
        int bksq = bb[BLACK][KING] ? lsb(bb[BLACK][KING]) : SQ_NONE;
        castling = 0;
        castling_rooks[0] = castling_rooks[1] = castling_rooks[2] = castling_rooks[3] = SQ_NONE;
        for (int i = 0; i < 64; ++i) castling_mask[i] = 15;

        if (cast != "-" && !cast.empty()) {
            for (char ch : cast) {
                if (ch == 'K' && wksq < 64) {
                    for (int f = 7; f > file_of(wksq); --f) {
                        int rsq = make_sq(f, 0);
                        if (piece_on[rsq] == ROOK && color_on[rsq] == WHITE) {
                            castling |= 1;
                            castling_rooks[0] = rsq;
                            break;
                        }
                    }
                } else if (ch == 'Q' && wksq < 64) {
                    for (int f = 0; f < file_of(wksq); ++f) {
                        int rsq = make_sq(f, 0);
                        if (piece_on[rsq] == ROOK && color_on[rsq] == WHITE) {
                            castling |= 2;
                            castling_rooks[1] = rsq;
                            break;
                        }
                    }
                } else if (ch == 'k' && bksq < 64) {
                    for (int f = 7; f > file_of(bksq); --f) {
                        int rsq = make_sq(f, 7);
                        if (piece_on[rsq] == ROOK && color_on[rsq] == BLACK) {
                            castling |= 4;
                            castling_rooks[2] = rsq;
                            break;
                        }
                    }
                } else if (ch == 'q' && bksq < 64) {
                    for (int f = 0; f < file_of(bksq); ++f) {
                        int rsq = make_sq(f, 7);
                        if (piece_on[rsq] == ROOK && color_on[rsq] == BLACK) {
                            castling |= 8;
                            castling_rooks[3] = rsq;
                            break;
                        }
                    }
                } else if (ch >= 'A' && ch <= 'H' && wksq < 64) {
                    int f = ch - 'A';
                    int rsq = make_sq(f, 0);
                    if (piece_on[rsq] == ROOK && color_on[rsq] == WHITE) {
                        if (f > file_of(wksq)) { castling |= 1; castling_rooks[0] = rsq; }
                        else if (f < file_of(wksq)) { castling |= 2; castling_rooks[1] = rsq; }
                    }
                } else if (ch >= 'a' && ch <= 'h' && bksq < 64) {
                    int f = ch - 'a';
                    int rsq = make_sq(f, 7);
                    if (piece_on[rsq] == ROOK && color_on[rsq] == BLACK) {
                        if (f > file_of(bksq)) { castling |= 4; castling_rooks[2] = rsq; }
                        else if (f < file_of(bksq)) { castling |= 8; castling_rooks[3] = rsq; }
                    }
                }
            }
        }
        if ((castling & 1) && wksq < 64 && castling_rooks[0] < 64) {
            castling_mask[wksq] &= ~1;
            castling_mask[castling_rooks[0]] &= ~1;
        }
        if ((castling & 2) && wksq < 64 && castling_rooks[1] < 64) {
            castling_mask[wksq] &= ~2;
            castling_mask[castling_rooks[1]] &= ~2;
        }
        if ((castling & 4) && bksq < 64 && castling_rooks[2] < 64) {
            castling_mask[bksq] &= ~4;
            castling_mask[castling_rooks[2]] &= ~4;
        }
        if ((castling & 8) && bksq < 64 && castling_rooks[3] < 64) {
            castling_mask[bksq] &= ~8;
            castling_mask[castling_rooks[3]] &= ~8;
        }
        zobrist_key ^= ZOBRIST_CASTLING[castling];

        ep_square = (ep == "-" || ep.empty()) ? SQ_NONE : str_to_square(ep);
        if (ep_square != SQ_NONE) zobrist_key ^= ZOBRIST_EP[file_of(ep_square)];

        rep_history[0] = zobrist_key;
        game_ply = 0;
    }

    inline bool is_square_attacked(int sq, Color by) const {
        if (PAWN_ATTACKS[by ^ 1][sq] & bb[by][PAWN]) return true;
        if (KNIGHT_ATTACKS[sq] & bb[by][KNIGHT]) return true;
        if (KING_ATTACKS[sq] & bb[by][KING]) return true;
        if (bishop_attacks(sq, occ[2]) & (bb[by][BISHOP] | bb[by][QUEEN])) return true;
        if (rook_attacks(sq, occ[2]) & (bb[by][ROOK] | bb[by][QUEEN])) return true;
        return false;
    }

    inline bool is_square_attacked_occ(int sq, Color by, U64 occupied, U64 ignore_mask = 0) const {
        U64 keep = ~ignore_mask;
        if (PAWN_ATTACKS[by ^ 1][sq] & (bb[by][PAWN] & keep)) return true;
        if (KNIGHT_ATTACKS[sq] & (bb[by][KNIGHT] & keep)) return true;
        if (KING_ATTACKS[sq] & bb[by][KING]) return true;
        if (bishop_attacks(sq, occupied) & ((bb[by][BISHOP] | bb[by][QUEEN]) & keep)) return true;
        if (rook_attacks(sq, occupied) & ((bb[by][ROOK] | bb[by][QUEEN]) & keep)) return true;
        return false;
    }

    inline bool in_check(Color c) const {
        if (!bb[c][KING]) return false;
        return is_square_attacked(lsb(bb[c][KING]), static_cast<Color>(c ^ 1));
    }

    inline bool gives_check(Move m) const {
        Color us = side;
        Color them = static_cast<Color>(us ^ 1);
        if (!bb[them][KING]) return false;
        int eks = lsb(bb[them][KING]);
        int from = move_from(m);
        int to = move_to(m);
        int pt = ::move_piece(m);
        int promo = move_promo(m);

        if (move_is_castle(m)) {
            int r_from = to;
            bool ks = (r_from > from);
            int k_to = (us == WHITE) ? (ks ? G1 : C1) : (ks ? G8 : C8);
            int r_to = (us == WHITE) ? (ks ? F1 : D1) : (ks ? F8 : D8);
            U64 occ_after = (occ[2] ^ bit(from) ^ bit(r_from)) | bit(k_to) | bit(r_to);
            if (rook_attacks(r_to, occ_after) & bit(eks)) return true;
            if (rook_attacks(eks, occ_after) & ((bb[us][ROOK] & ~bit(r_from)) | bb[us][QUEEN])) return true;
            if (bishop_attacks(eks, occ_after) & (bb[us][BISHOP] | bb[us][QUEEN])) return true;
            return false;
        }

        int eff_pt = (promo != NO_PIECE) ? promo : pt;
        U64 eks_bb = bit(eks);
        U64 to_bb = bit(to);
        bool direct_cand = false;
        switch (eff_pt) {
            case PAWN:   if (PAWN_ATTACKS[us][to] & eks_bb) return true; break;
            case KNIGHT: if (KNIGHT_ATTACKS[to] & eks_bb) return true; break;
            case BISHOP: direct_cand = (BISHOP_EMPTY[eks] & to_bb) != 0; break;
            case ROOK:   direct_cand = (ROOK_EMPTY[eks] & to_bb) != 0; break;
            case QUEEN:  direct_cand = (QUEEN_EMPTY[eks] & to_bb) != 0; break;
            default: break;
        }

        bool is_ep = move_is_ep(m);
        U64 rem_mask = bit(from) | (is_ep ? bit(to + (us == WHITE ? -8 : 8)) : 0ULL);
        bool disc_cand = (QUEEN_EMPTY[eks] & rem_mask) != 0;
        if (!direct_cand && !disc_cand) return false;

        U64 occ_after = (occ[2] ^ rem_mask) | to_bb;
        if (direct_cand) {
            if (eff_pt == BISHOP && (bishop_attacks(to, occ_after) & eks_bb)) return true;
            if (eff_pt == ROOK && (rook_attacks(to, occ_after) & eks_bb)) return true;
            if (eff_pt == QUEEN && (queen_attacks(to, occ_after) & eks_bb)) return true;
        }
        if (disc_cand) {
            if ((BISHOP_EMPTY[eks] & rem_mask) &&
                (bishop_attacks(eks, occ_after) & (bb[us][BISHOP] | bb[us][QUEEN]) & ~bit(from))) return true;
            if ((ROOK_EMPTY[eks] & rem_mask) &&
                (rook_attacks(eks, occ_after) & (bb[us][ROOK] | bb[us][QUEEN]) & ~bit(from))) return true;
        }
        return false;
    }

    inline U64 attackers_to(int sq, U64 occupied) const {
        return (PAWN_ATTACKS[BLACK][sq] & bb[WHITE][PAWN]) |
               (PAWN_ATTACKS[WHITE][sq] & bb[BLACK][PAWN]) |
               (KNIGHT_ATTACKS[sq] & (bb[WHITE][KNIGHT] | bb[BLACK][KNIGHT])) |
               (KING_ATTACKS[sq] & (bb[WHITE][KING] | bb[BLACK][KING])) |
               (bishop_attacks(sq, occupied) & (bb[WHITE][BISHOP] | bb[BLACK][BISHOP] | bb[WHITE][QUEEN] | bb[BLACK][QUEEN])) |
               (rook_attacks(sq, occupied) & (bb[WHITE][ROOK] | bb[BLACK][ROOK] | bb[WHITE][QUEEN] | bb[BLACK][QUEEN]));
    }

    inline Move to_full_move(uint16_t m16) const {
        if (m16 == 0) return MOVE_NONE;
        int from = m16 & 63;
        int to = (m16 >> 6) & 63;
        int promo = (m16 >> 12) & 7;
        if (from == to || color_on[from] != side) return MOVE_NONE;
        int pt = piece_on[from];
        if (pt == NO_PIECE) return MOVE_NONE;
        if (pt == KING && color_on[to] == side && piece_on[to] == ROOK && promo == NO_PIECE) {
            return encode_move(from, to, KING, NO_PIECE, NO_PIECE, false, false, true);
        }
        int cap = piece_on[to];
        if (color_on[to] == side) return MOVE_NONE;
        bool ep = (pt == PAWN && to == ep_square && cap == NO_PIECE);
        if (ep) cap = PAWN;
        bool dp = (pt == PAWN && std::abs(to - from) == 16);
        return encode_move(from, to, pt, cap, promo, ep, dp, false);
    }

    inline bool can_castle_rook(Color us, int idx, int ksq) const {
        if (!(castling & (1 << idx))) return false;
        int r_from = castling_rooks[idx];
        if (r_from >= 64 || piece_on[r_from] != ROOK || color_on[r_from] != us) return false;
        bool ks = (r_from > ksq);
        int k_to = (us == WHITE) ? (ks ? G1 : C1) : (ks ? G8 : C8);
        int r_to = (us == WHITE) ? (ks ? F1 : D1) : (ks ? F8 : D8);
        U64 path = BETWEEN_BB[ksq][k_to] | bit(k_to) | BETWEEN_BB[r_from][r_to] | bit(r_to);
        path &= ~(bit(ksq) | bit(r_from));
        if (occ[2] & path) return false;
        Color them = static_cast<Color>(us ^ 1);
        if (is_square_attacked(ksq, them)) return false;
        U64 k_pass = BETWEEN_BB[ksq][k_to];
        while (k_pass) {
            if (is_square_attacked(pop_lsb(k_pass), them)) return false;
        }
        return true;
    }

    inline bool is_pseudo_legal(Move m) const {
        if (m == MOVE_NONE) return false;
        int from = move_from(m);
        int to = move_to(m);
        int pt = ::move_piece(m);
        int cap = move_captured(m);
        int promo = move_promo(m);
        bool ep = move_is_ep(m);
        bool dp = move_is_dp(m);
        bool castle = move_is_castle(m);

        if (from == to || pt >= NO_PIECE) return false;
        if (color_on[from] != side || piece_on[from] != pt) return false;

        if (castle) {
            if (pt != KING || cap != NO_PIECE || promo != NO_PIECE || dp || ep) return false;
            int base_idx = (side == WHITE) ? 0 : 2;
            int idx = (to > from) ? base_idx : (base_idx + 1);
            if (castling_rooks[idx] != to) return false;
            return can_castle_rook(side, idx, from);
        }

        if (color_on[to] == side) return false;

        if (ep) {
            if (pt != PAWN || cap != PAWN || promo != NO_PIECE || dp || castle) return false;
            if (to != ep_square || ep_square == SQ_NONE || piece_on[to] != NO_PIECE) return false;
            if (!(PAWN_ATTACKS[side][from] & bit(to))) return false;
            int cap_sq = to + (side == WHITE ? -8 : 8);
            return piece_on[cap_sq] == PAWN && color_on[cap_sq] == (side ^ 1);
        }

        if (cap != piece_on[to] || cap == KING) return false;

        if (dp) {
            if (pt != PAWN || cap != NO_PIECE || promo != NO_PIECE) return false;
            int push_dir = (side == WHITE) ? 8 : -8;
            int start_rank = (side == WHITE) ? 1 : 6;
            if (rank_of(from) != start_rank || to != from + 2 * push_dir) return false;
            return !(occ[2] & bit(from + push_dir)) && !(occ[2] & bit(to));
        }

        if (pt == PAWN) {
            int promo_rank = (side == WHITE) ? 7 : 0;
            if (rank_of(to) == promo_rank) {
                if (promo < KNIGHT || promo > QUEEN) return false;
            } else {
                if (promo != NO_PIECE) return false;
            }
            if (cap != NO_PIECE) {
                return (PAWN_ATTACKS[side][from] & bit(to)) != 0;
            }
            int push_dir = (side == WHITE) ? 8 : -8;
            return to == from + push_dir && !(occ[2] & bit(to));
        }

        if (promo != NO_PIECE) return false;
        switch (pt) {
            case KNIGHT: return (KNIGHT_ATTACKS[from] & bit(to)) != 0;
            case BISHOP: return (bishop_attacks(from, occ[2]) & bit(to)) != 0;
            case ROOK:   return (rook_attacks(from, occ[2]) & bit(to)) != 0;
            case QUEEN:  return (queen_attacks(from, occ[2]) & bit(to)) != 0;
            case KING:   return (KING_ATTACKS[from] & bit(to)) != 0;
            default:     return false;
        }
    }

    struct ThreatMasks {
        U64 enemy_pawn_att = 0;
        U64 lesser_att[6]{};
        U64 threatened_by_lesser = 0;
        bool computed = false;
    };

    inline void compute_threat_masks(Color us, ThreatMasks& tm) const {
        Color them = static_cast<Color>(us ^ 1);
        U64 epawns = bb[them][PAWN];
        U64 att_p = (them == WHITE)
            ? (((epawns & ~FILE_MASKS[7]) << 9) | ((epawns & ~FILE_MASKS[0]) << 7))
            : (((epawns & ~FILE_MASKS[0]) >> 9) | ((epawns & ~FILE_MASKS[7]) >> 7));

        U64 att_nb = 0;
        U64 knights = bb[them][KNIGHT];
        while (knights) att_nb |= KNIGHT_ATTACKS[pop_lsb(knights)];
        U64 bishops = bb[them][BISHOP];
        while (bishops) att_nb |= bishop_attacks(pop_lsb(bishops), occ[2]);

        U64 att_r = 0;
        U64 rooks = bb[them][ROOK];
        while (rooks) att_r |= rook_attacks(pop_lsb(rooks), occ[2]);

        U64 att_minor = att_p | att_nb;
        U64 att_rook = att_minor | att_r;

        tm.enemy_pawn_att = att_p;
        tm.lesser_att[PAWN] = 0;
        tm.lesser_att[KNIGHT] = att_p;
        tm.lesser_att[BISHOP] = att_p;
        tm.lesser_att[ROOK] = att_minor;
        tm.lesser_att[QUEEN] = att_rook;
        tm.lesser_att[KING] = 0;
        tm.threatened_by_lesser = ((bb[us][KNIGHT] | bb[us][BISHOP]) & att_p)
                                | (bb[us][ROOK] & att_minor)
                                | (bb[us][QUEEN] & att_rook);
        tm.computed = true;
    }

    inline U64 piece_attacks_occ(int sq, int pt, int c, U64 occupied) const {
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

    inline bool make_move(Move m, UndoInfo& u, PatioChessNNUE::DirtyUpdate* dirty = nullptr,
                          bool known_not_in_check = false) {
        Color us = side;
        Color them = static_cast<Color>(us ^ 1);
        int from = move_from(m);
        int to = move_to(m);
        int pt = ::move_piece(m);
        int cap = move_captured(m);
        int promo = move_promo(m);

        // Fast pre-mutation legality gate: reject illegal moves BEFORE board mutation
        bool need_post_check = true;
        const int ksq = bb[us][KING] ? lsb(bb[us][KING]) : SQ_NONE;
        if (ksq != SQ_NONE && !move_is_castle(m) && !move_is_ep(m)) {
            if (pt == KING) {
                if (is_square_attacked_occ(to, them, (occ[2] ^ bit(from)) | bit(to))) {
                    if (dirty) dirty->reset();
                    return false;
                }
                need_post_check = false;
            } else if (known_not_in_check) {
                if (QUEEN_EMPTY[ksq] & bit(from)) {
                    U64 occ_after = (occ[2] ^ bit(from)) | bit(to);
                    U64 not_to = ~bit(to);
                    if ((bishop_attacks(ksq, occ_after) & ((bb[them][BISHOP] | bb[them][QUEEN]) & not_to)) ||
                        (rook_attacks(ksq, occ_after) & ((bb[them][ROOK] | bb[them][QUEEN]) & not_to))) {
                        if (dirty) dirty->reset();
                        return false;
                    }
                }
                need_post_check = false;
            } else {
                U64 occ_after = (occ[2] ^ bit(from)) | bit(to);
                if (is_square_attacked_occ(ksq, them, occ_after, bit(to))) {
                    if (dirty) dirty->reset();
                    return false;
                }
                need_post_check = false;
            }
        }

        u.castling = castling;
        u.ep_square = ep_square;
        u.halfmove_clock = halfmove_clock;
        u.zobrist_key = zobrist_key;

        if (dirty) {
            dirty->reset();
            dirty->valid = 1;

            struct PieceDelta { int sq; int c; int pt; };
            PieceDelta rem_list[2]{};
            PieceDelta add_list[2]{};
            int rem_n = 0, add_n = 0;

            const int old_wksq = bb[WHITE][KING] ? lsb(bb[WHITE][KING]) : A1;
            const int old_bksq = bb[BLACK][KING] ? lsb(bb[BLACK][KING]) : A8;
            int new_wksq = old_wksq;
            int new_bksq = old_bksq;

            if (move_is_ep(m)) {
                int cap_sq = to + (us == WHITE ? -8 : 8);
                rem_list[rem_n++] = { cap_sq, them, PAWN };
                rem_list[rem_n++] = { from,   us,   PAWN };
                add_list[add_n++] = { to,     us,   PAWN };
            } else if (move_is_castle(m)) {
                int r_from = to;
                bool ks = (r_from > from);
                int k_to = (us == WHITE) ? (ks ? G1 : C1) : (ks ? G8 : C8);
                int r_to = (us == WHITE) ? (ks ? F1 : D1) : (ks ? F8 : D8);
                rem_list[rem_n++] = { from,   us, KING };
                rem_list[rem_n++] = { r_from, us, ROOK };
                add_list[add_n++] = { k_to,   us, KING };
                add_list[add_n++] = { r_to,   us, ROOK };
                if (us == WHITE) new_wksq = k_to; else new_bksq = k_to;
            } else {
                int new_pt = (promo != NO_PIECE) ? promo : pt;
                rem_list[rem_n++] = { from, us, pt };
                if (cap != NO_PIECE) rem_list[rem_n++] = { to, them, cap };
                add_list[add_n++] = { to, us, new_pt };
                if (pt == KING) {
                    if (us == WHITE) new_wksq = to; else new_bksq = to;
                }
            }

            dirty->set_kings(new_wksq, new_bksq);
            const bool ref_w = (PatioChessNNUE::king_bucket(0, old_wksq) != dirty->bucket[0]) ||
                               (PatioChessNNUE::king_mirror(0, old_wksq) != dirty->mirror[0]);
            const bool ref_b = (PatioChessNNUE::king_bucket(1, old_bksq) != dirty->bucket[1]) ||
                               (PatioChessNNUE::king_mirror(1, old_bksq) != dirty->mirror[1]);
            if (ref_w) dirty->refresh[0] = 1;
            if (ref_b) dirty->refresh[1] = 1;

            if (!ref_w || !ref_b) {
                dirty->rem_n = static_cast<uint8_t>(rem_n);
                dirty->add_n = static_cast<uint8_t>(add_n);
                for (int i = 0; i < rem_n; ++i) {
                    dirty->rem_list[i] = { static_cast<uint8_t>(rem_list[i].sq),
                                           static_cast<uint8_t>(rem_list[i].c),
                                           static_cast<uint8_t>(rem_list[i].pt) };
                    dirty->record_remove_psq(rem_list[i].c, rem_list[i].pt, rem_list[i].sq);
                }
                for (int i = 0; i < add_n; ++i) {
                    dirty->add_list[i] = { static_cast<uint8_t>(add_list[i].sq),
                                           static_cast<uint8_t>(add_list[i].c),
                                           static_cast<uint8_t>(add_list[i].pt) };
                    dirty->record_add_psq(add_list[i].c, add_list[i].pt, add_list[i].sq);
                }
                std::memcpy(dirty->old_bb, bb, sizeof(bb));
                std::memcpy(dirty->old_occ, occ, sizeof(occ));
                dirty->threat_ready = 0;
            }
        }

        if (ep_square != SQ_NONE) {
            zobrist_key ^= ZOBRIST_EP[file_of(ep_square)];
            ep_square = SQ_NONE;
        }
        zobrist_key ^= ZOBRIST_CASTLING[castling];

        halfmove_clock = (pt == PAWN || cap != NO_PIECE) ? 0 : (halfmove_clock + 1);

        if (move_is_ep(m)) {
            int cap_sq = to + (us == WHITE ? -8 : 8);
            remove_piece(them, PAWN, cap_sq);
            move_piece(us, PAWN, from, to);
        } else if (move_is_castle(m)) {
            int r_from = to;
            bool ks = (r_from > from);
            int k_to = (us == WHITE) ? (ks ? G1 : C1) : (ks ? G8 : C8);
            int r_to = (us == WHITE) ? (ks ? F1 : D1) : (ks ? F8 : D8);
            remove_piece(us, KING, from);
            remove_piece(us, ROOK, r_from);
            put_piece(us, KING, k_to);
            put_piece(us, ROOK, r_to);
        } else {
            int new_pt = (promo != NO_PIECE) ? promo : pt;
            if (cap != NO_PIECE) {
                remove_piece(us, pt, from);
                remove_piece(them, cap, to);
                put_piece(us, new_pt, to);
            } else if (promo != NO_PIECE) {
                remove_piece(us, PAWN, from);
                put_piece(us, promo, to);
            } else {
                move_piece(us, pt, from, to);
                if (move_is_dp(m)) {
                    int ep_target = (from + to) >> 1;
                    if (PAWN_ATTACKS[us][ep_target] & bb[them][PAWN]) {
                        ep_square = ep_target;
                        zobrist_key ^= ZOBRIST_EP[file_of(ep_square)];
                    }
                }
            }
        }

        castling &= castling_mask[from] & castling_mask[to];
        zobrist_key ^= ZOBRIST_CASTLING[castling];

        side = them;
        zobrist_key ^= ZOBRIST_SIDE;
        if (us == BLACK) fullmove_number++;

        if (need_post_check && in_check(us)) {
            unmake_move(m, u);
            if (dirty) dirty->reset();
            return false;
        }

        game_ply++;
        if (game_ply < 2048) rep_history[game_ply] = zobrist_key;
        return true;
    }

    inline void unmake_move(Move m, const UndoInfo& u) {
        Color them = side;
        Color us = static_cast<Color>(them ^ 1);
        side = us;
        if (us == BLACK) fullmove_number--;

        int from = move_from(m);
        int to = move_to(m);
        int pt = ::move_piece(m);
        int cap = move_captured(m);
        int promo = move_promo(m);

        if (move_is_ep(m)) {
            int cap_sq = to + (us == WHITE ? -8 : 8);
            move_piece(us, PAWN, to, from);
            put_piece(them, PAWN, cap_sq);
        } else if (move_is_castle(m)) {
            int r_from = to;
            bool ks = (r_from > from);
            int k_to = (us == WHITE) ? (ks ? G1 : C1) : (ks ? G8 : C8);
            int r_to = (us == WHITE) ? (ks ? F1 : D1) : (ks ? F8 : D8);
            remove_piece(us, KING, k_to);
            remove_piece(us, ROOK, r_to);
            put_piece(us, KING, from);
            put_piece(us, ROOK, r_from);
        } else {
            if (promo != NO_PIECE) {
                remove_piece(us, promo, to);
                put_piece(us, PAWN, from);
            } else {
                move_piece(us, pt, to, from);
            }
            if (cap != NO_PIECE) {
                put_piece(them, cap, to);
            }
        }

        castling = u.castling;
        ep_square = u.ep_square;
        halfmove_clock = u.halfmove_clock;
        zobrist_key = u.zobrist_key;
    }

    inline void make_move_commit_undo(Move m, const UndoInfo& u) {
        game_ply--;
        unmake_move(m, u);
    }

    inline void make_null_move(UndoInfo& u) {
        u.castling = castling;
        u.ep_square = ep_square;
        u.halfmove_clock = halfmove_clock;
        u.zobrist_key = zobrist_key;

        if (ep_square != SQ_NONE) {
            zobrist_key ^= ZOBRIST_EP[file_of(ep_square)];
            ep_square = SQ_NONE;
        }
        halfmove_clock++;
        side = static_cast<Color>(side ^ 1);
        zobrist_key ^= ZOBRIST_SIDE;
        game_ply++;
        if (game_ply < 2048) rep_history[game_ply] = zobrist_key;
    }

    inline void unmake_null_move(const UndoInfo& u) {
        game_ply--;
        side = static_cast<Color>(side ^ 1);
        castling = u.castling;
        ep_square = u.ep_square;
        halfmove_clock = u.halfmove_clock;
        zobrist_key = u.zobrist_key;
    }

    // 2-fold inside search (after root_game_ply), 3-fold across prior game history
    inline bool is_repetition(int root_game_ply) const {
        if (halfmove_clock < 4 || game_ply >= 2048) return false;
        int limit = std::max(0, game_ply - halfmove_clock);
        int prior_seen = 0;
        for (int i = game_ply - 4; i >= limit; i -= 2) {
            if (rep_history[i] == zobrist_key) {
                if (i >= root_game_ply) return true;
                prior_seen++;
                if (prior_seen >= 2) return true;
            }
        }
        return false;
    }

    inline bool is_insufficient_material() const {
        if (total_pieces > 4) return false;
        if (bb[WHITE][PAWN] | bb[BLACK][PAWN] |
            bb[WHITE][ROOK] | bb[BLACK][ROOK] |
            bb[WHITE][QUEEN] | bb[BLACK][QUEEN]) return false;
        int wn = popcount(bb[WHITE][KNIGHT]), wb = popcount(bb[WHITE][BISHOP]);
        int bn = popcount(bb[BLACK][KNIGHT]), bb_cnt = popcount(bb[BLACK][BISHOP]);
        int w_minors = wn + wb, b_minors = bn + bb_cnt;
        if (w_minors == 0 && b_minors == 0) return true;
        if ((w_minors == 1 && b_minors == 0) || (b_minors == 1 && w_minors == 0)) return true;
        if (wn == 0 && bn == 0 && wb == 1 && bb_cnt == 1) {
            U64 all_bishops = bb[WHITE][BISHOP] | bb[BLACK][BISHOP];
            if ((all_bishops & LIGHT_SQUARES) == all_bishops || (all_bishops & ~LIGHT_SQUARES) == all_bishops)
                return true;
        }
        return false;
    }
};

