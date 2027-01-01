// PatioChess 12 — Precomputed attack tables, magic/BMI2 bitboards, Zobrist keys, LMR & KPK bitbase init
#pragma once
#include "types.hpp"

// ----------------------------------------------------------------------------
// Precomputed Attack & Magic Bitboard Tables
// ----------------------------------------------------------------------------
enum RayDir : int { NORTH = 0, SOUTH = 1, EAST = 2, WEST = 3, NE = 4, NW = 5, SE = 6, SW = 7 };

static U64 PAWN_ATTACKS[2][64];
static U64 KNIGHT_ATTACKS[64];
static U64 KING_ATTACKS[64];
static U64 RAYS[8][64];
static U64 FILE_MASKS[8];
static U64 ADJ_FILE_MASKS[8];
static U64 PASSED_MASKS[2][64];
static U64 ISOLATED_MASKS[64];
static U64 KING_ZONE_MASKS[64];

static constexpr U64 LIGHT_SQUARES = 0x55AA55AA55AA55AAULL;

// Verified Magic Bitboard Constants (fallback when BMI2 PEXT is unavailable)
#if !defined(__BMI2__) || defined(PATIOCHESS_NO_PEXT)
static constexpr U64 ROOK_MAGICS[64] = {
    0x0080068051e04000ULL, 0x0040001000402000ULL, 0x0080100020008008ULL, 0x4e000a0010208440ULL,
    0x4200040802002010ULL, 0x0100010008020400ULL, 0x9080608019000600ULL, 0x8100020080204100ULL,
    0x4103800480400020ULL, 0x8015004004802100ULL, 0x000200108a002040ULL, 0x0801000821001000ULL,
    0x0015000500080070ULL, 0x0120800400800200ULL, 0x0109000432001100ULL, 0x020080055b000080ULL,
    0x0080004000402002ULL, 0x5260848020004008ULL, 0x2402020014402080ULL, 0x3000808010000802ULL,
    0x0304018004810800ULL, 0x0000808004000200ULL, 0x0002040001500248ULL, 0x0012020000408401ULL,
    0x8440008080004020ULL, 0x0804200840100040ULL, 0x0820008080201000ULL, 0x2080100100082100ULL,
    0x0001000500100800ULL, 0x00a1000900028400ULL, 0x0100100400c80102ULL, 0x000001120000a044ULL,
    0x800080c004800620ULL, 0x4040081000202000ULL, 0x0d08802008801000ULL, 0x1000800800801004ULL,
    0x1004000801010010ULL, 0x0402800400800200ULL, 0x0004080204008110ULL, 0x0000404082000401ULL,
    0x00c0118861408000ULL, 0x1100220081020048ULL, 0x09a0430420050010ULL, 0x0000082200420010ULL,
    0x2110080004008080ULL, 0x2004201040680104ULL, 0x1106001451820008ULL, 0x0002224104820014ULL,
    0x00800c8044210500ULL, 0x02a0200040100040ULL, 0x040100a0001e4100ULL, 0x00204023108a0200ULL,
    0x2400080080040080ULL, 0x1289008400020900ULL, 0x0002088250010400ULL, 0x0001006084010200ULL,
    0x0001023480002141ULL, 0x0006400021810015ULL, 0x8400100840200101ULL, 0x40003000a1000825ULL,
    0x1002011008200402ULL, 0x100d000400080201ULL, 0x0020048806102904ULL, 0x8401000020804201ULL
};

static constexpr U64 BISHOP_MAGICS[64] = {
    0x4c40240122060016ULL, 0x8048110404004a80ULL, 0x8004440410414020ULL, 0x021c410060405000ULL,
    0x80cd1040d0480812ULL, 0x0002021104000082ULL, 0x08440082a8200001ULL, 0x00202a0800841002ULL,
    0x0200c40810842088ULL, 0x60c0081000c08901ULL, 0x00a3d0040042510cULL, 0x1c00110400808541ULL,
    0x0400820211084005ULL, 0x0000008860080800ULL, 0x002002020202c000ULL, 0x0400344e08040a81ULL,
    0x812800102098a080ULL, 0x00202010823a2040ULL, 0x4086400800830201ULL, 0x5008012a22004000ULL,
    0x0004801c00a00000ULL, 0x0000400200505400ULL, 0x0480408401080820ULL, 0x8000400029082824ULL,
    0x0008880804501000ULL, 0x0001600048084100ULL, 0x0108220624040400ULL, 0x0008080000820002ULL,
    0xc804040010410041ULL, 0x01080a0040208400ULL, 0x2018030480a88800ULL, 0x4040410020410810ULL,
    0x1108044010100210ULL, 0x084a100400029800ULL, 0x0801080100820c00ULL, 0x8010400808108200ULL,
    0x0084008400020500ULL, 0x0002004200290481ULL, 0x0010150200032090ULL, 0x8404042220404102ULL,
    0x0302080308004008ULL, 0x1200420820000408ULL, 0x0802002024200800ULL, 0x4020824208000084ULL,
    0x000002020c008200ULL, 0x2c40208081000882ULL, 0x2082223441000401ULL, 0x8804080081101020ULL,
    0x4401011002220808ULL, 0x81020c4202100000ULL, 0x4005004404040308ULL, 0x0820400c42020001ULL,
    0x0020206421820010ULL, 0x0150401001424008ULL, 0x02a20242020c0608ULL, 0x5020110109011200ULL,
    0x2050840108410401ULL, 0x0100090880842108ULL, 0x220008960142187aULL, 0x1111028880208820ULL,
    0x4400200042028200ULL, 0x4400010802084206ULL, 0x0000400242040100ULL, 0x0002201104010944ULL
};
#endif

static U64 ROOK_MASKS[64];
static U64 BISHOP_MASKS[64];
#if !defined(__BMI2__) || defined(PATIOCHESS_NO_PEXT)
static int ROOK_SHIFTS[64];
static int BISHOP_SHIFTS[64];
#endif
static U64* ROOK_TABLE_PTR[64];
static U64* BISHOP_TABLE_PTR[64];
static U64 ROOK_ATTACKS_FLAT[102400];
static U64 BISHOP_ATTACKS_FLAT[5248];

static U64 ZOBRIST_PIECE[2][6][64];
static U64 ZOBRIST_CASTLING[16];
static U64 ZOBRIST_EP[8];
static U64 ZOBRIST_SIDE;

static U64 INVERSE_RAY_PASS[64][64];
static U64 BETWEEN_BB[64][64];
static U64 BISHOP_EMPTY[64];
static U64 ROOK_EMPTY[64];
static U64 QUEEN_EMPTY[64];
static int LMR_TABLE[MAX_PLY][64];
static uint32_t KPK_BITBASE[6144]; // 2 * 24 * 64 * 64 = 196608 bits (24 KB exact KPK endgame bitbase)

enum KpkOutcome : int {
    KPK_UNKNOWN = -1,
    KPK_DRAW = 0,
    KPK_WIN_WHITE = 1,
    KPK_WIN_BLACK = 2
};

inline unsigned kpk_state_index(int stm, int bk, int wk, int p_idx24) {
    return static_cast<unsigned>(stm)
         | (static_cast<unsigned>(bk) << 1)
         | (static_cast<unsigned>(wk) << 7)
         | (static_cast<unsigned>(p_idx24) << 13);
}

inline void init_kpk_bitbase() {
    static constexpr uint8_t UNK = 0, DRW = 1, WIN = 2, INV = 4;
    std::vector<uint8_t> st(196608, UNK);

    auto p_sq_from_24 = [](int p_idx24) -> int {
        int r = (p_idx24 >> 2) + 1;
        int f = p_idx24 & 3;
        return make_sq(f, r);
    };

    for (int p24 = 0; p24 < 24; ++p24) {
        int psq = p_sq_from_24(p24);
        int pr = rank_of(psq);
        for (int wk = 0; wk < 64; ++wk) {
            if (wk == psq) {
                for (int bk = 0; bk < 64; ++bk) {
                    st[kpk_state_index(0, bk, wk, p24)] = INV;
                    st[kpk_state_index(1, bk, wk, p24)] = INV;
                }
                continue;
            }
            for (int bk = 0; bk < 64; ++bk) {
                unsigned i0 = kpk_state_index(0, bk, wk, p24);
                unsigned i1 = kpk_state_index(1, bk, wk, p24);
                if (bk == wk || bk == psq || (KING_ATTACKS[wk] & bit(bk))) {
                    st[i0] = st[i1] = INV;
                    continue;
                }
                if (PAWN_ATTACKS[WHITE][psq] & bit(bk)) {
                    st[i0] = INV; // White to move while Black king is already in check
                } else if (pr == 6) {
                    int promo = psq + 8;
                    if (promo != wk && promo != bk &&
                        (!(KING_ATTACKS[bk] & bit(promo)) || (KING_ATTACKS[wk] & bit(promo)))) {
                        st[i0] = WIN;
                    }
                }
                // Black to move: capturing unprotected pawn is an immediate draw
                if ((KING_ATTACKS[bk] & bit(psq)) && !(KING_ATTACKS[wk] & bit(psq))) {
                    st[i1] = DRW;
                }
            }
        }
    }

    bool changed = true;
    while (changed) {
        changed = false;
        for (int p24 = 0; p24 < 24; ++p24) {
            int psq = p_sq_from_24(p24);
            int pr = rank_of(psq);
            for (int wk = 0; wk < 64; ++wk) {
                if (wk == psq) continue;
                for (int bk = 0; bk < 64; ++bk) {
                    if (bk == wk || bk == psq) continue;
                    unsigned i0 = kpk_state_index(0, bk, wk, p24);
                    if (st[i0] == UNK) {
                        uint8_t agg = DRW;
                        bool any_legal = false;
                        // King moves for White
                        U64 wkm = KING_ATTACKS[wk] & ~KING_ATTACKS[bk] & ~bit(psq) & ~bit(bk);
                        while (wkm) {
                            int nwk = pop_lsb(wkm);
                            any_legal = true;
                            uint8_t child = st[kpk_state_index(1, bk, nwk, p24)];
                            if (child == WIN) { agg = WIN; break; }
                            if (child == UNK) agg = UNK;
                        }
                        // Pawn moves for White
                        if (agg != WIN && pr < 6) {
                            int np = psq + 8;
                            if (np != wk && np != bk) {
                                int np24 = (rank_of(np) - 1) * 4 + file_of(np);
                                any_legal = true;
                                uint8_t child = st[kpk_state_index(1, bk, wk, np24)];
                                if (child == WIN) agg = WIN;
                                else if (child == UNK) agg = UNK;
                                if (agg != WIN && pr == 1) {
                                    int np2 = psq + 16;
                                    if (np2 != wk && np2 != bk) {
                                        int np2_24 = (rank_of(np2) - 1) * 4 + file_of(np2);
                                        uint8_t child2 = st[kpk_state_index(1, bk, wk, np2_24)];
                                        if (child2 == WIN) agg = WIN;
                                        else if (child2 == UNK) agg = UNK;
                                    }
                                }
                            }
                        }
                        if (!any_legal) agg = DRW;
                        if (agg != UNK) {
                            st[i0] = agg;
                            changed = true;
                        }
                    }

                    unsigned i1 = kpk_state_index(1, bk, wk, p24);
                    if (st[i1] == UNK) {
                        uint8_t agg = WIN;
                        bool any_legal = false;
                        U64 bkm = KING_ATTACKS[bk] & ~KING_ATTACKS[wk] & ~PAWN_ATTACKS[WHITE][psq] & ~bit(wk);
                        while (bkm) {
                            int nbk = pop_lsb(bkm);
                            any_legal = true;
                            if (nbk == psq) { agg = DRW; break; }
                            uint8_t child = st[kpk_state_index(0, nbk, wk, p24)];
                            if (child == DRW) { agg = DRW; break; }
                            if (child == UNK) agg = UNK;
                        }
                        if (!any_legal) agg = DRW; // stalemate
                        if (agg != UNK) {
                            st[i1] = agg;
                            changed = true;
                        }
                    }
                }
            }
        }
    }

    std::memset(KPK_BITBASE, 0, sizeof(KPK_BITBASE));
    for (unsigned i = 0; i < 196608u; ++i) {
        if (st[i] == WIN) {
            KPK_BITBASE[i >> 5] |= (1u << (i & 31u));
        }
    }
}

inline U64 splitmix64(U64& state) {
    U64 z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline U64 slow_rook_attacks(int sq, U64 occ) {
    U64 attacks = 0;
    int f = file_of(sq), r = rank_of(sq);
    for (int rr = r + 1; rr < 8; ++rr) { attacks |= bit(make_sq(f, rr)); if (occ & bit(make_sq(f, rr))) break; }
    for (int rr = r - 1; rr >= 0; --rr) { attacks |= bit(make_sq(f, rr)); if (occ & bit(make_sq(f, rr))) break; }
    for (int ff = f + 1; ff < 8; ++ff) { attacks |= bit(make_sq(ff, r)); if (occ & bit(make_sq(ff, r))) break; }
    for (int ff = f - 1; ff >= 0; --ff) { attacks |= bit(make_sq(ff, r)); if (occ & bit(make_sq(ff, r))) break; }
    return attacks;
}

static inline U64 slow_bishop_attacks(int sq, U64 occ) {
    U64 attacks = 0;
    int f = file_of(sq), r = rank_of(sq);
    for (int ff = f + 1, rr = r + 1; ff < 8 && rr < 8; ++ff, ++rr) { attacks |= bit(make_sq(ff, rr)); if (occ & bit(make_sq(ff, rr))) break; }
    for (int ff = f - 1, rr = r + 1; ff >= 0 && rr < 8; --ff, ++rr) { attacks |= bit(make_sq(ff, rr)); if (occ & bit(make_sq(ff, rr))) break; }
    for (int ff = f + 1, rr = r - 1; ff < 8 && rr >= 0; ++ff, --rr) { attacks |= bit(make_sq(ff, rr)); if (occ & bit(make_sq(ff, rr))) break; }
    for (int ff = f - 1, rr = r - 1; ff >= 0 && rr >= 0; --ff, --rr) { attacks |= bit(make_sq(ff, rr)); if (occ & bit(make_sq(ff, rr))) break; }
    return attacks;
}

static inline U64 rook_relevant_mask(int sq) {
    U64 m = 0;
    int f = file_of(sq), r = rank_of(sq);
    for (int rr = r + 1; rr <= 6; ++rr) m |= bit(make_sq(f, rr));
    for (int rr = r - 1; rr >= 1; --rr) m |= bit(make_sq(f, rr));
    for (int ff = f + 1; ff <= 6; ++ff) m |= bit(make_sq(ff, r));
    for (int ff = f - 1; ff >= 1; --ff) m |= bit(make_sq(ff, r));
    return m;
}

static inline U64 bishop_relevant_mask(int sq) {
    U64 m = 0;
    int f = file_of(sq), r = rank_of(sq);
    for (int ff = f + 1, rr = r + 1; ff <= 6 && rr <= 6; ++ff, ++rr) m |= bit(make_sq(ff, rr));
    for (int ff = f - 1, rr = r + 1; ff >= 1 && rr <= 6; --ff, ++rr) m |= bit(make_sq(ff, rr));
    for (int ff = f + 1, rr = r - 1; ff <= 6 && rr >= 1; ++ff, --rr) m |= bit(make_sq(ff, rr));
    for (int ff = f - 1, rr = r - 1; ff >= 1 && rr >= 1; --ff, --rr) m |= bit(make_sq(ff, rr));
    return m;
}

static void init_magics() {
    size_t r_offset = 0;
    size_t b_offset = 0;

    for (int sq = 0; sq < 64; ++sq) {
        // Rooks
        U64 rmask = rook_relevant_mask(sq);
        int rbits = popcount(rmask);
        int rsize = 1 << rbits;
        ROOK_MASKS[sq] = rmask;
#if !defined(__BMI2__) || defined(PATIOCHESS_NO_PEXT)
        ROOK_SHIFTS[sq] = 64 - rbits;
#endif
        ROOK_TABLE_PTR[sq] = &ROOK_ATTACKS_FLAT[r_offset];
        r_offset += static_cast<size_t>(rsize);

        // Bishops
        U64 bmask = bishop_relevant_mask(sq);
        int bbits = popcount(bmask);
        int bsize = 1 << bbits;
        BISHOP_MASKS[sq] = bmask;
#if !defined(__BMI2__) || defined(PATIOCHESS_NO_PEXT)
        BISHOP_SHIFTS[sq] = 64 - bbits;
#endif
        BISHOP_TABLE_PTR[sq] = &BISHOP_ATTACKS_FLAT[b_offset];
        b_offset += static_cast<size_t>(bsize);

        // Enumerate all subsets using Carry-Rippler
        U64 occ = 0;
        do {
#if defined(__BMI2__) && !defined(PATIOCHESS_NO_PEXT)
            int ridx = static_cast<int>(_pext_u64(occ, rmask));
#else
            int ridx = static_cast<int>((occ * ROOK_MAGICS[sq]) >> ROOK_SHIFTS[sq]);
#endif
            ROOK_TABLE_PTR[sq][ridx] = slow_rook_attacks(sq, occ);
            occ = (occ - rmask) & rmask;
        } while (occ);

        occ = 0;
        do {
#if defined(__BMI2__) && !defined(PATIOCHESS_NO_PEXT)
            int bidx = static_cast<int>(_pext_u64(occ, bmask));
#else
            int bidx = static_cast<int>((occ * BISHOP_MAGICS[sq]) >> BISHOP_SHIFTS[sq]);
#endif
            BISHOP_TABLE_PTR[sq][bidx] = slow_bishop_attacks(sq, occ);
            occ = (occ - bmask) & bmask;
        } while (occ);
    }

    if (r_offset > sizeof(ROOK_ATTACKS_FLAT) / sizeof(U64) ||
        b_offset > sizeof(BISHOP_ATTACKS_FLAT) / sizeof(U64)) {
        std::cerr << "Magic table size overflow!\n";
        std::abort();
    }
}

static void init_ray_pass_table();

void init_tables() {
    init_magics();

    U64 rng = 0x517cc1b727220a95ULL;
    for (int c = 0; c < 2; ++c)
        for (int pt = 0; pt < 6; ++pt)
            for (int sq = 0; sq < 64; ++sq)
                ZOBRIST_PIECE[c][pt][sq] = splitmix64(rng);
    for (int i = 0; i < 16; ++i) ZOBRIST_CASTLING[i] = splitmix64(rng);
    for (int i = 0; i < 8; ++i) ZOBRIST_EP[i] = splitmix64(rng);
    ZOBRIST_SIDE = splitmix64(rng);

    for (int f = 0; f < 8; ++f) {
        U64 fm = 0;
        for (int r = 0; r < 8; ++r) fm |= bit(make_sq(f, r));
        FILE_MASKS[f] = fm;
    }
    for (int f = 0; f < 8; ++f) {
        U64 adj = 0;
        if (f > 0) adj |= FILE_MASKS[f - 1];
        if (f < 7) adj |= FILE_MASKS[f + 1];
        ADJ_FILE_MASKS[f] = adj;
    }

    const int df_k[8] = {1, 2, 2, 1, -1, -2, -2, -1};
    const int dr_k[8] = {2, 1, -1, -2, -2, -1, 1, 2};
    const int df_r[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    const int dr_r[8] = {1, -1, 0, 0, 1, 1, -1, -1};

    for (int sq = 0; sq < 64; ++sq) {
        int f = file_of(sq), r = rank_of(sq);

        PAWN_ATTACKS[WHITE][sq] = 0;
        PAWN_ATTACKS[BLACK][sq] = 0;
        if (r < 7) {
            if (f > 0) PAWN_ATTACKS[WHITE][sq] |= bit(make_sq(f - 1, r + 1));
            if (f < 7) PAWN_ATTACKS[WHITE][sq] |= bit(make_sq(f + 1, r + 1));
        }
        if (r > 0) {
            if (f > 0) PAWN_ATTACKS[BLACK][sq] |= bit(make_sq(f - 1, r - 1));
            if (f < 7) PAWN_ATTACKS[BLACK][sq] |= bit(make_sq(f + 1, r - 1));
        }

        KNIGHT_ATTACKS[sq] = 0;
        for (int i = 0; i < 8; ++i) {
            int nf = f + df_k[i], nr = r + dr_k[i];
            if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8)
                KNIGHT_ATTACKS[sq] |= bit(make_sq(nf, nr));
        }

        KING_ATTACKS[sq] = 0;
        for (int df = -1; df <= 1; ++df) {
            for (int dr = -1; dr <= 1; ++dr) {
                if (df == 0 && dr == 0) continue;
                int nf = f + df, nr = r + dr;
                if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8)
                    KING_ATTACKS[sq] |= bit(make_sq(nf, nr));
            }
        }
        KING_ZONE_MASKS[sq] = KING_ATTACKS[sq] | bit(sq);

        for (int d = 0; d < 8; ++d) {
            U64 ray = 0;
            int nf = f + df_r[d], nr = r + dr_r[d];
            while (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) {
                ray |= bit(make_sq(nf, nr));
                nf += df_r[d];
                nr += dr_r[d];
            }
            RAYS[d][sq] = ray;
        }

        ISOLATED_MASKS[sq] = ADJ_FILE_MASKS[f];
        U64 wp = 0, bp = 0;
        U64 span = FILE_MASKS[f] | ADJ_FILE_MASKS[f];
        for (int rr = r + 1; rr < 8; ++rr)
            for (int ff = 0; ff < 8; ++ff)
                if (span & bit(make_sq(ff, rr))) wp |= bit(make_sq(ff, rr));
        for (int rr = r - 1; rr >= 0; --rr)
            for (int ff = 0; ff < 8; ++ff)
                if (span & bit(make_sq(ff, rr))) bp |= bit(make_sq(ff, rr));
        PASSED_MASKS[WHITE][sq] = wp;
        PASSED_MASKS[BLACK][sq] = bp;
    }

    for (int d = 0; d < MAX_PLY; ++d) {
        for (int m = 0; m < 64; ++m) {
            if (d == 0 || m == 0) LMR_TABLE[d][m] = 0;
            else LMR_TABLE[d][m] = static_cast<int>(1024.0 * (0.36 + std::log(d) * std::log(m) / 2.20));
        }
    }
    init_ray_pass_table();
    init_kpk_bitbase();
}

inline U64 rook_attacks(int sq, U64 occ) {
#if defined(__BMI2__) && !defined(PATIOCHESS_NO_PEXT)
    return ROOK_TABLE_PTR[sq][_pext_u64(occ, ROOK_MASKS[sq])];
#else
    U64 masked = occ & ROOK_MASKS[sq];
    return ROOK_TABLE_PTR[sq][(masked * ROOK_MAGICS[sq]) >> ROOK_SHIFTS[sq]];
#endif
}

inline U64 bishop_attacks(int sq, U64 occ) {
#if defined(__BMI2__) && !defined(PATIOCHESS_NO_PEXT)
    return BISHOP_TABLE_PTR[sq][_pext_u64(occ, BISHOP_MASKS[sq])];
#else
    U64 masked = occ & BISHOP_MASKS[sq];
    return BISHOP_TABLE_PTR[sq][(masked * BISHOP_MAGICS[sq]) >> BISHOP_SHIFTS[sq]];
#endif
}

inline U64 queen_attacks(int sq, U64 occ) {
    return rook_attacks(sq, occ) | bishop_attacks(sq, occ);
}

static void init_ray_pass_table() {
    for (int s1 = 0; s1 < 64; ++s1) {
        BISHOP_EMPTY[s1] = bishop_attacks(s1, 0);
        ROOK_EMPTY[s1] = rook_attacks(s1, 0);
        QUEEN_EMPTY[s1] = BISHOP_EMPTY[s1] | ROOK_EMPTY[s1];
        for (int s2 = 0; s2 < 64; ++s2) {
            INVERSE_RAY_PASS[s2][s1] = 0;
            BETWEEN_BB[s1][s2] = 0;
            if (s1 == s2) continue;
            if (bishop_attacks(s1, 0) & bit(s2)) {
                INVERSE_RAY_PASS[s2][s1] = bishop_attacks(s1, 0) & (bishop_attacks(s2, bit(s1)) | bit(s2));
                BETWEEN_BB[s1][s2] = bishop_attacks(s1, bit(s2)) & bishop_attacks(s2, bit(s1));
            } else if (rook_attacks(s1, 0) & bit(s2)) {
                INVERSE_RAY_PASS[s2][s1] = rook_attacks(s1, 0) & (rook_attacks(s2, bit(s1)) | bit(s2));
                BETWEEN_BB[s1][s2] = rook_attacks(s1, bit(s2)) & rook_attacks(s2, bit(s1));
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Evaluation Constants & Classical Tapered HCE Fallback
// ----------------------------------------------------------------------------
static constexpr int MG_VAL[7] = { 82, 337, 365, 477, 1025, 0, 0 };
static constexpr int EG_VAL[7] = { 94, 281, 297, 512,  936, 0, 0 };
static constexpr int SEE_VAL[7] = { 100, 320, 330, 500, 950, 20000, 0 };
static constexpr int PHASE_WT[6] = { 0, 1, 1, 2, 4, 0 };

