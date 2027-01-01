# PatioChess 12

**PatioChess 12** is a standalone C++17 UCI chess engine organized cleanly under `src/` with a Pairwise King-Bucket + Threat NNUE network (`gen4_1024t_16b.nnue`) and a Node.js UCI toolkit.

## Engine Architecture & Features

- **Pairwise King-Bucket + Threat NNUE (`public/nnue/gen4_1024t_16b.nnue`, ~80.3 MiB):**
  - Architecture: `((768×10 + 66,864) → 1024)×2` `[int16 accumulator, horizontal king-mirroring, pairwise 1024→512/side]` → `(1024 → 1) × 16` `[factorized virtual PSQ + int8 threat rows]`.
  - Activation: **Pairwise SCReLU** (`clamp(a[i], 0, QA) * clamp(a[i + 512], 0, QA)`, `QA = 255`, `QB = 64`, `EVAL_SCALE = 400`).
  - Incremental dual-perspective PSQ + threat `DirtyUpdate` accumulator tracking (with exact ray-diff updates and king-bucket/mirror refresh) and AVX-512 / AVX2 / scalar parity.
  - Auto-loads from `public/nnue/gen4_1024t_16b.nnue` (configurable via the `EvalFile` UCI option), with balanced tapered HCE fallback when `UseNNUE = false`.
- **Board, Move Generation & Evaluation:**
  - Magic/BMI2 bitboard move generator with full **Chess960 (Berserker Chess960-FEN)** castling support.
  - Incremental make/unmake, Zobrist/pawn/non-pawn keys, X-Ray SEE, exact `gives_check`, and `StagedMovePicker`.
  - KPK retrograde bitbase, KBN corner mop-up, structural fortress & stalemate-trap dampening, and 50-move scaling.
  - External endgame tablebases have been removed for a smaller, simpler build.
- **Search & Heuristics (100% intact inside `src/`):**
  - Pure Iterative Deepening PVS with tight aspiration windows and ABDADA lockless Lazy SMP (`Threads` up to 192).
  - Modern pruning & extensions: check extensions, bad-check LMR, IIR, RFP, razoring, verified NMP with threat extraction, ProbCut, multi-trigger singular/double/negative extensions + multi-cut, futility, LMP, SEE & capture-history pruning, tuned LMR, and 1-ply QS checks.
  - Ordering & learning: 64-byte 6-bucket lockless XOR-tagged transposition table, killers, countermoves, low-ply history, 1/2/3/4/6-ply continuation history, capture history, threat-evasion history, and multi-source correction history.
  - Bounded depth-first proof-number (**df-pn**) forced mate solver and high-resolution phase-aware time manager.
- **Full UCI Toolkit (CLI):**
  - Advertises **19 UCI options** (`Hash`, `Threads`, `MultiPV`, `EvalFile`, `SimdISA`, `UCI_Chess960`, and search/eval controls).
  - `node uci-toolkit.js` provides inspection, protocol auditing, tactical suites, `perft`/`divide`, static `eval`, `bench`, and a safe command console.
  - The browser web app UI has been removed; `server.ts` is kept strictly as a minimal `/health` listener on port `3000` for Cloud Run deployment health.

## Project Layout

```text
src/
  Makefile            PGO + LTO build configuration -> src/patiochess
  main.cpp            Entry point, CLI modes (--verify-nnue, --eval, --search), UCI loop
  types.hpp           Core types, constants, move encoding, MoveList
  bitboard.hpp        Attack tables, magic/BMI2 bitboards, Zobrist keys, LMR & KPK init
  position.hpp        Board state, FEN/Chess960 parser, incremental make/unmake, attacks
  movegen.hpp         Pseudo-legal & legal move generator (All / Captures / Quiets)
  evaluate.hpp        Tapered HCE fallback, NNUE wrapper, accumulator refresh, X-Ray SEE
  tt.hpp              64B 6-bucket lockless XOR-tagged transposition table & option flags
  dfpn.hpp            Bounded df-pn forced mate solver
  abdada.hpp          ABDADA Lazy SMP table/guard, KPK probe, material & fortress scaling
  search.hpp          SearchStack, StagedMovePicker, heuristics, PVS/QS/ProbCut/LMR/NMP/SE
  misc.hpp            Perft, divide, FEN/ASCII printer, WDL tuple, safe parsing helpers
  selftest.hpp        Built-in verification suite (--verify-nnue, all 17 suites)
  nnue/
    nnue.hpp          Pairwise King-Bucket + Threat NNUE loader & AVX-512/AVX2/scalar evaluator
  uci/
    toolkit.ts        Typed UCI parser, protocol auditor, tactical suite, and helpers
  engine/
    fastBoard.js      Reference JS board/perft/SEE helper used by unit tests
  patiochess          Compiled native C++17 binary
public/nnue/
  gen4_1024t_16b.nnue  Active 80.3 MiB Pairwise King-Bucket + Threat NNUE weights
tests/
  uciToolkit.test.ts         UCI parser, protocol audit, tactical suite, and batch tests
  searchCorrectness.test.ts  Live C++ CLI, NNUE, mate, and FastBoard tests
patiochess-cli.js      Node.js bridge to src/patiochess
uci-toolkit.js        Command-line UCI toolkit
server.ts             Minimal /health listener (port 3000, required for Cloud Run)
```

## Quick Start

```bash
# Build the native C++17 engine (with PGO & LTO)
npm run build:cpp

# Run engine self-verification suite (all 17 suites: SIMD/scalar parity, perft, Chess960, mate solver, heuristics)
./src/patiochess --verify-nnue

# Run UCI benchmark
printf "bench 10\nquit\n" | ./src/patiochess

# Launch UCI loop via Node bridge
npm run uci

# Use the UCI toolkit CLI
node uci-toolkit.js info
node uci-toolkit.js audit
node uci-toolkit.js suite
node uci-toolkit.js eval
node uci-toolkit.js divide 2

# Run unit tests, type-check, and lint
npm test
npm run build
npm run lint

# Start the minimal health listener (port 3000)
npm start
```

## Provenance

- The C++17 engine code in `src/` is standalone **PatioChess 12 / Berserker** code with no external endgame tablebase code and no third-party chess engine code or weights.
- The default network `gen4_1024t_16b.nnue` (80.3 MiB) is sourced from `kryzelmolera7-sys/PatioChess-Official-Networks` release `01012027`.
