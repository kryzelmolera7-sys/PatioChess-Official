#!/usr/bin/env node

/**
 * ============================================================================
 * PatioChess 12 UCI Toolkit CLI
 * ============================================================================
 * Usage:
 *   node uci-toolkit.js info
 *   node uci-toolkit.js eval [fen]
 *   node uci-toolkit.js search [fen] [--depth N] [--movetime MS] [--threads N] [--multipv N] [--wdl]
 *   node uci-toolkit.js board [fen]
 *   node uci-toolkit.js divide [depth] [fen]
 *   node uci-toolkit.js bench [depth]
 *   node uci-toolkit.js audit
 *   node uci-toolkit.js suite
 *   node uci-toolkit.js send "uci" "position startpos" "d" "eval"
 * ============================================================================
 */

import { getCppBinaryPath } from './patiochess-cli.js';
import {
  STARTPOS_FEN,
  getEngineInfo,
  runEvalBreakdown,
  runUciSearch,
  runBoardInspect,
  runPerftDivide,
  runBenchmark,
  runUciProtocolAudit,
  runTacticalSuite,
  runSafeCommandBatch
} from './src/uci/toolkit.ts';

function getFlag(args, flag, fallback) {
  const idx = args.indexOf(flag);
  if (idx !== -1 && idx + 1 < args.length) return args[idx + 1];
  return fallback;
}

function printHelp() {
  console.log(`PatioChess 12 UCI Toolkit CLI

Commands:
  info                                   Show UCI engine identity, options, NNUE, and SIMD ISA
  eval [fen]                             Show NNUE/HCE static eval and WDL breakdown
  search [fen] [options]                 Run UCI search (--depth, --movetime, --threads, --hash, --multipv, --wdl)
  board [fen]                            Print ASCII board, FEN, Zobrist key, and legal moves
  divide [depth] [fen]                   Run perft divide root breakdown
  bench [depth]                          Run built-in benchmark positions
  audit                                  Run full UCI protocol compliance audit
  suite                                  Run tactical verification suite
  send <cmd1> [cmd2 ...]                 Run allowlisted UCI commands cleanly
  help                                   Show this help message`);
}

async function main() {
  const args = process.argv.slice(2);
  const sub = (args[0] || 'help').toLowerCase();
  const bin = getCppBinaryPath();

  if (sub === 'help' || sub === '--help' || sub === '-h') {
    printHelp();
    return;
  }

  if (sub === 'info') {
    const info = await getEngineInfo(bin);
    console.log(`${info.name} by ${info.author}`);
    console.log(`NNUE: ${info.evalLoaded} | ISA: ${info.isa}`);
    console.log(`Options (${info.options.length}):`);
    for (const o of info.options) {
      const range = o.min !== undefined && o.max !== undefined ? ` [${o.min}..${o.max}]` : '';
      const def = o.defaultValue !== undefined ? ` default=${o.defaultValue}` : '';
      console.log(`  - ${o.name} (${o.type})${def}${range}`);
    }
    return;
  }

  if (sub === 'eval') {
    const fen = args[1] || STARTPOS_FEN;
    const ev = await runEvalBreakdown(bin, fen);
    console.log(JSON.stringify(ev, null, 2));
    return;
  }

  if (sub === 'search') {
    const fen = args[1] && !args[1].startsWith('--') ? args[1] : STARTPOS_FEN;
    const res = await runUciSearch(bin, {
      fen,
      depth: Number(getFlag(args, '--depth', '10')),
      movetime: Number(getFlag(args, '--movetime', '400')),
      threads: Number(getFlag(args, '--threads', '1')),
      hash: Number(getFlag(args, '--hash', '64')),
      multipv: Number(getFlag(args, '--multipv', '1')),
      showWdl: args.includes('--wdl')
    });
    console.log(JSON.stringify(res, null, 2));
    return;
  }

  if (sub === 'board') {
    const fen = args[1] || STARTPOS_FEN;
    const board = await runBoardInspect(bin, fen);
    console.log(board.ascii);
    console.log(`FEN: ${board.fen}`);
    console.log(`Key: ${board.key}`);
    console.log(`Legal (${board.legalCount}): ${board.legalMoves.join(' ')}`);
    return;
  }

  if (sub === 'divide') {
    const depth = Number(args[1] || '3');
    const fen = args[2] || STARTPOS_FEN;
    const res = await runPerftDivide(bin, fen, depth);
    for (const e of res.entries) console.log(`${e.move}: ${e.nodes}`);
    console.log(`\nTotal: ${res.totalNodes} nodes in ${res.elapsedMs} ms (${res.nps} nps)`);
    return;
  }

  if (sub === 'bench') {
    const depth = Number(args[1] || '10');
    const res = await runBenchmark(bin, depth);
    console.log(res.raw);
    return;
  }

  if (sub === 'audit') {
    const report = await runUciProtocolAudit(bin);
    console.log(`UCI Audit: ${report.engineName} (${report.passed}/${report.total} passed)`);
    for (const c of report.checks) {
      console.log(`  [${c.passed ? 'PASS' : 'FAIL'}] ${c.name} — ${c.detail}`);
    }
    if (report.failed > 0) process.exitCode = 1;
    return;
  }

  if (sub === 'suite') {
    const results = await runTacticalSuite(bin);
    let passed = 0;
    for (const r of results) {
      if (r.passed) passed++;
      console.log(`  [${r.passed ? 'PASS' : 'FAIL'}] ${r.name}: got ${r.actualMove} (${r.scoreLabel}, d${r.depth}, ${r.nodes} nodes)`);
    }
    console.log(`Tactical Suite: ${passed}/${results.length} passed`);
    if (passed !== results.length) process.exitCode = 1;
    return;
  }

  if (sub === 'send') {
    const batch = await runSafeCommandBatch(bin, args.slice(1));
    for (const line of batch.output) console.log(line);
    if (batch.rejected.length > 0) {
      console.error(`Rejected: ${batch.rejected.join(', ')}`);
      process.exitCode = 1;
    }
    return;
  }

  printHelp();
  process.exitCode = 1;
}

main().catch((err) => {
  console.error('Error:', err instanceof Error ? err.message : String(err));
  process.exit(1);
});
