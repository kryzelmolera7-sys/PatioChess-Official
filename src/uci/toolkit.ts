/**
 * ============================================================================
 * PatioChess 12 Full UCI Toolkit
 * ============================================================================
 * Erasable TypeScript module (runs natively on Node 22 and passes tsc).
 * Provides structured UCI protocol parsers, managed engine session control,
 * Perft/Divide, Eval breakdown, Benchmarks, Protocol Audit, Tactical Suite,
 * and an allowlisted UCI command runner.
 * ============================================================================
 */

import { spawn } from 'node:child_process';
import { Chess } from 'chess.js';

export const STARTPOS_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';

export interface UciOption {
  name: string;
  type: string;
  defaultValue?: string;
  min?: number;
  max?: number;
  vars?: string[];
}

export interface UciInfo {
  depth?: number;
  seldepth?: number;
  multipv?: number;
  scoreType?: 'cp' | 'mate';
  scoreValue?: number;
  wdl?: [number, number, number];
  nodes?: number;
  nps?: number;
  hashfull?: number;
  tbhits?: number;
  time?: number;
  pv?: string[];
  raw: string;
}

export interface UciEngineInfo {
  name: string;
  author: string;
  options: UciOption[];
  evalLoaded: string;
  isa: string;
  rawLines: string[];
}

export interface UciSearchRequest {
  fen?: string;
  moves?: string[];
  depth?: number;
  movetime?: number;
  nodes?: number;
  mate?: number;
  threads?: number;
  hash?: number;
  multipv?: number;
  contempt?: number;
  showWdl?: boolean;
  chess960?: boolean;
  useNnue?: boolean;
  searchMoves?: string[];
}

export interface UciSearchResult {
  fen: string;
  bestMove: string;
  ponderMove: string | null;
  scoreType: 'cp' | 'mate';
  scoreValue: number;
  wdl: [number, number, number] | null;
  depth: number;
  seldepth: number;
  nodes: number;
  nps: number;
  hashfull: number;
  timeMs: number;
  pv: string[];
  multipv: UciInfo[];
  rawInfo: string[];
}

export interface EvalBreakdown {
  fen: string;
  nnueCp: number;
  hceCp: number;
  contemptCp: number;
  wdl: [number, number, number] | null;
  sideToMove: 'w' | 'b';
  netPath: string;
  isa: string;
  raw: string;
}

export interface DivideEntry {
  move: string;
  nodes: number;
}

export interface PerftDivideResult {
  fen: string;
  depth: number;
  totalNodes: number;
  elapsedMs: number;
  nps: number;
  entries: DivideEntry[];
  raw: string;
}

export interface BenchmarkResult {
  depth: number;
  totalNodes: number;
  elapsedMs: number;
  nps: number;
  hashfull: number;
  raw: string;
}

export interface AuditCheck {
  name: string;
  passed: boolean;
  detail: string;
}

export interface AuditReport {
  engineName: string;
  passed: number;
  failed: number;
  total: number;
  checks: AuditCheck[];
}

export interface TacticalCaseResult {
  name: string;
  fen: string;
  expectedMoves: string[];
  actualMove: string;
  scoreLabel: string;
  depth: number;
  nodes: number;
  passed: boolean;
}

export interface BoardInspectResult {
  fen: string;
  ascii: string;
  key: string;
  legalMoves: string[];
  legalCount: number;
  sideToMove: 'w' | 'b';
}

const ALLOWED_UCI_COMMANDS = new Set([
  'uci',
  'debug',
  'isready',
  'setoption',
  'ucinewgame',
  'position',
  'go',
  'stop',
  'ponderhit',
  'd',
  'eval',
  'flip',
  'legal',
  'moves',
  'perft',
  'divide',
  'bench',
  'help',
  'quit'
]);

const UCI_MOVE_RE = /^[a-h][1-8][a-h][1-8][nbrqNBRQ]?$/;

export function parseUciOptionLine(line: string): UciOption | null {
  if (!line.startsWith('option name ')) return null;
  const rest = line.slice('option name '.length);
  const typeIdx = rest.indexOf(' type ');
  if (typeIdx === -1) return null;

  const name = rest.slice(0, typeIdx).trim();
  const tokens = rest.slice(typeIdx + ' type '.length).trim().split(/\s+/);
  const type = tokens[0] || '';
  const option: UciOption = { name, type };
  const vars: string[] = [];

  for (let i = 1; i < tokens.length; i++) {
    const tok = tokens[i];
    if (tok === 'default' && i + 1 < tokens.length) {
      option.defaultValue = tokens[++i];
    } else if (tok === 'min' && i + 1 < tokens.length) {
      option.min = Number(tokens[++i]);
    } else if (tok === 'max' && i + 1 < tokens.length) {
      option.max = Number(tokens[++i]);
    } else if (tok === 'var' && i + 1 < tokens.length) {
      vars.push(tokens[++i]);
    }
  }
  if (vars.length > 0) option.vars = vars;
  return option;
}

export function parseUciInfoLine(line: string): UciInfo | null {
  if (!line.startsWith('info ')) return null;
  if (line.startsWith('info string ')) return null;

  const tokens = line.trim().split(/\s+/);
  const info: UciInfo = { raw: line.trim() };

  for (let i = 1; i < tokens.length; i++) {
    const tok = tokens[i];
    if (tok === 'depth' && tokens[i + 1]) info.depth = Number(tokens[++i]);
    else if (tok === 'seldepth' && tokens[i + 1]) info.seldepth = Number(tokens[++i]);
    else if (tok === 'multipv' && tokens[i + 1]) info.multipv = Number(tokens[++i]);
    else if (tok === 'score' && tokens[i + 1] && tokens[i + 2]) {
      const kind = tokens[++i];
      const val = Number(tokens[++i]);
      if ((kind === 'cp' || kind === 'mate') && Number.isFinite(val)) {
        info.scoreType = kind;
        info.scoreValue = val;
      }
    } else if (tok === 'wdl' && tokens[i + 3]) {
      const w = Number(tokens[++i]);
      const d = Number(tokens[++i]);
      const l = Number(tokens[++i]);
      if ([w, d, l].every(Number.isFinite)) info.wdl = [w, d, l];
    } else if (tok === 'nodes' && tokens[i + 1]) info.nodes = Number(tokens[++i]);
    else if (tok === 'nps' && tokens[i + 1]) info.nps = Number(tokens[++i]);
    else if (tok === 'hashfull' && tokens[i + 1]) info.hashfull = Number(tokens[++i]);
    else if (tok === 'tbhits' && tokens[i + 1]) info.tbhits = Number(tokens[++i]);
    else if (tok === 'time' && tokens[i + 1]) info.time = Number(tokens[++i]);
    else if (tok === 'pv') {
      info.pv = tokens.slice(i + 1);
      break;
    }
  }
  return info;
}

export function parseEvalLine(line: string, fen: string): EvalBreakdown {
  const cpMatch = line.match(/eval\s+(-?\d+)\s+cp/);
  const hceMatch = line.match(/hce=(-?\d+)\s+cp/);
  const contemptMatch = line.match(/contempt=(-?\d+)\s+cp/);
  const nnueMatch = line.match(/nnue=([^,)]+)/);
  const wdlMatch = line.match(/wdl=(\d+)\/(\d+)\/(\d+)/);
  const sideMatch = line.match(/side=(w|b)/);
  const isaMatch = line.match(/isa=([^,)]+)/);

  return {
    fen,
    nnueCp: cpMatch ? Number(cpMatch[1]) : 0,
    hceCp: hceMatch ? Number(hceMatch[1]) : 0,
    contemptCp: contemptMatch ? Number(contemptMatch[1]) : 0,
    wdl: wdlMatch ? [Number(wdlMatch[1]), Number(wdlMatch[2]), Number(wdlMatch[3])] : null,
    sideToMove: sideMatch && sideMatch[1] === 'b' ? 'b' : 'w',
    netPath: nnueMatch ? nnueMatch[1].trim() : 'unknown',
    isa: isaMatch ? isaMatch[1].trim() : 'unknown',
    raw: line.trim()
  };
}

export function parseDivideOutput(lines: string[], fen: string, depth: number): PerftDivideResult {
  const entries: DivideEntry[] = [];
  let totalNodes = 0;
  let elapsedMs = 0;
  let nps = 0;

  for (const rawLine of lines) {
    const line = rawLine.trim();
    const moveMatch = line.match(/^([a-h][1-8][a-h][1-8][nbrq]?):\s*(\d+)$/i);
    if (moveMatch) {
      entries.push({ move: moveMatch[1].toLowerCase(), nodes: Number(moveMatch[2]) });
      continue;
    }
    const sumMatch = line.match(/^Nodes searched:\s*(\d+)\s+in\s+(\d+)\s+ms\s*\((\d+)\s+nps\)/i);
    if (sumMatch) {
      totalNodes = Number(sumMatch[1]);
      elapsedMs = Number(sumMatch[2]);
      nps = Number(sumMatch[3]);
    }
  }
  if (totalNodes === 0 && entries.length > 0) {
    totalNodes = entries.reduce((acc, e) => acc + e.nodes, 0);
  }
  return { fen, depth, totalNodes, elapsedMs, nps, entries, raw: lines.join('\n') };
}

export function validateFenStrict(rawFen?: string): string {
  const fen = typeof rawFen === 'string' && rawFen.trim() ? rawFen.trim() : STARTPOS_FEN;
  const chess = new Chess(fen);
  return chess.fen();
}

export function sanitizeUciMoves(moves?: string[]): string[] {
  if (!Array.isArray(moves)) return [];
  const cleaned: string[] = [];
  for (const m of moves) {
    if (typeof m === 'string') {
      const t = m.trim().toLowerCase();
      if (UCI_MOVE_RE.test(t)) cleaned.push(t);
    }
  }
  return cleaned;
}

export function runUciSession(
  binaryPath: string,
  commands: string[],
  timeoutMs = 15000,
  cwd = process.cwd()
): Promise<string[]> {
  return new Promise((resolve, reject) => {
    const child = spawn(binaryPath, [], { cwd, stdio: ['pipe', 'pipe', 'pipe'] });
    const lines: string[] = [];
    let buffer = '';
    let stderr = '';
    let settled = false;

    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      child.kill('SIGKILL');
      reject(new Error(`UCI session timed out after ${timeoutMs}ms`));
    }, timeoutMs);

    child.stdout.on('data', (chunk: Buffer) => {
      buffer += chunk.toString('utf8');
      const parts = buffer.split(/\r?\n/);
      buffer = parts.pop() || '';
      for (const p of parts) {
        if (p.length > 0) lines.push(p);
      }
    });

    child.stderr.on('data', (chunk: Buffer) => {
      stderr += chunk.toString('utf8');
    });

    child.on('error', (err) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      reject(err);
    });

    child.on('close', (code) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (buffer.trim().length > 0) lines.push(buffer.trim());
      if (code !== 0 && code !== null) {
        reject(new Error(`Engine exited with code ${code}: ${stderr.trim() || 'unknown error'}`));
        return;
      }
      resolve(lines);
    });

    const payload = commands.join('\n') + (commands[commands.length - 1] === 'quit' ? '\n' : '\nquit\n');
    child.stdin.write(payload);
    child.stdin.end();
  });
}

export async function runInteractiveStopCheck(
  binaryPath: string,
  timeoutMs = 5000,
  cwd = process.cwd()
): Promise<{ ok: boolean; bestMove: string; detail: string }> {
  return new Promise((resolve) => {
    const child = spawn(binaryPath, [], { cwd, stdio: ['pipe', 'pipe', 'ignore'] });
    let buffer = '';
    let bestMove = '';
    let sawInfo = false;
    let done = false;

    const finish = (ok: boolean, detail: string) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      try { child.kill('SIGTERM'); } catch {}
      resolve({ ok, bestMove, detail });
    };

    const timer = setTimeout(() => finish(false, 'Timed out waiting for bestmove after stop'), timeoutMs);

    child.stdout.on('data', (chunk: Buffer) => {
      buffer += chunk.toString('utf8');
      const parts = buffer.split(/\r?\n/);
      buffer = parts.pop() || '';
      for (const line of parts) {
        if (line.startsWith('info depth ')) {
          sawInfo = true;
          if (sawInfo) {
            child.stdin.write('stop\n');
          }
        } else if (line.startsWith('bestmove ')) {
          bestMove = line.split(/\s+/)[1] || '';
          child.stdin.write('quit\n');
          child.stdin.end();
          finish(Boolean(bestMove && bestMove !== '0000'), bestMove ? `Stopped cleanly with bestmove ${bestMove}` : 'Empty bestmove');
        }
      }
    });

    child.on('error', (err) => finish(false, err.message));
    child.stdin.write('uci\nisready\nposition startpos\ngo infinite\n');
    setTimeout(() => {
      if (!done && !sawInfo) {
        child.stdin.write('stop\n');
      }
    }, 300);
  });
}

export async function getEngineInfo(binaryPath: string, cwd = process.cwd()): Promise<UciEngineInfo> {
  const lines = await runUciSession(binaryPath, ['uci', 'isready', 'eval', 'quit'], 10000, cwd);
  let name = 'Unknown';
  let author = 'Unknown';
  const options: UciOption[] = [];
  let evalLoaded = 'unknown';
  let isa = 'unknown';

  for (const line of lines) {
    if (line.startsWith('id name ')) name = line.slice('id name '.length).trim();
    else if (line.startsWith('id author ')) author = line.slice('id author '.length).trim();
    else if (line.startsWith('option name ')) {
      const opt = parseUciOptionLine(line);
      if (opt) options.push(opt);
    } else if (line.startsWith('eval ')) {
      const ev = parseEvalLine(line, STARTPOS_FEN);
      evalLoaded = ev.netPath;
      isa = ev.isa;
    }
  }
  return { name, author, options, evalLoaded, isa, rawLines: lines };
}

export async function runEvalBreakdown(
  binaryPath: string,
  rawFen?: string,
  moves?: string[],
  cwd = process.cwd()
): Promise<EvalBreakdown> {
  const fen = validateFenStrict(rawFen);
  const safeMoves = sanitizeUciMoves(moves);
  const posCmd = safeMoves.length > 0 ? `position fen ${fen} moves ${safeMoves.join(' ')}` : `position fen ${fen}`;
  const lines = await runUciSession(binaryPath, ['uci', 'isready', posCmd, 'eval', 'quit'], 10000, cwd);
  const evalLine = lines.find((l) => l.startsWith('eval ')) || 'eval 0 cp';
  return parseEvalLine(evalLine, fen);
}

export async function runUciSearch(
  binaryPath: string,
  req: UciSearchRequest,
  cwd = process.cwd()
): Promise<UciSearchResult> {
  const fen = validateFenStrict(req.fen);
  const safeMoves = sanitizeUciMoves(req.moves);
  const depth = Math.max(1, Math.min(40, Math.floor(Number(req.depth) || 10)));
  const movetime = Math.max(20, Math.min(10000, Math.floor(Number(req.movetime) || 350)));
  const threads = Math.max(1, Math.min(16, Math.floor(Number(req.threads) || 1)));
  const hash = Math.max(1, Math.min(2048, Math.floor(Number(req.hash) || 64)));
  const multipv = Math.max(1, Math.min(16, Math.floor(Number(req.multipv) || 1)));
  const contempt = Math.max(-100, Math.min(100, Math.floor(req.contempt !== undefined ? Number(req.contempt) : 0)));
  const showWdl = Boolean(req.showWdl);
  const chess960 = Boolean(req.chess960);
  const useNnue = req.useNnue !== false;

  const commands = [
    'uci',
    `setoption name Hash value ${hash}`,
    `setoption name Threads value ${threads}`,
    `setoption name MultiPV value ${multipv}`,
    `setoption name Contempt value ${contempt}`,
    `setoption name UCI_ShowWDL value ${showWdl ? 'true' : 'false'}`,
    `setoption name UCI_Chess960 value ${chess960 ? 'true' : 'false'}`,
    `setoption name UseNNUE value ${useNnue ? 'true' : 'false'}`,
    'isready',
    safeMoves.length > 0 ? `position fen ${fen} moves ${safeMoves.join(' ')}` : `position fen ${fen}`
  ];

  const goParts = ['go', 'depth', String(depth), 'movetime', String(movetime)];
  if (req.nodes && Number(req.nodes) > 0) {
    goParts.push('nodes', String(Math.floor(Number(req.nodes))));
  }
  if (req.mate && Number(req.mate) > 0) {
    goParts.push('mate', String(Math.min(15, Math.floor(Number(req.mate)))));
  }
  const safeSearchMoves = sanitizeUciMoves(req.searchMoves);
  if (safeSearchMoves.length > 0) {
    goParts.push('searchmoves', ...safeSearchMoves);
  }
  commands.push(goParts.join(' '));

  // Wait for bestmove before quitting by reading stream live
  return new Promise((resolve, reject) => {
    const child = spawn(binaryPath, [], { cwd, stdio: ['pipe', 'pipe', 'pipe'] });
    const rawInfo: string[] = [];
    const parsedInfos: UciInfo[] = [];
    const latestByPv = new Map<number, UciInfo>();
    let buffer = '';
    let stderr = '';
    let bestMove = '0000';
    let ponderMove: string | null = null;
    let settled = false;

    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      child.kill('SIGKILL');
      reject(new Error(`Search timed out after ${movetime + 5000}ms`));
    }, movetime + 5000);

    child.stdout.on('data', (chunk: Buffer) => {
      buffer += chunk.toString('utf8');
      const parts = buffer.split(/\r?\n/);
      buffer = parts.pop() || '';
      for (const line of parts) {
        if (line.startsWith('info depth ')) {
          rawInfo.push(line);
          const info = parseUciInfoLine(line);
          if (info) {
            parsedInfos.push(info);
            latestByPv.set(info.multipv || 1, info);
          }
        } else if (line.startsWith('bestmove ')) {
          const toks = line.trim().split(/\s+/);
          bestMove = toks[1] || '0000';
          const pIdx = toks.indexOf('ponder');
          ponderMove = pIdx !== -1 && toks[pIdx + 1] ? toks[pIdx + 1] : null;
          child.stdin.write('quit\n');
          child.stdin.end();
        }
      }
    });

    child.stderr.on('data', (chunk: Buffer) => {
      stderr += chunk.toString('utf8');
    });

    child.on('error', (err) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      reject(err);
    });

    child.on('close', (code) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (code !== 0 && bestMove === '0000') {
        reject(new Error(`Engine search failed (${code}): ${stderr.trim()}`));
        return;
      }
      const primary = latestByPv.get(1) || parsedInfos[parsedInfos.length - 1];
      const multipvLines = Array.from(latestByPv.entries())
        .sort((a, b) => a[0] - b[0])
        .map(([, v]) => v);
      resolve({
        fen,
        bestMove,
        ponderMove,
        scoreType: primary?.scoreType || 'cp',
        scoreValue: primary?.scoreValue ?? 0,
        wdl: primary?.wdl || null,
        depth: primary?.depth ?? 0,
        seldepth: primary?.seldepth ?? 0,
        nodes: primary?.nodes ?? 0,
        nps: primary?.nps ?? 0,
        hashfull: primary?.hashfull ?? 0,
        timeMs: primary?.time ?? 0,
        pv: primary?.pv || (bestMove !== '0000' ? [bestMove] : []),
        multipv: multipvLines,
        rawInfo: rawInfo.slice(-40)
      });
    });

    child.stdin.write(commands.join('\n') + '\n');
  });
}

export async function runPerftDivide(
  binaryPath: string,
  rawFen?: string,
  rawDepth = 3,
  moves?: string[],
  cwd = process.cwd()
): Promise<PerftDivideResult> {
  const fen = validateFenStrict(rawFen);
  const depth = Math.max(1, Math.min(5, Math.floor(Number(rawDepth) || 3)));
  const safeMoves = sanitizeUciMoves(moves);
  const posCmd = safeMoves.length > 0 ? `position fen ${fen} moves ${safeMoves.join(' ')}` : `position fen ${fen}`;
  const lines = await runUciSession(binaryPath, ['uci', 'isready', posCmd, `divide ${depth}`, 'quit'], 20000, cwd);
  return parseDivideOutput(lines, fen, depth);
}

export async function runBenchmark(
  binaryPath: string,
  rawDepth = 10,
  cwd = process.cwd()
): Promise<BenchmarkResult> {
  const depth = Math.max(1, Math.min(12, Math.floor(Number(rawDepth) || 10)));
  const lines = await runUciSession(binaryPath, ['uci', 'isready', `bench ${depth}`, 'quit'], 30000, cwd);
  const summary = lines.find((l) => l.startsWith('bench total nodes ')) || '';
  const match = summary.match(/bench total nodes (\d+) in (\d+) ms \((\d+) nps(?:,\s*hashfull (\d+))?\)/);
  return {
    depth,
    totalNodes: match ? Number(match[1]) : 0,
    elapsedMs: match ? Number(match[2]) : 0,
    nps: match ? Number(match[3]) : 0,
    hashfull: match && match[4] ? Number(match[4]) : 0,
    raw: summary || lines.join('\n')
  };
}

export async function runBoardInspect(
  binaryPath: string,
  rawFen?: string,
  moves?: string[],
  cwd = process.cwd()
): Promise<BoardInspectResult> {
  const fen = validateFenStrict(rawFen);
  const safeMoves = sanitizeUciMoves(moves);
  const posCmd = safeMoves.length > 0 ? `position fen ${fen} moves ${safeMoves.join(' ')}` : `position fen ${fen}`;
  const lines = await runUciSession(binaryPath, ['uci', posCmd, 'd', 'legal', 'quit'], 10000, cwd);

  const asciiLines: string[] = [];
  let key = '';
  let resolvedFen = fen;
  let legalMoves: string[] = [];
  let sideToMove: 'w' | 'b' = 'w';

  for (const line of lines) {
    if (line.startsWith(' +---') || line.startsWith(' |') || line.startsWith('   a')) {
      asciiLines.push(line);
    } else if (line.startsWith('Fen: ')) {
      resolvedFen = line.slice(5).trim();
    } else if (line.startsWith('Key: ')) {
      key = line.slice(5).trim();
    } else if (line.startsWith('Side: ')) {
      sideToMove = line.includes('black') ? 'b' : 'w';
    } else if (!line.startsWith('id ') && !line.startsWith('option ') && !line.startsWith('uciok') && !line.startsWith('legal count ') && /^[a-h][1-8][a-h][1-8]/.test(line.trim())) {
      legalMoves = line.trim().split(/\s+/);
    }
  }

  return {
    fen: resolvedFen,
    ascii: asciiLines.join('\n'),
    key,
    legalMoves,
    legalCount: legalMoves.length,
    sideToMove
  };
}

export async function runUciProtocolAudit(binaryPath: string, cwd = process.cwd()): Promise<AuditReport> {
  const checks: AuditCheck[] = [];
  const info = await getEngineInfo(binaryPath, cwd);

  checks.push({
    name: 'UCI handshake (uci / uciok)',
    passed: info.rawLines.includes('uciok') && info.name.length > 0,
    detail: `id name "${info.name}", id author "${info.author}"`
  });

  const optNames = new Set(info.options.map((o) => o.name));
  const requiredOpts = ['Hash', 'Clear Hash', 'Threads', 'MultiPV', 'Ponder', 'UCI_Chess960', 'UCI_ShowWDL', 'UCI_AnalyseMode'];
  const missingOpts = requiredOpts.filter((n) => !optNames.has(n));
  checks.push({
    name: 'Required UCI options advertised',
    passed: missingOpts.length === 0,
    detail: missingOpts.length === 0 ? `${info.options.length} options advertised` : `Missing: ${missingOpts.join(', ')}`
  });

  const debugLines = await runUciSession(binaryPath, ['uci', 'debug on', 'setoption name Clear Hash', 'debug off', 'isready', 'quit'], 10000, cwd);
  checks.push({
    name: 'debug on/off & Clear Hash button',
    passed: debugLines.includes('readyok') && debugLines.some((l) => l.includes('debug mode on')) && debugLines.some((l) => l.includes('hash cleared')),
    detail: 'Accepted debug mode toggle and Clear Hash button'
  });

  const perftRes = await runPerftDivide(binaryPath, STARTPOS_FEN, 3, [], cwd);
  checks.push({
    name: 'Perft & Divide accuracy (startpos d=3)',
    passed: perftRes.totalNodes === 8902 && perftRes.entries.length === 20,
    detail: `${perftRes.totalNodes} nodes across ${perftRes.entries.length} root moves (expected 8902 / 20)`
  });

  const evalRes = await runEvalBreakdown(binaryPath, STARTPOS_FEN, [], cwd);
  checks.push({
    name: 'Static Eval breakdown (NNUE + HCE + WDL)',
    passed: Number.isFinite(evalRes.nnueCp) && Number.isFinite(evalRes.hceCp) && evalRes.wdl !== null,
    detail: `NNUE=${evalRes.nnueCp} cp, HCE=${evalRes.hceCp} cp, ISA=${evalRes.isa}, net=${evalRes.netPath}`
  });

  const searchRes = await runUciSearch(binaryPath, { fen: STARTPOS_FEN, depth: 5, movetime: 400, multipv: 2, showWdl: true }, cwd);
  checks.push({
    name: 'MultiPV + UCI_ShowWDL search',
    passed: searchRes.bestMove !== '0000' && searchRes.multipv.length >= 2 && searchRes.wdl !== null,
    detail: `bestmove ${searchRes.bestMove}, lines=${searchRes.multipv.length}, wdl=${searchRes.wdl ? searchRes.wdl.join('/') : 'none'}`
  });

  const restrictedRes = await runUciSearch(binaryPath, { fen: STARTPOS_FEN, depth: 4, movetime: 300, searchMoves: ['e2e4', 'd2d4'] }, cwd);
  checks.push({
    name: 'go searchmoves filtering',
    passed: restrictedRes.bestMove === 'e2e4' || restrictedRes.bestMove === 'd2d4',
    detail: `bestmove ${restrictedRes.bestMove} from [e2e4, d2d4]`
  });

  const boardRes = await runBoardInspect(binaryPath, STARTPOS_FEN, ['e2e4', 'e7e5'], cwd);
  checks.push({
    name: 'position ... moves & board display (d / legal)',
    passed: boardRes.fen.startsWith('rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w ') && boardRes.legalCount === 29,
    detail: `legal moves=${boardRes.legalCount}, key=${boardRes.key}`
  });

  const stopRes = await runInteractiveStopCheck(binaryPath, 5000, cwd);
  checks.push({
    name: 'go infinite + stop handling',
    passed: stopRes.ok,
    detail: stopRes.detail
  });

  const passed = checks.filter((c) => c.passed).length;
  return {
    engineName: info.name,
    passed,
    failed: checks.length - passed,
    total: checks.length,
    checks
  };
}

export async function runTacticalSuite(binaryPath: string, cwd = process.cwd()): Promise<TacticalCaseResult[]> {
  const cases = [
    {
      name: 'Capture free undefended Queen',
      fen: 'rnb1kbnr/pppp1ppp/8/4q3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 3',
      expectedMoves: ['f3e5'],
      depth: 5,
      movetime: 400
    },
    {
      name: 'Back-rank Mate in 2',
      fen: '3r2k1/5ppp/8/8/8/8/3Q1PPP/3R2K1 w - - 0 1',
      expectedMoves: ['d2d8'],
      depth: 6,
      movetime: 500
    },
    {
      name: 'Battery Mate in 2 (Qe8+)',
      fen: '6k1/5ppp/8/8/8/8/4QPPP/4R1K1 w - - 0 1',
      expectedMoves: ['e2e8'],
      depth: 6,
      movetime: 500
    },
    {
      name: 'Knight Fork (Nc7+)',
      fen: 'r3k3/p7/8/3N4/8/8/P7/4K3 w - - 0 1',
      expectedMoves: ['d5c7'],
      depth: 5,
      movetime: 400
    }
  ];

  const results: TacticalCaseResult[] = [];
  for (const tc of cases) {
    const res = await runUciSearch(binaryPath, { fen: tc.fen, depth: tc.depth, movetime: tc.movetime }, cwd);
    results.push({
      name: tc.name,
      fen: tc.fen,
      expectedMoves: tc.expectedMoves,
      actualMove: res.bestMove,
      scoreLabel: res.scoreType === 'mate' ? `M${res.scoreValue}` : `${res.scoreValue} cp`,
      depth: res.depth,
      nodes: res.nodes,
      passed: tc.expectedMoves.includes(res.bestMove)
    });
  }
  return results;
}

export async function runSafeCommandBatch(
  binaryPath: string,
  rawCommands: string[],
  timeoutMs = 8000,
  cwd = process.cwd()
): Promise<{ commands: string[]; output: string[]; rejected: string[] }> {
  const accepted: string[] = [];
  const rejected: string[] = [];

  for (const raw of rawCommands.slice(0, 20)) {
    if (typeof raw !== 'string') continue;
    const trimmed = raw.trim();
    if (!trimmed || trimmed.length > 512) continue;
    const verb = trimmed.split(/\s+/)[0].toLowerCase();
    if (!ALLOWED_UCI_COMMANDS.has(verb)) {
      rejected.push(trimmed);
      continue;
    }
    if (verb === 'go' && /\binfinite\b/i.test(trimmed)) {
      rejected.push(`${trimmed} (infinite disabled in one-shot console; use movetime or depth)`);
      continue;
    }
    accepted.push(trimmed);
  }

  if (accepted.length === 0) {
    return { commands: [], output: [], rejected };
  }

  const lines = await runUciSession(binaryPath, accepted, timeoutMs, cwd);
  return { commands: accepted, output: lines, rejected };
}
