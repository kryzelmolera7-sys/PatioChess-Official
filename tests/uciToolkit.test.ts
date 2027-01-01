import test from 'node:test';
import assert from 'node:assert/strict';
import { getCppBinaryPath } from '../patiochess-cli.js';
import {
  STARTPOS_FEN,
  parseUciOptionLine,
  parseUciInfoLine,
  parseEvalLine,
  parseDivideOutput,
  getEngineInfo,
  runUciProtocolAudit,
  runTacticalSuite,
  runSafeCommandBatch
} from '../src/uci/toolkit.ts';

test('UCI parser: parses spin, combo, check, and button options accurately', () => {
  const spin = parseUciOptionLine('option name Hash type spin default 64 min 1 max 32768');
  assert.deepEqual(spin, { name: 'Hash', type: 'spin', defaultValue: '64', min: 1, max: 32768 });

  const combo = parseUciOptionLine('option name SimdISA type combo default auto var auto var avx2 var scalar');
  assert.deepEqual(combo, { name: 'SimdISA', type: 'combo', defaultValue: 'auto', vars: ['auto', 'avx2', 'scalar'] });

  const btn = parseUciOptionLine('option name Clear Hash type button');
  assert.deepEqual(btn, { name: 'Clear Hash', type: 'button' });
});

test('UCI parser: parses info line with multipv, score, wdl, nodes, nps, hashfull, pv', () => {
  const info = parseUciInfoLine('info depth 10 seldepth 16 multipv 2 score cp 34 wdl 410 520 70 nodes 12345 nps 200000 hashfull 12 time 62 pv e2e4 e7e5 g1f3');
  assert.equal(info?.depth, 10);
  assert.equal(info?.seldepth, 16);
  assert.equal(info?.multipv, 2);
  assert.equal(info?.scoreType, 'cp');
  assert.equal(info?.scoreValue, 34);
  assert.deepEqual(info?.wdl, [410, 520, 70]);
  assert.equal(info?.nodes, 12345);
  assert.equal(info?.nps, 200000);
  assert.equal(info?.hashfull, 12);
  assert.deepEqual(info?.pv, ['e2e4', 'e7e5', 'g1f3']);
  assert.equal(parseUciInfoLine('info string debug mode on'), null);
});

test('UCI parser: parses eval breakdown and divide output', () => {
  const ev = parseEvalLine('eval 98 cp (nnue=public/nnue/nn-d41a7c6e5b09.nnue, hce=12 cp, contempt=12 cp, wdl=210/760/30, side=w, isa=avx2)', STARTPOS_FEN);
  assert.equal(ev.nnueCp, 98);
  assert.equal(ev.hceCp, 12);
  assert.equal(ev.contemptCp, 12);
  assert.deepEqual(ev.wdl, [210, 760, 30]);
  assert.equal(ev.sideToMove, 'w');
  assert.equal(ev.isa, 'avx2');

  const div = parseDivideOutput(['e2e4: 20', 'd2d4: 20', 'Nodes searched: 40 in 1 ms (40000 nps)'], STARTPOS_FEN, 2);
  assert.equal(div.totalNodes, 40);
  assert.equal(div.entries.length, 2);
  assert.equal(div.nps, 40000);
});

test('PatioChess 12 UCI info & full protocol audit pass', async () => {
  const bin = getCppBinaryPath();
  const info = await getEngineInfo(bin);
  assert.equal(info.name, 'PatioChess 12');
  assert.equal(info.author, 'PatioChess Engine Team');
  assert.ok(info.options.length >= 19, `Expected >= 19 UCI options, got ${info.options.length}`);

  const audit = await runUciProtocolAudit(bin);
  assert.equal(audit.failed, 0, `Audit failures: ${audit.checks.filter((c) => !c.passed).map((c) => c.name + ': ' + c.detail).join('; ')}`);
  assert.equal(audit.passed, audit.total);
});

test('PatioChess 12 tactical suite and safe command batch work cleanly', async () => {
  const bin = getCppBinaryPath();
  const results = await runTacticalSuite(bin);
  for (const r of results) {
    assert.equal(r.passed, true, `Tactical miss on ${r.name}: got ${r.actualMove}`);
  }

  const batch = await runSafeCommandBatch(bin, ['uci', 'bogus_cmd', 'go infinite', 'isready']);
  assert.ok(batch.output.includes('uciok'));
  assert.ok(batch.output.includes('readyok'));
  assert.equal(batch.rejected.length, 2);
});
