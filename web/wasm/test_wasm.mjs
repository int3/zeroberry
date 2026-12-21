#!/usr/bin/env node
/**
 * Node verification suite for Zeroberry WASM engine (web/public/assets/zeroberry_wasm.mjs).
 *
 * Tests:
 *   1. Init from NWL23.kwg bytes
 *   2. Full seeded game + 100-tile conservation invariant at every ply + undo/seek
 *   3. Blank-exchange leave_counts & after-state unseen_counts invariant
 *   4. After-state extraction (placements, blanks, exchanges, pass)
 *   5. Exact bag==0 endgame solver (MAGPIE endgame_solve_inline) + PV line
 *   6. Native GCG parsing, NWL23 validation, seek, and event move matching
 *      for EVERY seeded championship game in web/app/src/data/games/*.gcg
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEB_DIR = path.resolve(__dirname, "..");
const ASSETS_DIR = path.join(WEB_DIR, "public", "assets");
const GAMES_DIR = path.join(WEB_DIR, "app", "src", "data", "games");

const wasmUrl = pathToFileURL(path.join(ASSETS_DIR, "zeroberry_wasm.mjs")).href;
const { default: createZeroberryWasm } = await import(wasmUrl);

const M = await createZeroberryWasm();

function allocI32(len) {
  const ptr = M._malloc(len * 4);
  if (!ptr) throw new Error(`malloc failed for ${len} i32s`);
  new Int32Array(M.HEAP32.buffer, ptr, len).fill(0);
  return {
    ptr,
    view: () => new Int32Array(M.HEAP32.buffer, ptr, len),
    free: () => M._free(ptr),
  };
}

function lastErr() {
  return M.UTF8ToString(M._zb_get_last_error());
}

// 1. Load NWL23.kwg & init
const kwgBytes = fs.readFileSync(path.join(ASSETS_DIR, "NWL23.kwg"));
const kwgPtr = M._malloc(kwgBytes.length);
M.HEAPU8.set(kwgBytes, kwgPtr);
const initRc = M._zb_init(kwgPtr, kwgBytes.length);
M._free(kwgPtr);
assert.equal(initRc, 0, `zb_init failed: ${lastErr()}`);
console.log(`[PASS] zb_init loaded NWL23.kwg (${(kwgBytes.length / 1e6).toFixed(2)} MB)`);

// Helper: read obs
function getObs() {
  const bt = allocI32(225);
  const bb = allocI32(225);
  const cs = allocI32(450);
  const csc = allocI32(450);
  const anc = allocI32(450);
  const rack = allocI32(27);
  const unseen = allocI32(27);
  const scalars = allocI32(10);
  const rc = M._zb_get_obs(
    bt.ptr, bb.ptr, cs.ptr, csc.ptr, anc.ptr, rack.ptr, unseen.ptr, scalars.ptr
  );
  assert.equal(rc, 0, `zb_get_obs failed: ${lastErr()}`);
  const res = {
    board_tiles: Int32Array.from(bt.view()),
    board_is_blank: Int32Array.from(bb.view()),
    cross_sets: Int32Array.from(cs.view()),
    cross_scores: Int32Array.from(csc.view()),
    anchors: Int32Array.from(anc.view()),
    my_rack: Int32Array.from(rack.view()),
    unseen_counts: Int32Array.from(unseen.view()),
    scalars: Int32Array.from(scalars.view()),
  };
  bt.free(); bb.free(); cs.free(); csc.free(); anc.free(); rack.free(); unseen.free(); scalars.free();
  return res;
}

function genAndCopyMoves() {
  const n = M._zb_gen_moves();
  assert.ok(n >= 0, `zb_gen_moves failed: ${lastErr()}`);
  if (n === 0) return { n: 0 };
  const move_type = allocI32(n);
  const row = allocI32(n);
  const col = allocI32(n);
  const dir = allocI32(n);
  const tiles_length = allocI32(n);
  const tiles_played = allocI32(n);
  const tiles = allocI32(n * 15);
  const tile_is_blank = allocI32(n * 15);
  const score = allocI32(n);
  const leave_counts = allocI32(n * 27);
  const is_bingo = allocI32(n);
  const rc = M._zb_copy_moves(
    move_type.ptr, row.ptr, col.ptr, dir.ptr, tiles_length.ptr, tiles_played.ptr,
    tiles.ptr, tile_is_blank.ptr, score.ptr, leave_counts.ptr, is_bingo.ptr
  );
  assert.equal(rc, n);
  const out = {
    n,
    move_type: Int32Array.from(move_type.view()),
    row: Int32Array.from(row.view()),
    col: Int32Array.from(col.view()),
    dir: Int32Array.from(dir.view()),
    tiles_length: Int32Array.from(tiles_length.view()),
    tiles_played: Int32Array.from(tiles_played.view()),
    tiles: Int32Array.from(tiles.view()),
    tile_is_blank: Int32Array.from(tile_is_blank.view()),
    score: Int32Array.from(score.view()),
    leave_counts: Int32Array.from(leave_counts.view()),
    is_bingo: Int32Array.from(is_bingo.view()),
  };
  move_type.free(); row.free(); col.free(); dir.free(); tiles_length.free();
  tiles_played.free(); tiles.free(); tile_is_blank.free(); score.free();
  leave_counts.free(); is_bingo.free();
  return out;
}

function formatMove(idx) {
  const buf = M._malloc(128);
  const rc = M._zb_format_move(idx, buf, 128);
  assert.equal(rc, 0);
  const s = M.UTF8ToString(buf);
  M._free(buf);
  return s;
}

// 2. Full seeded game + tile conservation + endgame solve + undo/seek
assert.equal(M._zb_new_game(42, 0, 0), 0);
const initialObs = getObs();
assert.equal(initialObs.scalars[2], 86, "initial bag_size should be 86");
assert.equal(initialObs.scalars[3], 7, "initial opp_rack_size should be 7");

let plies = 0;
let testedTruncOrExactEndgame = false;
let solvedExactEndgame = false;
let solvedPv = "";
while (plies < 120) {
  const obs = getObs();
  if (obs.scalars[8] === 1) break; // game over

  // Verify 100-tile conservation: board tiles + my_rack + unseen == 100
  let boardCount = 0;
  for (let i = 0; i < 225; i++) if (obs.board_tiles[i] > 0) boardCount++;
  let rackCount = 0;
  let unseenCount = 0;
  for (let i = 0; i < 27; i++) {
    rackCount += obs.my_rack[i];
    unseenCount += obs.unseen_counts[i];
  }
  assert.equal(boardCount + rackCount + unseenCount, 100, `tile conservation failed at ply ${plies}`);

  const mv = genAndCopyMoves();
  assert.ok(mv.n > 0, `no legal moves at ply ${plies}`);

  let chosen = 0;
  if (obs.scalars[2] === 0 && !solvedExactEndgame) {
    // Test exact bag==0 endgame solver!
    const effPl = Math.min(24, rackCount + obs.scalars[3] + 5);
    const bestIdx = allocI32(1);
    const spreadDelta = allocI32(1);
    const depth = allocI32(1);
    const isExact = allocI32(1);
    const actValid = allocI32(1);
    const actDelta = allocI32(1);
    const pvPtr = M._malloc(512);
    const rc = M._zb_solve_endgame(
      0, 0.25, 0.5, 0, 0,
      bestIdx.ptr, spreadDelta.ptr, depth.ptr, isExact.ptr,
      actValid.ptr, actDelta.ptr, pvPtr, 512
    );
    assert.equal(rc, 1, `zb_solve_endgame failed: ${lastErr()}`);
    chosen = bestIdx.view()[0];
    const sd = spreadDelta.view()[0];
    const dp = depth.view()[0];
    const ex = isExact.view()[0];
    solvedPv = M.UTF8ToString(pvPtr);
    assert.ok(chosen >= 0 && chosen < mv.n);
    assert.ok(dp >= 1);
    assert.equal(ex, dp >= effPl ? 1 : 0, `isExact must match depth (${dp}) >= effPl (${effPl})`);
    assert.ok(solvedPv.length > 0, "PV string should be non-empty");
    testedTruncOrExactEndgame = true;
    if (ex === 1) {
      solvedExactEndgame = true;
      console.log(`[PASS] Exact bag==0 endgame solve at ply ${plies}: move=${formatMove(chosen)}, delta=${sd}, depth=${dp}/${effPl}, exact=${ex}, pv="${solvedPv}"`);
    }
    bestIdx.free(); spreadDelta.free(); depth.free(); isExact.free(); actValid.free(); actDelta.free(); M._free(pvPtr);
  } else {
    // Pick highest-scoring legal move
    let bestScore = -1e9;
    for (let i = 0; i < mv.n; i++) {
      if (mv.score[i] > bestScore) {
        bestScore = mv.score[i];
        chosen = i;
      }
    }
  }

  assert.equal(M._zb_play_move_idx(chosen), 0);
  plies++;
}
const finalObs = getObs();
assert.equal(finalObs.scalars[8], 1, "game should have ended");
assert.ok(testedTruncOrExactEndgame && solvedExactEndgame, "full game should have exercised exact bag==0 endgame solver");
console.log(`[PASS] Full seeded game completed in ${plies} plies (final scores: ${finalObs.scalars[0]} - ${finalObs.scalars[1]})`);

// Test undo/seek back to ply 0
assert.equal(M._zb_seek_play_ply(0), 0);
const rewoundObs = getObs();
assert.deepEqual(Array.from(rewoundObs.my_rack), Array.from(initialObs.my_rack));
assert.equal(rewoundObs.scalars[2], 86);
console.log("[PASS] zb_seek_play_ply(0) restored exact starting state");

// 3 & 4. Blank-exchange fix + after-state extraction test
{
  const bt = allocI32(225);
  const bb = allocI32(225);
  const r0 = allocI32(27);
  const r1 = allocI32(27);
  // Put "CAT" at 8G..8I (row 7, cols 6..8)
  bt.view()[7 * 15 + 6] = 3; // C
  bt.view()[7 * 15 + 7] = 1; // A
  bt.view()[7 * 15 + 8] = 20; // T
  // Player 0 rack: ? A E I R S T (1 blank + 6 tiles)
  r0.view()[0] = 1; r0.view()[1] = 1; r0.view()[5] = 1; r0.view()[9] = 1;
  r0.view()[18] = 1; r0.view()[19] = 1; r0.view()[20] = 1;
  // Player 1 rack: D G O O N L U
  r1.view()[4] = 1; r1.view()[7] = 1; r1.view()[15] = 2; r1.view()[14] = 1;
  r1.view()[12] = 1; r1.view()[21] = 1;

  assert.equal(M._zb_set_custom_state(bt.ptr, bb.ptr, r0.ptr, r1.ptr, 42, 35, 0, 0, 2, 777), 0);
  bt.free(); bb.free(); r0.free(); r1.free();

  const obs = getObs();
  const mv = genAndCopyMoves();
  assert.ok(mv.n > 100);

  // Find a blank-including exchange, a placement using blank, a normal placement, and pass
  let idxBlankExch = -1;
  let idxBlankPlace = -1;
  let idxPlace = -1;
  let idxPass = -1;
  for (let i = 0; i < mv.n; i++) {
    if (mv.move_type[i] === 2) idxPass = i;
    if (mv.move_type[i] === 1 && idxBlankExch < 0) {
      for (let k = 0; k < mv.tiles_length[i]; k++) {
        if (mv.tile_is_blank[i * 15 + k] === 1 && mv.tiles[i * 15 + k] === 0) {
          idxBlankExch = i;
          // CRITICAL BLANK-EXCHANGE FIX CHECK: blank must be removed from leave_counts[0]!
          assert.equal(mv.leave_counts[i * 27 + 0], 0, "blank-exchange must decrement leave_counts[0]!");
          break;
        }
      }
    }
    if (mv.move_type[i] === 0 && idxBlankPlace < 0) {
      for (let k = 0; k < mv.tiles_length[i]; k++) {
        if (mv.tile_is_blank[i * 15 + k] === 1) {
          idxBlankPlace = i;
          assert.equal(mv.leave_counts[i * 27 + 0], 0, "blank placement must decrement leave_counts[0]!");
          break;
        }
      }
    }
    if (mv.move_type[i] === 0 && idxPlace < 0 && mv.tiles_played[i] >= 3) {
      idxPlace = i;
    }
  }
  assert.ok(idxBlankExch >= 0, "should find blank exchange");
  assert.ok(idxBlankPlace >= 0, "should find blank placement");
  assert.ok(idxPlace >= 0, "should find normal placement");
  assert.ok(idxPass >= 0, "should find pass");

  // Extract afterstates for these 4 diverse moves
  const candIds = [idxPlace, idxBlankPlace, idxBlankExch, idxPass];
  const K = candIds.length;
  const idxBuf = allocI32(K);
  idxBuf.view().set(candIds);
  const as_bt = allocI32(K * 225);
  const as_bb = allocI32(K * 225);
  const as_cs = allocI32(K * 450);
  const as_csc = allocI32(K * 450);
  const as_anc = allocI32(K * 450);
  const as_np = allocI32(K * 225);
  const as_lv = allocI32(K * 27);
  const as_un = allocI32(K * 27);
  const as_sc = allocI32(K * 6);
  const as_mt = allocI32(K);
  const as_ms = allocI32(K);
  const as_tp = allocI32(K);
  const as_bg = allocI32(K);

  const rc = M._zb_extract_afterstates(
    K, idxBuf.ptr, as_bt.ptr, as_bb.ptr, as_cs.ptr, as_csc.ptr, as_anc.ptr,
    as_np.ptr, as_lv.ptr, as_un.ptr, as_sc.ptr, as_mt.ptr, as_ms.ptr, as_tp.ptr, as_bg.ptr
  );
  assert.equal(rc, 0, `zb_extract_afterstates failed: ${lastErr()}`);

  // Check placement newly_placed count matches tiles_played
  let np0 = 0;
  for (let sq = 0; sq < 225; sq++) np0 += as_np.view()[sq];
  assert.equal(np0, mv.tiles_played[idxPlace]);

  // Check blank placement placed a blank on board
  let blanksAfter = 0;
  for (let sq = 0; sq < 225; sq++) blanksAfter += as_bb.view()[225 + sq];
  assert.equal(blanksAfter, 1);

  // Check blank exchange increased unseen_counts[0] by 1 (blank returned to bag)
  assert.equal(
    as_un.view()[2 * 27 + 0],
    obs.unseen_counts[0] + 1,
    "blank exchange must add returned blank to unseen_counts"
  );
  // Check pass kept unseen_counts unchanged
  assert.deepEqual(
    Array.from(as_un.view().subarray(3 * 27, 4 * 27)),
    Array.from(obs.unseen_counts)
  );

  idxBuf.free(); as_bt.free(); as_bb.free(); as_cs.free(); as_csc.free(); as_anc.free();
  as_np.free(); as_lv.free(); as_un.free(); as_sc.free(); as_mt.free(); as_ms.free();
  as_tp.free(); as_bg.free();
  console.log(`[PASS] Blank-exchange fix & after-state extraction verified (${formatMove(idxPlace)}, ${formatMove(idxBlankPlace)}, ${formatMove(idxBlankExch)}, ${formatMove(idxPass)})`);
}

// 5. Validate every seeded NWL23 .gcg game in web/app/src/data/games/
if (fs.existsSync(GAMES_DIR)) {
  const gcgFiles = fs.readdirSync(GAMES_DIR).filter((f) => f.endsWith(".gcg")).sort();
  if (gcgFiles.length > 0) {
    console.log(`Validating ${gcgFiles.length} seeded NWL23 .gcg games...`);
    for (const file of gcgFiles) {
      const text = fs.readFileSync(path.join(GAMES_DIR, file), "utf8");
      const ptr = M.stringToNewUTF8(text);
      const nEvents = M._zb_gcg_load(ptr);
      M._free(ptr);
      assert.ok(nEvents > 0, `GCG load/NWL23 validation failed for ${file}: ${lastErr()}`);
      const meta = JSON.parse(M.UTF8ToString(M._zb_gcg_get_meta_json()));
      assert.equal(meta.numEvents, nEvents);

      let matchedTurns = 0;
      for (const ev of meta.events) {
        if (ev.type === "play" || ev.type === "exchange" || ev.type === "pass") {
          assert.equal(M._zb_gcg_seek(ev.index), 0, `seek failed for ${file} ev ${ev.index}: ${lastErr()}`);
          const obs = getObs();
          const unseenSum = obs.unseen_counts.reduce((a, b) => a + b, 0);
          assert.equal(
            obs.scalars[2] + obs.scalars[3],
            unseenSum,
            `${file} ev ${ev.index}: bag(${obs.scalars[2]}) + oppRack(${obs.scalars[3]}) != unseen(${unseenSum})`
          );
          if (unseenSum > 0) {
            assert.ok(obs.scalars[3] > 0, `${file} ev ${ev.index}: oppRack must be > 0 when unseen > 0`);
          }
          if (ev.index === 0) {
            assert.equal(obs.scalars[2], 86, `${file} ply 0 bag_size should be 86`);
            assert.equal(obs.scalars[3], 7, `${file} ply 0 opp_rack_size should be 7`);
          }
          const nMoves = M._zb_gen_moves();
          assert.ok(nMoves > 0, `no legal moves at ${file} ev ${ev.index}`);
          const mIdx = M._zb_gcg_match_event_move(ev.index);
          assert.ok(mIdx >= 0, `played move not legal in NWL23 at ${file} ev ${ev.index} (${ev.cgpMove})`);
          matchedTurns++;
        }
      }
      console.log(`  [PASS] ${file}: ${meta.player0Name} vs ${meta.player1Name} — ${matchedTurns} legal NWL23 turns verified`);
    }

    // 6. Test Belief v2 27-tile counterfactual movegen (zb_belief_cf_run + zb_belief_cf_copy_moves)
    {
      const gcg0 = fs.readFileSync(path.join(GAMES_DIR, gcgFiles[0]), "utf8");
      const gPtr = M.stringToNewUTF8(gcg0);
      assert.ok(M._zb_gcg_load(gPtr) > 0);
      M._free(gPtr);
      // Event 11 in 01_richards_peltier_56313.gcg: E11 TAV (3 tiles played, bag > 0)
      assert.equal(M._zb_gcg_seek(11), 0);
      const mv11 = genAndCopyMoves();
      const mi = M._zb_gcg_match_event_move(11);
      assert.ok(mi >= 0);
      const placed = new Int32Array(27);
      const tlen = mv11.tiles_length[mi];
      for (let k = 0; k < tlen; k++) {
        const t = mv11.tiles[mi * 15 + k];
        if (t > 0) placed[mv11.tile_is_blank[mi * 15 + k] ? 0 : t]++;
      }
      assert.equal(M._zb_gcg_seek(12), 0);
      const obsAfter = getObs();
      assert.equal(M._zb_gcg_seek(11), 0);

      const pPlaced = allocI32(27); pPlaced.view().set(placed);
      const pUnseen = allocI32(27); pUnseen.view().set(obsAfter.unseen_counts);
      const pAT = allocI32(15); pAT.view().set(mv11.tiles.subarray(mi * 15, mi * 15 + 15));
      const pAB = allocI32(15); pAB.view().set(mv11.tile_is_blank.subarray(mi * 15, mi * 15 + 15));
      const pCf4Ptr = M._malloc(27 * 4 * 4);
      const pActiveC = allocI32(27), pNumActive = allocI32(1);
      const pBt = allocI32(225), pBb = allocI32(225), pCs = allocI32(450), pCsc = allocI32(450), pAnc = allocI32(450);
      const pOR = allocI32(27 * 27), pOU = allocI32(27 * 27), pOS = allocI32(27 * 6);
      const pOff = allocI32(28), pMatch = allocI32(27);

      const totalCfMoves = M._zb_belief_cf_run(
        0, pPlaced.ptr, pUnseen.ptr, mv11.score[mi], mv11.tiles_played[mi],
        mv11.row[mi], mv11.col[mi], mv11.dir[mi], tlen, pAT.ptr, pAB.ptr,
        pCf4Ptr, pActiveC.ptr, pNumActive.ptr, pBt.ptr, pBb.ptr, pCs.ptr, pCsc.ptr, pAnc.ptr,
        pOR.ptr, pOU.ptr, pOS.ptr, pOff.ptr, pMatch.ptr
      );
      const numActive = pNumActive.view()[0];
      assert.ok(numActive >= 10, `expected >= 10 active counterfactual letters, got ${numActive}`);
      assert.ok(totalCfMoves > 100, `expected > 100 CF moves, got ${totalCfMoves}`);
      const mView = pMatch.view().subarray(0, numActive);
      for (let b = 0; b < numActive; b++) {
        assert.ok(mView[b] >= 0, `actual move must match in counterfactual env ${b}`);
      }
      const mEnv = allocI32(totalCfMoves), mSc = allocI32(totalCfMoves);
      assert.equal(M._zb_belief_cf_copy_moves(mEnv.ptr, 0, 0, 0, 0, 0, 0, 0, 0, mSc.ptr, 0, 0), totalCfMoves);
      assert.equal(mEnv.view()[0], 0);
      assert.equal(mEnv.view()[totalCfMoves - 1], numActive - 1);

      mEnv.free(); mSc.free(); M._free(pCf4Ptr);
      pPlaced.free(); pUnseen.free(); pAT.free(); pAB.free();
      pActiveC.free(); pNumActive.free(); pBt.free(); pBb.free(); pCs.free(); pCsc.free(); pAnc.free();
      pOR.free(); pOU.free(); pOS.free(); pOff.free(); pMatch.free();
      console.log(`[PASS] Belief v2 27-tile counterfactual movegen verified (${numActive} active letters, ${totalCfMoves} CSR moves, ${numActive}/${numActive} matched)`);
    }

    // 7. Test CRN search pool: fork_crn (uniform + Belief opp_leaves), step_batch, extract_afterstates, exact bag==1/2 + slot endgame solve
    {
      // 7a. Midgame uniform CRN + Belief opp_leaves + 2-ply step + afterstate extraction
      assert.equal(M._zb_new_game(777, 0, 0), 0);
      for (let p = 0; p < 6; p++) {
        const mv = genAndCopyMoves();
        assert.ok(mv.n > 0);
        let bestIdx = 0;
        for (let i = 1; i < mv.n; i++) {
          if (mv.score[i] > mv.score[bestIdx]) bestIdx = i;
        }
        assert.equal(M._zb_play_move_idx(bestIdx), 0);
      }
      const rootObs = getObs();
      const rootMv = genAndCopyMoves();
      assert.ok(rootObs.scalars[2] > 20, `expected midgame bag > 20, got ${rootObs.scalars[2]}`);
      assert.ok(rootMv.n >= 4);

      const nSlots = 8; // 2 cands x 4 shared worlds
      const pCand = allocI32(nSlots);
      const pSlo = allocI32(nSlots);
      const pShi = allocI32(nSlots);
      const pGo = allocI32(nSlots);
      const pS0 = allocI32(nSlots);
      const pS1 = allocI32(nSlots);
      for (let w = 0; w < 4; w++) {
        for (let m = 0; m < 2; m++) {
          const s = w * 2 + m;
          pCand.view()[s] = m;
          pSlo.view()[s] = 1000 + w;
          pShi.view()[s] = 42;
        }
      }
      const totMoves1 = M._zb_search_fork_crn(
        nSlots, pCand.ptr, pSlo.ptr, pShi.ptr, 0, 0, pGo.ptr, pS0.ptr, pS1.ptr
      );
      assert.ok(totMoves1 > 0, `expected CSR moves after CRN fork, got ${totMoves1}`);

      // Verify aligned CRN: cand 0 and cand 1 in same world w draw the SAME opponent rack!
      const pSlotIds = allocI32(nSlots);
      for (let s = 0; s < nSlots; s++) pSlotIds.view()[s] = s;
      const pRack = allocI32(nSlots * 27);
      const pPot = allocI32(nSlots);
      const pBag = allocI32(nSlots);
      assert.equal(
        M._zb_search_read_obs(nSlots, pSlotIds.ptr, 0, 0, 0, 0, 0, pRack.ptr, 0, 0, pPot.ptr, pBag.ptr),
        0
      );
      const racks1 = new Int32Array(pRack.view());
      for (let w = 0; w < 4; w++) {
        const rA = racks1.subarray((w * 2) * 27, (w * 2 + 1) * 27);
        const rB = racks1.subarray((w * 2 + 1) * 27, (w * 2 + 2) * 27);
        assert.deepEqual(Array.from(rA), Array.from(rB), `CRN world ${w} opp racks must match across candidates`);
      }

      // Copy moves, step all slots by local move 0, then extract afterstates for ply-2
      const pEnv = allocI32(totMoves1);
      const pLoc = allocI32(totMoves1);
      assert.equal(M._zb_search_copy_moves(pEnv.ptr, pLoc.ptr, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), totMoves1);
      assert.equal(pEnv.view()[0], 0);
      assert.equal(pLoc.view()[0], 0);

      const pAct = allocI32(nSlots);
      const pMvIdx = allocI32(nSlots);
      for (let s = 0; s < nSlots; s++) {
        pAct.view()[s] = pGo.view()[s] === 0 ? 1 : 0;
        pMvIdx.view()[s] = 0;
      }
      const totMoves2 = M._zb_search_step_batch(nSlots, pAct.ptr, pMvIdx.ptr, pGo.ptr, pS0.ptr, pS1.ptr);
      assert.ok(totMoves2 > 0, `expected CSR moves after step_batch, got ${totMoves2}`);

      // Extract afterstates for live slots
      const liveSlots = [];
      for (let s = 0; s < nSlots; s++) {
        if (pGo.view()[s] === 0) liveSlots.push(s);
      }
      assert.ok(liveSlots.length > 0);
      const kAs = liveSlots.length;
      const pAsSlots = allocI32(kAs);
      const pAsMoves = allocI32(kAs);
      for (let i = 0; i < kAs; i++) {
        pAsSlots.view()[i] = liveSlots[i];
        pAsMoves.view()[i] = 0;
      }
      const asBt = allocI32(kAs * 225), asBb = allocI32(kAs * 225);
      const asCs = allocI32(kAs * 450), asCsc = allocI32(kAs * 450), asAnc = allocI32(kAs * 450);
      const asNp = allocI32(kAs * 225), asLv = allocI32(kAs * 27), asUn = allocI32(kAs * 27);
      const asSc = allocI32(kAs * 6), asMt = allocI32(kAs), asMs = allocI32(kAs), asTp = allocI32(kAs), asBg = allocI32(kAs);
      assert.equal(
        M._zb_search_extract_afterstates(
          kAs, pAsSlots.ptr, pAsMoves.ptr,
          asBt.ptr, asBb.ptr, asCs.ptr, asCsc.ptr, asAnc.ptr,
          asNp.ptr, asLv.ptr, asUn.ptr, asSc.ptr, asMt.ptr, asMs.ptr, asTp.ptr, asBg.ptr
        ),
        0
      );

      // 7b. Verify opp_leaves conditioning: force 2 specific unseen tiles into opp_rack
      const pOppLvPtr = M._malloc(nSlots * 27);
      M.HEAPU8.fill(0, pOppLvPtr, pOppLvPtr + nSlots * 27);
      const forcedTiles = [];
      for (let t = 1; t < 27 && forcedTiles.length < 2; t++) {
        if (rootObs.unseen_counts[t] >= 1) forcedTiles.push(t);
      }
      for (let s = 0; s < nSlots; s++) {
        for (const t of forcedTiles) M.HEAPU8[pOppLvPtr + s * 27 + t] = 1;
      }
      const totLvMoves = M._zb_search_fork_crn(
        nSlots, pCand.ptr, pSlo.ptr, pShi.ptr, pOppLvPtr, 0, pGo.ptr, pS0.ptr, pS1.ptr
      );
      assert.ok(totLvMoves > 0);
      assert.equal(
        M._zb_search_read_obs(nSlots, pSlotIds.ptr, 0, 0, 0, 0, 0, pRack.ptr, 0, 0, pPot.ptr, pBag.ptr),
        0
      );
      for (let s = 0; s < nSlots; s++) {
        for (const t of forcedTiles) {
          assert.ok(pRack.view()[s * 27 + t] >= 1, `slot ${s} opp rack must include forced kept tile ${t}`);
        }
      }
      M._free(pOppLvPtr);

      // 7c. Test exact bag==1 and bag==2 forks + slot endgame solve on a real game played down to bag<=2
      let foundBag2 = false;
      let foundBag1 = false;
      for (let seed = 10; seed < 40 && (!foundBag1 || !foundBag2); seed++) {
        assert.equal(M._zb_new_game(seed, 0, 0), 0);
        for (let ply = 0; ply < 40; ply++) {
          const obs = getObs();
          if (obs.scalars[8] === 1) break;
          const mv = genAndCopyMoves();
          if (mv.n <= 0) break;
          const bag = obs.scalars[2];
          if (bag === 2 && !foundBag2) {
            const uLetters = [];
            for (let t = 0; t < 27; t++) {
              for (let c = 0; c < obs.unseen_counts[t]; c++) uLetters.push(t);
            }
            assert.equal(uLetters.length, 9);
            const pT0 = M._malloc(2);
            const pT1 = M._malloc(2);
            M.HEAPU8[pT0] = uLetters[0]; M.HEAPU8[pT1] = uLetters[1];
            M.HEAPU8[pT0 + 1] = uLetters[2]; M.HEAPU8[pT1 + 1] = uLetters[3];
            pCand.view()[0] = 0; pCand.view()[1] = 0;
            const m2 = M._zb_search_fork_bag2(2, pCand.ptr, pT0, pT1, pGo.ptr, pS0.ptr, pS1.ptr);
            assert.ok(m2 >= 0);
            M._free(pT0); M._free(pT1);
            foundBag2 = true;
          }
          if (bag === 1 && !foundBag1) {
            let bagT = -1;
            for (let t = 0; t < 27; t++) {
              if (obs.unseen_counts[t] > 0) { bagT = t; break; }
            }
            // Pick a placement move so bag becomes 0
            let placeIdx = 0;
            for (let i = 0; i < mv.n; i++) {
              if (mv.move_type[i] === 0 && mv.tiles_played[i] >= 1) { placeIdx = i; break; }
            }
            const pBT = M._malloc(1);
            M.HEAPU8[pBT] = bagT;
            pCand.view()[0] = placeIdx;
            const m1 = M._zb_search_fork_bag1(1, pCand.ptr, pBT, pGo.ptr, pS0.ptr, pS1.ptr);
            assert.ok(m1 >= 0);
            M._free(pBT);
            if (pGo.view()[0] === 0) {
              const pBi = allocI32(1), pSp = allocI32(1), pDp = allocI32(1), pEx = allocI32(1);
              const egRc = M._zb_search_solve_endgame_slot(0, 0, 0.03, 0.08, 1, pBi.ptr, pSp.ptr, pDp.ptr, pEx.ptr);
              assert.ok(egRc >= 0, "zb_search_solve_endgame_slot should succeed");
              pBi.free(); pSp.free(); pDp.free(); pEx.free();
            }
            foundBag1 = true;
          }
          let bestIdx = 0;
          for (let i = 1; i < mv.n; i++) {
            if (mv.score[i] > mv.score[bestIdx]) bestIdx = i;
          }
          assert.equal(M._zb_play_move_idx(bestIdx), 0);
        }
      }
      assert.ok(foundBag1 && foundBag2, `expected to test both bag==1 (${foundBag1}) and bag==2 (${foundBag2})`);

      pCand.free(); pSlo.free(); pShi.free(); pGo.free(); pS0.free(); pS1.free();
      pSlotIds.free(); pRack.free(); pPot.free(); pBag.free();
      pEnv.free(); pLoc.free(); pAct.free(); pMvIdx.free();
      pAsSlots.free(); pAsMoves.free();
      asBt.free(); asBb.free(); asCs.free(); asCsc.free(); asAnc.free();
      asNp.free(); asLv.free(); asUn.free(); asSc.free(); asMt.free(); asMs.free(); asTp.free(); asBg.free();
      console.log("[PASS] WASM CRN search pool, Belief opp_leaves fork, exact bag 1/2 & slot endgame solve verified");
    }
  } else {
    console.log("[INFO] No .gcg files in web/app/src/data/games/ yet (will re-run after curating games)");
  }
}

M._zb_destroy();
console.log("ALL WASM TESTS PASSED!");
