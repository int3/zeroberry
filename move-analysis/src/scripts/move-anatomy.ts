import type {
  AnatomyTab,
  AnatomyViewState,
  BoardTimeMode,
  CandidateAnatomy,
  CandidatePriorStats,
  MovePlacementTile,
  PositionAnatomyData,
  PriorKey,
  PVLine,
  ScrollyBeat,
  ThreatOverlayMode,
  UnseenTileCopy,
} from "../types/move-anatomy";

const ALPHA = "?ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const COLS = "ABCDEFGHIJKLMNO";

const TILE_PTS: Record<string, number> = {
  "?": 0, A: 1, B: 3, C: 3, D: 2, E: 1, F: 4, G: 2, H: 4, I: 1, J: 8, K: 5, L: 1,
  M: 3, N: 1, O: 1, P: 3, Q: 10, R: 1, S: 1, T: 1, U: 1, V: 4, W: 4, X: 8, Y: 4, Z: 10,
};

// Classic 15x15 bonus layout: 4=3W, 3=2W, 5=Star(2W), 2=3L, 1=2L, 0=plain
function buildBonusGrid(): number[] {
  const g = new Array<number>(225).fill(0);
  const setSym = (r: number, c: number, v: number) => {
    for (const rr of [r, 14 - r]) {
      for (const cc of [c, 14 - c]) {
        g[rr * 15 + cc] = v;
        g[cc * 15 + rr] = v;
      }
    }
  };
  setSym(0, 0, 4);
  setSym(0, 7, 4);
  for (let i = 1; i <= 4; i++) setSym(i, i, 3);
  setSym(1, 5, 2);
  setSym(5, 5, 2);
  setSym(0, 3, 1);
  setSym(2, 6, 1);
  setSym(3, 7, 1);
  setSym(6, 6, 1);
  g[7 * 15 + 7] = 5;
  return g;
}

const BONUS_GRID = buildBonusGrid();

function bonusInfo(code: number): { cls: string; label: string } {
  switch (code) {
    case 4: return { cls: "b-3w", label: "3W" };
    case 3: return { cls: "b-2w", label: "2W" };
    case 5: return { cls: "b-star", label: "★" };
    case 2: return { cls: "b-3l", label: "3L" };
    case 1: return { cls: "b-2l", label: "2L" };
    default: return { cls: "", label: "" };
  }
}

function esc(s: string): string {
  return s
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function heatmapToMap(hm: Array<[number, number]> | number[] | undefined): Map<number, number> {
  const m = new Map<number, number>();
  if (!hm || hm.length === 0) return m;
  if (typeof hm[0] === "number") {
    const arr = hm as number[];
    for (let i = 0; i < arr.length; i++) {
      if (arr[i] > 0.004) m.set(i, arr[i]);
    }
  } else {
    for (const [sq, val] of hm as Array<[number, number]>) {
      if (val > 0.004) m.set(sq, val);
    }
  }
  return m;
}

function parseSiuTiles(siu: string): MovePlacementTile[] {
  if (!siu || siu.startsWith("ex.") || siu === "pass" || !siu.includes(".")) return [];
  const dot = siu.indexOf(".");
  const coord = siu.slice(0, dot);
  const word = siu.slice(dot + 1);
  let r0 = 0;
  let c0 = 0;
  let dr = 0;
  let dc = 0;
  const horiz = /^(\d+)([A-O])$/.exec(coord);
  const vert = /^([A-O])(\d+)$/.exec(coord);
  if (horiz) {
    r0 = Number(horiz[1]) - 1;
    c0 = COLS.indexOf(horiz[2]);
    dc = 1;
  } else if (vert) {
    c0 = COLS.indexOf(vert[1]);
    r0 = Number(vert[2]) - 1;
    dr = 1;
  } else {
    return [];
  }
  const tiles: MovePlacementTile[] = [];
  let inParen = false;
  let step = 0;
  for (const ch of word) {
    if (ch === "(") { inParen = true; continue; }
    if (ch === ")") { inParen = false; continue; }
    const r = r0 + step * dr;
    const c = c0 + step * dc;
    step++;
    if (inParen) continue;
    if (r >= 0 && r < 15 && c >= 0 && c < 15) {
      const upper = ch.toUpperCase();
      tiles.push({ row: r, col: c, letter: upper, isBlank: ch !== upper });
    }
  }
  return tiles;
}

function priorDisplayLabel(prior: PriorKey, trueOppRack: string): string {
  if (prior === "uniform") return "No rack inference";
  if (prior === "v15") return "With rack inference";
  return `Peeking at ${trueOppRack}`;
}

export type PulseTarget = "us" | "opp" | "clue" | "pv" | "prior" | null;

export class MoveAnatomyController {
  private root: HTMLElement;
  private datasets: Map<string, PositionAnatomyData>;
  private state: AnatomyViewState;
  private pulseTarget: PulseTarget = null;

  constructor(root: HTMLElement, positions: PositionAnatomyData[], initial?: Partial<AnatomyViewState>) {
    this.root = root;
    this.datasets = new Map(positions.map((p) => [p.id, p]));
    const first = positions[0];
    const firstCand = first.candidates[0]?.move ?? "";
    this.state = {
      positionId: initial?.positionId ?? first.id,
      prior: initial?.prior ?? "uniform",
      selectedMove: initial?.selectedMove ?? firstCand,
      tab: initial?.tab ?? "counterplay",
      overlay: initial?.overlay ?? "replies",
      boardMode: initial?.boardMode ?? "ply22",
      previewThreatMove: initial?.previewThreatMove ?? null,
      previewUsMove: initial?.previewUsMove ?? null,
      previewClueMoveId: initial?.previewClueMoveId ?? null,
      pvLineId: initial?.pvLineId ?? null,
      pvPly: initial?.pvPly ?? 0,
      revealActualRack: initial?.revealActualRack ?? false,
    };
    this.render();
  }

  public getPosition(): PositionAnatomyData {
    const pos = this.datasets.get(this.state.positionId);
    if (!pos) return this.datasets.values().next().value!;
    return pos;
  }

  public applyState(
    patch: Partial<AnatomyViewState>,
    fromScrolly = false,
    pulse: PulseTarget = null
  ): void {
    this.pulseTarget = pulse;

    const posChanged = patch.positionId != null && patch.positionId !== this.state.positionId;
    if (posChanged && this.datasets.has(patch.positionId!)) {
      this.state.positionId = patch.positionId!;
      const nextPos = this.getPosition();
      this.state.selectedMove = patch.selectedMove ?? nextPos.candidates[0]?.move ?? "";
      this.state.previewThreatMove = null;
      this.state.previewUsMove = null;
      this.state.previewClueMoveId = null;
      this.state.pvLineId = null;
      this.state.pvPly = 0;
    }

    if (patch.prior !== undefined) this.state.prior = patch.prior;
    if (patch.boardMode !== undefined) {
      this.state.boardMode = patch.boardMode;
      if (patch.boardMode === "ply21") {
        this.state.pvLineId = null;
        this.state.previewThreatMove = null;
        this.state.previewUsMove = null;
      } else {
        this.state.previewClueMoveId = null;
      }
    }
    if (patch.selectedMove !== undefined) {
      const pos = this.getPosition();
      if (pos.candidates.some((c) => c.move === patch.selectedMove)) {
        if (patch.selectedMove !== this.state.selectedMove) {
          this.state.previewThreatMove = null;
          this.state.previewUsMove = null;
          this.state.pvLineId = null;
          this.state.pvPly = 0;
        }
        this.state.selectedMove = patch.selectedMove;
      }
    }
    if (patch.tab !== undefined) this.state.tab = patch.tab;
    if (patch.overlay !== undefined) this.state.overlay = patch.overlay;
    if (patch.previewThreatMove !== undefined) this.state.previewThreatMove = patch.previewThreatMove;
    if (patch.previewUsMove !== undefined) {
      this.state.previewUsMove = patch.previewUsMove;
    } else if (fromScrolly) {
      this.state.previewUsMove = null;
    }
    if (patch.previewClueMoveId !== undefined) this.state.previewClueMoveId = patch.previewClueMoveId;
    if (patch.pvLineId !== undefined) {
      this.state.pvLineId = patch.pvLineId;
      this.state.pvPly = patch.pvPly ?? (patch.pvLineId ? 1 : 0);
      if (patch.pvLineId) this.state.boardMode = "ply22";
    } else if (patch.pvPly !== undefined) {
      this.state.pvPly = patch.pvPly;
    }
    if (patch.revealActualRack !== undefined) this.state.revealActualRack = patch.revealActualRack;

    this.render();
  }

  private getSelectedCandidate(pos: PositionAnatomyData): CandidateAnatomy {
    return (
      pos.candidates.find((c) => c.move === this.state.selectedMove) ??
      pos.candidates[0]
    );
  }

  private getOrderedCandidates(pos: PositionAnatomyData): CandidateAnatomy[] {
    return [...pos.candidates].sort(
      (a, b) => a.priors[this.state.prior].rank - b.priors[this.state.prior].rank
    );
  }

  private getActivePVLine(stats: CandidatePriorStats): PVLine | null {
    if (!this.state.pvLineId || this.state.boardMode === "ply21") return null;
    return stats.pvLines.find((l) => l.id === this.state.pvLineId) ?? null;
  }

  private render(): void {
    const pos = this.getPosition();
    const ordered = this.getOrderedCandidates(pos);
    const cand = this.getSelectedCandidate(pos);
    const stats = cand.priors[this.state.prior];
    const isRewound = this.state.boardMode === "ply21" && Boolean(pos.prevTurn);
    const activePV = this.getActivePVLine(stats);
    const pvMaxPly = activePV ? activePV.steps.length - 1 : 0;
    const clampedPvPly = activePV ? Math.max(0, Math.min(this.state.pvPly, pvMaxPly)) : 0;
    if (activePV && clampedPvPly !== this.state.pvPly) {
      this.state.pvPly = clampedPvPly;
    }

    const activeStep = activePV ? activePV.steps[clampedPvPly] : null;
    let dispUsScore = pos.gameMeta.moverScore;
    let dispOppScore = pos.gameMeta.oppScore;
    let dispBag = pos.gameMeta.bagSize;
    let scoreOwnerPrefix = "Nigel";

    if (isRewound && pos.prevTurn) {
      dispUsScore = pos.prevTurn.moverScore;
      dispOppScore = pos.prevTurn.oppScore;
      dispBag = pos.prevTurn.bagSize;
      scoreOwnerPrefix = "Mike";
    } else if (activeStep) {
      dispUsScore = activeStep.usScoreAfter;
      dispOppScore = activeStep.oppScoreAfter;
      dispBag = activeStep.bagAfter;
    }

    const dispLead = dispUsScore - dispOppScore;
    const leadCls = dispLead > 0 ? "is-lead-pos" : dispLead < 0 ? "is-lead-neg" : "";
    const dispRack = activeStep ? activeStep.rackBefore : pos.gameMeta.moverRack;
    const dispRackOwner = activeStep ? activeStep.moverName.split(" ")[0] : pos.gameMeta.moverName.split(" ")[0];

    const multiPos = this.datasets.size > 1;
    const posButtons = multiPos
      ? `<div class="ma-pos-tabs" role="tablist" aria-label="Position">${Array.from(this.datasets.values())
          .map(
            (p) =>
              `<button type="button" class="ma-pos-btn ${p.id === pos.id ? "is-active" : ""}" data-action="pos" data-val="${esc(p.id)}">${esc(p.id.toUpperCase())}</button>`
          )
          .join("")}</div>`
      : pos.prevTurn
        ? `<div class="ma-seg" role="group" aria-label="Board turn">
            <button type="button" class="ma-seg-btn ${isRewound ? "is-active" : ""}" data-action="bmode" data-bmode="ply21" data-val="ply21">Mike's Turn 11 · Clue</button>
            <button type="button" class="ma-seg-btn ${!isRewound ? "is-active" : ""}" data-action="bmode" data-bmode="ply22" data-val="ply22">Nigel's Turn 11 · Move</button>
          </div>`
        : "";

    const priorButtons: Array<{ k: PriorKey; label: string }> = [
      { k: "uniform", label: "No rack inference" },
      { k: "v15", label: "With rack inference" },
      { k: "oracle", label: `Peeking at ${pos.gameMeta.trueOppRack}` },
    ];

    const activeClueMove =
      isRewound && pos.prevTurn && this.state.previewClueMoveId
        ? pos.prevTurn.skippedMoves.find((m) => m.id === this.state.previewClueMoveId) ?? null
        : null;

    this.root.innerHTML = `
      <div class="ma-topbar">
        ${posButtons}
        <div class="ma-controls-right">
          <div class="ma-seg" role="group" aria-label="What we assume about Mike's rack">
            ${priorButtons
              .map(
                (b) =>
                  `<button type="button" class="ma-seg-btn ${this.state.prior === b.k ? "is-active" : ""}" data-action="prior" data-prior="${b.k}">${esc(b.label)}</button>`
              )
              .join("")}
          </div>
        </div>
      </div>

      <div class="ma-header-strip">
        <div class="ma-title-block">
          <div class="ma-pos-title">${esc(pos.title)}</div>
          <div class="ma-pos-sub">${esc(pos.gameMeta.tournament)} · Mike Johnson vs. Nigel Richards</div>
        </div>
        <div class="ma-meta-pills">
          <span class="ma-chip ${leadCls}">${scoreOwnerPrefix} <strong>${dispUsScore}–${dispOppScore} (${dispLead >= 0 ? "+" : ""}${dispLead})</strong></span>
          <span class="ma-chip">Bag <strong>${dispBag}</strong></span>
        </div>
      </div>

      <div class="ma-grid">
        <div class="ma-board-col">
          <div class="ma-board-toolbar">
            ${
              isRewound
                ? `<div class="ma-rack-strip">
                    <span class="ma-rack-label">Mike's Turn 11 · Played <strong>${esc(pos.prevTurn!.playedDisplay)} (+${pos.prevTurn!.playedScore})</strong></span>
                  </div>`
                : `<div class="ma-rack-strip" aria-label="Rack">
                    <span class="ma-rack-label">${esc(dispRackOwner)}</span>
                    ${this.renderRackTiles(dispRack)}
                  </div>
                  <div class="ma-seg" role="group" aria-label="Board overlay">
                    ${(
                      [
                        ["off", "Clean"],
                        ["replies", "Threats"],
                        ["bingos", "Bingos"],
                      ] as Array<[ThreatOverlayMode, string]>
                    )
                      .map(
                        ([k, lbl]) =>
                          `<button type="button" class="ma-seg-btn ${this.state.overlay === k ? "is-active" : ""}" data-action="overlay" data-val="${k}">${lbl}</button>`
                      )
                      .join("")}
                  </div>`
            }
          </div>

          <div class="ma-board-frame">
            ${this.renderBoard(pos, cand, stats, activePV, clampedPvPly, isRewound)}
          </div>

          <div class="ma-board-legend">
            ${
              isRewound
                ? `<div class="ma-legend-items">
                    <span><i class="ma-legend-dot" style="background:#fbf0d9;border:1.5px dashed #945904"></i>Played: ${esc(pos.prevTurn!.playedDisplay)} (+${pos.prevTurn!.playedScore})</span>
                    ${
                      activeClueMove
                        ? `<span><i class="ma-legend-dot" style="background:#e6f0fc;border:1.5px solid #0155bf"></i>Skipped: ${esc(activeClueMove.displayMove)} (+${activeClueMove.score})</span>`
                        : ""
                    }
                  </div>
                  <span>Mike's Turn 11</span>`
                : `<div class="ma-legend-items">
                    <span><i class="ma-legend-dot" style="background:#dff5ec;border:1px solid #0e9972"></i>${esc(this.state.previewUsMove ? this.state.previewUsMove.replace(".", " ") : cand.displayMove)}</span>
                    <span><i class="ma-legend-dot" style="background:#fde4e0;border:1px solid #ef402c"></i>Mike's reply / threat</span>
                    <span><i class="ma-legend-dot" style="background:#f5e7cb;border:1.5px solid #945904"></i>Last move: J11 (WO)E</span>
                  </div>
                  <span>${pos.computeMeta.racksEnumerated ? `${pos.computeMeta.racksEnumerated.toLocaleString()} racks` : `${pos.computeMeta.worldsPerPrior.toLocaleString()} games`}</span>`
            }
          </div>

          ${!isRewound ? this.renderUnseenTilesStrip(pos) : ""}
        </div>

        <div class="ma-panel-col">
          ${
            isRewound && pos.prevTurn
              ? this.renderPrevTurnPanel(pos)
              : `<div>
                  <div class="ma-section-head">
                    <span class="ma-section-title">1. Nigel's Move · ${esc(priorDisplayLabel(this.state.prior, pos.gameMeta.trueOppRack))}</span>
                    <span class="ma-ci">Click any move to compare</span>
                  </div>
                  ${this.renderCandidatesTable(ordered)}
                </div>

                <div class="ma-tabs" role="tablist">
                  ${(
                    [
                      ["counterplay", "Replies & Lines"],
                      ["outcomes", "Across Scenarios"],
                    ] as Array<[AnatomyTab, string]>
                  )
                    .map(
                      ([k, lbl]) =>
                        `<button type="button" class="ma-tab-btn ${this.state.tab === k ? "is-active" : ""}" data-action="tab" data-val="${k}">${lbl}</button>`
                    )
                    .join("")}
                </div>

                <div class="ma-tab-body">
                  ${this.state.tab === "outcomes" ? this.renderOutcomesTab(pos, ordered, cand) : this.renderCounterplayTab(cand, stats, activePV, clampedPvPly, isRewound)}
                </div>`
          }
        </div>
      </div>
    `;

    this.bindEvents();
    this.pulseTarget = null;
  }

  private renderRackTiles(rack: string): string {
    return rack
      .split("")
      .map((ch) => {
        const isBlank = ch === "?";
        const pts = TILE_PTS[ch] ?? 0;
        return `<span class="ma-rack-tile ${isBlank ? "is-blank" : ""}">${esc(ch)}${isBlank ? "" : `<sub>${pts}</sub>`}</span>`;
      })
      .join("");
  }

  private renderBoard(
    pos: PositionAnatomyData,
    cand: CandidateAnatomy,
    stats: CandidatePriorStats,
    activePV: PVLine | null,
    pvPly: number,
    isRewound: boolean
  ): string {
    const baseTiles = isRewound && pos.prevTurn ? pos.prevTurn.boardTiles : pos.board.tiles;
    const baseBlanks = isRewound && pos.prevTurn ? pos.prevTurn.boardIsBlank : pos.board.isBlank;
    const lastOppSet = isRewound ? new Set<number>() : new Set(pos.board.lastOppSquares);

    const ghostUs = new Map<number, MovePlacementTile>();
    const ghostOpp = new Map<number, MovePlacementTile>();
    const ghostClue = new Map<number, MovePlacementTile>();
    const ghostPlayedPrev = new Map<number, MovePlacementTile>();
    const committedExtra = new Map<number, MovePlacementTile>();

    if (isRewound && pos.prevTurn) {
      for (const t of pos.prevTurn.playedTiles) {
        ghostPlayedPrev.set(t.row * 15 + t.col, t);
      }
      if (this.state.previewClueMoveId) {
        const cm = pos.prevTurn.skippedMoves.find((m) => m.id === this.state.previewClueMoveId);
        if (cm) {
          for (const t of cm.tiles) {
            ghostClue.set(t.row * 15 + t.col, t);
          }
        }
      }
    } else if (activePV) {
      for (let i = 0; i <= pvPly; i++) {
        const st = activePV.steps[i];
        for (const t of st.tiles) {
          const sq = t.row * 15 + t.col;
          if (i < pvPly) {
            committedExtra.set(sq, t);
          } else if (st.mover === "us") {
            ghostUs.set(sq, t);
          } else {
            ghostOpp.set(sq, t);
          }
        }
      }
    } else {
      const usTiles = this.state.previewUsMove ? parseSiuTiles(this.state.previewUsMove) : cand.tiles;
      for (const t of usTiles) {
        ghostUs.set(t.row * 15 + t.col, t);
      }
      if (this.state.previewThreatMove) {
        const thr = stats.topThreats.find((t) => t.move === this.state.previewThreatMove);
        const lane = stats.counterplay?.whenOppBingos.lanes.find(
          (l) => l.moveKey === this.state.previewThreatMove
        );
        const tiles = thr?.tiles ?? lane?.tiles ?? parseSiuTiles(this.state.previewThreatMove);
        for (const t of tiles) {
          ghostOpp.set(t.row * 15 + t.col, t);
        }
      }
    }

    const heatMap =
      isRewound || activePV || this.state.overlay === "off"
        ? new Map<number, number>()
        : heatmapToMap(this.state.overlay === "bingos" ? stats.bingoHeatmap : stats.threatHeatmap);
    const maxHeat = heatMap.size > 0 ? Math.max(...Array.from(heatMap.values()), 0.15) : 1;

    const colHdr =
      `<div class="ma-col-headers"><span></span>` +
      COLS.split("")
        .map((c) => `<span>${c}</span>`)
        .join("") +
      `</div>`;

    const rowsHtml: string[] = [];
    for (let r = 0; r < 15; r++) {
      let cells = `<span class="ma-row-label">${r + 1}</span>`;
      for (let c = 0; c < 15; c++) {
        const sq = r * 15 + c;
        const baseTid = baseTiles[sq];
        const baseBlk = baseBlanks[sq] === 1;
        const extra = committedExtra.get(sq);
        const gClue = ghostClue.get(sq);
        const gPrev = ghostPlayedPrev.get(sq);
        const gOpp = ghostOpp.get(sq);
        const gUs = ghostUs.get(sq);
        const heat = heatMap.get(sq) ?? 0;

        const bInfo = bonusInfo(BONUS_GRID[sq]);
        const classes = ["ma-sq"];
        if (bInfo.cls) classes.push(bInfo.cls);

        let inner = "";
        const pt = this.pulseTarget;
        if (gClue) {
          classes.push("ghost-clue");
          if (pt === "clue") classes.push("ma-pulse-tile");
          const ch = gClue.isBlank ? gClue.letter.toLowerCase() : gClue.letter;
          const pts = gClue.isBlank ? 0 : (TILE_PTS[gClue.letter] ?? 0);
          inner = `${esc(ch)}<span class="ma-sq-pts">${pts}</span>`;
        } else if (gPrev) {
          classes.push("ghost-played-prev");
          const ch = gPrev.isBlank ? gPrev.letter.toLowerCase() : gPrev.letter;
          const pts = gPrev.isBlank ? 0 : (TILE_PTS[gPrev.letter] ?? 0);
          inner = `${esc(ch)}<span class="ma-sq-pts">${pts}</span>`;
        } else if (gOpp) {
          classes.push("ghost-opp");
          if (pt === "opp" || pt === "pv") classes.push("ma-pulse-tile");
          const ch = gOpp.isBlank ? gOpp.letter.toLowerCase() : gOpp.letter;
          const pts = gOpp.isBlank ? 0 : (TILE_PTS[gOpp.letter] ?? 0);
          inner = `${esc(ch)}<span class="ma-sq-pts">${pts}</span>`;
        } else if (gUs) {
          classes.push("ghost-us");
          if (pt === "us" || pt === "pv") classes.push("ma-pulse-tile");
          const ch = gUs.isBlank ? gUs.letter.toLowerCase() : gUs.letter;
          const pts = gUs.isBlank ? 0 : (TILE_PTS[gUs.letter] ?? 0);
          inner = `${esc(ch)}<span class="ma-sq-pts">${pts}</span>`;
        } else if (extra) {
          classes.push("has-tile");
          if (extra.isBlank) classes.push("is-blank-tile");
          const ch = extra.isBlank ? extra.letter.toLowerCase() : extra.letter;
          const pts = extra.isBlank ? 0 : (TILE_PTS[extra.letter] ?? 0);
          inner = `${esc(ch)}<span class="ma-sq-pts">${pts}</span>`;
        } else if (baseTid > 0) {
          classes.push("has-tile");
          if (baseBlk) classes.push("is-blank-tile");
          if (!activePV && lastOppSet.has(sq)) classes.push("is-last-opp");
          const letter = ALPHA[baseTid] ?? "?";
          const ch = baseBlk ? letter.toLowerCase() : letter;
          const pts = baseBlk ? 0 : (TILE_PTS[letter] ?? 0);
          inner = `${esc(ch)}<span class="ma-sq-pts">${pts}</span>`;
        } else {
          if (bInfo.label) {
            inner = `<span class="ma-sq-bonus">${bInfo.label}</span>`;
          }
          if (heat > 0.005) {
            const norm = Math.min(1, heat / maxHeat);
            const alpha = (0.09 + 0.44 * Math.pow(norm, 0.85)).toFixed(3);
            const rgb = this.state.overlay === "bingos" ? "217, 119, 6" : "239, 64, 44";
            inner += `<span class="ma-sq-heat" style="background:rgba(${rgb},${alpha})"></span>`;
            if (heat >= 0.12) {
              inner += `<span class="ma-sq-heat-pct">${Math.round(heat * 100)}</span>`;
            }
          }
        }
        cells += `<div class="${classes.join(" ")}" title="${COLS[c]}${r + 1}${heat > 0 ? ` · ${Math.round(heat * 100)}% of replies land here` : ""}">${inner}</div>`;
      }
      rowsHtml.push(`<div class="ma-board-row">${cells}</div>`);
    }

    return `${colHdr}<div class="ma-board-rows">${rowsHtml.join("")}</div>`;
  }

  private renderPVBar(stats: CandidatePriorStats, activePV: PVLine | null, pvPly: number): string {
    if (!stats.pvLines || stats.pvLines.length === 0) return "";

    const linePills = stats.pvLines
      .map((l) => {
        const isAct = activePV?.id === l.id;
        const lbl = l.label || (l.outcome === "loss" ? "Sample Loss" : "Sample Win");
        return `<button type="button" class="ma-pv-pill ${l.outcome === "loss" ? "is-loss" : ""} ${isAct ? "is-active" : ""}" data-action="pv-line" data-val="${esc(l.id)}">▶ ${esc(lbl)} (${l.finalSpread >= 0 ? "+" : ""}${l.finalSpread})</button>`;
      })
      .join("");

    if (!activePV) {
      return `
        <div class="ma-seq-pv">
          <div class="ma-seq-pv-inline">
            <span class="ma-seq-pv-label">↳ Play out a line</span>
            <div class="ma-pv-select-row">${linePills}</div>
          </div>
        </div>
      `;
    }

    const stepsHtml = activePV.steps
      .map(
        (st, i) =>
          `<button type="button" class="ma-pv-step-btn ${i === pvPly ? "is-active" : ""} ${i === pvPly && this.pulseTarget === "pv" ? "ma-pulse-row" : ""}" data-action="pv-ply" data-val="${i}">${i === 0 ? "0" : `+${i}`}. ${esc(st.displayMove)} (+${st.score})</button>`
      )
      .join("");

    const cur = activePV.steps[pvPly];
    return `
      <div class="ma-seq-pv is-open">
        <div class="ma-pv-head">
          <div class="ma-pv-select-row">
            ${linePills}
            <button type="button" class="ma-pv-pill" data-action="pv-close">✕ Exit</button>
          </div>
          <div class="ma-pv-nav">
            <button type="button" data-action="pv-prev" ${pvPly <= 0 ? "disabled" : ""}>← Prev</button>
            <button type="button" data-action="pv-next" ${pvPly >= activePV.steps.length - 1 ? "disabled" : ""}>Next →</button>
          </div>
        </div>
        <div class="ma-pv-steps">${stepsHtml}</div>
        <div class="ma-pv-caption">
          <strong>${esc(cur.moverName)}</strong> (${esc(cur.rackBefore)}) plays <code>${esc(cur.displayMove)}</code> (+${cur.score})
          · ${esc(activePV.summary)}
        </div>
      </div>
    `;
  }

  private renderCandidatesTable(ordered: CandidateAnatomy[]): string {
    const rows = ordered
      .map((c) => {
        const st = c.priors[this.state.prior];
        const isSel = c.move === this.state.selectedMove;
        const badge = c.isPlayed ? `<span class="ma-badge ma-badge-played">Nigel</span>` : "";
        const bagAfter = st.searchBreakdown?.bagAfter ?? (c.isExchange ? 7 : 7 - c.tiles.length);
        const bagColor = bagAfter <= 2 ? "var(--coral-ink)" : "var(--ink-secondary)";

        return `
          <tr class="ma-cand-row ${isSel ? "is-selected" : ""} ${isSel && this.pulseTarget === "us" ? "ma-pulse-row" : ""} ${st.rank === 1 ? "is-rank1" : ""}" data-action="cand" data-val="${esc(c.move)}">
            <td class="num">${st.rank}</td>
            <td>
              <span class="ma-move-name">${esc(c.displayMove)}</span>${badge}
            </td>
            <td class="num">${c.isExchange ? "—" : `+${c.score}`}</td>
            <td class="num" style="color:var(--ink-secondary)">${esc(c.leave || "∅")}</td>
            <td class="num" style="color:${bagColor}">${bagAfter}</td>
            <td class="num">
              <span class="ma-wp-bar-wrap">
                <span class="ma-wp-track"><span class="ma-wp-fill" style="width:${Math.max(2, Math.min(100, st.wpPct))}%"></span></span>
                <strong>${st.wpPct.toFixed(1)}%</strong>
              </span>
            </td>
          </tr>
        `;
      })
      .join("");

    return `
      <table class="ma-cand-table">
        <thead>
          <tr>
            <th class="num">#</th>
            <th>Move</th>
            <th class="num">Pts</th>
            <th class="num">Leave</th>
            <th class="num" title="Tiles remaining in the bag after this move">Bag</th>
            <th class="num" title="Win probability with both sides searching and 100% exact empty-bag endgame solves">Win %</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;
  }

  private renderCounterplayTab(
    cand: CandidateAnatomy,
    stats: CandidatePriorStats,
    activePV: PVLine | null,
    pvPly: number,
    isRewound: boolean
  ): string {
    const sb = stats.searchBreakdown;
    const yePct = stats.yeSetupRatePct ?? sb?.yeSetup.ratePct ?? 0;
    const bagAfter = sb?.bagAfter ?? (cand.isExchange ? 7 : 7 - cand.tiles.length);

    const threatItems = stats.topThreats
      .slice(0, 6)
      .map((t) => {
        const isAct = this.state.previewThreatMove === t.move;
        const isYe = Boolean(t.isYeSetup);
        const isLane = Boolean(t.isBingoLane);
        const swingCls = t.avgWinPctWhenPlayed < stats.wpPct - 3 ? "neg" : "pos";
        const exLine =
          isLane && t.examples && t.examples.length > 0
            ? `<div class="ma-threat-examples">e.g. ${t.examples.map((e) => `<code>${esc(e)}</code>`).join(", ")}</div>`
            : "";
        return `
          <div class="ma-threat-item ${isAct ? "is-active" : ""} ${isAct && this.pulseTarget === "opp" ? "ma-pulse-row" : ""} ${isLane ? "is-lane" : ""} ${isYe ? "is-ye" : ""}" data-action="threat" data-val="${esc(t.move)}" title="Click to preview on board">
            <div>
              <span class="ma-move-name">${esc(t.displayMove)}</span>
              ${isYe ? `<span class="ma-badge ma-badge-ye">8K Setup</span>` : ""}
              ${t.isBingo ? `<span class="ma-badge ma-badge-bingo">${isLane ? "Bingo Lane" : "Bingo"}</span>` : ""}
              ${exLine}
            </div>
            <div style="font-family:var(--font-mono);text-align:right">${isLane ? "~" : ""}+${t.score}</div>
            <div style="font-family:var(--font-mono);text-align:right;color:var(--ink-secondary)">${t.freqPct.toFixed(1)}%</div>
            <div class="ma-threat-swing ${swingCls}">${t.avgWinPctWhenPlayed.toFixed(0)}% win</div>
          </div>
        `;
      })
      .join("");

    const bagCls = bagAfter <= 2 ? "is-danger" : bagAfter === 7 ? "is-good" : "";
    const yeCls = yePct >= 35 ? "is-danger" : yePct === 0 ? "is-good" : "";

    return `
      <div class="ma-seq-branch">
        <div class="ma-seq-header">
          <span class="ma-section-title">2. After ${esc(cand.displayMove)} · Mike's Top Replies</span>
          <div class="ma-seq-pills">
            <span class="ma-seq-stat ${bagCls}">Bag <strong>${bagAfter}</strong></span>
            <span class="ma-seq-stat ${yeCls}">8K setups <strong>${yePct.toFixed(0)}%</strong></span>
            <span class="ma-seq-stat">Bingos <strong>${stats.oppBingoRatePct.toFixed(0)}%</strong></span>
          </div>
        </div>

        <div class="ma-threat-list">${threatItems}</div>

        ${!isRewound ? this.renderPVBar(stats, activePV, pvPly) : ""}
      </div>
    `;
  }

  private renderUnseenTilesStrip(pos: PositionAnatomyData): string {
    const copies: UnseenTileCopy[] =
      pos.belief.unseenTileCopies && pos.belief.unseenTileCopies.length > 0
        ? pos.belief.unseenTileCopies
        : pos.gameMeta.unseenTiles.split("").map((ch) => ({
            tile: ch,
            copyIndex: 1,
            totalCopies: 1,
            uniformProbPct: 50,
            v15ProbPct: 50,
            oracleProbPct: 50,
          }));

    const effPrior: PriorKey = this.state.prior;

    const hintText =
      effPrior === "oracle"
        ? `Highlighted = Mike's rack (${pos.gameMeta.trueOppRack})`
        : effPrior === "v15"
          ? "Brighter = likelier on Mike's rack · Hover for %"
          : "Hover any tile for odds";

    const n = copies.length;
    const tileEls = copies
      .map((tc, idx) => {
        const isBlank = tc.tile === "?";
        const pts = TILE_PTS[tc.tile] ?? 0;
        let opacity = 0.88;
        let sat = 0.85;
        let extraCls = "";
        let tip = "";

        const dupLabel =
          tc.totalCopies > 1
            ? tc.copyIndex === 1
              ? `≥1 ${tc.tile}`
              : `both ${tc.tile}s`
            : tc.tile;

        if (effPrior === "uniform") {
          opacity = 0.9;
          sat = 0.88;
          tip = `${tc.tile}${tc.totalCopies > 1 ? ` (#${tc.copyIndex})` : ""}: ${tc.uniformProbPct.toFixed(0)}% chance Mike holds ${dupLabel}`;
        } else if (effPrior === "v15") {
          const p = tc.v15ProbPct;
          const t = Math.max(0, Math.min(1, (p - 18) / (83 - 18)));
          opacity = 0.28 + 0.72 * t;
          sat = 0.25 + 0.85 * t;
          if (tc.v15ProbPct - tc.uniformProbPct >= 5) {
            extraCls = "is-clue-up";
          } else if (tc.v15ProbPct - tc.uniformProbPct <= -6) {
            extraCls = "is-clue-down";
          }
          tip = `${tc.tile}${tc.totalCopies > 1 ? ` (#${tc.copyIndex})` : ""}: ${p.toFixed(0)}% Mike holds ${dupLabel} (${tc.uniformProbPct.toFixed(0)}% random)`;
        } else {
          const held = tc.oracleProbPct >= 50;
          opacity = held ? 1.0 : 0.25;
          sat = held ? 1.05 : 0.2;
          extraCls = held ? "is-oracle-held" : "is-oracle-bag";
          tip = held
            ? `${tc.tile}: On Mike's rack (100%)`
            : `${tc.tile}${tc.totalCopies > 1 ? ` (#${tc.copyIndex})` : ""}: In the bag (0%)`;
        }

        const edgeCls = idx <= 2 ? "tip-left" : idx >= n - 3 ? "tip-right" : "";
        return `<span class="ma-rack-tile ma-unseen-tile ${isBlank ? "is-blank" : ""} ${extraCls} ${edgeCls}" style="opacity:${opacity.toFixed(2)};filter:saturate(${sat.toFixed(2)})" data-tip="${esc(tip)}" tabindex="0">${esc(tc.tile)}${isBlank ? "" : `<sub>${pts}</sub>`}</span>`;
      })
      .join("");

    const showLeaves = effPrior !== "uniform";
    const showActual = this.state.revealActualRack || this.state.prior === "oracle";
    const leavesHtml = showLeaves
      ? `<div class="ma-unseen-leaves">
          <div class="ma-unseen-subhead">
            <span class="ma-unseen-label">Most Likely 6-Tile Leaves Mike Kept</span>
            <button type="button" class="ma-pv-pill ${showActual ? "is-active" : ""}" data-action="toggle-actual">
              ${showActual ? `Actual: ${esc(pos.gameMeta.trueOppRack)}` : "Reveal actual"}
            </button>
          </div>
          <div class="ma-leaves-compact">
            ${pos.belief.topLeaves
              .slice(0, 6)
              .map((lv) => {
                const isTrue = showActual && lv.isTrueLeave;
                const pct = lv.v15Pct ?? lv.v14Pct;
                return `<span class="ma-leaf-chip ${isTrue ? "is-true-rack" : ""}"><strong>${esc(lv.leave)}${isTrue ? " ★" : ""}</strong><em>${pct.toFixed(1)}%</em></span>`;
              })
              .join("")}
          </div>
        </div>`
      : "";

    return `
      <div class="ma-unseen-box">
        <div class="ma-unseen-head">
          <span class="ma-unseen-label">Unseen Tiles (${n})</span>
          <span class="ma-unseen-hint">${esc(hintText)}</span>
        </div>
        <div class="ma-unseen-tiles" aria-label="Unseen tiles">${tileEls}</div>
        ${leavesHtml}
      </div>
    `;
  }

  private renderPrevTurnPanel(pos: PositionAnatomyData): string {
    const pt = pos.prevTurn!;
    const clueCards = pt.skippedMoves
      .map((m) => {
        const isAct = this.state.previewClueMoveId === m.id;
        return `
          <div class="ma-clue-card is-${m.signalKind} ${isAct ? "is-active" : ""} ${isAct && this.pulseTarget === "clue" ? "ma-pulse-row" : ""}" data-action="clue-move" data-val="${esc(m.id)}">
            <div class="ma-clue-head">
              <span class="ma-move-name">${esc(m.displayMove)} <span style="color:var(--ink-secondary);font-weight:500">(+${m.score})</span></span>
              <span class="ma-clue-signal">${esc(m.tileSignal)}</span>
            </div>
            <div class="ma-clue-desc">${esc(m.explanation)}</div>
          </div>
        `;
      })
      .join("");

    return `
      <div class="ma-prevturn-panel">
        <div class="ma-section-head">
          <span class="ma-section-title">Mike's Turn 11 · Played ${esc(pt.playedDisplay)} (+${pt.playedScore})</span>
          <button type="button" class="ma-rewind-btn" data-action="bmode" data-val="ply22">Back to Nigel's Turn 11 →</button>
        </div>
        <p class="ma-prevturn-note">
          Trailing <strong>${pt.moverScore}–${pt.oppScore}</strong> with <strong>${pt.bagSize}</strong> in the bag, Mike played a single <code>E</code> for 6 points—passing up scoring plays and bingos. Click any skipped move below to preview it on the board.
        </p>
        <div class="ma-clue-list">${clueCards}</div>
      </div>
    `;
  }

  private renderOutcomesTab(
    pos: PositionAnatomyData,
    ordered: CandidateAnatomy[],
    cand: CandidateAnatomy
  ): string {
    const rowH = 26;
    const cH = ordered.length * rowH + 26;
    const xL = 112;
    const xR = 374;
    const minP2 = 55;
    const maxP2 = 90;
    const sx2 = (v: number) => xL + ((Math.max(minP2, Math.min(maxP2, v)) - minP2) / (maxP2 - minP2)) * (xR - xL);
    const grid2 = [60, 70, 80, 90]
      .map(
        (v) =>
          `<line x1="${sx2(v).toFixed(1)}" y1="8" x2="${sx2(v).toFixed(1)}" y2="${cH - 18}" stroke="#e7e6e1" stroke-width="1"/>
           <text x="${sx2(v).toFixed(1)}" y="${cH - 4}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9" fill="#676767">${v}%</text>`
      )
      .join("");

    const rows2 = ordered
      .map((c, idx) => {
        const y = 20 + idx * rowH;
        const uWp = c.priors.uniform.wpPct;
        const vWp = c.priors.v15.wpPct;
        const oWp = c.priors.oracle.wpPct;
        const xU = sx2(uWp);
        const xV = sx2(vWp);
        const xO = sx2(oWp);
        const minX = Math.min(xU, xV, xO);
        const maxX = Math.max(xU, xV, xO);
        const isSel = c.move === cand.move;
        return `
          <text x="104" y="${y + 4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="${isSel ? "700" : "500"}" fill="${isSel ? "#0155bf" : "#282828"}">${esc(c.displayMove)}</text>
          <line x1="${minX.toFixed(1)}" y1="${y}" x2="${maxX.toFixed(1)}" y2="${y}" stroke="#d5d3cb" stroke-width="2"/>
          <polygon points="${xO.toFixed(1)},${y - 4.5} ${(xO + 4.5).toFixed(1)},${y} ${xO.toFixed(1)},${y + 4.5} ${(xO - 4.5).toFixed(1)},${y}" fill="#0e9972"><title>Peeking at ${pos.gameMeta.trueOppRack}: ${oWp.toFixed(1)}%</title></polygon>
          <circle cx="${xU.toFixed(1)}" cy="${y}" r="4.2" fill="#f7a224"><title>No rack inference: ${uWp.toFixed(1)}%</title></circle>
          <circle cx="${xV.toFixed(1)}" cy="${y}" r="4.6" fill="#0155bf"><title>With rack inference: ${vWp.toFixed(1)}%</title></circle>
          <text x="434" y="${y + 4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="10" fill="#504945">${uWp.toFixed(0)} / ${vWp.toFixed(0)}%</text>
        `;
      })
      .join("");

    const byMove = new Map(pos.candidates.map((c) => [c.move, c]));
    const cBest = byMove.get("ex.EELLNT");
    const cNigel = byMove.get("ex.EELLT");
    const cAllee = byMove.get("B6.ALLEE");

    const scenRows: Array<{ key: PriorKey; label: string }> = [
      { key: "uniform", label: "No rack inference" },
      { key: "v15", label: "With rack inference" },
      { key: "oracle", label: `Peeking at ${pos.gameMeta.trueOppRack}` },
    ];

    const scenTableHtml =
      cBest && cNigel && cAllee
        ? `<div class="ma-chart-box">
            <div class="ma-section-head">
              <span class="ma-section-title">Exchanging vs. B6 ALLEE Across Every Scenario</span>
              <span class="ma-ci">Click a row to switch</span>
            </div>
            <table class="ma-scen-table">
              <thead>
                <tr>
                  <th>Scenario</th>
                  <th class="num">exch EELLNT</th>
                  <th class="num">Nigel (EELLT)</th>
                  <th class="num">B6 ALLEE</th>
                  <th class="num">Edge</th>
                </tr>
              </thead>
              <tbody>
                ${scenRows
                  .map((r) => {
                    const bWp = cBest.priors[r.key].wpPct;
                    const nWp = cNigel.priors[r.key].wpPct;
                    const aWp = cAllee.priors[r.key].wpPct;
                    const edge = bWp - aWp;
                    return `
                      <tr class="${this.state.prior === r.key ? "is-active" : ""}" data-action="prior" data-prior="${r.key}">
                        <td>${esc(r.label)}</td>
                        <td class="num"><strong>${bWp.toFixed(1)}%</strong></td>
                        <td class="num">${nWp.toFixed(1)}%</td>
                        <td class="num" style="color:var(--coral-ink)">${aWp.toFixed(1)}%</td>
                        <td class="num" style="color:var(--emerald);font-weight:700">+${edge.toFixed(1)}%</td>
                      </tr>
                    `;
                  })
                  .join("")}
              </tbody>
            </table>
          </div>`
        : "";

    return `
      <div class="ma-chart-box">
        <div class="ma-section-head">
          <span class="ma-section-title">Win Odds Across Rack Assumptions</span>
          <span class="ma-ci"><span style="color:#d98300">●</span> No inference · <span style="color:#0155bf">●</span> Rack inference · <span style="color:#0e9972">◆</span> ${esc(pos.gameMeta.trueOppRack)}</span>
        </div>
        <svg class="ma-chart-svg" viewBox="0 0 440 ${cH}" role="img" aria-label="Win odds across rack assumptions">
          ${grid2}
          ${rows2}
        </svg>
      </div>

      ${scenTableHtml}
    `;
  }

  private bindEvents(): void {
    this.root.querySelectorAll<HTMLElement>("[data-action]").forEach((el) => {
      el.addEventListener("click", () => {
        const action = el.dataset.action;
        const val = el.dataset.val ?? "";
        if (action === "pos") {
          this.applyState({ positionId: val });
        } else if (action === "prior") {
          this.applyState({ prior: el.dataset.prior as PriorKey });
        } else if (action === "bmode") {
          this.applyState({ boardMode: val as BoardTimeMode });
        } else if (action === "overlay") {
          this.applyState({ overlay: val as ThreatOverlayMode, pvLineId: null, boardMode: "ply22" });
        } else if (action === "cand") {
          this.applyState({ selectedMove: val, boardMode: "ply22" });
        } else if (action === "tab") {
          this.applyState({ tab: val as AnatomyTab });
        } else if (action === "threat") {
          const next = this.state.previewThreatMove === val ? null : val;
          this.applyState({ previewThreatMove: next, pvLineId: null, boardMode: "ply22" });
        } else if (action === "clue-move") {
          const next = this.state.previewClueMoveId === val && this.state.boardMode === "ply21" ? null : val;
          this.applyState({ boardMode: "ply21", previewClueMoveId: next, pvLineId: null });
        } else if (action === "pv-line") {
          this.applyState({ pvLineId: val, pvPly: 1, previewThreatMove: null, boardMode: "ply22" });
        } else if (action === "pv-close") {
          this.applyState({ pvLineId: null, pvPly: 0 });
        } else if (action === "pv-prev") {
          this.applyState({ pvPly: Math.max(0, this.state.pvPly - 1) });
        } else if (action === "pv-next") {
          this.applyState({ pvPly: this.state.pvPly + 1 });
        } else if (action === "pv-ply") {
          this.applyState({ pvPly: Number(val) });
        } else if (action === "toggle-actual") {
          this.applyState({ revealActualRack: !this.state.revealActualRack });
        }
      });
    });
  }
}

export function bindScrollytelling(
  controller: MoveAnatomyController,
  beats: ScrollyBeat[],
  container: HTMLElement
): void {
  const beatEls = Array.from(container.querySelectorAll<HTMLElement>(".ma-beat[data-beat-id]"));
  const beatMap = new Map(beats.map((b) => [b.id, b]));
  let activeId = "";

  const activate = (id: string, force = false) => {
    if (!force && id === activeId) return;
    const beat = beatMap.get(id);
    if (!beat) return;
    activeId = id;
    for (const el of beatEls) {
      el.classList.toggle("is-active", el.dataset.beatId === id);
    }
    controller.applyState(beat.state, true);
  };

  for (const el of beatEls) {
    el.addEventListener("click", () => {
      if (el.dataset.beatId) activate(el.dataset.beatId, true);
    });
  }

  container.querySelectorAll<HTMLElement>(".ma-story-link").forEach((link) => {
    link.addEventListener("click", (e) => {
      e.stopPropagation();
      const beatEl = link.closest<HTMLElement>(".ma-beat[data-beat-id]");
      const beatId = beatEl?.dataset.beatId;
      if (beatId) {
        activeId = beatId;
        for (const el of beatEls) {
          el.classList.toggle("is-active", el.dataset.beatId === beatId);
        }
      }
      const patch: Partial<AnatomyViewState> = {};
      let pulse: PulseTarget = "us";

      if (link.dataset.maPrior) {
        patch.prior = link.dataset.maPrior as PriorKey;
        pulse = "prior";
      }
      if (link.dataset.maTab) {
        patch.tab = link.dataset.maTab as AnatomyTab;
      }
      if (link.dataset.maOverlay) {
        patch.overlay = link.dataset.maOverlay as ThreatOverlayMode;
      }
      if (link.dataset.maBmode) {
        patch.boardMode = link.dataset.maBmode as BoardTimeMode;
      }
      if (link.dataset.maMove) {
        patch.selectedMove = link.dataset.maMove;
        patch.boardMode = "ply22";
        patch.pvLineId = null;
        if (!link.dataset.maThreat) patch.previewThreatMove = null;
        if (!link.dataset.maPreviewUs) patch.previewUsMove = null;
        if (!link.dataset.maTab) patch.tab = "counterplay";
        pulse = "us";
      }
      if (link.dataset.maPreviewUs) {
        patch.boardMode = "ply22";
        patch.pvLineId = null;
        patch.previewThreatMove = null;
        patch.previewUsMove = link.dataset.maPreviewUs;
        if (!link.dataset.maTab) patch.tab = "counterplay";
        pulse = "us";
      }
      if (link.dataset.maThreat) {
        patch.boardMode = "ply22";
        patch.pvLineId = null;
        patch.previewThreatMove = link.dataset.maThreat;
        if (!link.dataset.maTab) patch.tab = "counterplay";
        if (!link.dataset.maOverlay) patch.overlay = "replies";
        pulse = "opp";
      }
      if (link.dataset.maPv) {
        patch.boardMode = "ply22";
        patch.pvLineId = link.dataset.maPv;
        patch.pvPly = link.dataset.maPly !== undefined ? Number(link.dataset.maPly) : 1;
        patch.previewThreatMove = null;
        if (!link.dataset.maTab) patch.tab = "counterplay";
        pulse = "pv";
      }
      if (link.dataset.maClue) {
        patch.boardMode = "ply21";
        patch.previewClueMoveId = link.dataset.maClue;
        patch.pvLineId = null;
        pulse = "clue";
      }

      controller.applyState(patch, false, pulse);
    });
  });

  if ("IntersectionObserver" in window && beatEls.length > 0) {
    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((e) => e.isIntersecting)
          .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (visible.length > 0) {
          const id = (visible[0].target as HTMLElement).dataset.beatId;
          if (id) activate(id, false);
        }
      },
      { rootMargin: "-22% 0px -52% 0px", threshold: 0.1 }
    );
    for (const el of beatEls) observer.observe(el);
  }
}
