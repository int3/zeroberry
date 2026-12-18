import React, { useMemo } from "react";
import {
  BOARD_DIM,
  BONUS_GRID,
  LETTER_CHARS,
  TILE_SCORES,
  type BonusCode,
  type CandidateMoveEval,
  type HumanTilePlacement,
} from "../engine/types";

export type BoardOverlayMode =
  | "off"
  | "opp_reply"
  | "opp_reply_win"
  | "my_placed"
  | "my_placed_win"
  | "tile_attn";

interface BoardProps {
  boardTiles: number[]; // [225]
  boardIsBlank: number[]; // [225]
  /** Optional highlights for newly placed tiles from the last committed move */
  lastMoveSquares?: Set<number>;
  /** Pending human placements in Play mode */
  pendingPlacements?: HumanTilePlacement[];
  /** Candidate move hovered/selected in Brain panel to preview as ghost tiles */
  previewMove?: CandidateMoveEval | null;
  /** Optional secondary comparison move (e.g., played move vs best move in Analyzer) */
  playedMoveHighlight?: CandidateMoveEval | null;
  /** Interactive mode (Play mode) */
  interactive?: boolean;
  cursor?: { row: number; col: number; dir: 0 | 1 } | null;
  onSquareClick?: (row: number, col: number) => void;
  onTileDrop?: (row: number, col: number, letter: number, isBlank: boolean) => void;
  /** Interpretability overlays */
  overlayMode?: BoardOverlayMode;
  spatialProbs?: number[] | null; // [225 * 4]
  tileToBoardAttn?: number[] | null; // [27 * 225]
  selectedAttnTile?: number; // 0..26
  theme?: "light" | "dark";
}

const COL_LABELS = "ABCDEFGHIJKLMNO".split("");

function bonusClass(code: BonusCode): string {
  switch (code) {
    case 4:
      return "bg-[#f8d7d2] text-[#b42318] border-[#ebb1a8] dark:bg-rose-900/85 dark:text-rose-200/90 dark:border-rose-700/50";
    case 3:
    case 5:
      return "bg-[#fbe9e5] text-[#c43a2b] border-[#f2c8c0] dark:bg-pink-900/65 dark:text-pink-200/90 dark:border-pink-700/40";
    case 2:
      return "bg-[#d0e2f8] text-[#0147a0] border-[#9ec1ee] dark:bg-blue-900/80 dark:text-blue-200/90 dark:border-blue-700/50";
    case 1:
      return "bg-[#e7f0fc] text-[#0155bf] border-[#c4daf5] dark:bg-sky-900/65 dark:text-sky-200/90 dark:border-sky-700/40";
    default:
      return "bg-[#ebeae7] text-[#676767] border-[#dcdbd6] dark:bg-[#151d2e] dark:text-slate-500 dark:border-slate-800/80";
  }
}

function bonusLabel(code: BonusCode): string {
  switch (code) {
    case 4:
      return "3W";
    case 3:
      return "2W";
    case 5:
      return "★";
    case 2:
      return "3L";
    case 1:
      return "2L";
    default:
      return "";
  }
}

export const Board: React.FC<BoardProps> = ({
  boardTiles,
  boardIsBlank,
  lastMoveSquares,
  pendingPlacements = [],
  previewMove = null,
  playedMoveHighlight = null,
  interactive = false,
  cursor = null,
  onSquareClick,
  onTileDrop,
  overlayMode = "off",
  spatialProbs = null,
  tileToBoardAttn = null,
  selectedAttnTile = 0,
  theme = "dark",
}) => {
  const pendingMap = useMemo(() => {
    const m = new Map<number, HumanTilePlacement>();
    for (const p of pendingPlacements) {
      m.set(p.row * BOARD_DIM + p.col, p);
    }
    return m;
  }, [pendingPlacements]);

  const previewMap = useMemo(() => {
    const m = new Map<number, { letter: number; isBlank: boolean; isBest: boolean }>();
    const addMove = (mv: CandidateMoveEval | null, isBest: boolean) => {
      if (!mv || mv.moveType !== 0) return;
      for (let k = 0; k < mv.tilesLength; k++) {
        const t = mv.tiles[k];
        if (t <= 0) continue; // played-through square
        const r = mv.row + (mv.dir === 1 ? k : 0);
        const c = mv.col + (mv.dir === 0 ? k : 0);
        const sq = r * BOARD_DIM + c;
        if (!m.has(sq)) {
          m.set(sq, { letter: t, isBlank: mv.tileIsBlank[k] === 1, isBest });
        }
      }
    };
    addMove(previewMove, true);
    if (!previewMove) {
      addMove(playedMoveHighlight, false);
    }
    return m;
  }, [previewMove, playedMoveHighlight]);

  // Compute normalized heat intensity [0..1] for active overlay
  const heatValues = useMemo(() => {
    if (overlayMode === "off") return null;
    const vals = new Float32Array(225);
    if (overlayMode === "tile_attn") {
      if (!tileToBoardAttn || tileToBoardAttn.length < 27 * 225) return null;
      const base = selectedAttnTile * 225;
      let maxV = 1e-6;
      for (let i = 0; i < 225; i++) {
        const v = tileToBoardAttn[base + i];
        vals[i] = v;
        if (v > maxV) maxV = v;
      }
      for (let i = 0; i < 225; i++) vals[i] = vals[i] / maxV;
      return { norm: vals, raw: tileToBoardAttn.slice(base, base + 225) };
    }
    if (!spatialProbs || spatialProbs.length < 225 * 4) return null;
    const chan =
      overlayMode === "my_placed"
        ? 0
        : overlayMode === "opp_reply"
          ? 1
          : overlayMode === "my_placed_win"
            ? 2
            : 3;
    const raw = new Float32Array(225);
    let maxV = 0.05;
    for (let i = 0; i < 225; i++) {
      const v = boardTiles[i] > 0 ? 0 : spatialProbs[i * 4 + chan];
      raw[i] = v;
      if (v > maxV) maxV = v;
    }
    for (let i = 0; i < 225; i++) vals[i] = Math.min(1, raw[i] / maxV);
    return { norm: vals, raw: Array.from(raw) };
  }, [overlayMode, spatialProbs, tileToBoardAttn, selectedAttnTile, boardTiles]);

  function heatColor(norm: number): string {
    if (norm < 0.08) return "transparent";
    if (theme === "light") {
      // Harmonized with writeup/styles.css editorial palette (--coral, --amber, --emerald, --cobalt)
      const alpha = 0.2 + norm * 0.65;
      if (overlayMode === "opp_reply" || overlayMode === "opp_reply_win") {
        // Amber #f7a224 -> Coral #ef402c
        const g = Math.round(162 - 98 * norm);
        return `rgba(239, ${g}, 44, ${alpha.toFixed(3)})`;
      }
      if (overlayMode === "my_placed" || overlayMode === "my_placed_win") {
        // Editorial Emerald #0e9972
        return `rgba(14, 153, 114, ${alpha.toFixed(3)})`;
      }
      // Editorial Cobalt #0155bf
      return `rgba(1, 85, 191, ${alpha.toFixed(3)})`;
    }
    const alpha = 0.14 + norm * 0.62;
    if (overlayMode === "opp_reply" || overlayMode === "opp_reply_win") {
      // Amber -> Red threat gradient
      const g = Math.round(160 * (1 - norm * 0.85));
      return `rgba(244, ${g}, 63, ${alpha.toFixed(3)})`;
    }
    if (overlayMode === "my_placed" || overlayMode === "my_placed_win") {
      // Teal -> Cyan target gradient
      const r = Math.round(20 + 30 * (1 - norm));
      return `rgba(${r}, 212, 191, ${alpha.toFixed(3)})`;
    }
    // Violet -> Fuchsia attention gradient
    const r = Math.round(139 + 93 * norm);
    return `rgba(${r}, 92, 246, ${alpha.toFixed(3)})`;
  }

  return (
    <div className="select-none w-full max-w-[610px] mx-auto">
      {/* Top column labels */}
      <div className="grid grid-cols-[20px_repeat(15,minmax(0,1fr))] gap-[2px] mb-1">
        <div />
        {COL_LABELS.map((c) => (
          <div
            key={c}
            className="text-center text-[10px] font-semibold tracking-wider text-[#676767] dark:text-slate-500"
          >
            {c}
          </div>
        ))}
      </div>

      {/* 15 rows */}
      <div className="bg-[#f3f3f2] dark:bg-slate-900/90 p-1.5 rounded-xl border border-[#d6d6d2] dark:border-slate-800 shadow-sm dark:shadow-2xl dark:shadow-black/50">
        <div className="grid grid-cols-[18px_repeat(15,minmax(0,1fr))] gap-[2px]">
          {Array.from({ length: BOARD_DIM }, (_, r) => (
            <React.Fragment key={r}>
              <div className="flex items-center justify-center text-[10px] font-semibold text-[#676767] dark:text-slate-500">
                {r + 1}
              </div>
              {Array.from({ length: BOARD_DIM }, (_, c) => {
                const sq = r * BOARD_DIM + c;
                const tile = boardTiles[sq] ?? 0;
                const isBlank = (boardIsBlank[sq] ?? 0) === 1;
                const pending = pendingMap.get(sq);
                const preview = tile === 0 && !pending ? previewMap.get(sq) : undefined;
                const isLast = lastMoveSquares?.has(sq) ?? false;
                const isCursor = cursor && cursor.row === r && cursor.col === c;
                const bonus = BONUS_GRID[sq];
                const hNorm = heatValues ? heatValues.norm[sq] : 0;
                const hRaw = heatValues ? heatValues.raw[sq] : 0;

                const tooltip =
                  overlayMode !== "off" && hRaw > 0.001
                    ? `${COL_LABELS[c]}${r + 1}: ${(hRaw * 100).toFixed(1)}%`
                    : `${COL_LABELS[c]}${r + 1}`;

                return (
                  <div
                    key={sq}
                    title={tooltip}
                    onClick={() => interactive && onSquareClick?.(r, c)}
                    onDragOver={(e) => {
                      if (interactive && tile === 0 && !pending) e.preventDefault();
                    }}
                    onDrop={(e) => {
                      if (!interactive || tile !== 0 || pending) return;
                      e.preventDefault();
                      const raw = e.dataTransfer.getData("application/x-zeroberry-tile");
                      if (!raw) return;
                      try {
                        const parsed = JSON.parse(raw) as { letter: number; isBlank: boolean };
                        onTileDrop?.(r, c, parsed.letter, parsed.isBlank);
                      } catch {
                        // ignore invalid drag payloads
                      }
                    }}
                    className={`relative aspect-square rounded-[4px] border flex items-center justify-center transition-colors ${bonusClass(
                      bonus
                    )} ${interactive && tile === 0 ? "cursor-pointer hover:brightness-125" : ""} ${
                      isCursor ? "ring-2 ring-amber-400 ring-inset z-10" : ""
                    }`}
                  >
                    {/* Bonus text when empty */}
                    {tile === 0 && !pending && !preview && (
                      <span
                        className={`font-bold leading-none pointer-events-none ${
                          bonus === 5 ? "text-sm sm:text-base" : "text-[9px] sm:text-[10px]"
                        }`}
                      >
                        {bonusLabel(bonus)}
                      </span>
                    )}

                    {/* Cursor direction indicator */}
                    {isCursor && tile === 0 && !pending && (
                      <span className="absolute bottom-0.5 right-0.5 text-[9px] font-bold text-amber-300 leading-none pointer-events-none">
                        {cursor.dir === 0 ? "→" : "↓"}
                      </span>
                    )}

                    {/* Heat / Attention Overlay */}
                    {overlayMode !== "off" && hNorm >= 0.08 && (
                      <div
                        className="absolute inset-0 rounded-[3px] pointer-events-none transition-all duration-150"
                        style={{ backgroundColor: heatColor(hNorm) }}
                      />
                    )}

                    {/* Committed board tile */}
                    {tile > 0 && (
                      <div
                        className={`absolute inset-[1px] rounded-[3px] flex items-center justify-center ${
                          isBlank
                            ? "tile-blank text-[#0147a0] dark:text-indigo-950"
                            : "tile-ivory text-[#282828] dark:text-slate-900"
                        } ${isLast ? "ring-2 ring-[#0e9972] dark:ring-emerald-400" : ""}`}
                      >
                        <span
                          className={`font-extrabold text-xs sm:text-sm leading-none ${
                            isBlank ? "italic text-[#0155bf] dark:text-indigo-800" : ""
                          }`}
                        >
                          {LETTER_CHARS[tile]}
                        </span>
                        <span className="absolute bottom-[1px] right-[2px] text-[7px] sm:text-[8px] font-bold opacity-75 leading-none">
                          {isBlank ? 0 : TILE_SCORES[tile]}
                        </span>
                      </div>
                    )}

                    {/* Pending human tile */}
                    {pending && (
                      <div className="absolute inset-[1px] rounded-[3px] tile-pending text-[#282828] flex items-center justify-center z-10">
                        <span
                          className={`font-extrabold text-xs sm:text-sm leading-none ${
                            pending.isBlank ? "italic text-[#0147a0]" : ""
                          }`}
                        >
                          {LETTER_CHARS[pending.letter]}
                        </span>
                        <span className="absolute bottom-[1px] right-[2px] text-[7px] sm:text-[8px] font-bold opacity-75 leading-none">
                          {pending.isBlank ? 0 : TILE_SCORES[pending.letter]}
                        </span>
                      </div>
                    )}

                    {/* Preview ghost tile (hover/select from Brain table) */}
                    {preview && (
                      <div
                        className={`absolute inset-[1px] rounded-[3px] flex items-center justify-center border-2 border-dashed z-10 pointer-events-none ${
                          preview.isBest
                            ? "bg-[#0e9972]/15 border-[#0e9972] text-[#08634a] dark:bg-emerald-400/25 dark:border-emerald-300 dark:text-emerald-100"
                            : "bg-[#0155bf]/15 border-[#0155bf] text-[#0147a0] dark:bg-sky-400/25 dark:border-sky-300 dark:text-sky-100"
                        }`}
                      >
                        <span
                          className={`font-extrabold text-xs sm:text-sm leading-none ${
                            preview.isBlank ? "italic" : ""
                          }`}
                        >
                          {LETTER_CHARS[preview.letter]}
                        </span>
                        <span className="absolute bottom-[1px] right-[2px] text-[7px] sm:text-[8px] font-bold opacity-85 leading-none">
                          {preview.isBlank ? 0 : TILE_SCORES[preview.letter]}
                        </span>
                      </div>
                    )}
                  </div>
                );
              })}
            </React.Fragment>
          ))}
        </div>
      </div>
    </div>
  );
};
