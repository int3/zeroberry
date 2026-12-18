import React, { useMemo, useState } from "react";
import {
  ArrowLeftRight,
  Check,
  RotateCcw,
  Send,
  Shuffle,
  SkipForward,
  Undo2,
  X,
} from "lucide-react";
import {
  ALPHABET_SIZE,
  LETTER_CHARS,
  TILE_SCORES,
  type HumanTilePlacement,
} from "../engine/types";

interface RackAndControlsProps {
  rackCounts: number[]; // [27]
  pendingPlacements: HumanTilePlacement[];
  unseenCounts: number[]; // [27]
  bagSize: number;
  disabled: boolean;
  gameOver: boolean;
  canUndo: boolean;
  selectedRackTile: { letter: number; isBlank: boolean } | null;
  onSelectRackTile: (tile: { letter: number; isBlank: boolean } | null) => void;
  onSubmitPlay: () => void;
  onRecallTiles: () => void;
  onPass: () => void;
  onExchange: (counts: number[]) => void;
  onUndo: () => void;
  onClickUnseenTile: (tileIdx: number) => void;
  selectedAttnTile: number;
  isAttnActive: boolean;
}

export const RackAndControls: React.FC<RackAndControlsProps> = ({
  rackCounts,
  pendingPlacements,
  unseenCounts,
  bagSize,
  disabled,
  gameOver,
  canUndo,
  selectedRackTile,
  onSelectRackTile,
  onSubmitPlay,
  onRecallTiles,
  onPass,
  onExchange,
  onUndo,
  onClickUnseenTile,
  selectedAttnTile,
  isAttnActive,
}) => {
  const [shuffleOrder, setShuffleOrder] = useState<number[]>([]);
  const [exchangeMode, setExchangeMode] = useState(false);
  const [exchSelected, setExchSelected] = useState<Set<number>>(new Set());

  const remainingTiles = useMemo(() => {
    const counts = [...rackCounts];
    for (const p of pendingPlacements) {
      const idx = p.isBlank ? 0 : p.letter;
      if (counts[idx] > 0) counts[idx]--;
    }
    const list: { uid: number; letter: number; isBlank: boolean }[] = [];
    let uid = 0;
    for (let i = 1; i < ALPHABET_SIZE; i++) {
      for (let k = 0; k < counts[i]; k++) {
        list.push({ uid: uid++, letter: i, isBlank: false });
      }
    }
    for (let k = 0; k < counts[0]; k++) {
      list.push({ uid: uid++, letter: 0, isBlank: true });
    }
    if (shuffleOrder.length === list.length) {
      return shuffleOrder.map((idx) => list[idx]).filter(Boolean);
    }
    return list;
  }, [rackCounts, pendingPlacements, shuffleOrder]);

  const handleShuffle = () => {
    const arr = Array.from({ length: remainingTiles.length }, (_, i) => i);
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
    setShuffleOrder(arr);
  };

  const confirmExchange = () => {
    const counts = new Array<number>(ALPHABET_SIZE).fill(0);
    for (const tile of remainingTiles) {
      if (exchSelected.has(tile.uid)) {
        counts[tile.isBlank ? 0 : tile.letter]++;
      }
    }
    setExchangeMode(false);
    setExchSelected(new Set());
    onExchange(counts);
  };

  const totalUnseen = unseenCounts.reduce((a, b) => a + b, 0);

  return (
    <div className="space-y-3 w-full max-w-[610px] mx-auto">
      {/* Tile Rack Bar */}
      <div className="bg-[#f8f8f7] dark:bg-slate-900/90 border border-[#dededb] dark:border-slate-800 rounded-xl p-3 shadow-sm dark:shadow-lg">
        <div className="flex items-center justify-between gap-2 flex-wrap">
          {/* Tiles */}
          <div className="flex items-center gap-1.5 min-h-[46px]">
            {remainingTiles.length === 0 && !gameOver && (
              <span className="text-xs text-[#676767] dark:text-slate-500 italic px-2">
                All tiles placed on board
              </span>
            )}
            {remainingTiles.map((t) => {
              const isSelected = exchangeMode
                ? exchSelected.has(t.uid)
                : selectedRackTile?.letter === t.letter &&
                  selectedRackTile?.isBlank === t.isBlank;
              return (
                <button
                  key={t.uid}
                  type="button"
                  disabled={disabled || gameOver}
                  draggable={!disabled && !gameOver && !exchangeMode}
                  onDragStart={(e) => {
                    e.dataTransfer.setData(
                      "application/x-zeroberry-tile",
                      JSON.stringify({ letter: t.letter, isBlank: t.isBlank })
                    );
                  }}
                  onClick={() => {
                    if (exchangeMode) {
                      const next = new Set(exchSelected);
                      if (next.has(t.uid)) next.delete(t.uid);
                      else next.add(t.uid);
                      setExchSelected(next);
                    } else if (isSelected) {
                      onSelectRackTile(null);
                    } else {
                      onSelectRackTile({ letter: t.letter, isBlank: t.isBlank });
                    }
                  }}
                  className={`relative w-10 h-11 sm:w-11 sm:h-12 rounded-lg flex items-center justify-center transition-transform cursor-pointer disabled:opacity-50 ${
                    t.isBlank
                      ? "tile-blank text-[#0147a0] dark:text-indigo-950"
                      : "tile-ivory text-[#282828] dark:text-slate-900"
                  } ${
                    isSelected
                      ? "-translate-y-1.5 ring-2 ring-[#f7a224] dark:ring-amber-400 shadow-lg shadow-amber-500/20"
                      : "hover:-translate-y-0.5"
                  }`}
                >
                  <span className="font-extrabold text-lg leading-none">
                    {t.isBlank ? "?" : LETTER_CHARS[t.letter]}
                  </span>
                  <span className="absolute bottom-1 right-1.5 text-[9px] font-bold opacity-75 leading-none">
                    {t.isBlank ? 0 : TILE_SCORES[t.letter]}
                  </span>
                </button>
              );
            })}
          </div>

          {/* Primary Actions */}
          {!exchangeMode ? (
            <div className="flex items-center gap-1.5 flex-wrap">
              <button
                type="button"
                disabled={disabled || gameOver || pendingPlacements.length === 0}
                onClick={onSubmitPlay}
                className="px-3 py-2 rounded-lg bg-[#0e9972] hover:bg-[#0b805f] dark:bg-emerald-600 dark:hover:bg-emerald-500 disabled:bg-[#e5e5e2] disabled:text-[#969696] dark:disabled:bg-slate-800 dark:disabled:text-slate-500 text-white text-xs font-bold inline-flex items-center gap-1.5 transition-colors cursor-pointer"
              >
                <Send className="w-3.5 h-3.5" />
                Play
              </button>
              <button
                type="button"
                disabled={disabled || pendingPlacements.length === 0}
                onClick={onRecallTiles}
                title="Recall pending tiles"
                className="p-2 rounded-lg bg-white hover:bg-[#f3f3f2] border border-[#dcdcd8] dark:border-transparent dark:bg-slate-800 dark:hover:bg-slate-700 disabled:opacity-40 text-[#282828] dark:text-slate-200 transition-colors cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                disabled={disabled || gameOver}
                onClick={handleShuffle}
                title="Shuffle rack"
                className="p-2 rounded-lg bg-white hover:bg-[#f3f3f2] border border-[#dcdcd8] dark:border-transparent dark:bg-slate-800 dark:hover:bg-slate-700 disabled:opacity-40 text-[#282828] dark:text-slate-200 transition-colors cursor-pointer"
              >
                <Shuffle className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                disabled={disabled || gameOver || bagSize < 7}
                onClick={() => {
                  onRecallTiles();
                  setExchSelected(new Set());
                  setExchangeMode(true);
                }}
                title={bagSize < 7 ? "Exchange requires >= 7 tiles in bag" : "Exchange tiles"}
                className="px-2.5 py-2 rounded-lg bg-white hover:bg-[#f3f3f2] border border-[#dcdcd8] dark:border-transparent dark:bg-slate-800 dark:hover:bg-slate-700 disabled:opacity-40 text-[#282828] dark:text-slate-200 text-xs font-medium inline-flex items-center gap-1 transition-colors cursor-pointer"
              >
                <ArrowLeftRight className="w-3.5 h-3.5" />
                Exch
              </button>
              <button
                type="button"
                disabled={disabled || gameOver}
                onClick={onPass}
                className="px-2.5 py-2 rounded-lg bg-white hover:bg-[#f3f3f2] border border-[#dcdcd8] dark:border-transparent dark:bg-slate-800 dark:hover:bg-slate-700 disabled:opacity-40 text-[#282828] dark:text-slate-200 text-xs font-medium inline-flex items-center gap-1 transition-colors cursor-pointer"
              >
                <SkipForward className="w-3.5 h-3.5" />
                Pass
              </button>
              <button
                type="button"
                disabled={disabled || !canUndo}
                onClick={onUndo}
                title="Undo last turn"
                className="p-2 rounded-lg bg-white hover:bg-[#f3f3f2] border border-[#dcdcd8] dark:border-transparent dark:bg-slate-800 dark:hover:bg-slate-700 disabled:opacity-40 text-[#282828] dark:text-slate-200 transition-colors cursor-pointer"
              >
                <Undo2 className="w-3.5 h-3.5" />
              </button>
            </div>
          ) : (
            <div className="flex items-center gap-1.5">
              <span className="text-xs text-[#945904] dark:text-amber-300 font-medium mr-1">
                Select tiles ({exchSelected.size})
              </span>
              <button
                type="button"
                disabled={exchSelected.size === 0}
                onClick={confirmExchange}
                className="px-3 py-1.5 rounded-lg bg-[#d2820c] hover:bg-[#b8710a] dark:bg-amber-600 dark:hover:bg-amber-500 disabled:opacity-40 text-white text-xs font-bold inline-flex items-center gap-1 cursor-pointer"
              >
                <Check className="w-3.5 h-3.5" />
                Swap
              </button>
              <button
                type="button"
                onClick={() => {
                  setExchangeMode(false);
                  setExchSelected(new Set());
                }}
                className="p-1.5 rounded-lg bg-white border border-[#dcdcd8] dark:border-transparent dark:bg-slate-800 dark:hover:bg-slate-700 text-[#504945] dark:text-slate-300 cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          )}
        </div>

        <div className="mt-2 text-[11px] text-[#676767] dark:text-slate-500 flex items-center justify-between flex-wrap gap-2">
          <span>
            Tip: Click any board square (click again for →/↓) &amp; type letters, or click/drag
            tiles from your rack.
          </span>
          <span className="font-mono text-[#676767] dark:text-slate-400">
            Bag: <strong className="text-[#282828] dark:text-slate-200">{bagSize}</strong> · Unseen:{" "}
            <strong className="text-[#282828] dark:text-slate-200">{totalUnseen}</strong>
          </span>
        </div>
      </div>

      {/* Live Unseen Tile Pool (click any letter to trigger Tile Attention Map!) */}
      <div className="bg-[#f8f8f7] dark:bg-slate-900/75 border border-[#dededb] dark:border-slate-800 rounded-xl px-3 py-2.5">
        <div className="flex items-center justify-between mb-1.5">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-[#676767] dark:text-slate-400">
            Unseen Pool ({totalUnseen} tiles: {bagSize} bag + {Math.max(0, totalUnseen - bagSize)}{" "}
            opp rack)
          </span>
          <span className="text-[10px] text-[#0155bf] dark:text-violet-300/80">
            Click a letter for Tile Attention
          </span>
        </div>
        <div className="flex flex-wrap gap-1">
          {LETTER_CHARS.map((ch, idx) => {
            const cnt = unseenCounts[idx] ?? 0;
            const active = isAttnActive && selectedAttnTile === idx;
            return (
              <button
                key={ch}
                type="button"
                onClick={() => onClickUnseenTile(idx)}
                className={`px-1.5 py-0.5 rounded text-[11px] font-mono border transition-colors cursor-pointer ${
                  active
                    ? "bg-[#0155bf] text-white border-[#0155bf] dark:bg-violet-500/30 dark:text-violet-100 dark:border-violet-400"
                    : cnt === 0
                      ? "bg-[#f3f3f2] text-[#969696] border-[#e7e7e4] dark:bg-slate-950/40 dark:text-slate-600 dark:border-slate-800/50"
                      : "bg-white text-[#282828] border-[#dcdcd8] hover:border-[#0155bf]/50 dark:bg-slate-800/80 dark:text-slate-200 dark:border-slate-700 dark:hover:border-violet-400/50"
                }`}
              >
                <span className="font-bold">{ch}</span>
                <span className="text-[9px] ml-0.5 opacity-70">{cnt}</span>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
};
