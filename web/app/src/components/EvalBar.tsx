import React from "react";

interface EvalBarProps {
  /** Player 0 win probability in [0, 1] */
  p0WinProb: number;
  /** Player 0 predicted final spread (points) */
  p0Spread: number;
  p0Label: string;
  p1Label: string;
  isExact?: boolean;
}

export const EvalBar: React.FC<EvalBarProps> = ({
  p0WinProb,
  p0Spread,
  p0Label,
  p1Label,
  isExact = false,
}) => {
  const clamped = Math.max(0.02, Math.min(0.98, p0WinProb));
  const p0Pct = (p0WinProb * 100).toFixed(1);
  const p1Pct = ((1 - p0WinProb) * 100).toFixed(1);
  const spStr = `${p0Spread >= 0 ? "+" : ""}${p0Spread.toFixed(1)}`;

  return (
    <div className="flex flex-col items-center h-full select-none w-10 shrink-0">
      <div
        className="text-[10px] font-bold text-[#676767] dark:text-slate-400 mb-1 text-center truncate w-full"
        title={p1Label}
      >
        {p1Pct}%
      </div>

      <div
        className="relative w-6 flex-1 min-h-[280px] rounded-full overflow-hidden bg-[#f3f3f2] dark:bg-slate-800 border border-[#d6d6d2] dark:border-slate-700/80 shadow-inner"
        title={`${p0Label}: ${p0Pct}% (${spStr} pts) vs ${p1Label}: ${p1Pct}%`}
      >
        {/* P1 (top) fill */}
        <div
          className="absolute top-0 left-0 right-0 bg-gradient-to-b from-[#ef402c]/80 to-[#ef402c]/70 dark:from-rose-500/80 dark:to-rose-600/75 transition-all duration-300"
          style={{ height: `${(1 - clamped) * 100}%` }}
        />
        {/* P0 (bottom) fill */}
        <div
          className="absolute bottom-0 left-0 right-0 bg-gradient-to-t from-[#0e9972] to-[#13b286] dark:from-emerald-500 dark:to-teal-400 transition-all duration-300"
          style={{ height: `${clamped * 100}%` }}
        />
        {/* 50% centerline tick */}
        <div className="absolute top-1/2 left-0 right-0 h-[1.5px] bg-[#282828]/50 dark:bg-slate-950/80" />
      </div>

      <div
        className="text-[10px] font-bold text-[#0e9972] dark:text-emerald-300 mt-1 text-center truncate w-full"
        title={p0Label}
      >
        {p0Pct}%
      </div>
      <div
        className={`text-[9px] font-mono mt-0.5 px-1 py-0.5 rounded ${
          isExact
            ? "bg-[#f7a224]/15 text-[#945904] border border-[#d2820c]/35 dark:bg-amber-500/20 dark:text-amber-300 dark:border-amber-500/40"
            : "bg-[#f3f3f2] text-[#504945] border border-[#e0e0dd] dark:border-transparent dark:bg-slate-800/90 dark:text-slate-300"
        }`}
        title={isExact ? "Exact endgame solve spread" : "Predicted final spread"}
      >
        {spStr}
      </div>
    </div>
  );
};
