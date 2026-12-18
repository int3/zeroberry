import React, { useState } from "react";
import type { AnalyzedTurn } from "../engine/types";

interface EvalChartProps {
  turns: AnalyzedTurn[];
  selectedPly: number; // 0..turns.length (0 = start)
  onSelectPly: (ply: number) => void;
  player0Name: string;
  player1Name: string;
  theme?: "light" | "dark";
}

export const EvalChart: React.FC<EvalChartProps> = ({
  turns,
  selectedPly,
  onSelectPly,
  player0Name,
  player1Name,
  theme = "dark",
}) => {
  const [mode, setMode] = useState<"wp" | "spread">("wp");
  const isLight = theme === "light";

  const width = 560;
  const height = 128;
  const padX = 14;
  const padY = 12;
  const plotW = width - padX * 2;
  const plotH = height - padY * 2;

  const points = [
    {
      ply: 0,
      wp: turns.length > 0 ? turns[0].p0WpBefore : 0.5,
      spread: 0,
      ann: "" as const,
      label: "Start",
    },
    ...turns.map((t) => ({
      ply: t.ply,
      wp: t.p0WpAfter,
      spread: t.p0SpreadAfter,
      ann: t.annotation,
      label: `#${t.ply} ${t.playerName}: ${t.playedMoveStr} (+${t.playedScore})`,
    })),
  ];

  const maxAbsSpread = Math.max(80, ...points.map((p) => Math.abs(p.spread)));

  const xOf = (idx: number) =>
    points.length <= 1 ? padX : padX + (idx / (points.length - 1)) * plotW;

  const yOf = (p: (typeof points)[number]) => {
    if (mode === "wp") {
      return padY + (1 - Math.max(0, Math.min(1, p.wp))) * plotH;
    }
    const norm = Math.max(-1, Math.min(1, p.spread / maxAbsSpread));
    return padY + (0.5 - norm * 0.48) * plotH;
  };

  const midY = padY + plotH / 2;
  const pathD = points
    .map((p, i) => `${i === 0 ? "M" : "L"} ${xOf(i).toFixed(1)} ${yOf(p).toFixed(1)}`)
    .join(" ");

  const areaD =
    points.length > 1
      ? `${pathD} L ${xOf(points.length - 1).toFixed(1)} ${midY.toFixed(1)} L ${xOf(0).toFixed(1)} ${midY.toFixed(1)} Z`
      : "";

  const dotColor = (ann: string): string | null => {
    if (ann === "!!") return isLight ? "#0155bf" : "#22d3ee";
    if (ann === "?!") return isLight ? "#d2820c" : "#fbbf24";
    if (ann === "?") return isLight ? "#c2410c" : "#fb923c";
    if (ann === "??") return isLight ? "#ef402c" : "#fb7185";
    return null;
  };

  return (
    <div className="bg-[#f8f8f7] dark:bg-slate-900/80 border border-[#dededb] dark:border-slate-800 rounded-xl p-3">
      <div className="flex items-center justify-between gap-2 mb-2">
        <div className="flex items-center gap-2 text-[11px]">
          <span className="font-semibold text-[#282828] dark:text-slate-200">Advantage Graph</span>
          <span className="text-[#0e9972] dark:text-emerald-400 font-medium">▲ {player0Name}</span>
          <span className="text-[#969696] dark:text-slate-600">/</span>
          <span className="text-[#bf2a1a] dark:text-rose-400 font-medium">▼ {player1Name}</span>
        </div>
        <div className="flex items-center gap-1 bg-[#f3f3f2] dark:bg-slate-950/70 p-0.5 rounded-md border border-[#dededb] dark:border-slate-800 text-[10px]">
          <button
            type="button"
            onClick={() => setMode("wp")}
            className={`px-2 py-0.5 rounded cursor-pointer ${
              mode === "wp"
                ? "bg-[#0155bf] text-white dark:bg-indigo-500/30 dark:text-indigo-100 font-semibold"
                : "text-[#676767] dark:text-slate-400"
            }`}
          >
            Win %
          </button>
          <button
            type="button"
            onClick={() => setMode("spread")}
            className={`px-2 py-0.5 rounded cursor-pointer ${
              mode === "spread"
                ? "bg-[#0155bf] text-white dark:bg-indigo-500/30 dark:text-indigo-100 font-semibold"
                : "text-[#676767] dark:text-slate-400"
            }`}
          >
            Spread
          </button>
        </div>
      </div>

      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-32 select-none">
        <defs>
          <linearGradient id="zbEvalGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={isLight ? "#0e9972" : "#10b981"} stopOpacity={isLight ? "0.32" : "0.45"} />
            <stop offset="50%" stopColor={isLight ? "#0e9972" : "#10b981"} stopOpacity="0.05" />
            <stop offset="50%" stopColor={isLight ? "#ef402c" : "#f43f5e"} stopOpacity="0.05" />
            <stop offset="100%" stopColor={isLight ? "#ef402c" : "#f43f5e"} stopOpacity={isLight ? "0.32" : "0.45"} />
          </linearGradient>
        </defs>

        {/* Horizontal gridlines */}
        <line
          x1={padX}
          y1={padY}
          x2={width - padX}
          y2={padY}
          stroke={isLight ? "#e2e2df" : "#1e293b"}
          strokeDasharray="3 3"
        />
        <line
          x1={padX}
          y1={midY}
          x2={width - padX}
          y2={midY}
          stroke={isLight ? "#969696" : "#475569"}
          strokeWidth="1"
        />
        <line
          x1={padX}
          y1={height - padY}
          x2={width - padX}
          y2={height - padY}
          stroke={isLight ? "#e2e2df" : "#1e293b"}
          strokeDasharray="3 3"
        />

        {/* Shaded fill */}
        {areaD && <path d={areaD} fill="url(#zbEvalGrad)" />}

        {/* Curve */}
        {pathD && (
          <path
            d={pathD}
            fill="none"
            stroke={isLight ? "#282828" : "#e2e8f0"}
            strokeWidth="2"
            strokeLinejoin="round"
            strokeLinecap="round"
          />
        )}

        {/* Selected ply vertical marker */}
        {selectedPly >= 0 && selectedPly < points.length && (
          <line
            x1={xOf(selectedPly)}
            y1={padY}
            x2={xOf(selectedPly)}
            y2={height - padY}
            stroke={isLight ? "#0155bf" : "#818cf8"}
            strokeWidth="1.5"
            strokeDasharray="3 2"
          />
        )}

        {/* Clickable ply markers */}
        {points.map((p, i) => {
          const cx = xOf(i);
          const cy = yOf(p);
          const col = dotColor(p.ann);
          const isSel = selectedPly === p.ply;
          return (
            <g key={p.ply} onClick={() => onSelectPly(p.ply)} className="cursor-pointer">
              <circle cx={cx} cy={cy} r={8} fill="transparent">
                <title>
                  {p.label} ·{" "}
                  {mode === "wp"
                    ? `${(p.wp * 100).toFixed(1)}%`
                    : `${p.spread >= 0 ? "+" : ""}${p.spread.toFixed(1)} pts`}
                </title>
              </circle>
              {(col || isSel) && (
                <circle
                  cx={cx}
                  cy={cy}
                  r={isSel ? 4.5 : 3.2}
                  fill={isSel ? "#ffffff" : col ?? "#94a3b8"}
                  stroke={isSel ? (isLight ? "#0155bf" : "#6366f1") : isLight ? "#ffffff" : "#090d16"}
                  strokeWidth={isSel ? 2 : 1}
                />
              )}
            </g>
          );
        })}
      </svg>
    </div>
  );
};
