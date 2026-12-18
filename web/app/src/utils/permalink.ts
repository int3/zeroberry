import { LETTER_CHARS } from "../engine/types";
import type { BoardOverlayMode } from "../components/Board";

export interface DeepLinkState {
  mode?: "analyze" | "play";
  game?: string;
  gcgEncoded?: string;
  ply?: number;
  view?: "pre" | "post";
  overlay?: BoardOverlayMode;
  tile?: number; // 0..26
  ghost?: boolean;
  theme?: "light" | "dark";
}

const VALID_OVERLAYS = new Set<BoardOverlayMode>([
  "off",
  "opp_reply",
  "opp_reply_win",
  "my_placed",
  "my_placed_win",
  "tile_attn",
]);

function bytesToBase64Url(bytes: Uint8Array): string {
  let bin = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function base64UrlToBytes(str: string): Uint8Array {
  const b64 = str.replace(/-/g, "+").replace(/_/g, "/");
  const pad = b64.length % 4 === 0 ? "" : "=".repeat(4 - (b64.length % 4));
  const bin = atob(b64 + pad);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

async function deflateRaw(text: string): Promise<string> {
  const input = new TextEncoder().encode(text);
  const cs = new CompressionStream("deflate-raw");
  const writer = cs.writable.getWriter();
  writer.write(input);
  writer.close();
  const buf = await new Response(cs.readable).arrayBuffer();
  return bytesToBase64Url(new Uint8Array(buf));
}

async function inflateRaw(encoded: string): Promise<string> {
  const bytes = base64UrlToBytes(encoded);
  const ds = new DecompressionStream("deflate-raw");
  const writer = ds.writable.getWriter();
  writer.write(bytes as unknown as BufferSource);
  writer.close();
  const buf = await new Response(ds.readable).arrayBuffer();
  return new TextDecoder().decode(buf);
}

/**
 * Compress a .gcg transcript to a compact deflate-raw + base64url string for `#gcg=...`.
 * Automatically strips `#note` commentary lines if the full file exceeds 3,600 chars.
 * Returns null if browser lacks CompressionStream or payload exceeds 8,000 chars.
 */
export async function encodeGcgForHash(gcgText: string): Promise<string | null> {
  if (typeof CompressionStream === "undefined") return null;
  try {
    let encoded = await deflateRaw(gcgText);
    if (encoded.length > 3600) {
      const stripped = gcgText
        .split(/\r?\n/)
        .filter((line) => !line.trimStart().startsWith("#note"))
        .join("\n");
      encoded = await deflateRaw(stripped);
    }
    if (encoded.length > 8000) return null;
    return encoded;
  } catch {
    return null;
  }
}

export async function decodeGcgFromHash(encoded: string): Promise<string | null> {
  if (typeof DecompressionStream === "undefined" || !encoded) return null;
  try {
    return await inflateRaw(encoded);
  } catch {
    return null;
  }
}

export function parseHashState(hashStr = window.location.hash): DeepLinkState {
  const raw = hashStr.startsWith("#") ? hashStr.slice(1) : hashStr;
  if (!raw) return {};
  const params = new URLSearchParams(raw);
  const out: DeepLinkState = {};

  const mode = params.get("mode");
  if (mode === "play" || mode === "analyze") out.mode = mode;

  const game = params.get("game");
  if (game) out.game = game;

  const gcg = params.get("gcg");
  if (gcg) out.gcgEncoded = gcg;

  const plyStr = params.get("ply");
  if (plyStr !== null && /^\d+$/.test(plyStr)) {
    out.ply = Number(plyStr);
  }

  const view = params.get("view");
  if (view === "pre" || view === "post") out.view = view;

  const overlay = params.get("overlay") as BoardOverlayMode | null;
  if (overlay && VALID_OVERLAYS.has(overlay)) out.overlay = overlay;

  const tile = params.get("tile");
  if (tile) {
    const upper = tile.toUpperCase();
    const idx = LETTER_CHARS.indexOf(upper as (typeof LETTER_CHARS)[number]);
    if (idx >= 0) out.tile = idx;
  }

  const ghost = params.get("ghost");
  if (ghost === "0" || ghost === "false") out.ghost = false;
  else if (ghost === "1" || ghost === "true") out.ghost = true;

  const theme = params.get("theme");
  if (theme === "light" || theme === "dark") out.theme = theme;

  return out;
}

export function buildHashString(state: {
  mode: "analyze" | "play";
  gameId: string | null;
  gcgEncoded: string | null;
  ply: number;
  viewAfterMove: boolean;
  overlayMode: BoardOverlayMode;
  selectedAttnTile: number;
  showGhost?: boolean;
  theme?: "light" | "dark";
}): string {
  const params = new URLSearchParams();
  if (state.mode === "play") {
    params.set("mode", "play");
  } else {
    if (state.gameId) {
      params.set("game", state.gameId);
    } else if (state.gcgEncoded) {
      params.set("gcg", state.gcgEncoded);
    }
    if (state.ply >= 0) {
      params.set("ply", String(state.ply));
    }
    if (state.viewAfterMove) {
      params.set("view", "post");
    }
    if (state.showGhost === false) {
      params.set("ghost", "0");
    }
  }
  if (state.overlayMode !== "off") {
    params.set("overlay", state.overlayMode);
    if (state.overlayMode === "tile_attn") {
      params.set("tile", LETTER_CHARS[state.selectedAttnTile] ?? "S");
    }
  }
  if (state.theme === "light") {
    params.set("theme", "light");
  }
  const qs = params.toString();
  return qs ? `#${qs}` : "";
}

export function replaceHashState(hash: string): void {
  const current = window.location.hash;
  if (current === hash) return;
  const url = `${window.location.pathname}${window.location.search}${hash}`;
  window.history.replaceState(null, "", url);
}
