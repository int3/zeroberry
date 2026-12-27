// SPDX-License-Identifier: MIT
/* Clean-room MIT-licensed stripped-down reference C11 Scrabble bag == 0
 * endgame solver mirroring solvers/blood_endgame/src/ Blood modules 1-to-1.
 * Used to separate language/codegen speed (Blood vs C11 on identical trees)
 * from algorithmic search heuristics (bare alpha-beta vs stock MAGPIE).
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define BOARD_DIM 15
#define BOARD_CELLS 225
#define ALPHABET_SIZE 27
#define ALL_LETTERS_MASK 0x07FFFFFEu
#define BLANK_BIT 0x80u
#define TILE_MASK 0x7Fu
#define MOVE_PLAY 0u
#define MOVE_PASS 2u
#define BINGO_BONUS 50

#define INF_SCORE 1000000
#define EXACT_DEPTH 127
#define TT_EMPTY 0u
#define TT_EXACT 1u
#define TT_LOWER 2u
#define TT_UPPER 3u
#define ARENA_CAPACITY 131072u
#define Z_BOARD_STRIDE 53u
#define Z_RACK_STRIDE 8u

static const int32_t TILE_SCORES[27] = {
    0,
    1, 3, 3, 2, 1, 4, 2, 4, 1, 8, 5, 1, 3,
    1, 1, 3, 10, 1, 1, 1, 1, 4, 4, 8, 4, 10,
};

static const int32_t LETTER_MULT[225] = {
    1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1,
    1, 1, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1,
    2, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 3, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1, 3, 1,
    1, 1, 2, 1, 1, 1, 2, 1, 2, 1, 1, 1, 2, 1, 1,
    1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1,
    1, 1, 2, 1, 1, 1, 2, 1, 2, 1, 1, 1, 2, 1, 1,
    1, 3, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1, 3, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 2,
    1, 1, 1, 1, 1, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1, 1, 1,
    1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1,
};

static const int32_t WORD_MULT[225] = {
    3, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 1, 1, 1, 3,
    1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1,
    1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1,
    1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1,
    1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    3, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 3,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1,
    1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1,
    1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1,
    1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1,
    3, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 1, 1, 1, 3,
};

typedef struct {
    int32_t score;
    uint8_t move_type;
    uint8_t row;
    uint8_t col;
    uint8_t dir;
    uint8_t tiles_length;
    uint8_t tiles_played;
    uint8_t tiles[15];
} RefMove;

typedef struct {
    uint64_t key;
    int32_t score;
    uint16_t gen;
    int8_t depth;
    uint8_t flag;
} TTEntry;

typedef struct {
    int32_t spread_delta;
    int32_t depth;
    uint64_t nodes;
    uint64_t movegens;
    RefMove best_move;
    uint8_t is_exact;
    uint8_t _pad0;
    uint8_t _pad1;
    uint8_t _pad2;
} RefSolveResult;

static inline uint8_t kwg_tile(uint32_t w) { return (uint8_t)(w >> 24); }
static inline bool kwg_accepts(uint32_t w) { return ((w >> 23) & 1u) != 0; }
static inline bool kwg_is_end(uint32_t w) { return ((w >> 22) & 1u) != 0; }
static inline uint32_t kwg_arc(uint32_t w) { return w & 0x3FFFFFu; }

static inline int32_t cell_score(uint8_t cell) {
    return (cell & BLANK_BIT) ? 0 : TILE_SCORES[cell & TILE_MASK];
}

static inline uint32_t kwg_find_word(const uint32_t *kwg, size_t kwg_len, uint32_t start, uint8_t tile) {
    if (start == 0) return 0;
    size_t idx = (size_t)start;
    while (idx < kwg_len) {
        uint32_t w = kwg[idx];
        if (kwg_tile(w) == tile) return w;
        if (kwg_is_end(w)) return 0;
        idx++;
    }
    return 0;
}

static void compute_cross_sets(
    const uint32_t *kwg,
    size_t kwg_len,
    const uint8_t board[225],
    uint32_t csets_h[225],
    int32_t cscores_h[225],
    uint32_t csets_v[225],
    int32_t cscores_v[225]
) {
    uint32_t dawg_root = kwg_arc(kwg[0]);

    for (size_t r = 0; r < 15; r++) {
        for (size_t c = 0; c < 15; c++) {
            size_t sq = r * 15 + c;
            if (board[sq] != 0) {
                csets_h[sq] = 0;
                cscores_h[sq] = -1;
                continue;
            }
            bool has_up = r > 0 && board[sq - 15] != 0;
            bool has_dn = r < 14 && board[sq + 15] != 0;
            if (!has_up && !has_dn) {
                csets_h[sq] = ALL_LETTERS_MASK;
                cscores_h[sq] = -1;
                continue;
            }
            size_t top = r;
            while (top > 0 && board[(top - 1) * 15 + c] != 0) top--;
            size_t bot = r;
            while (bot < 14 && board[(bot + 1) * 15 + c] != 0) bot++;
            int32_t cscore = 0;
            uint32_t node = dawg_root;
            bool ok = true;
            for (size_t k = top; k < r; k++) {
                uint8_t cell = board[k * 15 + c];
                cscore += cell_score(cell);
                uint32_t w = kwg_find_word(kwg, kwg_len, node, cell & TILE_MASK);
                if (w == 0) { ok = false; break; }
                node = kwg_arc(w);
                if (node == 0) { ok = false; break; }
            }
            for (size_t k2 = r + 1; k2 <= bot; k2++) cscore += cell_score(board[k2 * 15 + c]);
            cscores_h[sq] = cscore;
            if (!ok) { csets_h[sq] = 0; continue; }
            uint32_t mask = 0;
            for (size_t idx = node; idx < kwg_len; idx++) {
                uint32_t w = kwg[idx];
                uint8_t t = kwg_tile(w);
                if (t >= 1 && t <= 26) {
                    if (r == bot) {
                        if (kwg_accepts(w)) mask |= (1u << t);
                    } else {
                        uint32_t snode = kwg_arc(w);
                        if (snode != 0) {
                            bool s_ok = true, s_acc = false;
                            for (size_t m = r + 1; m <= bot; m++) {
                                uint32_t sw = kwg_find_word(kwg, kwg_len, snode, board[m * 15 + c] & TILE_MASK);
                                if (sw == 0) { s_ok = false; break; }
                                if (m == bot) s_acc = kwg_accepts(sw);
                                else {
                                    snode = kwg_arc(sw);
                                    if (snode == 0) { s_ok = false; break; }
                                }
                            }
                            if (s_ok && s_acc) mask |= (1u << t);
                        }
                    }
                }
                if (kwg_is_end(w)) break;
            }
            csets_h[sq] = mask;
        }
    }

    for (size_t r = 0; r < 15; r++) {
        size_t row_base = r * 15;
        for (size_t c = 0; c < 15; c++) {
            size_t sq = row_base + c;
            if (board[sq] != 0) {
                csets_v[sq] = 0;
                cscores_v[sq] = -1;
                continue;
            }
            bool has_lt = c > 0 && board[sq - 1] != 0;
            bool has_rt = c < 14 && board[sq + 1] != 0;
            if (!has_lt && !has_rt) {
                csets_v[sq] = ALL_LETTERS_MASK;
                cscores_v[sq] = -1;
                continue;
            }
            size_t lt = c;
            while (lt > 0 && board[row_base + lt - 1] != 0) lt--;
            size_t rt = c;
            while (rt < 14 && board[row_base + rt + 1] != 0) rt++;
            int32_t cscore = 0;
            uint32_t node = dawg_root;
            bool ok = true;
            for (size_t k = lt; k < c; k++) {
                uint8_t cell = board[row_base + k];
                cscore += cell_score(cell);
                uint32_t w = kwg_find_word(kwg, kwg_len, node, cell & TILE_MASK);
                if (w == 0) { ok = false; break; }
                node = kwg_arc(w);
                if (node == 0) { ok = false; break; }
            }
            for (size_t k2 = c + 1; k2 <= rt; k2++) cscore += cell_score(board[row_base + k2]);
            cscores_v[sq] = cscore;
            if (!ok) { csets_v[sq] = 0; continue; }
            uint32_t mask = 0;
            for (size_t idx = node; idx < kwg_len; idx++) {
                uint32_t w = kwg[idx];
                uint8_t t = kwg_tile(w);
                if (t >= 1 && t <= 26) {
                    if (c == rt) {
                        if (kwg_accepts(w)) mask |= (1u << t);
                    } else {
                        uint32_t snode = kwg_arc(w);
                        if (snode != 0) {
                            bool s_ok = true, s_acc = false;
                            for (size_t m = c + 1; m <= rt; m++) {
                                uint32_t sw = kwg_find_word(kwg, kwg_len, snode, board[row_base + m] & TILE_MASK);
                                if (sw == 0) { s_ok = false; break; }
                                if (m == rt) s_acc = kwg_accepts(sw);
                                else {
                                    snode = kwg_arc(sw);
                                    if (snode == 0) { s_ok = false; break; }
                                }
                            }
                            if (s_ok && s_acc) mask |= (1u << t);
                        }
                    }
                }
                if (kwg_is_end(w)) break;
            }
            csets_v[sq] = mask;
        }
    }
}

typedef struct {
    uint8_t line;
    uint8_t dir;
    uint8_t tiles[15];
    uint32_t csets[15];
    int32_t cscores[15];
    int32_t lm[15];
    int32_t wm[15];
    uint8_t placed[15];
    uint8_t rack[27];
    int32_t rack_left;
    size_t count;
    size_t base;
    size_t cap;
} LineCtx;

static inline void emit_move(
    LineCtx *ctx, RefMove *out, int32_t left_col, int32_t right_col, int32_t score, int32_t played
) {
    size_t slot = ctx->base + ctx->count;
    if (slot >= ctx->cap) return;
    int32_t ln = right_col - left_col + 1;
    RefMove *m = &out[slot];
    m->score = score;
    m->move_type = MOVE_PLAY;
    m->row = (ctx->dir == 0) ? ctx->line : (uint8_t)left_col;
    m->col = (ctx->dir == 0) ? (uint8_t)left_col : ctx->line;
    m->dir = ctx->dir;
    m->tiles_length = (uint8_t)ln;
    m->tiles_played = (uint8_t)played;
    memset(m->tiles, 0, 15);
    for (int32_t k = 0; k < ln; k++) m->tiles[k] = ctx->placed[left_col + k];
    ctx->count++;
}

static void go_right(
    const uint32_t *kwg, size_t kwg_len, LineCtx *ctx, RefMove *out,
    int32_t pos, int32_t anchor, uint32_t node_arc, int32_t left_col,
    int32_t m_sum, int32_t m_mult, int32_t c_total, int32_t played
) {
    uint8_t cell = ctx->tiles[pos];
    if (cell != 0) {
        uint32_t w = kwg_find_word(kwg, kwg_len, node_arc, cell & TILE_MASK);
        if (w == 0) return;
        int32_t new_sum = m_sum + cell_score(cell);
        bool right_free = (pos == 14) || (ctx->tiles[pos + 1] == 0);
        if (kwg_accepts(w) && right_free) {
            if (!(ctx->dir == 1 && played == 1 && ctx->cscores[anchor] >= 0)) {
                int32_t bonus = (played == 7) ? BINGO_BONUS : 0;
                emit_move(ctx, out, left_col, pos, new_sum * m_mult + c_total + bonus, played);
            }
        }
        uint32_t next_arc = kwg_arc(w);
        if (pos < 14 && next_arc != 0) {
            go_right(kwg, kwg_len, ctx, out, pos + 1, anchor, next_arc, left_col, new_sum, m_mult, c_total, played);
        }
        return;
    }
    if (ctx->rack_left == 0) return;
    uint32_t cset = ctx->csets[pos];
    if (cset == 0) return;
    bool has_blank = ctx->rack[0] > 0;
    int32_t lm = ctx->lm[pos];
    int32_t wm = ctx->wm[pos];
    int32_t cs = ctx->cscores[pos];
    bool right_free = (pos == 14) || (ctx->tiles[pos + 1] == 0);
    int32_t new_mult = m_mult * wm;
    int32_t new_played = played + 1;
    int32_t bonus = (new_played == 7) ? BINGO_BONUS : 0;

    for (size_t idx = node_arc; idx < kwg_len; idx++) {
        uint32_t w = kwg[idx];
        uint8_t t = kwg_tile(w);
        if (t >= 1 && ((cset >> t) & 1u) != 0) {
            bool acc = kwg_accepts(w);
            uint32_t next_arc = kwg_arc(w);
            if (ctx->rack[t] > 0) {
                int32_t vlm = TILE_SCORES[t] * lm;
                int32_t new_sum = m_sum + vlm;
                int32_t new_ctot = (cs >= 0) ? (c_total + (cs + vlm) * wm) : c_total;
                ctx->placed[pos] = t;
                if (acc && right_free) {
                    emit_move(ctx, out, left_col, pos, new_sum * new_mult + new_ctot + bonus, new_played);
                }
                if (pos < 14 && next_arc != 0) {
                    ctx->rack[t]--;
                    ctx->rack_left--;
                    go_right(kwg, kwg_len, ctx, out, pos + 1, anchor, next_arc, left_col, new_sum, new_mult, new_ctot, new_played);
                    ctx->rack_left++;
                    ctx->rack[t]++;
                }
                ctx->placed[pos] = 0;
            }
            if (has_blank) {
                int32_t new_ctot = (cs >= 0) ? (c_total + cs * wm) : c_total;
                ctx->placed[pos] = (uint8_t)(BLANK_BIT | t);
                if (acc && right_free) {
                    emit_move(ctx, out, left_col, pos, m_sum * new_mult + new_ctot + bonus, new_played);
                }
                if (pos < 14 && next_arc != 0) {
                    ctx->rack[0]--;
                    ctx->rack_left--;
                    go_right(kwg, kwg_len, ctx, out, pos + 1, anchor, next_arc, left_col, m_sum, new_mult, new_ctot, new_played);
                    ctx->rack_left++;
                    ctx->rack[0]++;
                }
                ctx->placed[pos] = 0;
            }
        }
        if (kwg_is_end(w)) break;
    }
}

static void go_left(
    const uint32_t *kwg, size_t kwg_len, LineCtx *ctx, RefMove *out,
    int32_t pos, int32_t anchor, int32_t prev_anchor, uint32_t node_arc,
    bool accepts, int32_t left_col, int32_t m_sum, int32_t m_mult,
    int32_t c_total, int32_t played
) {
    if (pos >= 0 && ctx->tiles[pos] != 0) {
        if (node_arc == 0) return;
        uint8_t cell = ctx->tiles[pos];
        uint32_t w = kwg_find_word(kwg, kwg_len, node_arc, cell & TILE_MASK);
        if (w == 0) return;
        go_left(kwg, kwg_len, ctx, out, pos - 1, anchor, prev_anchor, kwg_arc(w), kwg_accepts(w),
                pos, m_sum + cell_score(cell), m_mult, c_total, played);
        return;
    }
    if (accepts && (anchor == 14 || ctx->tiles[anchor + 1] == 0)) {
        if (!(ctx->dir == 1 && played == 1 && ctx->cscores[anchor] >= 0)) {
            int32_t bonus = (played == 7) ? BINGO_BONUS : 0;
            emit_move(ctx, out, left_col, anchor, m_sum * m_mult + c_total + bonus, played);
        }
    }
    if (node_arc == 0) return;
    if (anchor < 14) {
        uint32_t sep_w = kwg_find_word(kwg, kwg_len, node_arc, 0);
        if (sep_w != 0) {
            uint32_t sep_arc = kwg_arc(sep_w);
            if (sep_arc != 0) {
                go_right(kwg, kwg_len, ctx, out, anchor + 1, anchor, sep_arc, left_col, m_sum, m_mult, c_total, played);
            }
        }
    }
    if (pos > prev_anchor && ctx->rack_left > 0) {
        uint32_t cset = ctx->csets[pos];
        if (cset == 0) return;
        bool has_blank = ctx->rack[0] > 0;
        int32_t lm = ctx->lm[pos];
        int32_t wm = ctx->wm[pos];
        int32_t cs = ctx->cscores[pos];
        int32_t new_mult = m_mult * wm;
        int32_t new_played = played + 1;
        for (size_t idx = node_arc; idx < kwg_len; idx++) {
            uint32_t w = kwg[idx];
            uint8_t t = kwg_tile(w);
            if (t >= 1 && ((cset >> t) & 1u) != 0) {
                bool acc = kwg_accepts(w);
                uint32_t next_arc = kwg_arc(w);
                if (ctx->rack[t] > 0) {
                    int32_t vlm = TILE_SCORES[t] * lm;
                    int32_t new_ctot = (cs >= 0) ? (c_total + (cs + vlm) * wm) : c_total;
                    ctx->placed[pos] = t;
                    ctx->rack[t]--;
                    ctx->rack_left--;
                    go_left(kwg, kwg_len, ctx, out, pos - 1, anchor, prev_anchor, next_arc, acc,
                            pos, m_sum + vlm, new_mult, new_ctot, new_played);
                    ctx->rack_left++;
                    ctx->rack[t]++;
                    ctx->placed[pos] = 0;
                }
                if (has_blank) {
                    int32_t new_ctot = (cs >= 0) ? (c_total + cs * wm) : c_total;
                    ctx->placed[pos] = (uint8_t)(BLANK_BIT | t);
                    ctx->rack[0]--;
                    ctx->rack_left--;
                    go_left(kwg, kwg_len, ctx, out, pos - 1, anchor, prev_anchor, next_arc, acc,
                            pos, m_sum, new_mult, new_ctot, new_played);
                    ctx->rack_left++;
                    ctx->rack[0]++;
                    ctx->placed[pos] = 0;
                }
            }
            if (kwg_is_end(w)) break;
        }
    }
}

static void generate_line(const uint32_t *kwg, size_t kwg_len, LineCtx *ctx, RefMove *out, bool board_empty) {
    uint32_t gaddag_root = kwg_arc(kwg[1]);
    int32_t prev_anchor = -1;
    for (int32_t a = 0; a < 15; a++) {
        if (ctx->tiles[a] != 0) continue;
        bool is_anchor = board_empty
            ? (ctx->dir == 0 && ctx->line == 7 && a == 7)
            : (ctx->cscores[a] >= 0 || (a > 0 && ctx->tiles[a - 1] != 0) || (a < 14 && ctx->tiles[a + 1] != 0));
        if (!is_anchor) continue;
        uint32_t cset = ctx->csets[a];
        if (cset != 0 && ctx->rack_left > 0) {
            bool has_blank = ctx->rack[0] > 0;
            int32_t lm = ctx->lm[a];
            int32_t wm = ctx->wm[a];
            int32_t cs = ctx->cscores[a];
            for (size_t idx = gaddag_root; idx < kwg_len; idx++) {
                uint32_t w = kwg[idx];
                uint8_t t = kwg_tile(w);
                if (t >= 1 && ((cset >> t) & 1u) != 0) {
                    bool acc = kwg_accepts(w);
                    uint32_t next_arc = kwg_arc(w);
                    if (ctx->rack[t] > 0) {
                        int32_t vlm = TILE_SCORES[t] * lm;
                        int32_t c_add = (cs >= 0) ? ((cs + vlm) * wm) : 0;
                        ctx->placed[a] = t;
                        ctx->rack[t]--;
                        ctx->rack_left--;
                        go_left(kwg, kwg_len, ctx, out, a - 1, a, prev_anchor, next_arc, acc, a, vlm, wm, c_add, 1);
                        ctx->rack_left++;
                        ctx->rack[t]++;
                        ctx->placed[a] = 0;
                    }
                    if (has_blank) {
                        int32_t c_add = (cs >= 0) ? (cs * wm) : 0;
                        ctx->placed[a] = (uint8_t)(BLANK_BIT | t);
                        ctx->rack[0]--;
                        ctx->rack_left--;
                        go_left(kwg, kwg_len, ctx, out, a - 1, a, prev_anchor, next_arc, acc, a, 0, wm, c_add, 1);
                        ctx->rack_left++;
                        ctx->rack[0]++;
                        ctx->placed[a] = 0;
                    }
                }
                if (kwg_is_end(w)) break;
            }
        }
        prev_anchor = a;
    }
}

static size_t generate_moves(
    const uint32_t *kwg, size_t kwg_len, const uint8_t board[225], const uint8_t rack[27],
    RefMove *out, size_t out_start, size_t cap
) {
    uint32_t csets_h[225], csets_v[225];
    int32_t cscores_h[225], cscores_v[225];
    compute_cross_sets(kwg, kwg_len, board, csets_h, cscores_h, csets_v, cscores_v);

    bool board_empty = (board[7 * 15 + 7] == 0);
    LineCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    memcpy(ctx.rack, rack, 27);
    int32_t rc = 0;
    for (int i = 0; i < 27; i++) rc += rack[i];
    ctx.rack_left = rc;
    ctx.base = out_start;
    ctx.cap = cap;

    ctx.dir = 0;
    for (size_t r = 0; r < 15; r++) {
        ctx.line = (uint8_t)r;
        size_t base_sq = r * 15;
        for (size_t c = 0; c < 15; c++) {
            size_t sq = base_sq + c;
            ctx.tiles[c] = board[sq];
            ctx.csets[c] = csets_h[sq];
            ctx.cscores[c] = cscores_h[sq];
            ctx.lm[c] = LETTER_MULT[sq];
            ctx.wm[c] = WORD_MULT[sq];
        }
        generate_line(kwg, kwg_len, &ctx, out, board_empty);
    }

    if (!board_empty) {
        ctx.dir = 1;
        for (size_t c = 0; c < 15; c++) {
            ctx.line = (uint8_t)c;
            for (size_t r = 0; r < 15; r++) {
                size_t sq = r * 15 + c;
                ctx.tiles[r] = board[sq];
                ctx.csets[r] = csets_v[sq];
                ctx.cscores[r] = cscores_v[sq];
                ctx.lm[r] = LETTER_MULT[sq];
                ctx.wm[r] = WORD_MULT[sq];
            }
            generate_line(kwg, kwg_len, &ctx, out, false);
        }
    }

    size_t slot = ctx.base + ctx.count;
    if (slot < ctx.cap) {
        memset(&out[slot], 0, sizeof(RefMove));
        out[slot].move_type = MOVE_PASS;
        ctx.count++;
    }
    return ctx.count;
}

static inline uint64_t splitmix64(uint64_t *state) {
    *state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = *state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

typedef struct {
    uint64_t board[BOARD_CELLS * Z_BOARD_STRIDE];
    uint64_t my_rack[ALPHABET_SIZE * Z_RACK_STRIDE];
    uint64_t opp_rack[ALPHABET_SIZE * Z_RACK_STRIDE];
    uint64_t consec[8];
} ZobristTable;

static inline size_t z_cell_code(uint8_t cell) {
    if (cell == 0) return 0;
    return (cell & BLANK_BIT) ? (size_t)(26 + (cell & TILE_MASK)) : (size_t)(cell & TILE_MASK);
}

static void zt_init(ZobristTable *zt) {
    uint64_t seed = 0x5A45524F42455259ULL;
    for (size_t i = 0; i < BOARD_CELLS * Z_BOARD_STRIDE; i++) {
        zt->board[i] = (i % Z_BOARD_STRIDE == 0) ? 0 : splitmix64(&seed);
    }
    for (size_t i = 0; i < ALPHABET_SIZE * Z_RACK_STRIDE; i++) {
        zt->my_rack[i] = (i % Z_RACK_STRIDE == 0) ? 0 : splitmix64(&seed);
    }
    for (size_t i = 0; i < ALPHABET_SIZE * Z_RACK_STRIDE; i++) {
        zt->opp_rack[i] = (i % Z_RACK_STRIDE == 0) ? 0 : splitmix64(&seed);
    }
    for (size_t i = 0; i < 8; i++) zt->consec[i] = splitmix64(&seed);
}

static inline uint64_t zt_hash_board(const ZobristTable *zt, const uint8_t board[225], uint64_t salt) {
    uint64_t h = salt;
    for (size_t sq = 0; sq < 225; sq++) {
        if (board[sq] != 0) h ^= zt->board[sq * Z_BOARD_STRIDE + z_cell_code(board[sq])];
    }
    return h;
}

static inline uint64_t zt_hash_racks(const ZobristTable *zt, const uint8_t my_rack[27], const uint8_t opp_rack[27], uint8_t cz) {
    uint64_t h = zt->consec[cz & 7];
    for (size_t t = 0; t < 27; t++) {
        if (my_rack[t]) h ^= zt->my_rack[t * Z_RACK_STRIDE + (my_rack[t] & 7)];
        if (opp_rack[t]) h ^= zt->opp_rack[t * Z_RACK_STRIDE + (opp_rack[t] & 7)];
    }
    return h;
}

static inline int32_t move_sort_key(const RefMove *m) {
    return (m->score << 1) | ((m->move_type == MOVE_PLAY) ? 1 : 0);
}

static void sort_moves_desc(RefMove *arena, size_t lo_in, size_t hi_in) {
    if (hi_in <= lo_in + 1) return;
    size_t stack_lo[64], stack_hi[64];
    size_t sp = 1;
    stack_lo[0] = lo_in;
    stack_hi[0] = hi_in;
    while (sp > 0) {
        sp--;
        size_t lo = stack_lo[sp], hi = stack_hi[sp];
        size_t len = hi - lo;
        if (len <= 16) {
            for (size_t i = lo + 1; i < hi; i++) {
                RefMove cur = arena[i];
                int32_t cur_k = move_sort_key(&cur);
                size_t j = i;
                while (j > lo && move_sort_key(&arena[j - 1]) < cur_k) {
                    arena[j] = arena[j - 1];
                    j--;
                }
                arena[j] = cur;
            }
            continue;
        }
        size_t mid = lo + (len >> 1), last = hi - 1;
        if (move_sort_key(&arena[mid]) > move_sort_key(&arena[lo])) {
            RefMove tmp = arena[lo]; arena[lo] = arena[mid]; arena[mid] = tmp;
        }
        if (move_sort_key(&arena[last]) > move_sort_key(&arena[lo])) {
            RefMove tmp = arena[lo]; arena[lo] = arena[last]; arena[last] = tmp;
        }
        if (move_sort_key(&arena[last]) > move_sort_key(&arena[mid])) {
            RefMove tmp = arena[mid]; arena[mid] = arena[last]; arena[last] = tmp;
        }
        RefMove ptmp = arena[lo]; arena[lo] = arena[mid]; arena[mid] = ptmp;
        int32_t pivot_k = move_sort_key(&arena[lo]);
        size_t left = lo, right = last;
        for (;;) {
            while (move_sort_key(&arena[left]) > pivot_k) left++;
            while (move_sort_key(&arena[right]) < pivot_k) right--;
            if (left >= right) break;
            RefMove tmp = arena[left];
            arena[left] = arena[right];
            arena[right] = tmp;
            left++;
            right--;
        }
        size_t split = right + 1;
        size_t left_len = split - lo, right_len = hi - split;
        if (left_len >= right_len) {
            if (left_len > 1 && sp < 64) { stack_lo[sp] = lo; stack_hi[sp] = split; sp++; }
            if (right_len > 1 && sp < 64) { stack_lo[sp] = split; stack_hi[sp] = hi; sp++; }
        } else {
            if (right_len > 1 && sp < 64) { stack_lo[sp] = split; stack_hi[sp] = hi; sp++; }
            if (left_len > 1 && sp < 64) { stack_lo[sp] = lo; stack_hi[sp] = split; sp++; }
        }
    }
}

typedef struct {
    RefMove *arena;
    TTEntry *tt;
    uint64_t tt_mask;
    bool use_tt;
    uint16_t tt_gen;
    uint64_t nodes;
    uint64_t movegens;
    RefMove root_best;
} RefSearcher;

static inline uint64_t apply_move(const ZobristTable *zt, uint8_t board[225], uint8_t rack[27], uint64_t h, const RefMove *m) {
    size_t step = (m->dir == 0) ? 1 : 15;
    size_t sq = (size_t)m->row * 15 + m->col;
    for (size_t k = 0; k < m->tiles_length; k++) {
        uint8_t code = m->tiles[k];
        if (code != 0) {
            board[sq] = code;
            h ^= zt->board[sq * Z_BOARD_STRIDE + z_cell_code(code)];
            if (code & BLANK_BIT) rack[0]--;
            else rack[code]--;
        }
        sq += step;
    }
    return h;
}

static inline void unapply_move(uint8_t board[225], uint8_t rack[27], const RefMove *m) {
    size_t step = (m->dir == 0) ? 1 : 15;
    size_t sq = (size_t)m->row * 15 + m->col;
    for (size_t k = 0; k < m->tiles_length; k++) {
        uint8_t code = m->tiles[k];
        if (code != 0) {
            board[sq] = 0;
            if (code & BLANK_BIT) rack[0]++;
            else rack[code]++;
        }
        sq += step;
    }
}

static int32_t negamax(
    const uint32_t *kwg, size_t kwg_len, const ZobristTable *zt, RefSearcher *s,
    uint8_t board[225], uint8_t my_rack[27], uint8_t opp_rack[27],
    int32_t my_cnt, int32_t opp_cnt, int32_t my_pts, int32_t opp_pts,
    uint8_t consec_zeros, uint64_t board_hash,
    int32_t alpha, int32_t beta, int32_t rem_depth, size_t arena_base,
    bool is_root, bool *out_cutoff
) {
    s->nodes++;
    if (consec_zeros >= 6) { *out_cutoff = false; return opp_pts - my_pts; }
    if (my_cnt == 0) { *out_cutoff = false; return 2 * opp_pts; }
    if (opp_cnt == 0) { *out_cutoff = false; return -2 * my_pts; }
    if (rem_depth <= 0) { *out_cutoff = true; return 0; }

    int32_t orig_alpha = alpha;
    bool any_cutoff = false;
    uint64_t full_hash = 0;

    if (s->use_tt) {
        full_hash = board_hash ^ zt_hash_racks(zt, my_rack, opp_rack, consec_zeros);
        TTEntry e = s->tt[full_hash & s->tt_mask];
        if (e.flag != TT_EMPTY && e.key == full_hash) {
            bool is_exact_d = (e.depth == EXACT_DEPTH);
            if ((is_exact_d || (e.gen == s->tt_gen && e.depth >= rem_depth)) && !is_root) {
                bool e_cut = !is_exact_d;
                if (e.flag == TT_EXACT) { *out_cutoff = e_cut; return e.score; }
                if (e.flag == TT_LOWER && e.score > alpha) { alpha = e.score; if (e_cut) any_cutoff = true; }
                else if (e.flag == TT_UPPER && e.score < beta) { beta = e.score; if (e_cut) any_cutoff = true; }
                if (alpha >= beta) { *out_cutoff = e_cut; return e.score; }
            }
        }
    }

    s->movegens++;
    size_t n_moves = generate_moves(kwg, kwg_len, board, my_rack, s->arena, arena_base, ARENA_CAPACITY);
    if (n_moves > 1) sort_moves_desc(s->arena, arena_base, arena_base + n_moves);

    size_t next_base = arena_base + n_moves;
    int32_t best_val = -INF_SCORE - 1;
    bool local_cutoff = false;
    bool did_beta = false;

    for (size_t i = 0; i < n_moves; i++) {
        RefMove m = s->arena[arena_base + i];
        int32_t val = 0;
        bool c_cut = false;
        if (m.move_type == MOVE_PASS) {
            uint8_t next_cz = consec_zeros + 1;
            if (next_cz >= 6) {
                s->nodes++;
                val = opp_pts - my_pts;
            } else {
                int32_t cv = negamax(kwg, kwg_len, zt, s, board, opp_rack, my_rack,
                                     opp_cnt, my_cnt, opp_pts, my_pts, next_cz, board_hash,
                                     -beta, -alpha, rem_depth - 1, next_base, false, &c_cut);
                val = -cv;
            }
        } else {
            int32_t played = m.tiles_played;
            if (played == my_cnt) {
                s->nodes++;
                val = m.score + 2 * opp_pts;
            } else {
                int32_t played_pts = 0;
                for (size_t k = 0; k < m.tiles_length; k++) {
                    uint8_t code = m.tiles[k];
                    if (code != 0 && !(code & BLANK_BIT)) played_pts += TILE_SCORES[code];
                }
                uint64_t new_hash = apply_move(zt, board, my_rack, board_hash, &m);
                int32_t cv = negamax(kwg, kwg_len, zt, s, board, opp_rack, my_rack,
                                     opp_cnt, my_cnt - played, opp_pts, my_pts - played_pts,
                                     0, new_hash, m.score - beta, m.score - alpha,
                                     rem_depth - 1, next_base, false, &c_cut);
                unapply_move(board, my_rack, &m);
                val = m.score - cv;
            }
        }
        if (c_cut) any_cutoff = true;
        if (val > best_val) {
            best_val = val;
            if (is_root) s->root_best = m;
        }
        if (best_val > alpha) alpha = best_val;
        if (alpha >= beta) {
            did_beta = true;
            local_cutoff = c_cut;
            break;
        }
    }
    if (!did_beta) local_cutoff = any_cutoff;

    if (s->use_tt) {
        uint8_t flag = (best_val <= orig_alpha) ? TT_UPPER : ((best_val >= beta) ? TT_LOWER : TT_EXACT);
        int8_t d_store = !local_cutoff ? EXACT_DEPTH : (rem_depth > 120 ? 120 : (int8_t)rem_depth);
        s->tt[full_hash & s->tt_mask] = (TTEntry){
            .key = full_hash, .score = best_val, .gen = s->tt_gen, .depth = d_store, .flag = flag
        };
    }
    *out_cutoff = local_cutoff;
    return best_val;
}

uint64_t zb_c_bench_movegen_batch(
    const uint32_t *kwg, size_t kwg_len,
    const uint8_t *boards_tiles, const uint8_t *boards_is_blank, const uint8_t *racks,
    size_t n_pos, size_t reps
) {
    RefMove *arena = (RefMove *)calloc(16384, sizeof(RefMove));
    uint64_t total = 0;
    uint8_t board[225], rack[27];
    for (size_t rep = 0; rep < reps; rep++) {
        for (size_t p = 0; p < n_pos; p++) {
            const uint8_t *bt = boards_tiles + p * 225;
            const uint8_t *bb = boards_is_blank + p * 225;
            for (size_t i = 0; i < 225; i++) board[i] = (bt[i] && bb[i]) ? (uint8_t)(BLANK_BIT | bt[i]) : bt[i];
            memcpy(rack, racks + p * 27, 27);
            total += generate_moves(kwg, kwg_len, board, rack, arena, 0, 16384);
        }
    }
    free(arena);
    return total;
}

int32_t zb_c_solve_batch(
    const uint32_t *kwg, size_t kwg_len,
    const uint8_t *boards_tiles, const uint8_t *boards_is_blank,
    const uint8_t *my_racks, const uint8_t *opp_racks, const uint8_t *consec_zeros,
    size_t n_pos, int32_t max_plies, uint8_t use_tt, uint8_t tt_bits, uint8_t iterative,
    RefSolveResult *out_results
) {
    ZobristTable zt;
    zt_init(&zt);
    uint8_t cb = (tt_bits < 10) ? 10 : ((tt_bits > 24) ? 24 : tt_bits);
    size_t tt_len = use_tt ? ((size_t)1u << cb) : 1u;
    RefSearcher s;
    s.arena = (RefMove *)calloc(ARENA_CAPACITY, sizeof(RefMove));
    s.tt = (TTEntry *)calloc(tt_len, sizeof(TTEntry));
    s.tt_mask = tt_len - 1;
    s.use_tt = (use_tt != 0);
    s.tt_gen = 1;

    int32_t eff_max = (max_plies <= 0) ? 64 : max_plies;
    uint8_t board[225], my_rack[27], opp_rack[27];

    for (size_t p = 0; p < n_pos; p++) {
        const uint8_t *bt = boards_tiles + p * 225;
        const uint8_t *bb = boards_is_blank + p * 225;
        for (size_t i = 0; i < 225; i++) board[i] = (bt[i] && bb[i]) ? (uint8_t)(BLANK_BIT | bt[i]) : bt[i];
        memcpy(my_rack, my_racks + p * 27, 27);
        memcpy(opp_rack, opp_racks + p * 27, 27);
        int32_t my_cnt = 0, opp_cnt = 0, my_pts = 0, opp_pts = 0;
        for (int t = 0; t < 27; t++) {
            my_cnt += my_rack[t];
            opp_cnt += opp_rack[t];
            if (t >= 1) {
                my_pts += my_rack[t] * TILE_SCORES[t];
                opp_pts += opp_rack[t] * TILE_SCORES[t];
            }
        }
        uint64_t salt_s = p + 1;
        uint64_t salt = splitmix64(&salt_s);
        uint64_t bhash = zt_hash_board(&zt, board, salt);
        s.nodes = 0;
        s.movegens = 0;
        memset(&s.root_best, 0, sizeof(RefMove));
        s.root_best.move_type = MOVE_PASS;

        int32_t final_val = 0, final_depth = 0;
        bool solved_exact = false;
        if (iterative) {
            for (int32_t d = 1; d <= eff_max; d++) {
                s.tt_gen++;
                if (s.tt_gen == 0) s.tt_gen = 1;
                bool cut = false;
                final_val = negamax(kwg, kwg_len, &zt, &s, board, my_rack, opp_rack,
                                    my_cnt, opp_cnt, my_pts, opp_pts, consec_zeros[p], bhash,
                                    -INF_SCORE, INF_SCORE, d, 0, true, &cut);
                final_depth = d;
                if (!cut) { solved_exact = true; break; }
            }
        } else {
            s.tt_gen++;
            if (s.tt_gen == 0) s.tt_gen = 1;
            bool cut = false;
            final_val = negamax(kwg, kwg_len, &zt, &s, board, my_rack, opp_rack,
                                my_cnt, opp_cnt, my_pts, opp_pts, consec_zeros[p], bhash,
                                -INF_SCORE, INF_SCORE, eff_max, 0, true, &cut);
            final_depth = eff_max;
            solved_exact = !cut;
        }
        out_results[p] = (RefSolveResult){
            .spread_delta = final_val,
            .depth = final_depth,
            .nodes = s.nodes,
            .movegens = s.movegens,
            .best_move = s.root_best,
            .is_exact = solved_exact ? 1 : 0,
            ._pad0 = 0, ._pad1 = 0, ._pad2 = 0,
        };
    }
    free(s.arena);
    free(s.tt);
    return 0;
}
