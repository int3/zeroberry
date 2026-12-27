/* SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (c) 2026 Jez Ng
 *
 * Thin C adapter bridging Zeroberry to MAGPIE (GPL-3.0). See csrc/LICENSE.
 */
#ifndef MAGPIE_RL_H
#define MAGPIE_RL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
  MRL_BOARD_DIM = 15,
  MRL_BOARD_SQUARES = 225,
  MRL_ALPHABET_SIZE = 27,   /* 0 = blank, 1..26 = A..Z */
  MRL_RACK_SIZE = 7,
  MRL_MOVE_MAX_TILES = 15,
  MRL_NUM_SCALARS = 10,
};

typedef enum MRLMoveType {
  MRL_MOVE_TILE_PLACEMENT = 0,
  MRL_MOVE_EXCHANGE = 1,
  MRL_MOVE_PASS = 2,
} MRLMoveType;

typedef enum MRLPolicy {
  MRL_POLICY_NONE = -1,
  MRL_POLICY_GREEDY = 0, /* MOVE_SORT_SCORE, MOVE_RECORD_BEST */
  MRL_POLICY_HASTY = 1,  /* MOVE_SORT_EQUITY, MOVE_RECORD_BEST (classic KLV, no PAT) */
} MRLPolicy;

typedef enum MRLEndReason {
  MRL_END_NONE = 0,
  MRL_END_STANDARD = 1,          /* A player went out (emptied rack with empty bag) */
  MRL_END_CONSECUTIVE_ZEROS = 2, /* 6 consecutive scoreless turns */
} MRLEndReason;

typedef enum MRLScalarIndex {
  MRL_SCALAR_MY_SCORE = 0,
  MRL_SCALAR_OPP_SCORE = 1,
  MRL_SCALAR_BAG_SIZE = 2,
  MRL_SCALAR_OPP_RACK_SIZE = 3,
  MRL_SCALAR_CONSECUTIVE_SCORELESS = 4,
  MRL_SCALAR_TURN_NUMBER = 5,
  MRL_SCALAR_PLAYER_ON_TURN = 6,
  MRL_SCALAR_STARTING_PLAYER = 7,
  MRL_SCALAR_GAME_OVER = 8,
  MRL_SCALAR_END_REASON = 9,
} MRLScalarIndex;

typedef enum MRLStatus {
  MRL_OK = 0,
  MRL_ERR_INVALID_ARG = -1,
  MRL_ERR_LOAD_FAILED = -2,
  MRL_ERR_GAME_OVER = -3,
  MRL_ERR_CAPACITY = -4,
  MRL_ERR_INVALID_MOVE_IDX = -5,
  MRL_ERR_INTERNAL = -6,
} MRLStatus;

typedef struct MRLContext MRLContext;
typedef struct MRLGame MRLGame;
typedef struct MRLVecEnv MRLVecEnv;

/*
 * Caller-allocated contiguous buffers for pre-move observations.
 * For single game: B = 1. For VecEnv: B = batch_size.
 * Any nullable pointer may be NULL if the caller does not want that field.
 *
 * cross_sets bit layout (for empty squares; 0 on occupied squares):
 *   - bits 1..26: letter A..Z is legal at (r, c) when playing in direction `dir`
 *     (dir=0 horizontal play constrained by vertical cross-word;
 *      dir=1 vertical play constrained by horizontal cross-word).
 *   - bit 0: blank indicator (1 iff any bit 1..26 is set; 0 iff none).
 *
 * Terminal observations: after game_over == 1, player_on_turn may be either seat,
 * so MY_SCORE / OPP_SCORE reflect whichever seat happens to be on turn. Always
 * use mrl_game_get_scores / mrl_vec_get_scores with known seat indices for rewards.
 */
typedef struct MRLObsBuffers {
  uint8_t *board_tiles;    /* [B, 15, 15]     0=empty, 1..26=A..Z (blank bit stripped) */
  uint8_t *board_is_blank; /* [B, 15, 15]     0 or 1 */
  uint64_t *cross_sets;    /* [B, 15, 15, 2]  bits 0..26 allowed letters (dir 0=H, 1=V) */
  int32_t *cross_scores;   /* [B, 15, 15, 2]  cross-word points (dir 0=H, 1=V) */
  uint8_t *anchors;        /* [B, 15, 15, 2]  0 or 1 (nullable) */
  uint8_t *my_rack;        /* [B, 27]         current player's rack counts */
  uint8_t *unseen_counts;  /* [B, 27]         bag + opponent rack counts (public only) */
  int32_t *scalars;        /* [B, 10]         indexed by MRLScalarIndex */
} MRLObsBuffers;

/*
 * Caller-allocated contiguous buffers for all legal moves.
 * Stride per game is max_moves (M).
 * For placements: tiles[0..tiles_length-1] holds 0 for played-through squares
 * and 1..26 (A..Z) for placed tiles (blank bit stripped; see tile_is_blank).
 * For exchanges: tiles[0..tiles_length-1] holds 0 (blank) or 1..26 (A..Z)
 * sorted ascending, and tile_is_blank[k] == 1 iff tiles[k] == 0.
 * For pass: tiles_length == 0, tiles_played == 0, all tiles/tile_is_blank == 0.
 * static_equity and klv_leave_value are nullable diagnostic arrays (never fed to
 * zero-prior models). For pass, static_equity is -INFINITY.
 */
typedef struct MRLMoveBuffers {
  uint8_t *move_type;     /* [B, M]          MRLMoveType */
  uint8_t *row;           /* [B, M] */
  uint8_t *col;           /* [B, M] */
  uint8_t *dir;           /* [B, M]          0=horiz, 1=vert */
  uint8_t *tiles_length;  /* [B, M] */
  uint8_t *tiles_played;  /* [B, M] */
  uint8_t *tiles;         /* [B, M, 15] */
  uint8_t *tile_is_blank; /* [B, M, 15] */
  int32_t *score;         /* [B, M]          integer points */
  uint8_t *leave_counts;  /* [B, M, 27]      remaining rack counts after move */
  uint8_t *is_bingo;      /* [B, M]          0 or 1 */
  float *static_equity;   /* [B, M]          nullable; diagnostic only */
  float *klv_leave_value; /* [B, M]          nullable; diagnostic only */
} MRLMoveBuffers;

typedef struct MRLMatchResult {
  int64_t num_pairs;
  int64_t num_games;
  int64_t p0_wins;
  int64_t p0_losses;
  int64_t draws;
  int64_t pair_sweeps; /* pair_score == 1.0 (2-0) */
  int64_t pair_splits; /* pair_score == 0.5 (1-1 or 0-0-2) */
  int64_t pair_losses; /* pair_score == 0.0 (0-2) */
  int64_t pair_other;  /* pair_score == 0.75 (1W-1D) or 0.25 (1L-1D) */
  int64_t total_turns;
  double p0_win_rate;    /* exact per-game win rate == mean(pair_score) */
  double p0_win_rate_se; /* paired SE: std(pair_score, ddof=1) / sqrt(num_pairs) */
  double mean_spread;    /* mean((s0_g0 - s1_g0 + s0_g1 - s1_g1) / 2) */
  double mean_spread_se; /* paired SE of pair mean spread */
  double mean_p0_score;
  double mean_p1_score;
} MRLMatchResult;

/* -------- Context lifecycle & static metadata -------- */
/* Note: All MRLGame / MRLVecEnv handles created from a context must be
 * destroyed before mrl_ctx_destroy(ctx). Never fork() after creating a VecEnv. */

MRLContext *mrl_ctx_create(const char *data_dir, const char *lexicon,
                           int use_wmp, int use_rit, char *err_buf,
                           int err_buf_len);
void mrl_ctx_destroy(MRLContext *ctx);

int mrl_ctx_get_board_layout(const MRLContext *ctx, uint8_t *out_letter_mult,
                             uint8_t *out_word_mult, uint8_t *out_bonus_raw);
int mrl_ctx_get_letter_dist(const MRLContext *ctx, uint8_t *out_counts,
                            int32_t *out_scores);

/* Generate MAGPIE XoshiroPRNG seed stream matching `magpie autoplay -seed S`. */
int mrl_xoshiro_seeds(uint64_t master_seed, uint64_t *out_seeds, int64_t count);

/* -------- Single-game API -------- */

MRLGame *mrl_game_create(const MRLContext *ctx, int initial_move_capacity);
void mrl_game_destroy(MRLGame *game);

int mrl_game_reset_paired(MRLGame *game, uint64_t seed, int starting_player);
int mrl_game_get_obs(const MRLGame *game, const MRLObsBuffers *obs);

/*
 * Generate ALL legal moves (MOVE_RECORD_ALL) into internal MoveList (auto-growing
 * capacity if ever hit so no move is silently evicted) and copy into `bufs`.
 * If total moves > max_moves, sets *out_num_moves = total moves and returns
 * MRL_ERR_CAPACITY; caller may resize and call mrl_game_copy_moves().
 * If sort_by_equity != 0, uses MOVE_SORT_EQUITY (populates true static equity);
 * if sort_by_equity == 0, uses MOVE_SORT_SCORE (skips KLV lookup for zero-prior RL;
 * static_equity then reflects raw score, or -INFINITY for pass).
 */
int mrl_game_gen_moves(MRLGame *game, const MRLMoveBuffers *bufs, int max_moves,
                       int sort_by_equity, int sort_moves, int *out_num_moves);
int mrl_game_copy_moves(const MRLGame *game, const MRLMoveBuffers *bufs,
                        int max_moves, int *out_num_moves);

int mrl_game_play_move_idx(MRLGame *game, int move_idx);
int mrl_game_play_greedy(MRLGame *game);
int mrl_game_play_hasty(MRLGame *game);

/* Inspection & testing helpers */
int mrl_game_get_scores(const MRLGame *game, int32_t *out_score0,
                        int32_t *out_score1);
int mrl_game_get_rack(const MRLGame *game, int player_idx,
                      uint8_t *out_rack_counts);
int mrl_game_get_move_list_capacity(const MRLGame *game);
int mrl_game_format_move(const MRLGame *game, int move_idx, char *out_buf,
                         int out_buf_len);

/* -------- C-batched multi-threaded VecGameEnv API -------- */
/* Note: A single MRLVecEnv instance must not be called concurrently from
 * multiple caller threads, and must only be used in the process that created it
 * (use spawn, not fork). */

MRLVecEnv *mrl_vec_create(const MRLContext *ctx, int batch_size,
                          int num_threads, int initial_move_capacity);
void mrl_vec_destroy(MRLVecEnv *vec);

int mrl_vec_reset_paired(MRLVecEnv *vec, const uint64_t *seeds,
                         const int32_t *starting_players,
                         const uint8_t *env_mask);

/*
 * Play one built-in policy move (MRL_POLICY_GREEDY or MRL_POLICY_HASTY) in all
 * non-terminal envs selected by env_mask (or all envs if env_mask == NULL).
 */
int mrl_vec_play_policy(MRLVecEnv *vec, int32_t policy,
                        const uint8_t *env_mask);

/*
 * Combined batched step + optional opponent reply + obs extraction + all-moves
 * generation across all B envs in parallel on the persistent pthread pool.
 *
 * - move_indices: nullable. If non-NULL, for each active env b with
 *   move_indices[b] >= 0 and !game_over, plays move_indices[b].
 * - auto_reply_policy: MRL_POLICY_NONE (-1) for self-play, or
 *   MRL_POLICY_GREEDY / MRL_POLICY_HASTY to immediately play the opponent's
 *   response if the game is not over after the agent's move.
 * - obs: nullable (if non-NULL, writes observations for all selected envs).
 * - moves: nullable (if non-NULL, generates all legal moves for non-terminal
 *   selected envs and copies up to max_moves; writes out_num_moves[b]).
 * - If any env has num_moves > max_moves, all envs still finish generating and
 *   writing their true out_num_moves[b], and MRL_ERR_CAPACITY is returned so
 *   the caller can grow buffers once and call mrl_vec_copy_moves().
 */
int mrl_vec_step_obs_gen(MRLVecEnv *vec, const int32_t *move_indices,
                         int32_t auto_reply_policy, const uint8_t *env_mask,
                         const MRLObsBuffers *obs, const MRLMoveBuffers *moves,
                         int max_moves, int sort_by_equity, int sort_moves,
                         int32_t *out_num_moves);

int mrl_vec_copy_moves(MRLVecEnv *vec, const uint8_t *env_mask,
                       const MRLMoveBuffers *moves, int max_moves,
                       int32_t *out_num_moves);

/*
 * Flat CSR ragged move extraction across B envs.
 *
 * - All active envs (!env_mask || env_mask[b]) step, auto-reply, extract obs,
 *   and generate legal moves in parallel.
 * - out_move_offsets (required, length B + 1) receives prefix sums:
 *   env b's moves live at [out_move_offsets[b], out_move_offsets[b + 1]),
 *   and total_moves = out_move_offsets[B]. Masked-out or terminal envs have
 *   empty ranges (out_move_offsets[b + 1] == out_move_offsets[b]).
 * - If (moves != NULL || out_move_env_idx != NULL) and total_moves > max_total_moves,
 *   returns MRL_ERR_CAPACITY with out_move_offsets already populated so the caller can
 *   grow flat buffers to at least out_move_offsets[B] and call
 *   mrl_vec_copy_moves_csr() with the same env_mask.
 * - out_move_env_idx (nullable, length >= max_total_moves) receives the owning
 *   env index b for each packed move i in [0, total_moves).
 */
int mrl_vec_step_obs_gen_csr(MRLVecEnv *vec, const int32_t *move_indices,
                             int32_t auto_reply_policy,
                             const uint8_t *env_mask,
                             const MRLObsBuffers *obs,
                             const MRLMoveBuffers *moves, int max_total_moves,
                             int sort_by_equity, int sort_moves,
                             int32_t *out_move_offsets,
                             int32_t *out_move_env_idx);

int mrl_vec_copy_moves_csr(MRLVecEnv *vec, const uint8_t *env_mask,
                           const MRLMoveBuffers *moves, int max_total_moves,
                           int32_t *out_move_offsets,
                           int32_t *out_move_env_idx);

/*
 * Fork parent games from `src_vec` into `dst_vec` under Common Random Numbers
 * (CRN), play each slot's candidate move from `src_vec`, extract post-move
 * observations, and generate & pack all legal opponent replies in CSR layout.
 *
 * - `dst_vec` and `src_vec` must be distinct (`dst_vec != src_vec`) and share
 *   the same `MRLContext`. `src_vec` is never mutated.
 * - For each slot `s` in [0, dst_vec->batch_size):
 *   - `src_env_idx[s] < 0` marks an inactive slot (empty CSR range).
 *   - Otherwise, clones `src_vec->games[src_env_idx[s]]`, resamples opponent's
 *     hidden rack using `world_seeds[s]` (if `preserve_opp_leave == 0`: strictly
 *     public uniform CRN returning opponent's entire rack to the bag; if
 *     `preserve_opp_leave != 0` and opponent has moved and `bag > 0`: offline
 *     self-play leave-preserving CRN that keeps opponent's real last kept leave
 *     and CRN-resamples only their random refill tiles + bag, excluding
 *     just-exchanged tiles from their redraw), plays `cand_move_idx[s]`
 *     (refilling mover's rack from mover's opposite side of the bag), extracts
 *     post-move obs, and generates legal opponent replies if `!game_over`.
 * - Returns MRL_ERR_CAPACITY (with `out_move_offsets` populated) if total
 *   opponent moves exceed `max_total_moves`; caller can grow flat CSR buffers
 *   and call `mrl_vec_copy_moves_csr` with the active slot mask.
 */
int mrl_vec_fork_crn_csr(MRLVecEnv *dst_vec, MRLVecEnv *src_vec,
                         const int32_t *src_env_idx,
                         const int32_t *cand_move_idx,
                         const uint64_t *world_seeds,
                         const MRLObsBuffers *obs,
                         const MRLMoveBuffers *moves, int max_total_moves,
                         int sort_by_equity, int sort_moves,
                         int preserve_opp_leave,
                         int32_t *out_move_offsets,
                         int32_t *out_move_env_idx);

/*
 * Exact pure-rules bag==1 pre-endgame fork: for each active slot `s`
 * (`src_env_idx[s] >= 0`, requiring `bag == 1`), places `bag_tile[s]` as the
 * sole tile in the bag and the remaining unseen tiles on the opponent's rack,
 * plays `cand_move_idx[s]`, extracts post-move obs, and generates legal replies
 * in CSR layout. Strictly public (never inspects hidden rack).
 */
int mrl_vec_fork_bag1_exact_csr(MRLVecEnv *dst_vec, MRLVecEnv *src_vec,
                                const int32_t *src_env_idx,
                                const int32_t *cand_move_idx,
                                const uint8_t *bag_tile,
                                const MRLObsBuffers *obs,
                                const MRLMoveBuffers *moves,
                                int max_total_moves,
                                int sort_by_equity, int sort_moves,
                                int32_t *out_move_offsets,
                                int32_t *out_move_env_idx);

/*
 * Exact pure-rules bag==2 pre-endgame fork: for each active slot `s`
 * (`src_env_idx[s] >= 0`, requiring `bag == 2`), sets the 2-tile bag in exact
 * deterministic draw order (mover draws `bag_tile0[s]` first, then
 * `bag_tile1[s]`, with zero PRNG involvement) and deals the remaining unseen
 * tiles to opponent's rack, plays `cand_move_idx[s]`, extracts post-move obs,
 * and generates legal replies in CSR layout. Strictly public (never inspects
 * hidden rack).
 */
int mrl_vec_fork_bag2_exact_csr(MRLVecEnv *dst_vec, MRLVecEnv *src_vec,
                                const int32_t *src_env_idx,
                                const int32_t *cand_move_idx,
                                const uint8_t *bag_tile0,
                                const uint8_t *bag_tile1,
                                const MRLObsBuffers *obs,
                                const MRLMoveBuffers *moves,
                                int max_total_moves,
                                int sort_by_equity, int sort_moves,
                                int32_t *out_move_offsets,
                                int32_t *out_move_env_idx);

/*
 * Copy a single game slot `src_vec[src_idx]` into `dst_vec[dst_idx]` (snapshot).
 * Clears move list validity on `dst_vec[dst_idx]`.
 */
int mrl_vec_copy_slot(MRLVecEnv *dst_vec, int dst_idx, MRLVecEnv *src_vec,
                      int src_idx);

/*
 * Strictly public rack-inference fork: for each active slot `s`
 * (`src_env_idx[s] >= 0`), clones `src_vec->games[src_env_idx[s]]`, returns
 * mover's rack to the bag (erasing any hidden rack), draws the caller-supplied
 * public hypothetical rack `target_racks[s * 27 + 0..26]` from the bag onto
 * mover's rack, extracts obs, and generates all legal moves in CSR layout.
 */
int mrl_vec_fork_set_mover_rack_csr(MRLVecEnv *dst_vec, MRLVecEnv *src_vec,
                                    const int32_t *src_env_idx,
                                    const uint8_t *target_racks,
                                    const MRLObsBuffers *obs,
                                    const MRLMoveBuffers *moves,
                                    int max_total_moves,
                                    int sort_by_equity, int sort_moves,
                                    int32_t *out_move_offsets,
                                    int32_t *out_move_env_idx);

/*
 * Strictly public CRN fork with caller-supplied inferred opponent kept leave:
 * identical to `mrl_vec_fork_crn_csr(..., preserve_opp_leave=0)`, except after
 * returning opponent's real hidden rack to the bag, pulls `opp_leaves[s*27..]`
 * onto opponent's rack (and if `opp_exchanged != NULL`, temporarily excludes
 * `opp_exchanged[s*27..]` from opponent's own refill draw before returning them
 * to the bag and re-seeding), then plays `cand_move_idx[s]` and generates replies.
 */
int mrl_vec_fork_crn_opp_leave_csr(MRLVecEnv *dst_vec, MRLVecEnv *src_vec,
                                   const int32_t *src_env_idx,
                                   const int32_t *cand_move_idx,
                                   const uint64_t *world_seeds,
                                   const uint8_t *opp_leaves,
                                   const uint8_t *opp_exchanged,
                                   const MRLObsBuffers *obs,
                                   const MRLMoveBuffers *moves,
                                   int max_total_moves,
                                   int sort_by_equity, int sort_moves,
                                   int32_t *out_move_offsets,
                                   int32_t *out_move_env_idx);

int mrl_vec_get_scores(const MRLVecEnv *vec, int32_t *out_score0,
                       int32_t *out_score1);

/*
 * Pure-rules exact bag==0 endgame solver over MAGPIE's `endgame_solve_inline`.
 * Strictly zero-prior (`static_leaf_playouts = false`; never reads KLV2).
 * Only solves envs with `env_mask[b] != 0` (or all if NULL), `bag == 0`,
 * and `!game_over`. Unsolved/skipped envs return `out_best_move_idx[b] = -1`,
 * `out_depth[b] = -1`.
 */
int mrl_vec_solve_endgame(MRLVecEnv *vec, const uint8_t *env_mask,
                          int32_t plies, double soft_time_limit_sec,
                          double hard_time_limit_sec, int32_t first_win,
                          int32_t *out_best_move_idx,
                          int32_t *out_spread_delta, int32_t *out_depth);

/*
 * Extended pure-rules bag==0 endgame solver with deterministic MAGPIE
 * `MovegenBudget` support and optional per-env telemetry outputs.
 *
 * - When `movegen_budget > 0`, installs a thread-local `MovegenBudget` with
 *   that limit on each worker thread (enforcing hardware-invariant stopping).
 *   Callers using `movegen_budget > 0` should pass `soft_time_limit_sec = 0`
 *   and `hard_time_limit_sec = 0`.
 * - When `movegen_budget == 0` and `out_movegens_spent != NULL`, installs an
 *   unlimited accounting-only `MovegenBudget` (`limit = 0`) so exact movegen
 *   expenditure is recorded without altering stopping behavior.
 * - Any of `out_eff_plies`, `out_is_exact`, `out_movegens_spent`,
 *   `out_nodes_searched` may be NULL.
 */
int mrl_vec_solve_endgame_ex(MRLVecEnv *vec, const uint8_t *env_mask,
                             int32_t plies, double soft_time_limit_sec,
                             double hard_time_limit_sec, int32_t first_win,
                             uint64_t movegen_budget,
                             int32_t *out_best_move_idx,
                             int32_t *out_spread_delta, int32_t *out_depth,
                             int32_t *out_eff_plies, uint8_t *out_is_exact,
                             uint64_t *out_movegens_spent,
                             uint64_t *out_nodes_searched);

/*
 * V2 extended pure-rules bag==0 endgame solver exposing zero-prior MAGPIE
 * search controls for fast inner-rollout / selective-verification solving:
 *   - `first_win_fallback_moves`: 0 = MAGPIE default (12), <0 = skip depth-0
 *     greedy sweep completely, >0 = explicit cap (effective when first_win != 0).
 *   - `skip_word_pruning`: 1 = use the full KWG directly instead of building a
 *     fresh pruned GADDAG per cell (avoids per-cell KWG build overhead on
 *     low-budget solves).
 *   - `use_initial_window`: 1 = pass caller-supplied `[initial_alpha, initial_beta]`
 *     final-spread proof window (effective when first_win == 0).
 *   - `small_tt`: 1 = use a 2^14-entry (256 KiB, L2-resident) transposition table
 *     instead of 2^18 (4 MiB), cutting per-cell memset overhead 16x on small budgets.
 */
int mrl_vec_solve_endgame_v2(
    MRLVecEnv *vec, const uint8_t *env_mask, int32_t plies,
    double soft_time_limit_sec, double hard_time_limit_sec, int32_t first_win,
    uint64_t movegen_budget, int32_t first_win_fallback_moves,
    int32_t skip_word_pruning, int32_t use_initial_window,
    int32_t initial_alpha, int32_t initial_beta, int32_t small_tt,
    int32_t *out_best_move_idx, int32_t *out_spread_delta, int32_t *out_depth,
    int32_t *out_eff_plies, uint8_t *out_is_exact,
    uint64_t *out_movegens_spent, uint64_t *out_nodes_searched);

/* -------- Deterministic zero-prior after-state batch extractor -------- */

typedef struct MRLAfterstatePool MRLAfterstatePool;

MRLAfterstatePool *mrl_afterstate_pool_create(const MRLContext *ctx,
                                              int num_threads);
void mrl_afterstate_pool_destroy(MRLAfterstatePool *pool);

/*
 * Deterministically compute exact post-move board features (board_tiles,
 * board_is_blank, cross_sets, cross_scores, anchors, and optional newly_placed
 * mask) for `num_items` `(parent_board, candidate_move)` pairs.
 * Strictly zero-prior: never touches bag or opponent rack.
 *
 * - `parent_idx[i]` indexes into `pre_board_tiles[num_parents, 225]` and
 *   `pre_board_is_blank[num_parents, 225]`.
 * - Outputs are compactly typed for direct GPU upload:
 *     out_board_tiles:    uint8_t  [num_items, 225]
 *     out_board_is_blank: uint8_t  [num_items, 225]
 *     out_cross_sets:     uint32_t [num_items, 225, 2]
 *     out_cross_scores:   int16_t  [num_items, 225, 2]
 *     out_anchors:        uint8_t  [num_items, 225, 2]
 *     out_newly_placed:   uint8_t  [num_items, 225] (nullable)
 */
int mrl_afterstate_pool_compute(
    MRLAfterstatePool *pool, int num_parents, const uint8_t *pre_board_tiles,
    const uint8_t *pre_board_is_blank, int num_items, const int32_t *parent_idx,
    const uint8_t *move_type, const uint8_t *row, const uint8_t *col,
    const uint8_t *dir, const uint8_t *tiles_length, const uint8_t *tiles,
    const uint8_t *tile_is_blank, uint8_t *out_board_tiles,
    uint8_t *out_board_is_blank, uint32_t *out_cross_sets,
    int16_t *out_cross_scores, uint8_t *out_anchors,
    uint8_t *out_newly_placed);

/* -------- Pure-C multi-threaded paired-seed match runner -------- */

int mrl_vec_get_opp_racks(const MRLVecEnv *vec, uint8_t *out_opp_racks);

int mrl_vec_load_cgp(MRLVecEnv *vec, int slot, const char *cgp,
                     int turn_number);

int mrl_run_paired_match(const MRLContext *ctx, int32_t policy0,
                         int32_t policy1, const uint64_t *seeds,
                         int64_t num_pairs, int32_t num_threads,
                         int32_t record_all_moves, MRLMatchResult *out_result,
                         int32_t *out_p0_scores, int32_t *out_p1_scores);

#ifdef __cplusplus
}
#endif

#endif /* MAGPIE_RL_H */
