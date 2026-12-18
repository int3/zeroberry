# Build single-threaded Zeroberry WASM engine over third_party/MAGPIE/src/
# Outputs: web/public/assets/zeroberry_wasm.mjs + web/public/assets/zeroberry_wasm.wasm

MAGPIE_SRC := ../third_party/MAGPIE/src
BUILD_DIR := wasm/build
OUT_DIR := public/assets
TARGET := $(OUT_DIR)/zeroberry_wasm.mjs

# Exclude CLI/HTTP/TUI-only files not needed for core gameplay/endgame/GCG engine
MAGPIE_ALL_C := $(shell find $(MAGPIE_SRC) -name '*.c')
MAGPIE_EXCL := \
	$(MAGPIE_SRC)/compat/linenoise.c \
	$(MAGPIE_SRC)/compat/chttp.c \
	$(MAGPIE_SRC)/util/http_client.c

MAGPIE_C := $(filter-out $(MAGPIE_EXCL),$(MAGPIE_ALL_C))
MAGPIE_OBJ := $(patsubst $(MAGPIE_SRC)/%.c,$(BUILD_DIR)/magpie/%.o,$(MAGPIE_C))
WRAPPER_OBJ := $(BUILD_DIR)/zeroberry_wasm.o

CFLAGS := -O3 -Wall -Wextra -Wno-trigraphs -Wno-unused-parameter -I$(MAGPIE_SRC)
DEPFLAGS := -MMD -MP

EXPORTED_FUNCS := \
	_malloc,_free,$\
	_zb_init,_zb_destroy,_zb_get_last_error,$\
	_zb_new_game,_zb_set_custom_state,_zb_seek_play_ply,$\
	_zb_get_obs,_zb_get_scores,_zb_get_racks,$\
	_zb_gen_moves,_zb_copy_moves,_zb_format_move,_zb_play_move_idx,$\
	_zb_find_human_placement,_zb_find_human_exchange,_zb_find_pass_move,$\
	_zb_extract_afterstates,_zb_solve_endgame,$\
	_zb_gcg_load,_zb_gcg_get_meta_json,_zb_gcg_seek,_zb_gcg_match_event_move,$\
	_zb_belief_cf_run,_zb_belief_cf_copy_moves,$\
	_zb_search_fork_crn,_zb_search_fork_bag1,_zb_search_fork_bag2,$\
	_zb_search_step_batch,_zb_search_read_obs,_zb_search_copy_moves,$\
	_zb_search_extract_afterstates,_zb_search_solve_endgame_slot

EXPORTED_RUNTIME := ["UTF8ToString","stringToNewUTF8","HEAPU8","HEAP32","HEAPF32"]

LDFLAGS := -O3 -lm \
	-s MODULARIZE=1 \
	-s EXPORT_ES6=1 \
	-s EXPORT_NAME="createZeroberryWasm" \
	-s ENVIRONMENT="web,worker,node" \
	-s INITIAL_MEMORY=64MB \
	-s ALLOW_MEMORY_GROWTH=1 \
	-s MAXIMUM_MEMORY=512MB \
	-s STACK_SIZE=2MB \
	-s EXIT_RUNTIME=0 \
	-s EXPORTED_FUNCTIONS='$(EXPORTED_FUNCS)' \
	-s EXPORTED_RUNTIME_METHODS='$(EXPORTED_RUNTIME)'

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(MAGPIE_OBJ) $(WRAPPER_OBJ)
	@mkdir -p $(OUT_DIR)
	emcc $(LDFLAGS) $^ -o $@

$(WRAPPER_OBJ): wasm/zeroberry_wasm.c
	@mkdir -p $(dir $@)
	emcc $(CFLAGS) $(DEPFLAGS) -c $< -o $@

$(BUILD_DIR)/magpie/%.o: $(MAGPIE_SRC)/%.c
	@mkdir -p $(dir $@)
	emcc $(CFLAGS) $(DEPFLAGS) -c $< -o $@

clean:
	rm -rf $(BUILD_DIR) $(OUT_DIR)/zeroberry_wasm.mjs $(OUT_DIR)/zeroberry_wasm.wasm

-include $(MAGPIE_OBJ:.o=.d)
-include $(WRAPPER_OBJ:.o=.d)
