#pragma once
/*
 * SplaX Native Wwise C-ABI Bridge Header (ABI v1)
 *
 * Mirrors `crates/engine-audio/src/wwise/capi.rs` symbol-for-symbol.
 * Build `native/wwise_capi` against your Audiokinetic %WWISESDK% to produce:
 *   - Windows: splax_wwise.dll
 *   - Linux:   libsplax_wwise.so
 *   - macOS:   libsplax_wwise.dylib
 * Place the built shared library next to `splax-studio` / `splax-player` / `splax`
 * (or set `SPLAX_WWISE_BRIDGE_PATH`) for automatic zero-recompile native Wwise execution.
 */

#include <stdint.h>

#if defined(_WIN32)
  #define SPLAX_WWISE_API __declspec(dllexport)
#else
  #define SPLAX_WWISE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define SPLAX_WWISE_ABI_VERSION 1u

typedef struct SplaxWwiseCallbackEvent {
    uint32_t kind;        /* 1 = EndOfEvent, 2 = Marker, 3 = MusicSyncBeat, 4 = MusicSyncBar */
    uint32_t playing_id;
    uint64_t game_obj_id;
    uint32_t marker_hash;
} SplaxWwiseCallbackEvent;

typedef struct SplaxWwiseRoomParams {
    uint64_t room_id;
    uint32_t aux_bus_id;
    float    reverb_level;
    float    wall_occlusion;
    float    front[3];
    float    up[3];
    uint32_t keep_registered;
} SplaxWwiseRoomParams;

typedef struct SplaxWwisePortalParams {
    uint64_t portal_id;
    uint64_t front_room_id;
    uint64_t back_room_id;
    float    center[3];
    float    front[3];
    float    up[3];
    float    extent[3];
    uint32_t enabled;
} SplaxWwisePortalParams;

SPLAX_WWISE_API uint32_t splax_wwise_abi_version(void);
SPLAX_WWISE_API int32_t  splax_wwise_init(const char* base_path_utf8, uint32_t enable_comm_profiler, uint16_t comm_port);
SPLAX_WWISE_API void     splax_wwise_term(void);
SPLAX_WWISE_API int32_t  splax_wwise_render_audio(void);

SPLAX_WWISE_API int32_t  splax_wwise_set_base_path(const char* base_path_utf8);
SPLAX_WWISE_API int32_t  splax_wwise_load_bank(const char* bank_name_utf8, uint32_t* out_bank_id);
SPLAX_WWISE_API int32_t  splax_wwise_unload_bank(const char* bank_name_utf8);

SPLAX_WWISE_API int32_t  splax_wwise_register_game_obj(uint64_t game_obj_id, const char* name_utf8);
SPLAX_WWISE_API int32_t  splax_wwise_unregister_game_obj(uint64_t game_obj_id);
SPLAX_WWISE_API int32_t  splax_wwise_set_default_listeners(const uint64_t* listener_ids, uint32_t count);
SPLAX_WWISE_API int32_t  splax_wwise_set_position(
    uint64_t game_obj_id,
    float pos_x, float pos_y, float pos_z,
    float fwd_x, float fwd_y, float fwd_z,
    float up_x,  float up_y,  float up_z);

SPLAX_WWISE_API uint32_t splax_wwise_post_event(const char* event_name_utf8, uint64_t game_obj_id);
SPLAX_WWISE_API void     splax_wwise_stop_playing_id(uint32_t playing_id, int32_t transition_ms);
SPLAX_WWISE_API void     splax_wwise_stop_all(uint64_t game_obj_id);
SPLAX_WWISE_API int32_t  splax_wwise_set_rtpc_value(const char* rtpc_name_utf8, float value, uint64_t game_obj_id, int32_t interp_ms);
SPLAX_WWISE_API int32_t  splax_wwise_set_switch(const char* group_utf8, const char* state_utf8, uint64_t game_obj_id);
SPLAX_WWISE_API int32_t  splax_wwise_set_state(const char* group_utf8, const char* state_utf8);
SPLAX_WWISE_API int32_t  splax_wwise_post_trigger(const char* trigger_utf8, uint64_t game_obj_id);
SPLAX_WWISE_API int32_t  splax_wwise_set_obstruction_occlusion(uint64_t emitter_id, uint64_t listener_id, float obstruction, float occlusion);

/* AK::SpatialAudio extensions */
SPLAX_WWISE_API int32_t  splax_wwise_set_room(const SplaxWwiseRoomParams* params);
SPLAX_WWISE_API int32_t  splax_wwise_remove_room(uint64_t room_id);
SPLAX_WWISE_API int32_t  splax_wwise_set_portal(const SplaxWwisePortalParams* params);
SPLAX_WWISE_API int32_t  splax_wwise_remove_portal(uint64_t portal_id);
SPLAX_WWISE_API int32_t  splax_wwise_set_game_obj_in_room(uint64_t game_obj_id, uint64_t room_id);
SPLAX_WWISE_API int32_t  splax_wwise_set_geometry(
    uint64_t geom_id,
    const float* vertices_xyz, uint32_t vertex_count,
    const uint16_t* triangles_u16, uint32_t triangle_count,
    float transmission_loss);

SPLAX_WWISE_API uint32_t splax_wwise_poll_callbacks(SplaxWwiseCallbackEvent* out_events, uint32_t max_count);

#ifdef __cplusplus
}
#endif
