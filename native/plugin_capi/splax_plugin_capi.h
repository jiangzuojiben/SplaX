#pragma once
/*
 * SplaX Native Extension C-ABI (Godot GDExtension-inspired Engine Stub)
 * Licensees & closed-source game developers can drop compiled shared libraries
 * (`*.dll` / `*.so` / `*.dylib`) into `<project_root>/plugins/<os>-<arch>/`
 * to integrate native middleware (FMOD, Steamworks, EOS, custom netcode) without
 * modifying or recompiling the closed-source SplaX Engine binaries.
 */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SPLAX_PLUGIN_ABI_VERSION 2u

typedef struct SplaxPluginInfo {
    uint32_t abi_version;
    const char* name;
    const char* version;
    const char* author;
} SplaxPluginInfo;

/* Host callback table provided to the native extension during `splax_plugin_init`. */
typedef struct SplaxHostApi {
    uint32_t abi_version;
    void (*log_info)(const char* msg);
    void (*log_warn)(const char* msg);
    void (*log_error)(const char* msg);
    /* Emit a JSON event into SplaX's Luau EventBus (`ctx.bus`). */
    int32_t (*emit_bus_event)(const char* topic, const char* json_payload);
    /* ABI v2 Render / Texture / Dynamic Splat Extension Callbacks (safe, queued; never expose raw wgpu handles): */
    int32_t (*register_render_graph)(const char* ron_spec_utf8);
    int32_t (*set_render_param)(const char* graph_name, const char* buffer_name, const float* values, uint32_t float_count);
    int32_t (*upload_texture_rgba8)(const char* slot_name, uint32_t width, uint32_t height, const uint8_t* rgba_ptr, uint32_t byte_len);
    int32_t (*patch_splat_slice)(uint64_t entity_id, uint32_t offset, const void* splat64_ptr, uint32_t splat_count);
} SplaxHostApi;

/* Required exports for any SplaX Native Extension DLL/SO/DYLIB: */
#if defined(_WIN32)
#define SPLAX_PLUGIN_EXPORT __declspec(dllexport)
#else
#define SPLAX_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

SPLAX_PLUGIN_EXPORT uint32_t splax_plugin_abi_version(void);
SPLAX_PLUGIN_EXPORT int32_t  splax_plugin_describe(SplaxPluginInfo* out_info);
SPLAX_PLUGIN_EXPORT int32_t  splax_plugin_init(const SplaxHostApi* host, const char* project_root_utf8);
SPLAX_PLUGIN_EXPORT void     splax_plugin_tick(float dt_seconds, uint32_t is_playing);
SPLAX_PLUGIN_EXPORT void     splax_plugin_on_event(const char* topic_utf8, const char* json_payload_utf8);
SPLAX_PLUGIN_EXPORT void     splax_plugin_shutdown(void);

#ifdef __cplusplus
}
#endif
