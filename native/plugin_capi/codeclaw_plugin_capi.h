#pragma once
/*
 * CodeClaw Native Extension C-ABI (Godot GDExtension-inspired Engine Stub)
 * Licensees & closed-source game developers can drop compiled shared libraries
 * (`*.dll` / `*.so` / `*.dylib`) into `<project_root>/plugins/<os>-<arch>/`
 * to integrate native middleware (FMOD, Steamworks, EOS, custom netcode) without
 * modifying or recompiling the closed-source CodeClaw Engine binaries.
 */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CODECLAW_PLUGIN_ABI_VERSION 1u

typedef struct CcPluginInfo {
    uint32_t abi_version;
    const char* name;
    const char* version;
    const char* author;
} CcPluginInfo;

/* Host callback table provided to the native extension during `cc_plugin_init`. */
typedef struct CcHostApi {
    uint32_t abi_version;
    void (*log_info)(const char* msg);
    void (*log_warn)(const char* msg);
    void (*log_error)(const char* msg);
    /* Emit a JSON event into CodeClaw's Luau EventBus (`ctx.bus`). */
    int32_t (*emit_bus_event)(const char* topic, const char* json_payload);
} CcHostApi;

/* Required exports for any CodeClaw Native Extension DLL/SO/DYLIB: */
#if defined(_WIN32)
#define CC_PLUGIN_EXPORT __declspec(dllexport)
#else
#define CC_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

CC_PLUGIN_EXPORT uint32_t cc_plugin_abi_version(void);
CC_PLUGIN_EXPORT int32_t  cc_plugin_describe(CcPluginInfo* out_info);
CC_PLUGIN_EXPORT int32_t  cc_plugin_init(const CcHostApi* host, const char* project_root_utf8);
CC_PLUGIN_EXPORT void     cc_plugin_tick(float dt_seconds, uint32_t is_playing);
CC_PLUGIN_EXPORT void     cc_plugin_on_event(const char* topic_utf8, const char* json_payload_utf8);
CC_PLUGIN_EXPORT void     cc_plugin_shutdown(void);

#ifdef __cplusplus
}
#endif
