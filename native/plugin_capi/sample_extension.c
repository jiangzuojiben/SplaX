#include "splax_plugin_capi.h"
#include <stddef.h>

/* Reference stub implementation showing how a closed-source game project integrates
 * native C/C++ middleware (e.g. Steamworks / EOS / FMOD / custom telemetry). */

static SplaxHostApi g_host = {0};

uint32_t splax_plugin_abi_version(void) {
    return SPLAX_PLUGIN_ABI_VERSION;
}

int32_t splax_plugin_describe(SplaxPluginInfo* out_info) {
    if (!out_info) return -1;
    out_info->abi_version = SPLAX_PLUGIN_ABI_VERSION;
    out_info->name = "sample_native_extension";
    out_info->version = "0.1.0";
    out_info->author = "SplaX SDK Sample";
    return 0;
}

int32_t splax_plugin_init(const SplaxHostApi* host, const char* project_root_utf8) {
    if (!host || host->abi_version != SPLAX_PLUGIN_ABI_VERSION) {
        return -1;
    }
    g_host = *host;
    if (g_host.log_info) {
        g_host.log_info(project_root_utf8 ? project_root_utf8 : "SplaX native plugin initialized");
    }
    return 0;
}

void splax_plugin_tick(float dt_seconds, uint32_t is_playing) {
    (void)dt_seconds;
    (void)is_playing;
}

void splax_plugin_on_event(const char* topic_utf8, const char* json_payload_utf8) {
    (void)topic_utf8;
    (void)json_payload_utf8;
}

void splax_plugin_shutdown(void) {
    if (g_host.log_info) {
        g_host.log_info("SplaX native plugin shut down");
    }
}
