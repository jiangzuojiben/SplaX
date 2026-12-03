#include "codeclaw_plugin_capi.h"
#include <stddef.h>

/* Reference stub implementation showing how a closed-source game project integrates
 * native C/C++ middleware (e.g. Steamworks / EOS / FMOD / custom telemetry). */

static CcHostApi g_host = {0};

uint32_t cc_plugin_abi_version(void) {
    return CODECLAW_PLUGIN_ABI_VERSION;
}

int32_t cc_plugin_describe(CcPluginInfo* out_info) {
    if (!out_info) return -1;
    out_info->abi_version = CODECLAW_PLUGIN_ABI_VERSION;
    out_info->name = "sample_native_extension";
    out_info->version = "0.1.0";
    out_info->author = "CodeClaw SDK Sample";
    return 0;
}

int32_t cc_plugin_init(const CcHostApi* host, const char* project_root_utf8) {
    if (!host || host->abi_version != CODECLAW_PLUGIN_ABI_VERSION) {
        return -1;
    }
    g_host = *host;
    if (g_host.log_info) {
        g_host.log_info(project_root_utf8 ? project_root_utf8 : "CodeClaw native plugin initialized");
    }
    return 0;
}

void cc_plugin_tick(float dt_seconds, uint32_t is_playing) {
    (void)dt_seconds;
    (void)is_playing;
}

void cc_plugin_on_event(const char* topic_utf8, const char* json_payload_utf8) {
    (void)topic_utf8;
    (void)json_payload_utf8;
}

void cc_plugin_shutdown(void) {
    if (g_host.log_info) {
        g_host.log_info("CodeClaw native plugin shut down");
    }
}
