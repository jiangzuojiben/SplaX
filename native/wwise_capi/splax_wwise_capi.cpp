// SplaX Native Audiokinetic Wwise SDK C++20 Bridge (ABI v1)
// Compiles cleanly against Audiokinetic Wwise SDK 2022.1 / 2023.1 / 2024.1+ when %WWISESDK% is set.

#include "splax_wwise_capi.h"

#include <AK/SoundEngine/Common/AkMemoryMgr.h>
#include <AK/SoundEngine/Common/AkMemoryMgrModule.h>
#include <AK/SoundEngine/Common/AkModule.h>
#include <AK/SoundEngine/Common/IAkStreamMgr.h>
#include <AK/SoundEngine/Common/AkStreamMgrModule.h>
#include <AK/SoundEngine/Common/AkSoundEngine.h>
#include <AK/MusicEngine/Common/AkMusicEngine.h>
#include <AK/SpatialAudio/Common/AkSpatialAudio.h>
#include <AK/Tools/Common/AkPlatformFuncs.h>

#ifndef AK_OPTIMIZED
#include <AK/Comm/AkCommunication.h>
#endif

// Standard Wwise SDK default low-level blocking IO sample hook
#include <AkFilePackageLowLevelIODeferred.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

CAkFilePackageLowLevelIODeferred g_low_level_io;
bool g_initialized = false;
bool g_comm_initialized = false;

std::mutex g_cb_mutex;
std::vector<SplaxWwiseCallbackEvent> g_cb_queue;

void wwise_event_callback(AkCallbackType in_eType, AkCallbackInfo* in_pCallbackInfo) {
    if (!in_pCallbackInfo) return;
    SplaxWwiseCallbackEvent ev{};
    ev.game_obj_id = static_cast<uint64_t>(in_pCallbackInfo->gameObjID);
    if (in_eType == AK_EndOfEvent) {
        auto* info = static_cast<AkEventCallbackInfo*>(in_pCallbackInfo);
        ev.kind = 1;
        ev.playing_id = static_cast<uint32_t>(info->playingID);
    } else if (in_eType == AK_Marker) {
        auto* info = static_cast<AkMarkerCallbackInfo*>(in_pCallbackInfo);
        ev.kind = 2;
        ev.playing_id = static_cast<uint32_t>(info->playingID);
        ev.marker_hash = static_cast<uint32_t>(info->uIdentifier);
    } else if (in_eType == AK_MusicSyncBeat) {
        ev.kind = 3;
    } else if (in_eType == AK_MusicSyncBar) {
        ev.kind = 4;
    } else {
        return;
    }
    std::lock_guard<std::mutex> lock(g_cb_mutex);
    if (g_cb_queue.size() < 256) {
        g_cb_queue.push_back(ev);
    }
}

#if defined(_WIN32)
std::wstring utf8_to_wide(const char* s) {
    if (!s || !*s) return L"";
    int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    if (n <= 1) return L"";
    std::wstring w(static_cast<size_t>(n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, w.data(), n);
    return w;
}
#endif

int32_t ak_rc(AKRESULT r) {
    return (r == AK_Success) ? 0 : static_cast<int32_t>(r);
}

} // namespace

extern "C" {

uint32_t splax_wwise_abi_version(void) {
    return SPLAX_WWISE_ABI_VERSION;
}

int32_t splax_wwise_init(const char* base_path_utf8, uint32_t enable_comm_profiler, uint16_t comm_port) {
    if (g_initialized) return 0;

    AkMemSettings memSettings;
    AK::MemoryMgr::GetDefaultSettings(memSettings);
    if (AK::MemoryMgr::Init(&memSettings) != AK_Success) {
        return -1;
    }

    AkStreamMgrSettings stmSettings;
    AK::StreamMgr::GetDefaultSettings(stmSettings);
    if (!AK::StreamMgr::Create(stmSettings)) {
        AK::MemoryMgr::Term();
        return -2;
    }

    AkDeviceSettings devSettings;
    AK::StreamMgr::GetDefaultDeviceSettings(devSettings);
    if (g_low_level_io.Init(devSettings) != AK_Success) {
        if (AK::IAkStreamMgr::Get()) AK::IAkStreamMgr::Get()->Destroy();
        AK::MemoryMgr::Term();
        return -3;
    }

    if (base_path_utf8 && *base_path_utf8) {
        splax_wwise_set_base_path(base_path_utf8);
    }

    AkInitSettings initSettings;
    AkPlatformInitSettings platformInitSettings;
    AK::SoundEngine::GetDefaultInitSettings(initSettings);
    AK::SoundEngine::GetDefaultPlatformInitSettings(platformInitSettings);
    if (AK::SoundEngine::Init(&initSettings, &platformInitSettings) != AK_Success) {
        g_low_level_io.Term();
        if (AK::IAkStreamMgr::Get()) AK::IAkStreamMgr::Get()->Destroy();
        AK::MemoryMgr::Term();
        return -4;
    }

    AkMusicSettings musicInit;
    AK::MusicEngine::GetDefaultInitSettings(musicInit);
    AK::MusicEngine::Init(&musicInit);

    AkSpatialAudioInitSettings spatialInit;
    AK::SpatialAudio::Init(spatialInit);

#ifndef AK_OPTIMIZED
    if (enable_comm_profiler != 0) {
        AkCommSettings commSettings;
        AK::Comm::GetDefaultInitSettings(commSettings);
        if (comm_port > 0) {
            commSettings.ports.uDiscoveryBroadcast = comm_port;
        }
        std::strncpy(commSettings.szAppNetworkName, "SplaX Engine", sizeof(commSettings.szAppNetworkName) - 1);
        g_comm_initialized = (AK::Comm::Init(commSettings) == AK_Success);
    }
#else
    (void)enable_comm_profiler;
    (void)comm_port;
#endif

    g_initialized = true;
    return 0;
}

void splax_wwise_term(void) {
    if (!g_initialized) return;
#ifndef AK_OPTIMIZED
    if (g_comm_initialized) {
        AK::Comm::Term();
        g_comm_initialized = false;
    }
#endif
    AK::MusicEngine::Term();
    AK::SoundEngine::Term();
    g_low_level_io.Term();
    if (AK::IAkStreamMgr::Get()) {
        AK::IAkStreamMgr::Get()->Destroy();
    }
    AK::MemoryMgr::Term();
    g_initialized = false;
}

int32_t splax_wwise_render_audio(void) {
    if (!g_initialized) return 0;
    return ak_rc(AK::SoundEngine::RenderAudio());
}

int32_t splax_wwise_set_base_path(const char* base_path_utf8) {
    if (!base_path_utf8) return -1;
#if defined(_WIN32)
    auto wpath = utf8_to_wide(base_path_utf8);
    return ak_rc(g_low_level_io.SetBasePath(wpath.c_str()));
#else
    return ak_rc(g_low_level_io.SetBasePath(base_path_utf8));
#endif
}

int32_t splax_wwise_load_bank(const char* bank_name_utf8, uint32_t* out_bank_id) {
    if (!g_initialized || !bank_name_utf8) return -1;
    AkBankID bid = AK_INVALID_BANK_ID;
    AKRESULT r = AK::SoundEngine::LoadBank(bank_name_utf8, bid);
    if (out_bank_id) *out_bank_id = static_cast<uint32_t>(bid);
    return ak_rc(r);
}

int32_t splax_wwise_unload_bank(const char* bank_name_utf8) {
    if (!g_initialized || !bank_name_utf8) return -1;
    return ak_rc(AK::SoundEngine::UnloadBank(bank_name_utf8, nullptr));
}

int32_t splax_wwise_register_game_obj(uint64_t game_obj_id, const char* name_utf8) {
    if (!g_initialized) return -1;
    return ak_rc(AK::SoundEngine::RegisterGameObj(
        static_cast<AkGameObjectID>(game_obj_id),
        name_utf8 ? name_utf8 : "GameObj"));
}

int32_t splax_wwise_unregister_game_obj(uint64_t game_obj_id) {
    if (!g_initialized) return -1;
    return ak_rc(AK::SoundEngine::UnregisterGameObj(static_cast<AkGameObjectID>(game_obj_id)));
}

int32_t splax_wwise_set_default_listeners(const uint64_t* listener_ids, uint32_t count) {
    if (!g_initialized || !listener_ids || count == 0) return -1;
    std::vector<AkGameObjectID> ids(count);
    for (uint32_t i = 0; i < count; ++i) {
        ids[i] = static_cast<AkGameObjectID>(listener_ids[i]);
    }
    return ak_rc(AK::SoundEngine::SetDefaultListeners(ids.data(), count));
}

int32_t splax_wwise_set_position(
    uint64_t game_obj_id,
    float pos_x, float pos_y, float pos_z,
    float fwd_x, float fwd_y, float fwd_z,
    float up_x,  float up_y,  float up_z) {
    if (!g_initialized) return -1;
    AkSoundPosition sp;
    sp.Set(pos_x, pos_y, pos_z, fwd_x, fwd_y, fwd_z, up_x, up_y, up_z);
    return ak_rc(AK::SoundEngine::SetPosition(static_cast<AkGameObjectID>(game_obj_id), sp));
}

uint32_t splax_wwise_post_event(const char* event_name_utf8, uint64_t game_obj_id) {
    if (!g_initialized || !event_name_utf8) return 0;
    AkPlayingID pid = AK::SoundEngine::PostEvent(
        event_name_utf8,
        static_cast<AkGameObjectID>(game_obj_id),
        AK_EndOfEvent | AK_Marker | AK_MusicSyncBeat | AK_MusicSyncBar,
        &wwise_event_callback,
        nullptr);
    return static_cast<uint32_t>(pid);
}

void splax_wwise_stop_playing_id(uint32_t playing_id, int32_t transition_ms) {
    if (!g_initialized) return;
    AK::SoundEngine::StopPlayingID(
        static_cast<AkPlayingID>(playing_id),
        static_cast<AkTimeMs>(std::max(0, transition_ms)));
}

void splax_wwise_stop_all(uint64_t game_obj_id) {
    if (!g_initialized) return;
    AkGameObjectID id = (game_obj_id == UINT64_MAX)
        ? AK_INVALID_GAME_OBJECT
        : static_cast<AkGameObjectID>(game_obj_id);
    AK::SoundEngine::StopAll(id);
}

int32_t splax_wwise_set_rtpc_value(const char* rtpc_name_utf8, float value, uint64_t game_obj_id, int32_t interp_ms) {
    if (!g_initialized || !rtpc_name_utf8) return -1;
    AkGameObjectID id = (game_obj_id == UINT64_MAX)
        ? AK_INVALID_GAME_OBJECT
        : static_cast<AkGameObjectID>(game_obj_id);
    return ak_rc(AK::SoundEngine::SetRTPCValue(
        rtpc_name_utf8,
        static_cast<AkRtpcValue>(value),
        id,
        static_cast<AkTimeMs>(std::max(0, interp_ms))));
}

int32_t splax_wwise_set_switch(const char* group_utf8, const char* state_utf8, uint64_t game_obj_id) {
    if (!g_initialized || !group_utf8 || !state_utf8) return -1;
    return ak_rc(AK::SoundEngine::SetSwitch(
        group_utf8, state_utf8, static_cast<AkGameObjectID>(game_obj_id)));
}

int32_t splax_wwise_set_state(const char* group_utf8, const char* state_utf8) {
    if (!g_initialized || !group_utf8 || !state_utf8) return -1;
    return ak_rc(AK::SoundEngine::SetState(group_utf8, state_utf8));
}

int32_t splax_wwise_post_trigger(const char* trigger_utf8, uint64_t game_obj_id) {
    if (!g_initialized || !trigger_utf8) return -1;
    return ak_rc(AK::SoundEngine::PostTrigger(trigger_utf8, static_cast<AkGameObjectID>(game_obj_id)));
}

int32_t splax_wwise_set_obstruction_occlusion(uint64_t emitter_id, uint64_t listener_id, float obstruction, float occlusion) {
    if (!g_initialized) return -1;
    return ak_rc(AK::SoundEngine::SetObjectObstructionAndOcclusion(
        static_cast<AkGameObjectID>(emitter_id),
        static_cast<AkGameObjectID>(listener_id),
        obstruction,
        occlusion));
}

int32_t splax_wwise_set_room(const SplaxWwiseRoomParams* params) {
    if (!g_initialized || !params) return -1;
    AkRoomParams rp;
    rp.Front.Set(params->front[0], params->front[1], params->front[2]);
    rp.Up.Set(params->up[0], params->up[1], params->up[2]);
    rp.ReverbAuxBus = static_cast<AkAuxBusID>(params->aux_bus_id);
    rp.ReverbLevel = params->reverb_level;
    rp.TransmissionLoss = params->wall_occlusion;
    rp.KeepRegistered = (params->keep_registered != 0);
    return ak_rc(AK::SpatialAudio::SetRoom(static_cast<AkRoomID>(params->room_id), rp, "SplaXRoom"));
}

int32_t splax_wwise_remove_room(uint64_t room_id) {
    if (!g_initialized) return -1;
    return ak_rc(AK::SpatialAudio::RemoveRoom(static_cast<AkRoomID>(room_id)));
}

int32_t splax_wwise_set_portal(const SplaxWwisePortalParams* params) {
    if (!g_initialized || !params) return -1;
    AkPortalParams pp;
    pp.Transform.Set(
        params->center[0], params->center[1], params->center[2],
        params->front[0], params->front[1], params->front[2],
        params->up[0], params->up[1], params->up[2]);
    pp.Extent.halfWidth = params->extent[0];
    pp.Extent.halfHeight = params->extent[1];
    pp.Extent.halfDepth = params->extent[2];
    pp.bEnabled = (params->enabled != 0);
    pp.FrontRoom = static_cast<AkRoomID>(params->front_room_id);
    pp.BackRoom = static_cast<AkRoomID>(params->back_room_id);
    return ak_rc(AK::SpatialAudio::SetPortal(static_cast<AkPortalID>(params->portal_id), pp, "SplaXPortal"));
}

int32_t splax_wwise_remove_portal(uint64_t portal_id) {
    if (!g_initialized) return -1;
    return ak_rc(AK::SpatialAudio::RemovePortal(static_cast<AkPortalID>(portal_id)));
}

int32_t splax_wwise_set_game_obj_in_room(uint64_t game_obj_id, uint64_t room_id) {
    if (!g_initialized) return -1;
    return ak_rc(AK::SpatialAudio::SetGameObjectInRoom(
        static_cast<AkGameObjectID>(game_obj_id),
        static_cast<AkRoomID>(room_id)));
}

int32_t splax_wwise_set_geometry(
    uint64_t geom_id,
    const float* vertices_xyz, uint32_t vertex_count,
    const uint16_t* triangles_u16, uint32_t triangle_count,
    float transmission_loss) {
    if (!g_initialized || !vertices_xyz || !triangles_u16 || vertex_count < 3 || triangle_count == 0) {
        return -1;
    }
    std::vector<AkVertex> verts(vertex_count);
    for (uint32_t i = 0; i < vertex_count; ++i) {
        verts[i] = AkVertex(vertices_xyz[i * 3], vertices_xyz[i * 3 + 1], vertices_xyz[i * 3 + 2]);
    }
    AkAcousticSurface surface{};
    surface.transmissionLoss = transmission_loss;
    std::vector<AkTriangle> tris(triangle_count);
    for (uint32_t i = 0; i < triangle_count; ++i) {
        tris[i] = AkTriangle(triangles_u16[i * 3], triangles_u16[i * 3 + 1], triangles_u16[i * 3 + 2], 0);
    }
    AkGeometryParams gp{};
    gp.NumVertices = vertex_count;
    gp.Vertices = verts.data();
    gp.NumTriangles = triangle_count;
    gp.Triangles = tris.data();
    gp.NumSurfaces = 1;
    gp.Surfaces = &surface;
    gp.EnableDiffraction = true;
    gp.EnableDiffractionOnBoundaryEdges = true;
    return ak_rc(AK::SpatialAudio::SetGeometry(static_cast<AkGeometrySetID>(geom_id), gp));
}

uint32_t splax_wwise_poll_callbacks(SplaxWwiseCallbackEvent* out_events, uint32_t max_count) {
    if (!out_events || max_count == 0) return 0;
    std::lock_guard<std::mutex> lock(g_cb_mutex);
    uint32_t n = static_cast<uint32_t>(std::min<size_t>(g_cb_queue.size(), max_count));
    for (uint32_t i = 0; i < n; ++i) {
        out_events[i] = g_cb_queue[i];
    }
    g_cb_queue.erase(g_cb_queue.begin(), g_cb_queue.begin() + n);
    return n;
}

} // extern "C"
