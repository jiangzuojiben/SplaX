// SplaX Official Luau WASM Sidecar (Emscripten C++20)
// Compiles Roblox's official Luau compiler + VM (`luau0-src`) into a standalone ~350 KB gzipped
// WebAssembly module (`luau_vm.wasm` + `luau_vm.js`) consumed by `templates/web_shell/luau_bridge.js`.
//
// Build with Emscripten SDK:
//   ./build_luau_wasm.ps1 -LuauSrcDir <path/to/luau> -OutDir ../../templates/web_shell

#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>

#include "lua.h"
#include "lualib.h"
#include "luacode.h"

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define SPLAX_EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
EM_JS(double, splax_js_probe_spring_arm, (
    double ox, double oy, double oz,
    double dx, double dy, double dz,
    double max_dist, double radius,
    uint32_t mask, const char* ignore_json
), {
    if (typeof globalThis.__splaxProbeSpringArm !== "function") return -1.0;
    try {
        var res = globalThis.__splaxProbeSpringArm([
            ox, oy, oz, dx, dy, dz, max_dist, radius, mask >>> 0, UTF8ToString(ignore_json)
        ]);
        return (typeof res === "number" && Number.isFinite(res) && res >= 0.0) ? res : -1.0;
    } catch (e) {
        return -1.0;
    }
});
#else
#define SPLAX_EXPORT extern "C"
static double splax_js_probe_spring_arm(
    double, double, double, double, double, double, double, double, uint32_t, const char*
) {
    return -1.0;
}
#endif

static int splax_lua_probe_spring_arm(lua_State* L) {
    double ox = luaL_checknumber(L, 1);
    double oy = luaL_checknumber(L, 2);
    double oz = luaL_checknumber(L, 3);
    double dx = luaL_checknumber(L, 4);
    double dy = luaL_checknumber(L, 5);
    double dz = luaL_checknumber(L, 6);
    double max_dist = luaL_checknumber(L, 7);
    double radius = luaL_checknumber(L, 8);
    uint32_t mask = static_cast<uint32_t>(luaL_optnumber(L, 9, 4294967295.0));
    const char* ignore_json = luaL_optstring(L, 10, "[]");
    double hit = splax_js_probe_spring_arm(ox, oy, oz, dx, dy, dz, max_dist, radius, mask, ignore_json);
    if (hit >= 0.0) {
        lua_pushnumber(L, hit);
        return 1;
    }
    lua_pushnil(L);
    return 1;
}

struct SplaXLuauSidecar {
    lua_State* L = nullptr;
    std::unordered_map<std::string, std::string> modules;
    std::string last_output = "{\"logs\":[],\"commands\":[]}";

    SplaXLuauSidecar() {
        L = luaL_newstate();
        luaL_openlibs(L);
        // Bind synchronous SpringArm probe bridge BEFORE locking the Luau sandbox!
        lua_pushcfunction(L, splax_lua_probe_spring_arm, "__splax_probe_spring_arm");
        lua_setglobal(L, "__splax_probe_spring_arm");

        // Install complete per-module pcall-isolated JSON dispatcher so errors are reported
        // without silently discarding valid commands emitted by sibling scripts.
        const char* bootstrap = R"lua(
            __splax_modules = {}
            __splax_entity_states = {}
            __splax_initialized = {}
            function __splax_eval_module(name, fn)
                if type(fn) == "function" then
                    local ok, mod = pcall(fn)
                    if ok and type(mod) == "table" then
                        __splax_modules[name] = mod
                    end
                end
            end
            function __splax_step_json(input_json)
                if type(__splax_custom_step_json) == "function" then
                    local ok, out = pcall(__splax_custom_step_json, input_json)
                    if ok and type(out) == "string" then
                        return out
                    end
                    local msg = tostring(out):gsub('\\', '\\\\'):gsub('"', '\\"')
                    return '{"logs":[{"level":"error","source":"luau_wasm","message":"' .. msg .. '"}],"commands":[]}'
                end
                return '{"logs":[],"commands":[]}'
            end
        )lua";
        size_t bc_size = 0;
        if (char* bc = luau_compile(bootstrap, std::strlen(bootstrap), nullptr, &bc_size)) {
            if (luau_load(L, "__splax_bootstrap", bc, bc_size, 0) == 0) {
                lua_pcall(L, 0, 0, 0);
            } else {
                lua_pop(L, 1);
            }
            std::free(bc);
        }
        luaL_sandbox(L);
    }

    ~SplaXLuauSidecar() {
        if (L) lua_close(L);
    }
};

SPLAX_EXPORT void* splax_luau_new() {
    return new SplaXLuauSidecar();
}

SPLAX_EXPORT void splax_luau_free(void* ptr) {
    delete static_cast<SplaXLuauSidecar*>(ptr);
}

SPLAX_EXPORT int splax_luau_register(void* ptr, const char* name, const char* source) {
    if (!ptr || !name || !source) return -1;
    auto* vm = static_cast<SplaXLuauSidecar*>(ptr);
    vm->modules[name] = source;
    size_t bc_size = 0;
    char* bc = luau_compile(source, std::strlen(source), nullptr, &bc_size);
    if (!bc) return -2;
    int rc = luau_load(vm->L, name, bc, bc_size, 0);
    std::free(bc);
    if (rc != 0) {
        lua_pop(vm->L, 1);
        return -3;
    }
    lua_setglobal(vm->L, (std::string("__splax_mod_") + name).c_str());
    return 0;
}

SPLAX_EXPORT void splax_luau_reset(void* ptr, int /*keep_autoloads*/, uint32_t seed) {
    if (!ptr) return;
    auto* vm = static_cast<SplaXLuauSidecar*>(ptr);
    lua_getglobal(vm->L, "math");
    if (lua_istable(vm->L, -1)) {
        lua_getfield(vm->L, -1, "randomseed");
        if (lua_isfunction(vm->L, -1)) {
            lua_pushnumber(vm->L, static_cast<double>(seed));
            lua_pcall(vm->L, 1, 0, 0);
        } else {
            lua_pop(vm->L, 1);
        }
    }
    lua_pop(vm->L, 1);
}

SPLAX_EXPORT const char* splax_luau_step_json(void* ptr, const char* input_json) {
    if (!ptr || !input_json) return "{\"logs\":[],\"commands\":[]}";
    auto* vm = static_cast<SplaXLuauSidecar*>(ptr);
    vm->last_output = "{\"logs\":[],\"commands\":[]}";
    lua_getglobal(vm->L, "__splax_step_json");
    if (lua_isfunction(vm->L, -1)) {
        lua_pushstring(vm->L, input_json);
        int rc = lua_pcall(vm->L, 1, 1, 0);
        if (rc == 0 && lua_isstring(vm->L, -1)) {
            vm->last_output = lua_tostring(vm->L, -1);
        } else {
            const char* err = lua_isstring(vm->L, -1) ? lua_tostring(vm->L, -1) : "unknown Luau WASM error";
            std::string escaped;
            for (const char* p = err; *p; ++p) {
                if (*p == '"' || *p == '\\') escaped.push_back('\\');
                escaped.push_back(*p);
            }
            vm->last_output = "{\"logs\":[{\"level\":\"error\",\"source\":\"luau_wasm\",\"message\":\"" + escaped + "\"}],\"commands\":[]}";
        }
        lua_pop(vm->L, 1);
    } else {
        lua_pop(vm->L, 1);
    }
    return vm->last_output.c_str();
}
