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
#else
#define SPLAX_EXPORT extern "C"
#endif

struct SplaXLuauSidecar {
    lua_State* L = nullptr;
    std::unordered_map<std::string, std::string> modules;
    std::string last_output = "{\"logs\":[],\"commands\":[]}";

    SplaXLuauSidecar() {
        L = luaL_newstate();
        luaL_openlibs(L);
        // Install lightweight JSON dispatcher stub if project runtime expects `__splax_step_json`
        const char* bootstrap = R"lua(
            __splax_modules = {}
            function __splax_eval_module(name, fn)
                if type(fn) == "function" then
                    local ok, mod = pcall(fn)
                    if ok and type(mod) == "table" then
                        __splax_modules[name] = mod
                    end
                end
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
        if (lua_pcall(vm->L, 1, 1, 0) == 0 && lua_isstring(vm->L, -1)) {
            vm->last_output = lua_tostring(vm->L, -1);
        }
        lua_pop(vm->L, 1);
    } else {
        lua_pop(vm->L, 1);
    }
    return vm->last_output.c_str();
}
