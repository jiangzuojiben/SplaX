param(
    [Parameter(Mandatory = $true)]
    [string]$LuauSrcDir,
    [string]$OutDir = "..\..\templates\web_shell"
)

$ErrorActionPreference = "Stop"
if (-not (Get-Command em++ -ErrorAction SilentlyContinue)) {
    throw "Emscripten (em++) not found in PATH. Install emsdk and run emsdk_env.ps1 first."
}

$OutFull = Resolve-Path -Path $OutDir -ErrorAction SilentlyContinue
if (-not $OutFull) {
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
    $OutFull = Resolve-Path -Path $OutDir
}

$Sources = @(
    "$PSScriptRoot\luau_sidecar.cpp"
) + (Get-ChildItem "$LuauSrcDir\Ast\src\*.cpp","$LuauSrcDir\Compiler\src\*.cpp","$LuauSrcDir\VM\src\*.cpp" | ForEach-Object { $_.FullName })

$Includes = @(
    "-I$LuauSrcDir\Common\include",
    "-I$LuauSrcDir\Ast\include",
    "-I$LuauSrcDir\Compiler\include",
    "-I$LuauSrcDir\VM\include"
)

Write-Host "Building official Luau WASM sidecar -> $OutFull\luau_vm.js + luau_vm.wasm"
& em++ -O3 -std=c++20 -fexceptions `
    @Includes `
    @Sources `
    -sMODULARIZE=1 `
    -sEXPORT_ES6=1 `
    -sALLOW_MEMORY_GROWTH=1 `
    -sEXPORTED_FUNCTIONS="['_splax_luau_new','_splax_luau_free','_splax_luau_register','_splax_luau_reset','_splax_luau_step_json']" `
    -sEXPORTED_RUNTIME_METHODS="['ccall','cwrap']" `
    -o "$OutFull\luau_vm.js"

Write-Host "Done! Built luau_vm.js & luau_vm.wasm."
