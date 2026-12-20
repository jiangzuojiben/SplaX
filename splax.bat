@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul

REM Always anchor working directory to repository root so `scripts/` and `scenes/` resolve cleanly
set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
cd /d "%ROOT_DIR%"

REM Locate Cargo binary
set "CARGO_BIN=cargo"
where cargo >nul 2>&1
if errorlevel 1 (
    if exist "%USERPROFILE%\.cargo\bin\cargo.exe" (
        set "CARGO_BIN=%USERPROFILE%\.cargo\bin\cargo.exe"
    ) else (
        echo [Error] cargo not found in PATH or "%USERPROFILE%\.cargo\bin\cargo.exe".
        pause
        exit /b 1
    )
)

set "PROFILE=release"
set "FORCE_BUILD=0"
set "OFFLINE_FLAG=--offline"
set "BUILD_ALL=0"
set "SPLAX_LINKER_HINT=0"

REM Auto-detect fast lld-link.exe on Windows MSVC without affecting CI or non-LLVM machines
if "%CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER%"=="" (
    where lld-link.exe >nul 2>&1
    if not errorlevel 1 (
        set "CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER=lld-link.exe"
    ) else if exist "C:\Program Files\LLVM\bin\lld-link.exe" (
        set "CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER=C:\Program Files\LLVM\bin\lld-link.exe"
    ) else (
        for %%E in (Community Professional Enterprise BuildTools) do (
            if "!CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER!"=="" (
                if exist "C:\Program Files\Microsoft Visual Studio\2022\%%E\VC\Tools\Llvm\x64\bin\lld-link.exe" (
                    set "CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER=C:\Program Files\Microsoft Visual Studio\2022\%%E\VC\Tools\Llvm\x64\bin\lld-link.exe"
                )
            )
        )
    )
)

if "%~1"=="" goto :menu

set "ACTION=%~1"
shift

if /i "%ACTION%"=="help" goto :usage
if /i "%ACTION%"=="-h" goto :usage
if /i "%ACTION%"=="--help" goto :usage
if /i "%ACTION%"=="build" goto :cmd_build
if /i "%ACTION%"=="test" goto :cmd_test
if /i "%ACTION%"=="studio" goto :cmd_studio
if /i "%ACTION%"=="player" goto :cmd_player
if /i "%ACTION%"=="cli" goto :cmd_cli
if /i "%ACTION%"=="shortcut" goto :cmd_shortcut

echo [Error] Unknown command: "%ACTION%"
echo.
goto :usage

:menu
echo ============================================================
echo   SplaX Engine - Unified Build ^& Launch Tool
echo   Workspace: %ROOT_DIR%
echo ============================================================
echo   [1] Launch Studio (Release, auto-build if missing)
echo   [2] Launch Studio + Living World Showcase (scenes\living_world.ron)
echo   [3] Launch Player + Living World Showcase (Play Mode)
echo   [4] Build Desktop Apps (Release: studio / player / cli)
echo   [5] Build Desktop Apps (Debug: studio / player / cli)
echo   [6] Run Workspace Tests (single-threaded GPU safe)
echo   [7] Create Desktop Shortcut (SplaX Studio)
echo   [0] Exit
echo ============================================================
set "CHOICE="
set /p "CHOICE=Select an option [1-7, 0]: "

if "%CHOICE%"=="1" (
    set "SCENE_ARG="
    goto :launch_studio
)
if "%CHOICE%"=="2" (
    set "SCENE_ARG=scenes\living_world.ron"
    goto :launch_studio
)
if "%CHOICE%"=="3" (
    set "SCENE_ARG=scenes\living_world.ron"
    goto :launch_player
)
if "%CHOICE%"=="4" (
    set "PROFILE=release"
    call :do_build_workspace
    pause
    exit /b %ERRORLEVEL%
)
if "%CHOICE%"=="5" (
    set "PROFILE=debug"
    call :do_build_workspace
    pause
    exit /b %ERRORLEVEL%
)
if "%CHOICE%"=="6" (
    echo [Test] Running full workspace test suite...
    "%CARGO_BIN%" test --workspace %OFFLINE_FLAG% -- --test-threads=1
    pause
    exit /b %ERRORLEVEL%
)
if "%CHOICE%"=="7" (
    set "SHORTCUT_PROJECT="
    set "SHORTCUT_NAME=SplaX Studio"
    set "SHORTCUT_NO_SPLASH=0"
    call :create_desktop_shortcut
    pause
    exit /b %ERRORLEVEL%
)
if "%CHOICE%"=="0" exit /b 0

echo [Warn] Invalid choice: "%CHOICE%"
pause
goto :menu

:cmd_build
set "BUILD_PKG="
set "BUILD_ALL=0"
:parse_build_args
if "%~1"=="" goto :run_cmd_build
if /i "%~1"=="debug" (
    set "PROFILE=debug"
) else if /i "%~1"=="--debug" (
    set "PROFILE=debug"
) else if /i "%~1"=="release" (
    set "PROFILE=release"
) else if /i "%~1"=="--release" (
    set "PROFILE=release"
) else if /i "%~1"=="--online" (
    set "OFFLINE_FLAG="
) else if /i "%~1"=="all" (
    set "BUILD_ALL=1"
) else if /i "%~1"=="--workspace" (
    set "BUILD_ALL=1"
) else if /i "%~1"=="splax-studio" (
    set "BUILD_PKG=%BUILD_PKG% --bin splax-studio"
) else if /i "%~1"=="splax-player" (
    set "BUILD_PKG=%BUILD_PKG% --bin splax-player"
) else if /i "%~1"=="splax" (
    set "BUILD_PKG=%BUILD_PKG% --bin splax"
) else (
    set "BUILD_PKG=%BUILD_PKG% -p %~1"
)
shift
goto :parse_build_args

:run_cmd_build
if "%BUILD_PKG%"=="" (
    call :do_build_workspace
) else (
    call :do_build_packages "%BUILD_PKG%"
)
exit /b %ERRORLEVEL%

:cmd_test
set "TEST_ARGS="
:collect_test_args
if "%~1"=="" goto :run_cmd_test
set "TEST_ARGS=%TEST_ARGS% %1"
shift
goto :collect_test_args

:run_cmd_test
if "%TEST_ARGS%"=="" (
    echo [Test] Running full workspace tests...
    "%CARGO_BIN%" test --workspace %OFFLINE_FLAG% -- --test-threads=1
) else (
    echo [Test] Running: cargo test %TEST_ARGS%
    "%CARGO_BIN%" test %OFFLINE_FLAG% %TEST_ARGS%
)
exit /b %ERRORLEVEL%

:cmd_studio
set "SCENE_ARG="
set "STUDIO_EXTRA_ARGS="
:parse_studio_args
if "%~1"=="" goto :launch_studio
if /i "%~1"=="--debug" (
    set "PROFILE=debug"
) else if /i "%~1"=="--release" (
    set "PROFILE=release"
) else if /i "%~1"=="--build" (
    set "FORCE_BUILD=1"
) else if /i "%~1"=="--online" (
    set "OFFLINE_FLAG="
) else if /i "%~1"=="--no-splash" (
    set "STUDIO_EXTRA_ARGS=%STUDIO_EXTRA_ARGS% --no-splash"
) else (
    set "SCENE_ARG=%~1"
)
shift
goto :parse_studio_args

:launch_studio
set "EXE_PATH=%ROOT_DIR%\target\%PROFILE%\splax-studio.exe"
if "%FORCE_BUILD%"=="1" (
    call :do_build_single splax-studio
    if errorlevel 1 exit /b %ERRORLEVEL%
) else if not exist "%EXE_PATH%" (
    echo [Info] "%EXE_PATH%" not found; building splax-studio ^(%PROFILE%^)...
    call :do_build_single splax-studio
    if errorlevel 1 exit /b %ERRORLEVEL%
)
echo [Launch] Studio (%PROFILE%) from "%ROOT_DIR%"
if "%SCENE_ARG%"=="" (
    start "" /D "%ROOT_DIR%" "%EXE_PATH%" %STUDIO_EXTRA_ARGS%
) else (
    echo [Scene]  %SCENE_ARG%
    start "" /D "%ROOT_DIR%" "%EXE_PATH%" %STUDIO_EXTRA_ARGS% "%SCENE_ARG%"
)
exit /b 0

:cmd_player
set "SCENE_ARG="
:parse_player_args
if "%~1"=="" goto :launch_player_check
if /i "%~1"=="--debug" (
    set "PROFILE=debug"
) else if /i "%~1"=="--release" (
    set "PROFILE=release"
) else if /i "%~1"=="--build" (
    set "FORCE_BUILD=1"
) else if /i "%~1"=="--online" (
    set "OFFLINE_FLAG="
) else (
    set "SCENE_ARG=%~1"
)
shift
goto :parse_player_args

:launch_player_check
if "%SCENE_ARG%"=="" set "SCENE_ARG=scenes\living_world.ron"

:launch_player
set "EXE_PATH=%ROOT_DIR%\target\%PROFILE%\splax-player.exe"
if "%FORCE_BUILD%"=="1" (
    call :do_build_single splax-player
    if errorlevel 1 exit /b %ERRORLEVEL%
) else if not exist "%EXE_PATH%" (
    echo [Info] "%EXE_PATH%" not found; building splax-player ^(%PROFILE%^)...
    call :do_build_single splax-player
    if errorlevel 1 exit /b %ERRORLEVEL%
)
echo [Launch] Player (%PROFILE%) from "%ROOT_DIR%"
if "%SCENE_ARG%"=="" (
    start "" /D "%ROOT_DIR%" "%EXE_PATH%"
) else (
    echo [Scene]  %SCENE_ARG%
    start "" /D "%ROOT_DIR%" "%EXE_PATH%" "%SCENE_ARG%"
)
exit /b 0

:cmd_cli
set "EXE_PATH=%ROOT_DIR%\target\%PROFILE%\splax.exe"
if not exist "%EXE_PATH%" (
    echo [Info] "%EXE_PATH%" not found; building splax ^(%PROFILE%^)...
    call :do_build_single splax
    if errorlevel 1 exit /b %ERRORLEVEL%
)
set "CLI_ARGS="
:collect_cli_args
if "%~1"=="" goto :run_cli
set "CLI_ARGS=%CLI_ARGS% %1"
shift
goto :collect_cli_args

:run_cli
"%EXE_PATH%" %CLI_ARGS%
exit /b %ERRORLEVEL%

:cmd_shortcut
set "SHORTCUT_PROJECT="
set "SHORTCUT_NAME=SplaX Studio"
set "SHORTCUT_NO_SPLASH=0"
:parse_shortcut_args
if "%~1"=="" goto :run_cmd_shortcut
if /i "%~1"=="--debug" (
    set "PROFILE=debug"
) else if /i "%~1"=="--release" (
    set "PROFILE=release"
) else if /i "%~1"=="--build" (
    set "FORCE_BUILD=1"
) else if /i "%~1"=="--online" (
    set "OFFLINE_FLAG="
) else if /i "%~1"=="--no-splash" (
    set "SHORTCUT_NO_SPLASH=1"
) else if /i "%~1"=="--project" (
    if "%~2"=="" (
        echo [Error] --project requires a directory path.
        exit /b 1
    )
    set "SHORTCUT_PROJECT=%~2"
    shift
) else if /i "%~1"=="--name" (
    if "%~2"=="" (
        echo [Error] --name requires a shortcut label.
        exit /b 1
    )
    set "SHORTCUT_NAME=%~2"
    shift
) else if "%SHORTCUT_PROJECT%"=="" (
    set "SHORTCUT_PROJECT=%~1"
)
shift
goto :parse_shortcut_args

:run_cmd_shortcut
call :create_desktop_shortcut
exit /b %ERRORLEVEL%

:create_desktop_shortcut
set "PROJ_ARG="
set "WORK_DIR=%ROOT_DIR%"
if not "%SHORTCUT_PROJECT%"=="" (
    for %%I in ("%SHORTCUT_PROJECT%") do set "PROJ_ARG=%%~fI"
    if not exist "!PROJ_ARG!\" (
        echo [Error] Project directory not found: "!PROJ_ARG!"
        exit /b 1
    )
    set "WORK_DIR=!PROJ_ARG!"
)
set "EXE_PATH=%ROOT_DIR%\target\%PROFILE%\splax-studio.exe"
set "ICON_PATH=%ROOT_DIR%\apps\studio\assets\splax_studio.ico"
if "%FORCE_BUILD%"=="1" (
    call :do_build_single splax-studio
    if errorlevel 1 exit /b %ERRORLEVEL%
) else if not exist "%EXE_PATH%" (
    echo [Info] "%EXE_PATH%" not found; building splax-studio ^(%PROFILE%^)...
    call :do_build_single splax-studio
    if errorlevel 1 exit /b %ERRORLEVEL%
)
set "SPLAX_SC_EXE=%EXE_PATH%"
set "SPLAX_SC_WORK_DIR=%WORK_DIR%"
set "SPLAX_SC_PROJ=%PROJ_ARG%"
set "SPLAX_SC_NO_SPLASH=%SHORTCUT_NO_SPLASH%"
set "SPLAX_SC_ICON=%ICON_PATH%"
set "SPLAX_SC_NAME=%SHORTCUT_NAME%"
echo [Shortcut] Creating Desktop shortcut for %SHORTCUT_NAME% ^(%PROFILE%^)...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ws = New-Object -ComObject WScript.Shell; $desktop = [Environment]::GetFolderPath('Desktop'); $name = if ([string]::IsNullOrWhiteSpace($env:SPLAX_SC_NAME)) { 'SplaX Studio' } else { $env:SPLAX_SC_NAME }; $lnk = Join-Path $desktop ($name + '.lnk'); $sc = $ws.CreateShortcut($lnk); $sc.TargetPath = $env:SPLAX_SC_EXE; $q = [char]34; $parts = New-Object System.Collections.Generic.List[string]; if (-not [string]::IsNullOrWhiteSpace($env:SPLAX_SC_PROJ)) { $parts.Add('--project ' + $q + $env:SPLAX_SC_PROJ + $q) }; if ($env:SPLAX_SC_NO_SPLASH -eq '1') { $parts.Add('--no-splash') }; $sc.Arguments = [string]::Join(' ', $parts); $sc.WorkingDirectory = $env:SPLAX_SC_WORK_DIR; if (Test-Path -LiteralPath $env:SPLAX_SC_ICON) { $sc.IconLocation = $env:SPLAX_SC_ICON + ',0' }; $sc.Description = $name; $sc.Save(); Write-Host ('[OK] Desktop shortcut created: ' + $lnk); Write-Host ('     Target   : ' + $sc.TargetPath); Write-Host ('     Arguments: ' + $sc.Arguments); Write-Host ('     WorkDir  : ' + $sc.WorkingDirectory)"
exit /b %ERRORLEVEL%

:print_linker_info
if "%SPLAX_LINKER_HINT%"=="1" exit /b 0
set "SPLAX_LINKER_HINT=1"
if not "%CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER%"=="" (
    echo [Linker] Using fast linker: %CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER%
) else (
    echo [Linker] Using default MSVC link.exe ^(tip: install LLVM `winget install LLVM.LLVM` to auto-enable lld-link for 3-5x faster linking^)
)
exit /b 0

:do_build_workspace
call :print_linker_info
set "SCOPE_FLAG="
if "%BUILD_ALL%"=="1" set "SCOPE_FLAG=--workspace"
if /i "%PROFILE%"=="release" (
    echo [Build] cargo build --release %SCOPE_FLAG% %OFFLINE_FLAG%
    "%CARGO_BIN%" build --release %SCOPE_FLAG% %OFFLINE_FLAG%
) else (
    echo [Build] cargo build %SCOPE_FLAG% %OFFLINE_FLAG%
    "%CARGO_BIN%" build %SCOPE_FLAG% %OFFLINE_FLAG%
)
exit /b %ERRORLEVEL%

:do_build_single
call :print_linker_info
set "PKG_NAME=%~1"
set "TARGET_FLAG=-p %PKG_NAME%"
if /i "%PKG_NAME%"=="splax-studio" set "TARGET_FLAG=--bin splax-studio"
if /i "%PKG_NAME%"=="splax-player" set "TARGET_FLAG=--bin splax-player"
if /i "%PKG_NAME%"=="splax" set "TARGET_FLAG=--bin splax"
if /i "%PROFILE%"=="release" (
    echo [Build] cargo build --release %TARGET_FLAG% %OFFLINE_FLAG%
    "%CARGO_BIN%" build --release %TARGET_FLAG% %OFFLINE_FLAG%
) else (
    echo [Build] cargo build %TARGET_FLAG% %OFFLINE_FLAG%
    "%CARGO_BIN%" build %TARGET_FLAG% %OFFLINE_FLAG%
)
exit /b %ERRORLEVEL%

:do_build_packages
call :print_linker_info
set "PKG_FLAGS=%~1"
if /i "%PROFILE%"=="release" (
    echo [Build] cargo build --release %PKG_FLAGS% %OFFLINE_FLAG%
    "%CARGO_BIN%" build --release %PKG_FLAGS% %OFFLINE_FLAG%
) else (
    echo [Build] cargo build %PKG_FLAGS% %OFFLINE_FLAG%
    "%CARGO_BIN%" build %PKG_FLAGS% %OFFLINE_FLAG%
)
exit /b %ERRORLEVEL%

:usage
echo Usage: splax.bat [command] [options]
echo.
echo Commands:
echo   (no args)                   Open interactive build ^& launch menu
echo   studio [scene.ron] [opts]   Launch splax-studio.exe (auto-builds if missing)
echo   player [scene.ron] [opts]   Launch splax-player.exe (default: scenes\living_world.ron)
echo   cli ^<args...^>               Run splax.exe with workspace root as CWD
echo   build [release^|debug] [all^|pkg...]  Build desktop apps (default), all workspace crates, or specific crate(s)
echo   test [args...]              Run workspace tests (default: -- --test-threads=1)
echo   shortcut [proj_dir] [opts]  Create Desktop shortcut for SplaX Studio (Release by default)
echo   help                        Show this help message
echo.
echo Options for studio / player / shortcut:
echo   --build                     Force rebuild before launching or creating shortcut
echo   --debug                     Use debug profile instead of release
echo   --no-splash                 Skip startup splash screen (studio / shortcut)
echo   --name ^<label^>              Custom Desktop shortcut filename (shortcut only)
echo   --online                    Allow cargo network access (default is --offline)
echo.
echo Examples:
echo   splax.bat studio
echo   splax.bat studio scenes\living_world.ron --build
echo   splax.bat player scenes\living_world.ron
echo   splax.bat cli pcg biomes
echo   splax.bat shortcut
echo   splax.bat shortcut D:\MyGame --name "MyGame Studio"
echo   splax.bat build release
echo   splax.bat build release splax-studio
echo   splax.bat build release all
exit /b 0
