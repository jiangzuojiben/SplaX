<#
.SYNOPSIS
    Set up and optionally build SplaX Android (arm64-v8a / x86_64) Export Templates on Windows.

.DESCRIPTION
    1. Installs Rust Android targets (`aarch64-linux-android`, `x86_64-linux-android`).
    2. Installs `cargo-ndk` if missing.
    3. Auto-detects Android SDK / NDK from environment variables or `%LOCALAPPDATA%\Android\Sdk`.
    4. Optionally compiles `splax-player-mobile` `.so` libraries + stages `dist/templates/android-arm64-v8a`.
    5. Optionally exports a sample Android Gradle project and runs `gradle assembleDebug`.

.EXAMPLE
    .\tools\setup_android_windows.ps1
.EXAMPLE
    .\tools\setup_android_windows.ps1 -BuildTemplate -Abis "arm64-v8a"
.EXAMPLE
    .\tools\setup_android_windows.ps1 -BuildTemplate -BuildApk -Abis "arm64-v8a,x86_64"
#>
param(
    [string]$Abis = "arm64-v8a",
    [string]$Profile = "release",
    [string]$TemplatesOut = "dist/templates",
    [string]$ProjectDir = "",
    [switch]$InstallTools,
    [switch]$BuildTemplate,
    [switch]$BuildApk
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

Write-Host "=== SplaX Windows Android NDK Setup & Build Helper ===" -ForegroundColor Cyan

# 1. Verify rustup & cargo
if (-not (Get-Command rustup -ErrorAction SilentlyContinue)) {
    throw "rustup not found in PATH. Install Rust via https://rustup.rs first."
}
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    throw "cargo not found in PATH."
}

# 2. Check / install Rust Android targets
$abiToTarget = @{
    "arm64-v8a"   = "aarch64-linux-android"
    "x86_64"      = "x86_64-linux-android"
    "armeabi-v7a" = "armv7-linux-androideabi"
    "x86"         = "i686-linux-android"
}
$requestedAbis = $Abis.Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" }
$installedTargets = rustup target list --installed

foreach ($abi in $requestedAbis) {
    $triple = $abiToTarget[$abi]
    if (-not $triple) {
        throw "Unsupported Android ABI '$abi'. Expected one of: arm64-v8a, x86_64, armeabi-v7a, x86."
    }
    if ($installedTargets -contains $triple) {
        Write-Host "[OK] Rust target installed: $triple" -ForegroundColor Green
    } else {
        Write-Host "[Install] rustup target add $triple" -ForegroundColor Yellow
        rustup target add $triple
    }
}

# 3. Check / install cargo-ndk
if (Get-Command cargo-ndk -ErrorAction SilentlyContinue) {
    Write-Host "[OK] cargo-ndk found: $((Get-Command cargo-ndk).Source)" -ForegroundColor Green
} elseif ($InstallTools -or $BuildTemplate) {
    Write-Host "[Install] cargo install cargo-ndk --locked" -ForegroundColor Yellow
    cargo install cargo-ndk --locked
} else {
    Write-Host "[Missing] cargo-ndk not found. Re-run with -InstallTools or run: cargo install cargo-ndk --locked" -ForegroundColor Yellow
}

# 4. Detect Android SDK & NDK
$sdkCandidates = @(
    $env:ANDROID_HOME,
    $env:ANDROID_SDK_ROOT,
    (Join-Path $env:LOCALAPPDATA "Android\Sdk")
) | Where-Object { $_ -and (Test-Path $_) }

$androidSdk = $sdkCandidates | Select-Object -First 1
if ($androidSdk) {
    $env:ANDROID_HOME = $androidSdk
    Write-Host "[OK] ANDROID_HOME = $androidSdk" -ForegroundColor Green
} else {
    Write-Host "[Missing] Android SDK not found." -ForegroundColor Yellow
    Write-Host "          Install Android Studio (or Android Command-line Tools) and install NDK r26+ + Platform 35." -ForegroundColor Gray
    Write-Host "          Expected default path: $env:LOCALAPPDATA\Android\Sdk" -ForegroundColor Gray
}

$ndkCandidates = @(
    $env:ANDROID_NDK_HOME,
    $env:NDK_HOME,
    $env:ANDROID_NDK_ROOT
) | Where-Object { $_ -and (Test-Path $_) }

$androidNdk = $ndkCandidates | Select-Object -First 1
if (-not $androidNdk -and $androidSdk) {
    $ndkParent = Join-Path $androidSdk "ndk"
    if (Test-Path $ndkParent) {
        $androidNdk = Get-ChildItem -Directory $ndkParent | Sort-Object Name -Descending | Select-Object -First 1 -ExpandProperty FullName
    }
}

if ($androidNdk) {
    $env:ANDROID_NDK_HOME = $androidNdk
    Write-Host "[OK] ANDROID_NDK_HOME = $androidNdk" -ForegroundColor Green
} else {
    Write-Host "[Missing] Android NDK not found. Install NDK (side-by-side, r26+) via Android Studio SDK Manager or sdkmanager:" -ForegroundColor Yellow
    Write-Host '          sdkmanager "ndk;26.3.11579264" "platforms;android-35" "build-tools;35.0.0"' -ForegroundColor Gray
}

# 5. Check JDK 17+ & Gradle
$javaCmd = Get-Command java -ErrorAction SilentlyContinue
if ($javaCmd) {
    Write-Host "[OK] java found: $($javaCmd.Source)" -ForegroundColor Green
} else {
    Write-Host "[Info] java (JDK 17+) not in PATH. Required only when assembling APKs locally with Gradle." -ForegroundColor Yellow
}

$gradleCmd = Get-Command gradle -ErrorAction SilentlyContinue
if ($gradleCmd) {
    Write-Host "[OK] gradle found: $($gradleCmd.Source)" -ForegroundColor Green
} else {
    Write-Host "[Info] gradle not in PATH. Install Gradle 8.7+ (e.g. 'winget install Gradle.Gradle') or open exported project in Android Studio." -ForegroundColor Yellow
}

# 6. Optional: Build Android Export Template
if ($BuildTemplate) {
    if (-not $androidNdk) {
        throw "Cannot build Android native library without ANDROID_NDK_HOME. Install Android NDK first."
    }
    Write-Host ""
    Write-Host "[Build] cargo run --release -p xtask -- build-template --target android-arm64 --profile $Profile --android-abis $Abis --out-dir $TemplatesOut" -ForegroundColor Cyan
    cargo run --release -p xtask -- build-template `
        --target android-arm64 `
        --profile $Profile `
        --android-abis $Abis `
        --out-dir $TemplatesOut
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# 7. Optional: Export project & assemble Debug APK
if ($BuildApk) {
    if (-not $gradleCmd) {
        throw "gradle not found in PATH; install Gradle 8.7+ or open exported project in Android Studio to build the APK."
    }
    $targetProj = $ProjectDir
    if (-not $targetProj) {
        $targetProj = Join-Path $RepoRoot "dist\android_smoke_project"
        if (-not (Test-Path (Join-Path $targetProj "splax.project.ron"))) {
            Write-Host "[Init] Creating starter project at $targetProj" -ForegroundColor Cyan
            cargo run --release -p splax -- init SplaXAndroidSmoke --dir $targetProj --template blank
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }
    }
    Write-Host ""
    Write-Host "[Export] splax --project $targetProj build --target android --templates-dir $TemplatesOut --out-dir dist/android" -ForegroundColor Cyan
    cargo run --release -p splax -- --project $targetProj build `
        --target android `
        --templates-dir $TemplatesOut `
        --out-dir dist/android
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Push-Location (Join-Path $RepoRoot "dist\android")
    try {
        Write-Host "[Gradle] gradle assembleDebug" -ForegroundColor Cyan
        gradle assembleDebug --no-daemon
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        $apk = Join-Path (Get-Location) "app\build\outputs\apk\debug\app-debug.apk"
        if (Test-Path $apk) {
            Write-Host "[OK] APK built successfully: $apk" -ForegroundColor Green
        }
    } finally {
        Pop-Location
    }
}

Write-Host ""
Write-Host "Done. To avoid installing Android NDK locally, you can also run the GitHub Actions 'Multi-Platform Build & Verify' workflow and download the prebuilt templates zip." -ForegroundColor Cyan
