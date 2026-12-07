<#
.SYNOPSIS
    Offline-bakes the 5 official Intel New Sponza (2022) glTF packs into lossless gzip SPXG .bin
    3DGS bundles within the 4.0M splat high-precision budget (up to ~11.18M on 1 GiB storage adapters).

.PARAMETER SourceDir
    Directory containing the extracted Intel New Sponza glTF packages (default: assets/sponza/raw).

.PARAMETER OutDir
    Destination directory for the 5 baked .bin bundles (default: assets/sponza/baked).

.PARAMETER MaxTexDim
    Maximum decoded texture resolution per axis during glTF sampling (default: 2048).

.PARAMETER SplaxExe
    Optional path to release splax.exe (auto-builds if absent).
#>
param(
    [string]$SourceDir = "assets/sponza/raw",
    [string]$OutDir = "assets/sponza/baked",
    [int]$MaxTexDim = 2048,
    [string]$SplaxExe = "target/release/splax.exe"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Push-Location $RepoRoot

try {
    if (-not (Test-Path $SplaxExe)) {
        Write-Host "[bake_sponza] Building release splax CLI..." -ForegroundColor Cyan
        cargo build --release -p splax
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to build release splax CLI"
        }
    }

    if (-not (Test-Path $SourceDir)) {
        throw "Source directory '$SourceDir' not found. Extract the 5 Intel New Sponza glTF packages there first."
    }

    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

    $allModels = Get-ChildItem -Path $SourceDir -Recurse -File |
        Where-Object { $_.Extension -in @(".gltf", ".glb") }

    function Find-Pack([string]$Label, [string[]]$Patterns) {
        foreach ($pat in $Patterns) {
            $hit = $allModels | Where-Object { $_.Name -like $pat -or $_.FullName -like $pat } | Select-Object -First 1
            if ($hit) { return $hit.FullName }
        }
        return $null
    }

    $packs = @(
        @{
            Name = "Main Sponza"
            OutFile = "sponza_main.bin"
            MaxSplats = 2400000
            AdaptiveDetail = "1.8"
            Patterns = @("*NewSponza_Main*.gltf", "*NewSponza_Main*.glb", "*Main*Sponza*.gltf", "*Sponza_Main*.gltf")
        },
        @{
            Name = "Curtains (Pkg A)"
            OutFile = "sponza_curtains.bin"
            MaxSplats = 500000
            AdaptiveDetail = "1.4"
            Patterns = @("*Curtains*.gltf", "*Curtains*.glb", "*pkg_a*.gltf")
        },
        @{
            Name = "Ivy (Pkg B)"
            OutFile = "sponza_ivy.bin"
            MaxSplats = 550000
            AdaptiveDetail = "1.6"
            Patterns = @("*Ivy*.gltf", "*Ivy*.glb", "*pkg_b*.gltf")
        },
        @{
            Name = "Trees (Pkg C)"
            OutFile = "sponza_trees.bin"
            MaxSplats = 300000
            AdaptiveDetail = "1.4"
            Patterns = @("*Trees*.gltf", "*Cypress*.gltf", "*Trees*.glb", "*pkg_c*.gltf")
        },
        @{
            Name = "Candles (Pkg D)"
            OutFile = "sponza_candles.bin"
            MaxSplats = 250000
            AdaptiveDetail = "1.6"
            Patterns = @("*Candles*.gltf", "*Candles*.glb", "*pkg_d*.gltf")
        }
    )

    $missing = @()
    foreach ($p in $packs) {
        $p.InputPath = Find-Pack $p.Name $p.Patterns
        if (-not $p.InputPath) {
            $missing += $p.Name
        }
    }
    if ($missing.Count -gt 0) {
        $foundList = ($allModels | ForEach-Object { $_.FullName }) -join "`n  "
        throw "Missing Sponza glTF packs: $($missing -join ', '). Discovered models:`n  $foundList"
    }

    $summary = @()
    $totalSplats = 0
    $totalBytes = 0

    foreach ($p in $packs) {
        $outPath = Join-Path $OutDir $p.OutFile
        Write-Host ("[bake_sponza] Baking {0} ({1} max splats) -> {2}" -f $p.Name, $p.MaxSplats, $outPath) -ForegroundColor Green
        $jsonOut = & $SplaxExe asset convert $p.InputPath `
            --out $outPath `
            --format bin `
            --max-splats $p.MaxSplats `
            --adaptive-detail $p.AdaptiveDetail `
            --max-tex-dim $MaxTexDim
        if ($LASTEXITCODE -ne 0) {
            throw "splax asset convert failed for $($p.Name)"
        }
        $stats = $jsonOut | ConvertFrom-Json
        $totalSplats += [int]$stats.splat_count
        $totalBytes += [int64]$stats.file_bytes
        $summary += [PSCustomObject]@{
            Pack = $p.Name
            Splats = $stats.splat_count
            FileMB = [math]::Round($stats.file_bytes / 1MB, 2)
            Ratio = [math]::Round($stats.compression_ratio, 2)
            Min = ($stats.bounds_min | ForEach-Object { [math]::Round($_, 2) }) -join ","
            Max = ($stats.bounds_max | ForEach-Object { [math]::Round($_, 2) }) -join ","
        }
    }

    Write-Host "`n=== Intel New Sponza Bake Summary ===" -ForegroundColor Cyan
    $summary | Format-Table -AutoSize
    Write-Host ("Total Splats: {0:N0} / 4,000,000 budget ({1:N2} MB SPXG gzip)" -f $totalSplats, ($totalBytes / 1MB)) -ForegroundColor Yellow
}
finally {
    Pop-Location
}
