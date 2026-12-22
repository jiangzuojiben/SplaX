<#
.SYNOPSIS
    Bake the 5 Intel New Sponza (2022) glTF packs directly to the showcase's
    SPXG v2 bundles with a combined 2.59M leaf splat budget.

.PARAMETER SourceDir
    Directory containing the extracted Intel New Sponza glTF packages (default: assets/sponza/raw).

.PARAMETER OutDir
    Destination directory for the 5 baked .spxg2 bundles (default: assets/sponza/baked).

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
            OutFile = "sponza_main.spxg2"
            MaxSplats = 1660000
            AdaptiveDetail = "1.3"
            DetailArgs = @("--coverage-floor", "0.76", "--blend-cutoff", "0.4", "--material-weight", "26=0.4", "--material-weight", "2=0.7")
            Patterns = @("*NewSponza_Main*.gltf", "*NewSponza_Main*.glb", "*Main*Sponza*.gltf", "*Sponza_Main*.gltf")
        },
        @{
            Name = "Curtains (Pkg A)"
            OutFile = "sponza_curtains.spxg2"
            MaxSplats = 380000
            AdaptiveDetail = "1.0"
            DetailArgs = @("--coverage-floor", "0.96", "--no-double-sided", "--no-anisotropic")
            Patterns = @("*Curtains*.gltf", "*Curtains*.glb", "*pkg_a*.gltf")
        },
        @{
            Name = "Ivy (Pkg B)"
            OutFile = "sponza_ivy.spxg2"
            MaxSplats = 210000
            AdaptiveDetail = "0.8"
            DetailArgs = @("--coverage-floor", "0.98", "--no-double-sided", "--no-anisotropic")
            Patterns = @("*Ivy*.gltf", "*Ivy*.glb", "*pkg_b*.gltf")
        },
        @{
            Name = "Trees (Pkg C)"
            OutFile = "sponza_trees.spxg2"
            MaxSplats = 230000
            AdaptiveDetail = "0.6"
            DetailArgs = @("--coverage-floor", "0.83", "--no-double-sided", "--no-anisotropic", "--blend-cutoff", "0.37", "--material-weight", "1=2")
            Patterns = @("*Trees*.gltf", "*Cypress*.gltf", "*Trees*.glb", "*pkg_c*.gltf")
        },
        @{
            Name = "Candles (Pkg D)"
            OutFile = "sponza_candles.spxg2"
            MaxSplats = 110000
            DetailArgs = @("--coverage-floor", "0.7", "--no-double-sided", "--material-weight", "2=1.2")
            AdaptiveDetail = "1.6"
            Patterns = @("*NewSponza_4_Combined*.gltf", "*Candles*.gltf", "*Candles*.glb", "*pkg_d*.gltf")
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
        # Keep the cypress sample's albedo and normal instead of projecting
        # the leaf atlas beyond the alpha silhouette. Candles are untextured.
        $textureArgs = @()
        if ($p.OutFile -notin @("sponza_candles.spxg2", "sponza_trees.spxg2")) {
            $textureArgs = @("--bake-gstex", "--gstex-dim", "512")
        }
        # For Intel New Sponza 2022 main, 26 = roof tiles and 2 = metal door.
        # In the cypress pack, 1 = LeafSpring. The low-alpha dirt overlay is
        # excluded by the main pack's cutout threshold on the opaque renderer.
        if ($p.DetailArgs) { $textureArgs += $p.DetailArgs }
        Write-Host ("[bake_sponza] Baking {0} ({1} max splats) -> {2}" -f $p.Name, $p.MaxSplats, $outPath) -ForegroundColor Green
        $jsonOut = & $SplaxExe asset convert $p.InputPath `
            --out $outPath `
            --max-splats $p.MaxSplats `
            --adaptive-detail $p.AdaptiveDetail `
            --max-tex-dim $MaxTexDim --oct12-normals @textureArgs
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
    Write-Host ("Leaf splats: {0:N0} / 2,590,000 budget ({1:N2} MiB SPXG v2)" -f $totalSplats, ($totalBytes / 1MB)) -ForegroundColor Yellow
}
finally {
    Pop-Location
}
