<#
.SYNOPSIS
    Clones (if absent) and offline-bakes Amazon Lumberyard Bistro (zeux/niagara_bistro, CC-BY 4.0)
    into a lossless gzip SPXG .bin 3DGS bundle under assets/bistro/baked/bistro_full.bin.
#>
param(
    [string]$SourceDir = "assets/bistro/raw/niagara_bistro",
    [string]$OutFile = "assets/bistro/baked/bistro_full.bin",
    [int]$MaxSplats = 4800000,
    [int]$MaxTexDim = 1024,
    [string]$SplaxExe = "target/release/splax.exe"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Push-Location $RepoRoot

try {
    if (-not (Test-Path $SplaxExe)) {
        Write-Host "[bake_bistro] Building release splax CLI..." -ForegroundColor Cyan
        cargo build --release -p splax
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to build release splax CLI"
        }
    }

    if (-not (Test-Path (Join-Path $SourceDir "bistro.gltf"))) {
        New-Item -ItemType Directory -Force -Path (Split-Path $SourceDir -Parent) | Out-Null
        Write-Host "[bake_bistro] Cloning zeux/niagara_bistro into $SourceDir..." -ForegroundColor Cyan
        git clone --depth 1 https://github.com/zeux/niagara_bistro.git $SourceDir
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to clone zeux/niagara_bistro"
        }
    }

    $inGltf = Join-Path $SourceDir "bistro.gltf"
    New-Item -ItemType Directory -Force -Path (Split-Path $OutFile -Parent) | Out-Null

    Write-Host ("[bake_bistro] Baking Lumberyard Bistro ({0:N0} max splats, MaxTexDim={1}) -> {2}" -f $MaxSplats, $MaxTexDim, $OutFile) -ForegroundColor Green
    $jsonOut = & $SplaxExe asset convert $inGltf `
        --out $OutFile `
        --format bin `
        --max-splats $MaxSplats `
        --adaptive-detail 1.6 `
        --max-tex-dim $MaxTexDim
    if ($LASTEXITCODE -ne 0) {
        throw "splax asset convert failed for Bistro"
    }

    $stats = $jsonOut | ConvertFrom-Json
    Write-Host "`n=== Amazon Lumberyard Bistro Bake Summary ===" -ForegroundColor Cyan
    [PSCustomObject]@{
        Asset = "Bistro Full (Exterior + Interior)"
        Splats = $stats.splat_count
        FileMB = [math]::Round($stats.file_bytes / 1MB, 2)
        Ratio = [math]::Round($stats.compression_ratio, 2)
        BoundsMin = ($stats.bounds_min | ForEach-Object { [math]::Round($_, 2) }) -join ","
        BoundsMax = ($stats.bounds_max | ForEach-Object { [math]::Round($_, 2) }) -join ","
    } | Format-Table -AutoSize
}
finally {
    Pop-Location
}
