<#
.SYNOPSIS
    Generates (if missing) and offline-bakes the canonical Cornell Box glTF 2.0 layers into
    lossless gzip SPXG .bin 3DGS bundles under assets/cornell_box/baked/.
#>
param(
    [string]$SourceDir = "assets/cornell_box/raw",
    [string]$OutDir = "assets/cornell_box/baked",
    [string]$SplaxExe = "target/release/splax.exe"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Push-Location $RepoRoot

try {
    if (-not (Test-Path $SplaxExe)) {
        Write-Host "[bake_cornell_box] Building release splax CLI..." -ForegroundColor Cyan
        cargo build --release -p splax
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to build release splax CLI"
        }
    }

    if (-not (Test-Path (Join-Path $SourceDir "cornell_box_room.gltf"))) {
        Write-Host "[bake_cornell_box] Generating canonical Cornell Box glTF 2.0 assets..." -ForegroundColor Cyan
        python tools/generate_cornell_box_gltf.py
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to generate Cornell Box glTF assets"
        }
    }

    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

    $packs = @(
        @{ Name = "Room"; Input = "cornell_box_room.gltf"; OutFile = "cornell_box_room.bin"; MaxSplats = 320000; Detail = "1.0" },
        @{ Name = "Blocks"; Input = "cornell_box_blocks.gltf"; OutFile = "cornell_box_blocks.bin"; MaxSplats = 120000; Detail = "1.0" },
        @{ Name = "Spheres"; Input = "cornell_box_spheres.gltf"; OutFile = "cornell_box_spheres.bin"; MaxSplats = 100000; Detail = "1.4" }
    )

    $summary = @()
    $totalSplats = 0
    $totalBytes = 0

    foreach ($p in $packs) {
        $inPath = Join-Path $SourceDir $p.Input
        $outPath = Join-Path $OutDir $p.OutFile
        Write-Host ("[bake_cornell_box] Baking {0} ({1} max splats) -> {2}" -f $p.Name, $p.MaxSplats, $outPath) -ForegroundColor Green
        $jsonOut = & $SplaxExe asset convert $inPath `
            --out $outPath `
            --format bin `
            --max-splats $p.MaxSplats `
            --adaptive-detail $p.Detail
        if ($LASTEXITCODE -ne 0) {
            throw "splax asset convert failed for $($p.Name)"
        }
        $stats = $jsonOut | ConvertFrom-Json
        $totalSplats += [int]$stats.splat_count
        $totalBytes += [int64]$stats.file_bytes
        $summary += [PSCustomObject]@{
            Layer = $p.Name
            Splats = $stats.splat_count
            FileKB = [math]::Round($stats.file_bytes / 1KB, 1)
            Ratio = [math]::Round($stats.compression_ratio, 2)
        }
    }

    Write-Host "`n=== Cornell Box Bake Summary ===" -ForegroundColor Cyan
    $summary | Format-Table -AutoSize
    Write-Host ("Total Splats: {0:N0} ({1:N2} MB SPXG gzip)" -f $totalSplats, ($totalBytes / 1MB)) -ForegroundColor Yellow
}
finally {
    Pop-Location
}
