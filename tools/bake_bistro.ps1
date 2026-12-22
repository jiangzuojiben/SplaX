<#
.SYNOPSIS
    Clones (if absent) and offline-bakes Amazon Lumberyard Bistro (zeux/niagara_bistro, CC-BY 4.0)
    directly into the showcase's SPXG v2 bundle at assets/bistro/baked/bistro_full.spxg2.
#>
param(
    [string]$SourceDir = "assets/bistro/raw/niagara_bistro",
    [string]$OutFile = "assets/bistro/baked/bistro_full.spxg2",
    [int]$MaxSplats = 2730000,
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
    # Match by source name so a re-export with reordered materials stays valid.
    # The fixed point budget prioritizes narrow wires, lamps, foliage and patio details.
    $weights = @{
        "LMBR_0000007_Fabric" = "4"
        "LMBR_0000006_Beams" = "3"
        "LMBR_0000082_Mesh" = "4"
        "LMBR_0000085_Mesh" = "4"
        "LMBR_0000094_Mesh" = "3"
        "LMBR_000009a_mesh" = "3"
        "LMBR_00000a5_leaf_a" = "2"
        "LMBR_00000aa_Leaves" = "1.7"
        "LMBR_00000b2_Paris_flowers" = "2"
        "LMBR_00000b3_Foliage" = "2"
        "LMBR_00000bc_mesh" = "3"
        "LMBR_00000c2_vespa" = "5"
        "LMBR_00000c7_wheel_rim" = "4"
        "LMBR_00000c6_tire" = "4"
        "LMBR_0000117_Mesh" = "3"
        "LMBR_0000172_Paris_Streetpivot" = "16"
        "LMBR_000017b_leaf" = "3"
        "LMBR_000017d_Paris_flowers" = "1.6"
        "LMBR_0000188_metal" = "8"
        "LMBR_000018a_chains" = "96"
        "LMBR_0000196_fixtures" = "72"
        "LMBR_000019c_Paris_StringLights_01_Yellow_Color" = "18"
        "LMBR_000019a_Paris_StringLights_01_Pink_Color" = "18"
        "LMBR_0000197_Paris_StringLights_01_Red_Color" = "18"
        "LMBR_0000199_Paris_StringLights_01_Green_Color" = "18"
        "LMBR_000019b_Paris_StringLights_01_Orange_Color" = "18"
        "LMBR_0000198_Paris_StringLights_01_Blue_Color" = "18"
    }
    $materials = (Get-Content -LiteralPath $inGltf -Raw -Encoding UTF8 | ConvertFrom-Json).materials
    $detailArgs = @("--coverage-floor", "0.65", "--no-double-sided")
    for ($i = 0; $i -lt $materials.Count; $i++) {
        $name = $materials[$i].name
        if ($name -and $weights.ContainsKey($name)) {
            $detailArgs += @("--material-weight", "$i=$($weights[$name])")
        }
    }
    $textureArgs = if ([IO.Path]::GetExtension($OutFile) -eq ".spxg2") {
        @("--bake-gstex", "--gstex-dim", "512", "--oct12-normals")
    }
    New-Item -ItemType Directory -Force -Path (Split-Path $OutFile -Parent) | Out-Null

    Write-Host ("[bake_bistro] Baking Lumberyard Bistro ({0:N0} max splats, MaxTexDim={1}) -> {2}" -f $MaxSplats, $MaxTexDim, $OutFile) -ForegroundColor Green
    $jsonOut = & $SplaxExe asset convert $inGltf `
        --out $OutFile `
        --max-splats $MaxSplats `
        --adaptive-detail 1.25 @detailArgs `
        --max-tex-dim $MaxTexDim @textureArgs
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
