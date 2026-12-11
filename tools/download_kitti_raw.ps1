[CmdletBinding()]
param(
    [string]$Destination = "D:\CAMSF_Data",
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$date = "2011_09_26"
$drives = @(
    "0001",
    "0002",
    "0005",
    "0009",
    "0011",
    "0015",
    "0018",
    "0020",
    "0022"
)

$destinationRoot = [System.IO.Path]::GetFullPath($Destination)
$dateRoot = Join-Path $destinationRoot $date
$downloadRoot = Join-Path $destinationRoot "_downloads"

New-Item -ItemType Directory -Force -Path $dateRoot, $downloadRoot | Out-Null

function Download-AndExtract([string]$Url, [string]$ArchiveName) {
    $archivePath = Join-Path $downloadRoot $ArchiveName
    $extractPath = Join-Path $downloadRoot ([System.IO.Path]::GetFileNameWithoutExtension($ArchiveName))

    if ($Force -or -not (Test-Path -LiteralPath $archivePath)) {
        Write-Host "Downloading $ArchiveName ..."
        & curl.exe -L --fail --retry 3 --retry-delay 5 -o $archivePath $Url
        if ($LASTEXITCODE -ne 0) {
            throw "Download failed: $Url"
        }
    } else {
        Write-Host "Using existing archive $ArchiveName"
    }

    if ($Force -and (Test-Path -LiteralPath $extractPath)) {
        Remove-Item -LiteralPath $extractPath -Recurse -Force
    }

    if (-not (Test-Path -LiteralPath $extractPath)) {
        Write-Host "Extracting $ArchiveName ..."
        Expand-Archive -LiteralPath $archivePath -DestinationPath $extractPath
    }

    Remove-Item -LiteralPath $archivePath -Force
    return $extractPath
}

$calibrationUrl = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/${date}_calib.zip"
$calibrationExtract = Download-AndExtract $calibrationUrl "${date}_calib.zip"

Get-ChildItem -LiteralPath $calibrationExtract -Recurse -File |
    Where-Object { $_.Name -like "calib_*.txt" } |
    ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $dateRoot $_.Name) -Force
    }
Remove-Item -LiteralPath $calibrationExtract -Recurse -Force

foreach ($drive in $drives) {
    $driveName = "${date}_drive_${drive}_sync"
    $url = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/${date}_drive_${drive}/${driveName}.zip"
    $extractPath = Download-AndExtract $url "${driveName}.zip"
    $expectedDrivePath = Join-Path $dateRoot $driveName

    if (-not (Test-Path -LiteralPath $expectedDrivePath)) {
        $extractedDrive = Get-ChildItem -LiteralPath $extractPath -Directory -Recurse |
            Where-Object { $_.Name -eq $driveName } |
            Select-Object -First 1
        if ($null -eq $extractedDrive) {
            throw "Could not find extracted drive folder '$driveName'."
        }
        Move-Item -LiteralPath $extractedDrive.FullName -Destination $expectedDrivePath
    }
    Remove-Item -LiteralPath $extractPath -Recurse -Force
}

if (Test-Path -LiteralPath $downloadRoot) {
    Remove-Item -LiteralPath $downloadRoot -Recurse -Force
}

Write-Host ""
Write-Host "KITTI Raw download complete: $dateRoot"
Write-Host "Use this dataset root when running the pipeline: $destinationRoot"
