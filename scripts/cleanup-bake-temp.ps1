<#
.SYNOPSIS
    Remove abandoned bake/mediapipe workspaces from the project temp root.

.DESCRIPTION
    Scans %ISL_TEMP_DIR% (default: <project>\.bake-temp) and removes child
    directories whose heartbeat marker (.active) is older than MaxAgeHours.
    An active run refreshes .active every five minutes, so a live bake is never
    removed. The script never touches backend\animations or final outputs.

    Use -WhatIf to preview without deleting anything.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\cleanup-bake-temp.ps1 -WhatIf

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\cleanup-bake-temp.ps1
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [int]$MaxAgeHours = 24,
    [string]$TempDir,
    [string]$LogDir
)

$ErrorActionPreference = 'Stop'

$ProjectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
if (-not $TempDir) {
    if ($env:ISL_TEMP_DIR) { $TempDir = $env:ISL_TEMP_DIR }
    else { $TempDir = Join-Path $ProjectRoot '.bake-temp' }
}
if (-not $LogDir) { $LogDir = Join-Path $ProjectRoot '.storage-logs' }

$TempDir = [System.IO.Path]::GetFullPath($TempDir)
$LogDir = [System.IO.Path]::GetFullPath($LogDir)

# Safety guard: this script deletes child directories recursively. Refuse a
# drive root, the project root, or any project path other than .bake-temp, so a
# mistyped -TempDir can never touch backend\animations or source.
$projectBakeTemp = [System.IO.Path]::GetFullPath((Join-Path $ProjectRoot '.bake-temp'))
$tempDriveRoot = [System.IO.Path]::GetPathRoot($TempDir)
if ($TempDir -eq $tempDriveRoot) {
    throw "Refusing to clean a drive root: $TempDir"
}
if ($TempDir.Equals($ProjectRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to clean the project root: $TempDir"
}
$projectPrefix = $ProjectRoot.TrimEnd('\') + '\'
$bakeTempPrefix = $projectBakeTemp.TrimEnd('\') + '\'
if ($TempDir.StartsWith($projectPrefix, [System.StringComparison]::OrdinalIgnoreCase) -and
    -not $TempDir.Equals($projectBakeTemp, [System.StringComparison]::OrdinalIgnoreCase) -and
    -not $TempDir.StartsWith($bakeTempPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to clean a project path other than .bake-temp: $TempDir"
}

if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir -Force | Out-Null }

$logPath = Join-Path $LogDir ("bake-temp-cleanup-{0}.log" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
$cutoff = (Get-Date).AddHours(-[math]::Max(1, $MaxAgeHours))
$removed = New-Object System.Collections.Generic.List[object]
$kept = 0
$failed = 0
$totalBytes = 0.0

function Write-CleanupLog {
    param([string]$Line)
    # Use .NET directly so -WhatIf only suppresses deletions, not audit logging.
    [System.IO.File]::AppendAllText($logPath, $Line + [Environment]::NewLine)
    if ($WhatIfPreference) { Write-Host $Line }
}

Write-CleanupLog "Bake temp cleanup $(Get-Date -Format o)"
Write-CleanupLog "Root: $TempDir"
Write-CleanupLog "Remove children older than: $($cutoff.ToString('o'))"
if ($WhatIfPreference) { Write-CleanupLog 'Mode: -WhatIf (no deletion)' }

if (-not (Test-Path $TempDir)) {
    Write-CleanupLog 'Temp root does not exist; nothing to do.'
    Write-Host "Nothing to do: $TempDir does not exist."
    exit 0
}

foreach ($dir in Get-ChildItem -Path $TempDir -Directory -Force) {
    $marker = Join-Path $dir.FullName '.active'
    $reference = $dir.LastWriteTime
    if (Test-Path $marker) { $reference = (Get-Item $marker).LastWriteTime }

    if ($reference -gt $cutoff) {
        $kept++
        Write-CleanupLog "KEEP   $($dir.FullName)  (heartbeat $($reference.ToString('o')))"
        continue
    }

    $size = 0.0
    try {
        $sum = Get-ChildItem -Path $dir.FullName -Recurse -Force -File -ErrorAction SilentlyContinue |
            Measure-Object -Property Length -Sum
        if ($sum.Sum) { $size = [double]$sum.Sum }
    }
    catch { }

    if ($PSCmdlet.ShouldProcess($dir.FullName, 'Remove stale bake workspace')) {
        try {
            Remove-Item -Path $dir.FullName -Recurse -Force -ErrorAction Stop
            $totalBytes += $size
            $removed.Add([pscustomobject]@{ Path = $dir.FullName; MB = [math]::Round($size / 1MB, 2) })
            Write-CleanupLog ("REMOVE {0}  {1} MB" -f $dir.FullName, [math]::Round($size / 1MB, 2))
        }
        catch {
            $failed++
            Write-CleanupLog "FAIL   $($dir.FullName)  $($_.Exception.Message)"
        }
    }
    else {
        Write-CleanupLog ("WOULD  {0}  {1} MB" -f $dir.FullName, [math]::Round($size / 1MB, 2))
    }
}

$removedMB = [math]::Round($totalBytes / 1MB, 2)
Write-CleanupLog "Done. removed=$($removed.Count) kept=$kept failed=$failed reclaimed=$removedMB MB"
Write-Host "Bake temp cleanup: removed=$($removed.Count) kept=$kept failed=$failed reclaimed=$removedMB MB"
Write-Host "Log: $logPath"
if ($failed -gt 0) { exit 1 }
exit 0
