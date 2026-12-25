<#
.SYNOPSIS
    Disk-space preflight and long-running monitor for ISL Avatar storage work.

.DESCRIPTION
    Preflight checks C:, D:, the Docker data VHDX and (when Docker is running)
    the BuildKit cache. Monitor samples the same values and can create a STOP
    flag that SignBake honours between clips.

    Thresholds are deliberately conservative:
      C: warn < 30 GB, stop new tasks < 15 GB
      D: warn < 60 GB, minimum free < 50 GB

    The script never deletes images, containers, volumes, databases, models,
    virtualenvs, or baked clips. It only writes logs/alerts and an optional
    STOP flag.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\storage_guard.ps1

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\storage_guard.ps1 `
      -Mode monitor -DurationMinutes 240 -WriteStopFlag
#>
[CmdletBinding()]
param(
    [ValidateSet('preflight', 'monitor')]
    [string]$Mode = 'preflight',

    [int]$DurationMinutes = 0,
    [int]$IntervalSeconds = 30,

    [double]$WarnCFreeGB = 30,
    [double]$StopCFreeGB = 15,
    [double]$WarnDFreeGB = 60,
    [double]$MinDFreeGB = 50,

    [string]$LogDir,
    [switch]$WriteStopFlag,
    [switch]$ClearStopFlag,
    [int]$HardStopProcessId = 0
)

$ErrorActionPreference = 'Stop'

$ProjectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
if (-not $LogDir) { $LogDir = Join-Path $ProjectRoot '.storage-logs' }
$LogDir = [System.IO.Path]::GetFullPath($LogDir)
if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir -Force | Out-Null }

$StopFlagPath = Join-Path $LogDir 'STOP'
$Stamp = Get-Date -Format 'yyyyMMdd'
$CsvPath = Join-Path $LogDir ("storage-guard-{0}.csv" -f $Stamp)

function Get-FreeGB {
    param([string]$Path)
    try {
        $root = [System.IO.Path]::GetPathRoot([System.IO.Path]::GetFullPath($Path))
        if (-not $root) { return $null }
        $drive = New-Object System.IO.DriveInfo($root)
        if (-not $drive.IsReady) { return $null }
        return [math]::Round($drive.AvailableFreeSpace / 1GB, 2)
    }
    catch {
        return $null
    }
}

function Get-DockerVhdx {
    $candidates = @(
        (Join-Path $ProjectRoot '..\Docker\DockerDesktopWSL\disk\docker_data.vhdx'),
        (Join-Path $env:LOCALAPPDATA 'Docker\wsl\disk\docker_data.vhdx'),
        'D:\Docker\DockerDesktopWSL\disk\docker_data.vhdx'
    )
    foreach ($candidate in $candidates) {
        try {
            $full = [System.IO.Path]::GetFullPath($candidate)
            if (Test-Path $full) {
                $item = Get-Item $full
                return [pscustomobject]@{
                    Path = $full
                    GB   = [math]::Round($item.Length / 1GB, 2)
                }
            }
        }
        catch { }
    }
    return $null
}

function Convert-SizeToGB {
    param([string]$Size)
    if ([string]::IsNullOrWhiteSpace($Size)) { return $null }
    $m = [regex]::Match($Size.Trim(), '^([0-9]+(?:\.[0-9]+)?)\s*([KMGTP]?B)$', 'IgnoreCase')
    if (-not $m.Success) { return $null }
    $value = [double]$m.Groups[1].Value
    switch ($m.Groups[2].Value.ToUpperInvariant()) {
        'B'  { return [math]::Round($value / 1GB, 3) }
        'KB' { return [math]::Round($value / 1MB, 3) }
        'MB' { return [math]::Round($value / 1KB, 3) }
        'GB' { return [math]::Round($value, 3) }
        'TB' { return [math]::Round($value * 1024, 3) }
        'PB' { return [math]::Round($value * 1024 * 1024, 3) }
    }
    return $null
}

function Get-DockerCacheGB {
    try {
        $raw = & docker system df --format '{{json .}}' 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $raw) { return $null }
        $total = 0.0
        $found = $false
        foreach ($line in @($raw)) {
            if ([string]::IsNullOrWhiteSpace($line)) { continue }
            try { $row = $line | ConvertFrom-Json } catch { continue }
            if ($row.Type -eq 'Build Cache') {
                $gb = Convert-SizeToGB ([string]$row.Size)
                if ($null -ne $gb) { $total += $gb; $found = $true }
            }
        }
        if (-not $found) { return $null }
        return [math]::Round($total, 2)
    }
    catch {
        return $null
    }
}

function Get-StorageSnapshot {
    $freeC = Get-FreeGB 'C:\'
    $freeD = Get-FreeGB 'D:\'
    $vhdx = Get-DockerVhdx
    $cache = $null
    if ($Mode -eq 'preflight') { $cache = Get-DockerCacheGB }

    $status = 'OK'
    if ($null -eq $freeC -or $null -eq $freeD -or $freeD -lt $MinDFreeGB -or $freeC -lt $StopCFreeGB) {
        $status = 'BLOCKED'
    }
    elseif ($freeC -lt $WarnCFreeGB -or $freeD -lt $WarnDFreeGB) {
        $status = 'WARN'
    }

    $vhdxPath = ''
    $vhdxGB = $null
    if ($vhdx) {
        $vhdxPath = $vhdx.Path
        $vhdxGB = $vhdx.GB
    }

    return [pscustomobject]@{
        Timestamp = (Get-Date).ToString('o')
        FreeCGB   = $freeC
        FreeDGB   = $freeD
        VhdxPath  = $vhdxPath
        VhdxGB    = $vhdxGB
        CacheGB   = $cache
        Status    = $status
    }
}

function Write-SnapshotCsv {
    param($Snapshot)
    if (-not (Test-Path $CsvPath)) {
        'timestamp,free_c_gb,free_d_gb,vhdx_gb,build_cache_gb,status' | Set-Content $CsvPath -Encoding utf8
    }
    $line = '{0},{1},{2},{3},{4},{5}' -f $Snapshot.Timestamp,
        $Snapshot.FreeCGB, $Snapshot.FreeDGB, $Snapshot.VhdxGB, $Snapshot.CacheGB, $Snapshot.Status
    Add-Content -Path $CsvPath -Value $line -Encoding utf8
}

function Write-Alert {
    param($Snapshot, [string]$Reason)
    $path = Join-Path $LogDir ("alert-{0}.txt" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
    @(
        "Storage alert: $Reason"
        "Timestamp: $($Snapshot.Timestamp)"
        "C: free: $($Snapshot.FreeCGB) GB (warn < $WarnCFreeGB, stop < $StopCFreeGB)"
        "D: free: $($Snapshot.FreeDGB) GB (warn < $WarnDFreeGB, minimum $MinDFreeGB)"
        "Docker VHDX: $($Snapshot.VhdxPath) $($Snapshot.VhdxGB) GB"
        "Build cache: $($Snapshot.CacheGB) GB"
    ) | Set-Content $path -Encoding utf8
    return $path
}

function Show-Snapshot {
    param($Snapshot)
    Write-Host ("Storage {0}  {1}" -f $Mode, $Snapshot.Timestamp)
    Write-Host ("  C: free {0} GB  (warn < {1}, stop < {2})" -f $Snapshot.FreeCGB, $WarnCFreeGB, $StopCFreeGB)
    Write-Host ("  D: free {0} GB  (warn < {1}, minimum {2})" -f $Snapshot.FreeDGB, $WarnDFreeGB, $MinDFreeGB)
    if ($Snapshot.VhdxPath) {
        Write-Host ("  Docker VHDX {0} GB  {1}" -f $Snapshot.VhdxGB, $Snapshot.VhdxPath)
    }
    else {
        Write-Host '  Docker VHDX not found (Docker may not be installed yet)'
    }
    if ($null -ne $Snapshot.CacheGB) {
        Write-Host ("  Build cache {0} GB" -f $Snapshot.CacheGB)
    }
    Write-Host ("  Status: {0}" -f $Snapshot.Status)
}

if ($ClearStopFlag -and (Test-Path $StopFlagPath)) {
    Remove-Item $StopFlagPath -Force
    Write-Host "Cleared stop flag: $StopFlagPath"
}

if ($Mode -eq 'preflight') {
    $snapshot = Get-StorageSnapshot
    Write-SnapshotCsv $snapshot
    Show-Snapshot $snapshot

    if ($snapshot.Status -eq 'BLOCKED') {
        $alert = Write-Alert $snapshot 'preflight blocked new work'
        Write-Host "Blocked. Alert: $alert"
        if ($WriteStopFlag) { "blocked $($snapshot.Timestamp)" | Set-Content $StopFlagPath -Encoding utf8 }
        exit 2
    }
    if ($snapshot.Status -eq 'WARN') {
        $alert = Write-Alert $snapshot 'preflight warning'
        Write-Host "Warning. Alert: $alert"
        exit 1
    }
    exit 0
}

# Monitor mode ---------------------------------------------------------------
$deadline = $null
if ($DurationMinutes -gt 0) { $deadline = (Get-Date).AddMinutes($DurationMinutes) }
$lastStatus = ''
$lastAlertAt = [datetime]::MinValue

while ($true) {
    $snapshot = Get-StorageSnapshot
    Write-SnapshotCsv $snapshot

    if ($snapshot.Status -ne $lastStatus) {
        Show-Snapshot $snapshot
        $lastStatus = $snapshot.Status
    }

    if ($snapshot.Status -eq 'BLOCKED') {
        $alert = Write-Alert $snapshot 'monitor hard floor reached'
        Write-Host "BLOCKED. Alert: $alert"
        if ($WriteStopFlag) { "blocked $($snapshot.Timestamp)" | Set-Content $StopFlagPath -Encoding utf8 }
        if ($HardStopProcessId -gt 0) {
            try {
                Stop-Process -Id $HardStopProcessId -Force -ErrorAction Stop
                Write-Host "Stopped process $HardStopProcessId at the hard floor."
            }
            catch {
                Write-Host "Could not stop process $($HardStopProcessId): $($_.Exception.Message)"
            }
        }
        exit 2
    }

    if ($snapshot.Status -eq 'WARN') {
        if (((Get-Date) - $lastAlertAt).TotalMinutes -ge 30) {
            $alert = Write-Alert $snapshot 'monitor warning'
            Write-Host "Warning. Alert: $alert"
            $lastAlertAt = Get-Date
        }
    }

    if ($null -ne $deadline -and (Get-Date) -ge $deadline) {
        if ($snapshot.Status -eq 'WARN') { exit 1 }
        exit 0
    }

    Start-Sleep -Seconds ([math]::Max(5, $IntervalSeconds))
}
