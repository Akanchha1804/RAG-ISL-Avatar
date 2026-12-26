param([switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Url = 'http://127.0.0.1:8082'
$Project = 'isl-release-qa'
$Context = 'desktop-linux'
$Services = @('postgres','backend','frontend')

function Test-AppReady {
    try {
        $ready = Invoke-RestMethod -Uri "$Url/api/ready" -TimeoutSec 8 -ErrorAction Stop
        if ($ready.status -ne 'ready') { return $false }
        $page = Invoke-WebRequest -UseBasicParsing -Uri "$Url/" -TimeoutSec 8 -ErrorAction Stop
        return ($page.StatusCode -eq 200 -and $page.Content -match '<title>ISL Avatar Translator</title>')
    } catch { return $false }
}

function Test-Docker {
    try {
        $null = & $Docker --context $Context info --format '{{.ServerVersion}}' 2>$null
        return ($LASTEXITCODE -eq 0)
    } catch { return $false }
}

try {
    Write-Host 'ISL Avatar Translator'
    Write-Host 'Checking the existing local Unity release...'
    if (-not (Test-AppReady)) {
        $command = Get-Command docker.exe -ErrorAction SilentlyContinue
        if ($command) { $Docker = $command.Source }
        else {
            $Docker = Join-Path $env:ProgramFiles 'Docker\Docker\resources\bin\docker.exe'
            if (-not (Test-Path -LiteralPath $Docker)) { throw 'Docker Desktop is not installed. Use start-dev.bat for the native development setup.' }
        }
        if (-not (Test-Docker)) {
            $desktop = Join-Path $env:ProgramFiles 'Docker\Docker\Docker Desktop.exe'
            if (-not (Test-Path -LiteralPath $desktop)) { throw 'Docker Desktop was not found. Start Docker Desktop manually, then retry.' }
            Write-Host 'Starting Docker Desktop. This may take a few minutes...'
            if (-not (Get-Process -Name 'Docker Desktop' -ErrorAction SilentlyContinue)) {
                Start-Process -FilePath $desktop -WindowStyle Hidden
            }
            $deadline = (Get-Date).AddMinutes(4)
            while (-not (Test-Docker)) {
                if ((Get-Date) -gt $deadline) { throw 'Docker Desktop did not become ready. Open Docker Desktop and try again.' }
                Start-Sleep -Seconds 4
            }
        }
        # Use only the three existing verified containers. Never rebuild, pull,
        # recreate, remove, or touch another Compose project or any volumes.
        $containers = @()
        foreach ($service in $Services) {
            $name = "$Project-$service-1"
            $line = & $Docker --context $Context inspect --format '{{index .Config.Labels "com.docker.compose.project"}}|{{index .Config.Labels "com.docker.compose.service"}}|{{.State.Running}}' $name 2>$null
            if ($LASTEXITCODE -ne 0 -or -not ($line -match "^$Project\|$service\|(true|false)$")) {
                throw "The existing local release is missing $service. No containers were rebuilt. Use start-dev.bat or set up the documented Docker release."
            }
            $containers += [pscustomobject]@{Name=$name; Running=($line -match '\|true$')}
        }
        foreach ($container in $containers) {
            if (-not $container.Running) {
                Write-Host "Starting $($container.Name)..."
                & $Docker --context $Context start $container.Name
                if ($LASTEXITCODE -ne 0) { throw "Could not start $($container.Name)." }
            }
        }
        Write-Host 'Waiting for the database, translation models and Unity assets...'
        $deadline = (Get-Date).AddMinutes(8)
        while (-not (Test-AppReady)) {
            if ((Get-Date) -gt $deadline) { throw 'The app did not reach readiness. Check the ISL containers in Docker Desktop. No existing data was modified.' }
            Start-Sleep -Seconds 5
        }
    }
    Write-Host "Ready: $Url"
    if (-not $NoBrowser) { Start-Process $Url }
    exit 0
} catch {
    Write-Host ("[ERROR] " + $_.Exception.Message) -ForegroundColor Red
    exit 1
}
