<#
.SYNOPSIS
  End-to-end demo: start the target, scan every preset through the X-Ray server, open the dashboard.

.DESCRIPTION
  Operator script. It controls the target's infrastructure (docker compose, preset switch, manifest export); the
  probes themselves still only see the target's HTTP API and container pause/stop.

  Steps:
    1. venv + install (first run only)
    2. target up (docker compose, GPU override if -Gpu)
    3. ground-truth manifest per preset -> ground_truth\<preset>.json   (used only for scoring)
    4. X-Ray server (xray serve) on 127.0.0.1:8765
    5. per preset: redeploy the target's API with that preset, POST /api/runs, wait for the scan
    6. static HTML reports into docs\results\<preset>\, open the dashboard

.EXAMPLE
  $env:XRAY_TARGET_DIR = "C:\path\to\compliance-copilot"
  .\scripts\demo.ps1 -Gpu
.EXAMPLE
  .\scripts\demo.ps1 -SkipScan        # just start the server on the runs already on disk and open it
#>
param(
  [string]$TargetDir = $env:XRAY_TARGET_DIR,
  [string[]]$Presets = @("default", "no_reranker", "minilm", "nomic", "small_llm"),
  [string]$TargetUrl = "http://localhost:8000",
  [string]$ContainerPrefix = "compliance-copilot-",   # only containers with this prefix are ever paused/stopped
  [switch]$Gpu,
  [switch]$NoFaults,
  [switch]$SkipScan
)
$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
Set-Location $Repo
$Py = Join-Path $Repo ".venv\Scripts\python.exe"
$Api = "http://127.0.0.1:8765"

function Step($msg) { Write-Host "`n== $msg" -ForegroundColor Cyan }

function Wait-Http($url, $seconds) {
  $deadline = (Get-Date).AddSeconds($seconds)
  while ((Get-Date) -lt $deadline) {
    try { $r = Invoke-RestMethod -TimeoutSec 5 $url; if ($r.status -eq "ok") { return $true } } catch {}
    Start-Sleep 3
  }
  throw "$url not healthy after $seconds s"
}

# 1. venv
if (-not (Test-Path $Py)) {
  Step "creating .venv"
  python -m venv .venv
  & $Py -m pip install -q -r requirements.lock
  & $Py -m pip install -q -e . --no-deps
}

if (-not $SkipScan) {
  if (-not $TargetDir -or -not (Test-Path $TargetDir)) { throw "set -TargetDir or `$env:XRAY_TARGET_DIR to the target's compose directory" }
  $compose = if ($Gpu) { "docker-compose.yml;docker-compose.gpu.yml" } else { "docker-compose.yml" }

  # 2. target up
  Step "starting the target ($TargetDir)"
  Push-Location $TargetDir
  try {
    $env:COMPOSE_FILE = $compose
    $env:RAG_PRESET = $Presets[0]
    docker compose up -d --build
    if ($LASTEXITCODE) { throw "docker compose up failed" }

    # 3. manifests (operator side; X-Ray probes never read these)
    Step "exporting ground-truth manifests"
    $gt = Join-Path $Repo "ground_truth"
    New-Item -ItemType Directory -Force $gt | Out-Null
    foreach ($p in $Presets) {
      $tmp = Join-Path $env:TEMP "xray-gt-$p"
      New-Item -ItemType Directory -Force $tmp | Out-Null
      docker compose run --rm -e RAG_PRESET=$p -v "${tmp}:/app/ground_truth" api python -m src.manifest | Out-Null
      Move-Item -Force (Join-Path $tmp "pipeline_manifest.json") (Join-Path $gt "$p.json")
      Write-Host "  ground_truth\$p.json"
    }
  } finally { Pop-Location }
}

# 4. server
Step "starting the X-Ray server on $Api"
$env:XRAY_TARGET_URL = $TargetUrl
$env:XRAY_SERVER__ALLOWED_TARGETS = "[`"$TargetUrl`"]"
$env:XRAY_FAULTS__ENABLED = if ($NoFaults) { "false" } else { "true" }
$env:XRAY_SERVER__ALLOW_FAULTS = $env:XRAY_FAULTS__ENABLED   # the server's --allow-faults
$env:XRAY_FAULTS__CONTAINER_PREFIX = $ContainerPrefix
New-Item -ItemType Directory -Force (Join-Path $Repo "runs") | Out-Null
$server = Start-Process -FilePath $Py -ArgumentList "-m", "xray.cli", "serve" -WorkingDirectory $Repo -PassThru -WindowStyle Hidden `
  -RedirectStandardOutput (Join-Path $Repo "runs\serve.log") -RedirectStandardError (Join-Path $Repo "runs\serve.err.log")
Wait-Http "$Api/health" 60 | Out-Null

if (-not $SkipScan) {
  # 5. one scan per preset
  foreach ($p in $Presets) {
    Step "preset $p"
    Push-Location $TargetDir
    try { $env:COMPOSE_FILE = $compose; $env:RAG_PRESET = $p; docker compose up -d api | Out-Null } finally { Pop-Location }
    Wait-Http "$TargetUrl/health" 900 | Out-Null
    $body = @{ target_url = $TargetUrl; probes = @(); preset_label = $p; manifest_path = "$p.json" } | ConvertTo-Json
    $run = Invoke-RestMethod -Method Post -ContentType "application/json" -Body $body "$Api/api/runs"
    Write-Host "  run $($run.id) started"
    do { Start-Sleep 10; $run = Invoke-RestMethod "$Api/api/runs/$($run.id)"; Write-Host "  $($run.status) - $($run.requests) requests" }
    while ($run.status -in @("queued", "running"))
    if ($run.status -ne "done") { Write-Warning "scan failed: $($run.error)"; continue }
    $out = Join-Path $Repo "docs\results\$p"
    New-Item -ItemType Directory -Force $out | Out-Null
    & $Py -m xray.cli report $run.id --out (Join-Path $out "report.html") | Out-Null
    Write-Host "  accuracy $($run.accuracy) - report docs\results\$p\report.html"
  }
}

# 6. dashboard
Step "dashboard: $Api  (server pid $($server.Id); stop it with Stop-Process -Id $($server.Id))"
Start-Process "$Api/scorecard"
