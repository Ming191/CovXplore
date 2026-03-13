#Requires -Version 5.1
<#
.SYNOPSIS
    CovXplore runner -- edit the CONFIG section below, then run this script.
.EXAMPLE
    .\run.ps1
    .\run.ps1 -AgentVerbose
    .\run.ps1 -NoExport -LogDir ".\logs"
#>

[CmdletBinding()]
param (
    [switch]$AgentVerbose,
    [switch]$NoExport,
    [switch]$DebugMode,
    [string]$LogDir = ""
)

# ===========================================================================
# CONFIG -- replace this with your function path
# ===========================================================================

$FUNCTION_PATH = "E:\Code\LAB\akautauto\thucnghiem\allhjson\hjson_encode.cpp\Hjson\_writeValueBegin(Encoder*)"

# Directory for audit JSON logs. Set to "" to disable file logging.
$DEFAULT_LOG_DIR = ".\logs"

# ===========================================================================
# (nothing below this line normally needs changing)
# ===========================================================================

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $ScriptDir

try {
    Write-Host ""
    Write-Host "  CovXplore -- Evolutionary MCDC Maximizer" -ForegroundColor Cyan
    Write-Host "  =========================================" -ForegroundColor Cyan
    Write-Host "  Target: $FUNCTION_PATH" -ForegroundColor White
    Write-Host ""

    # Pre-flight: Python
    if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
        Write-Host "ERROR: 'python' not found in PATH." -ForegroundColor Red
        exit 1
    }
    $pyVersion = python --version 2>&1
    Write-Host "  Python : $pyVersion" -ForegroundColor DarkGray

    # Pre-flight: AkaUT
    Write-Host "  Checking AkaUT at http://localhost:8080 ..." -ForegroundColor DarkGray
    $akautOk = $false
    try {
        $akautResp = Invoke-RestMethod -Uri "http://localhost:8080/api/search" `
            -Method Post `
            -ContentType "application/json" `
            -Body '{"query":"","types":["FUNCTION"]}' `
            -TimeoutSec 5 `
            -ErrorAction Stop
        Write-Host "  AkaUT  : OK" -ForegroundColor Green
        $akautOk = $true
    } catch {
        Write-Host ""
        Write-Host "  WARNING: Cannot reach AkaUT at http://localhost:8080." -ForegroundColor Yellow
        Write-Host "           Make sure AkaUT is open with a project loaded." -ForegroundColor Yellow
        Write-Host "           Continuing -- run will fail if AkaUT is not ready." -ForegroundColor Yellow
    }

    Write-Host ""

    # Build Python argument list
    $pyArgs = @($FUNCTION_PATH)

    if ($AgentVerbose) {
        $pyArgs += "-v"
        Write-Host "  Mode   : verbose (agent reasoning shown)" -ForegroundColor DarkGray
    }

    if ($DebugMode) {
        $pyArgs += "--debug"
        Write-Host "  Mode   : debug (raw HTTP traces)" -ForegroundColor DarkGray
    }

    if ($NoExport) {
        $pyArgs += "--no-export"
        Write-Host "  Export : disabled" -ForegroundColor DarkGray
    } else {
        Write-Host "  Export : enabled (elites saved to AkaUT GUI)" -ForegroundColor DarkGray
    }

    $resolvedLogDir = if ($LogDir -ne "") { $LogDir } else { $DEFAULT_LOG_DIR }
    if ($resolvedLogDir -ne "") {
        $pyArgs += "--log-dir"
        $pyArgs += $resolvedLogDir
        Write-Host "  Log dir: $resolvedLogDir" -ForegroundColor DarkGray
    }

    Write-Host ""

    $env:PYTHONUTF8 = "1"
    python -m covxplore.main @pyArgs
    $exitCode = $LASTEXITCODE

    Write-Host ""
    if ($exitCode -eq 0) {
        Write-Host "  Run completed successfully." -ForegroundColor Green
    } else {
        Write-Host "  Run exited with code $exitCode." -ForegroundColor Red
        exit $exitCode
    }

} finally {
    Pop-Location
}
