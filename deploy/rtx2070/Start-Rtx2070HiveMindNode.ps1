# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# Turnkey Windows PowerShell launcher for HiveMind Producer Shield + Agent on RTX 2070 (8 GiB, sm_75).
# Enforces OLLAMA_CONTEXT_LENGTH=8192 (#1318/#1323), OLLAMA_MAX_LOADED_MODELS=1,
# --min-free-vram-mib 1536, loopback shield :8787, env-only secrets, and Crowd-v1 (:8791) co-routing.
[CmdletBinding()]
param(
    [ValidateSet("moe-inference", "coder", "sub4gb", "qwen35")]
    [string]$Profile = "moe-inference",
    [string]$Gateway = $(if ($env:HIVEMIND_GATEWAY_URL) { $env:HIVEMIND_GATEWAY_URL } else { "https://hivemind-openrouter-1003063861791.us-central1.run.app" }),
    [string]$Endpoint = $(if ($env:HIVEMIND_PUBLIC_ENDPOINT) { $env:HIVEMIND_PUBLIC_ENDPOINT } else { "" }),
    [string]$OllamaUrl = $(if ($env:OLLAMA_LOCAL_URL) { $env:OLLAMA_LOCAL_URL } else { "http://127.0.0.1:11434" }),
    [string]$CrowdV1Url = $(if ($env:HIVEMIND_CROWD_V1_URL) { $env:HIVEMIND_CROWD_V1_URL } else { "http://127.0.0.1:8791" }),
    [int]$Port = 8787,
    [int]$ContextTokens = 8192,
    [int]$PinnedVramMib = 0,
    [string]$PythonExe = "python",
    [switch]$RouteCrowdV1,
    [switch]$DryRun
)
$ErrorActionPreference = "Stop"
if ($ContextTokens -lt 4096) { throw "Refusing -ContextTokens $ContextTokens < 4096 (8192 recommended)." }
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$ControlState = if ($env:HIVEMIND_CONTROL_STATE_FILE) { $env:HIVEMIND_CONTROL_STATE_FILE } else { Join-Path $env:USERPROFILE ".hivemind\rtx2070_control_state.json" }
$env:OLLAMA_CONTEXT_LENGTH = "$ContextTokens"; $env:OLLAMA_MAX_LOADED_MODELS = "1"
$AllowArgs = @(); $RouteArgs = @(); $ModelArgs = @(); $RoutedUpstreams = @()
$CostPer1k = "0.4"; $Capacity1k = "50"
switch ($Profile) {
    "moe-inference" {
        $AllowArgs += @("--allow-model", "granite3.1-moe:3b", "--allow-model", "qwen2.5-coder:7b", "--allow-model", "qwen2.5-coder:3b")
        $ModelArgs += @("--model", "granite-moe=granite3.1-moe:3b", "--model", "coder=qwen2.5-coder:7b", "--model", "coder-lite=qwen2.5-coder:3b")
        $CostPer1k = "0.2"; $Capacity1k = "55"
    }
    "coder" {
        $AllowArgs += @("--allow-model", "qwen2.5-coder:7b", "--allow-model", "qwen2.5-coder:3b")
        $ModelArgs += @("--model", "coder=qwen2.5-coder:7b", "--model", "coder-lite=qwen2.5-coder:3b")
    }
    "sub4gb" {
        $AllowArgs += @("--allow-model", "qwen3:4b", "--allow-model", "smollm3:3b")
        $ModelArgs += @("--model", "coder-lite=qwen3:4b", "--model", "gemma-core=smollm3:3b")
        $CostPer1k = "0.2"; $Capacity1k = "55"
    }
    "qwen35" { $AllowArgs += @("--allow-model", "qwen3:8b"); $ModelArgs += @("--model", "qwen35-core=qwen3:8b") }
}
if ($RouteCrowdV1) {
    $AllowArgs += @("--allow-model", "hf.co/Vxtzq/Crowd-v1")
    $RouteArgs += @("--route", "hf.co/Vxtzq/Crowd-v1=$CrowdV1Url")
    $ModelArgs += @("--model", "crowd-v1=hf.co/Vxtzq/Crowd-v1")
    $RoutedUpstreams += @("--routed-upstream", "hf.co/Vxtzq/Crowd-v1=$CrowdV1Url")
    if ($PinnedVramMib -eq 0) { $PinnedVramMib = 1200 }
}

$ShieldScript = Join-Path $RepoRoot "scripts\hivemind_producer_shield.py"
$AgentScript = Join-Path $RepoRoot "scripts\hivemind_producer_agent.py"
$ShieldArgs = @($ShieldScript, "--upstream", $OllamaUrl, "--host", "127.0.0.1", "--port", "$Port",
    "--max-concurrent", "1", "--control-state-file", $ControlState) + $AllowArgs + $RouteArgs
$EndpointArg = if ($Endpoint) { $Endpoint } else { "https://REPLACE_WITH_YOUR_HTTPS_TUNNEL" }
$AgentArgs = @($AgentScript, "--gateway", $Gateway, "--endpoint", $EndpointArg, "--local-endpoint", $OllamaUrl,
    "--execution-class", "gpu", "--cost-per-1k", $CostPer1k, "--capacity-1k", $Capacity1k,
    "--context-tokens", "$ContextTokens", "--gpu-vram-mib", "8192", "--pinned-vram-mib", "$PinnedVramMib",
    "--min-free-vram-mib", "1536", "--control-state-file", $ControlState, "--sync-remote-config") + $ModelArgs + $RoutedUpstreams

if ($DryRun) {
    Write-Host "[DRY-RUN] RTX 2070 Profile=$Profile RouteCrowdV1=$RouteCrowdV1 PinnedMiB=$PinnedVramMib"
    Write-Host "[DRY-RUN] OLLAMA_CONTEXT_LENGTH=$env:OLLAMA_CONTEXT_LENGTH OLLAMA_MAX_LOADED_MODELS=$env:OLLAMA_MAX_LOADED_MODELS"
    Write-Host ("[DRY-RUN] Shield: $PythonExe " + ($ShieldArgs -join " "))
    Write-Host ("[DRY-RUN] Agent : $PythonExe " + ($AgentArgs -join " "))
    exit 0
}

if (-not $env:HIVEMIND_API_KEY) { throw "Set HIVEMIND_API_KEY in environment before live start." }
if (-not $env:HIVEMIND_ENDPOINT_TOKEN) { throw "Set HIVEMIND_ENDPOINT_TOKEN in environment before live start." }
if (-not $Endpoint.StartsWith("https://")) { throw "Set -Endpoint or HIVEMIND_PUBLIC_ENDPOINT to a valid https:// tunnel URL." }
$FreeMib = [int]((nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | Select-Object -First 1).Trim())
if ($FreeMib -lt 1536) { throw "Refusing start: free VRAM ${FreeMib}MiB < 1536MiB floor." }

New-Item -ItemType Directory -Force -Path (Split-Path -Parent $ControlState) | Out-Null
$ShieldProc = Start-Process -FilePath $PythonExe -ArgumentList $ShieldArgs -NoNewWindow -PassThru
try {
    Start-Sleep -Seconds 2
    & $PythonExe @AgentArgs
    exit $LASTEXITCODE
} finally {
    if ($ShieldProc -and -not $ShieldProc.HasExited) { Stop-Process -Id $ShieldProc.Id -Force }
}
