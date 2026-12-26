param(
    [Parameter(Mandatory = $true)]
    [string] $TunnelHostname,
    [string] $ModelId = "qwen2.5-1.5b-instruct-q4_k_m",
    [switch] $RestartOnExit
)

$ErrorActionPreference = "Stop"

if ($TunnelHostname -notmatch '^(?=.{1,253}$)([a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,63}$') {
    throw "Pass only the public tunnel hostname, such as mini.example.tech."
}

$mieExecutable = Join-Path $PSScriptRoot "..\.venv\Scripts\mie.exe"
if (-not (Test-Path -LiteralPath $mieExecutable -PathType Leaf)) {
    throw "Mini's project virtual environment is missing. Create mini-ai-model\.venv and install the project first."
}

$credentialDirectory = Join-Path $env:LOCALAPPDATA "MIE"
$credentialPath = Join-Path $credentialDirectory "inference-api-key.xml"
New-Item -ItemType Directory -Path $credentialDirectory -Force | Out-Null

if (-not (Test-Path -LiteralPath $credentialPath -PathType Leaf)) {
    $bytes = [byte[]]::new(48)
    $random = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try {
        $random.GetBytes($bytes)
    }
    finally {
        $random.Dispose()
    }
    $apiKey = [Convert]::ToBase64String($bytes).TrimEnd("=").Replace("+", "-").Replace("/", "_")
    $secureKey = ConvertTo-SecureString -String $apiKey -AsPlainText -Force
    [System.Management.Automation.PSCredential]::new("Mini inference", $secureKey) |
        Export-Clixml -Path $credentialPath
    try {
        Set-Clipboard -Value $apiKey
        Write-Host "A new inference key was DPAPI-encrypted for this Windows account and copied to the clipboard. Add it to Vercel as AI_OPENAI_COMPAT_KEY."
    }
    catch {
        Write-Warning "The key is stored for this Windows account. Use the copy command in FREE_STUDENT_DEPLOYMENT.md to put it on the clipboard."
    }
}

$credential = Import-Clixml -Path $credentialPath
$env:MIE_ENVIRONMENT = "production"
$env:MIE_HOST = "127.0.0.1"
$env:MIE_PORT = "8000"
$env:MIE_STARTUP_MODEL = $ModelId
$env:MIE_INFERENCE_API_KEY = $credential.GetNetworkCredential().Password
$env:MIE_ALLOWED_HOSTS = ConvertTo-Json -InputObject @("127.0.0.1", "localhost", $TunnelHostname.ToLowerInvariant()) -Compress
$env:MIE_CORS_ORIGINS = "[]"
$env:MIE_ALLOW_NON_LOCAL_BIND = "false"
$env:MIE_REQUIRE_TOKEN = "true"

Write-Host "Starting Mini on loopback only. Stop with Ctrl+C."
do {
    $started = Get-Date
    & $mieExecutable serve --host 127.0.0.1 --port 8000
    $miniExitCode = $LASTEXITCODE
    if (-not $RestartOnExit) {
        exit $miniExitCode
    }
    # Avoid rapid reloads if the configured model cannot start.
    $delay = if (((Get-Date) - $started).TotalMinutes -ge 2) { 5 } else { 20 }
    Write-Warning "Mini exited with code $miniExitCode. Restarting in $delay seconds."
    Start-Sleep -Seconds $delay
} while ($RestartOnExit)
