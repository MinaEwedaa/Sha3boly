$ErrorActionPreference = "Stop"

# Load GEMINI_API_KEY from backend\.env if present, or fallback to aswani-main\backend\.env
$localEnv = "D:\College\GP\doc-humanizer\backend\.env"
$fallbackEnv = "D:\College\GP\aswani-main\backend\.env"
$envFile = if (Test-Path $localEnv) { $localEnv } elseif (Test-Path $fallbackEnv) { $fallbackEnv } else { $null }

if ($envFile -and -not $env:GEMINI_API_KEY) {
    $keyLine = Select-String -Path $envFile -Pattern "^GEMINI_API_KEY=" | Select-Object -First 1
    if ($keyLine) {
        $env:GEMINI_API_KEY = $keyLine.Line.Split("=", 2)[1].Trim().Trim('"').Trim("'")
    }
}

# Prepend CUDA PyTorch site-packages so RTX 4050 GPU is used
$env:PYTHONPATH = "D:\College\GP\aswani-main\ml\.venv\Lib\site-packages;D:\College\GP\doc-humanizer\backend"
$env:LOW_RAM_MODE = "false"
$env:HF_HUB_OFFLINE = "1"

Write-Host "Starting Doc Humanizer API on RTX 4050 GPU (http://127.0.0.1:8000)..." -ForegroundColor Cyan
$uvicornProc = Start-Process -FilePath "D:\College\GP\doc-humanizer\backend\.venv\Scripts\python.exe" `
    -ArgumentList "-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory "D:\College\GP\doc-humanizer\backend" `
    -PassThru

Start-Sleep -Seconds 3
Write-Host "Starting Cloudflare Tunnel (keep this window open)..." -ForegroundColor Green
try {
    & "D:\College\GP\aswani-main\cloudflared.exe" tunnel --url http://127.0.0.1:8000
} finally {
    if ($uvicornProc -and -not $uvicornProc.HasExited) {
        Stop-Process -Id $uvicornProc.Id -Force
    }
}
