# Starts the backend WITHOUT --reload for demo/recording purposes.
# See README: Demo Mode for the full pre-recording checklist.
# Run from the repo root: .\demo.ps1
#
# See dev.ps1 for why the frontend defaults to 4310 rather than 3000.

param(
    [int]$FrontendPort = 4310,
    [int]$BackendPort = 8000
)

$root = $PSScriptRoot

Start-Process powershell -ArgumentList @(
    "-NoExit", "-Command",
    "Set-Location '$root\backend'; .\venv\Scripts\Activate.ps1; uvicorn app.main:app --port $BackendPort"
)

# See dev.ps1: `npm run dev -- --port N` does not forward the port under npm 11.
Start-Process powershell -ArgumentList @(
    "-NoExit", "-Command",
    "Set-Location '$root\frontend'; npx next dev --port $FrontendPort"
)

Write-Host "Backend starting on http://localhost:$BackendPort (no --reload) and frontend on http://localhost:$FrontendPort."
Write-Host "Check http://localhost:$BackendPort/health before recording -- see README: Demo Mode."
