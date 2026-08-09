# Starts the backend (FastAPI) and frontend (Next.js) dev servers together.
# Run from the repo root: .\dev.ps1
# Each server opens in its own PowerShell window so their logs stay separate;
# closing either window stops that server.
#
# The frontend defaults to 4310 rather than Next's usual 3000 because Windows
# reserves large TCP ranges for Hyper-V and 3000 commonly falls inside one — on
# this machine 2921-3020. Binding then fails with EACCES, which reads like a
# permissions problem rather than a reserved port. Check yours with:
#   netsh interface ipv4 show excludedportrange protocol=tcp
# The API accepts any localhost origin, so changing these ports needs no
# corresponding CORS change.

param(
    [int]$FrontendPort = 4310,
    [int]$BackendPort = 8000
)

$root = $PSScriptRoot

Start-Process powershell -ArgumentList @(
    "-NoExit", "-Command",
    "Set-Location '$root\backend'; .\venv\Scripts\Activate.ps1; uvicorn app.main:app --reload --port $BackendPort"
)

# `npx next dev`, not `npm run dev -- --port N`. npm 11 parses the forwarded
# --port as one of its own config flags, warns, and exits without ever starting
# Next — the window closes so fast it looks like nothing happened.
Start-Process powershell -ArgumentList @(
    "-NoExit", "-Command",
    "Set-Location '$root\frontend'; npx next dev --port $FrontendPort"
)

Write-Host "Backend starting on http://localhost:$BackendPort and frontend on http://localhost:$FrontendPort in separate windows."
