param(
    [int]$Port = 8000,
    [string]$StateDirectory = ''
)
$ErrorActionPreference = 'Stop'
$C3DashboardRoot = [System.IO.Path]::GetFullPath($PSScriptRoot)
$C3DashboardPython = $null
foreach ($candidate in @('..\..\.venv\Scripts\python.exe', '..\..\outputs\c3_cpu_runtime\python311\python.exe')) {
    $path = [System.IO.Path]::GetFullPath((Join-Path $C3DashboardRoot $candidate))
    if (-not (Test-Path -LiteralPath $path)) { continue }
    & $path -c 'import sys; print(sys.version_info.major)' *> $null
    if ($LASTEXITCODE -eq 0) { $C3DashboardPython = $path; break }
}
if (-not $C3DashboardPython) { throw 'No working Component 03 Python found. Restore .venv or the local CPU runtime.' }
$C3LocalFFmpeg = 'C:\Program Files\KMPlayer 64X\LAVFilters64\ffmpeg.exe'
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue) -and (Test-Path -LiteralPath $C3LocalFFmpeg)) {
    $env:PATH = (Split-Path -Parent $C3LocalFFmpeg) + [System.IO.Path]::PathSeparator + $env:PATH
}
if ($Port -lt 1024 -or $Port -gt 65535) { throw 'Choose a local port from 1024 to 65535.' }
Set-Location -LiteralPath $C3DashboardRoot
$env:PYTHONDONTWRITEBYTECODE = '1'
$C3DashboardArguments = @('-m', 'src.serve_dashboard', '--port', $Port)
if ($StateDirectory) { $C3DashboardArguments += @('--state-dir', $StateDirectory) }
& $C3DashboardPython @C3DashboardArguments
exit $LASTEXITCODE
