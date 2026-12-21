param([ValidateSet('login', 'tui')][string]$Mode = 'login')
$HarnessCommand = Join-Path $env:USERPROFILE '.harness\bin\harness.exe'
if (-not (Test-Path -LiteralPath $HarnessCommand)) {
    Write-Host 'Run install_harness.ps1 in D:\Jarvis_agent first.'
    exit 1
}
& $HarnessCommand $Mode
