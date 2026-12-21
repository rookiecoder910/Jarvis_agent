# Official Windows installer, reviewed at upstream commit 150f267c679b2e72aa611605675c1718c28112ff.
# Downloads signed runtime binaries. No startup service or desktop replacement.
$ErrorActionPreference = 'Stop'
$HarnessInstaller = Join-Path $env:TEMP ('ultron-harness-install-' + [guid]::NewGuid() + '.ps1')
try {
    Invoke-WebRequest -UseBasicParsing 'https://raw.githubusercontent.com/autonomous-ai/openharness/150f267c679b2e72aa611605675c1718c28112ff/cli/scripts/install.ps1' -OutFile $HarnessInstaller
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $HarnessInstaller -NoService
    if ($LASTEXITCODE -ne 0) { throw 'OpenHarness installation failed.' }
} finally {
    if (Test-Path -LiteralPath $HarnessInstaller) { Remove-Item -LiteralPath $HarnessInstaller }
}
