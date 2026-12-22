# Registers Supernova Quant in the current user's Windows Startup folder (no admin required)
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$pyw = Join-Path $root ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $pyw)) { $pyw = Join-Path $root ".venv\Scripts\python.exe" }
$startupDir = [Environment]::GetFolderPath("Startup")
$vbsPath = Join-Path $startupDir "SupernovaQuantAutoBot.vbs"
$cmd = "`"$pyw`" -m uvicorn app.main:app --host 127.0.0.1 --port 8000"
$vbs = "Set sh = CreateObject(`"WScript.Shell`")`r`nsh.CurrentDirectory = `"$root`"`r`nsh.Run `"$($cmd -replace '"','""')`", 0, False`r`n"
Set-Content -Path $vbsPath -Value $vbs -Encoding ASCII
Write-Host "Installed Startup auto-launcher: $vbsPath"
