# 22AIE312 Big Data Analytics - Windows launcher for the WSL setup
# Right-click > "Run with PowerShell"  (or:  powershell -ExecutionPolicy Bypass -File setup_windows.ps1)
# Step 1 (first run): installs WSL + Ubuntu 24.04 if missing  -> reboot, open Ubuntu, create your user.
# Step 2 (run again): installs Java 17, Hadoop 3.5.0, Scala 2.12.18, Spark 3.5.10, MongoDB 8.0 inside Ubuntu.

$ErrorActionPreference = 'Stop'
$Distro = 'Ubuntu-24.04'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

$list = (wsl.exe -l -q 2>$null) -replace "`0", '' | Where-Object { $_.Trim() -ne '' }
if (-not ($list -contains $Distro)) {
    Write-Host "Ubuntu 24.04 (WSL) not found - installing it now. This needs Administrator rights." -ForegroundColor Yellow
    $isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
    if (-not $isAdmin) {
        Start-Process powershell -Verb RunAs -ArgumentList "-ExecutionPolicy Bypass -NoExit -Command wsl --install -d $Distro"
    } else {
        wsl --install -d $Distro
    }
    Write-Host ""
    Write-Host "NEXT: 1) Restart the laptop if asked.  2) Open 'Ubuntu 24.04' from Start and create a username/password." -ForegroundColor Cyan
    Write-Host "      3) Run this script again to install the Big Data tools." -ForegroundColor Cyan
    exit
}

# Quick network test inside WSL (mirrored networking breaks on some laptops)
wsl -d $Distro -- bash -c "timeout 15 curl -sI https://archive.apache.org >/dev/null"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Ubuntu has no internet. If %USERPROFILE%\.wslconfig has 'networkingMode=mirrored', comment it out, run 'wsl --shutdown' and retry." -ForegroundColor Red
    exit 1
}

$user = ((wsl -d $Distro -- whoami) -replace "`0", '').Trim()
if ($user -eq 'root' -or $user -eq '') { Write-Host "Open Ubuntu once and create a normal user first." -ForegroundColor Red; exit 1 }
$wslPath = ((wsl -d $Distro -- wslpath -a "$here") -replace "`0", '').Trim()

Write-Host "Installing Big Data tools for Linux user '$user' (takes 10-20 min)..." -ForegroundColor Green
wsl -d $Distro -u root -- bash -c "cd '$wslPath' && sed -i 's/\r$//' setup_wsl.sh && TARGET_USER=$user bash setup_wsl.sh"
if ($LASTEXITCODE -ne 0) { Write-Host "`nLab setup failed - scroll up for the error." -ForegroundColor Red; exit 1 }

Write-Host "`nInstalling BD-30 project environments (BigDL + TorchDistributor, 15-30 min)..." -ForegroundColor Green
$bd30 = "$wslPath/../BD30_project/env"
wsl -d $Distro -u root -- bash -c "cd '$bd30' && sed -i 's/\r$//' setup_bd30.sh && TARGET_USER=$user bash setup_bd30.sh"
if ($LASTEXITCODE -eq 0) {
    Write-Host "`nDone. Open Ubuntu and run:  bd-start   then   bd-check" -ForegroundColor Green
    Write-Host "BD-30: see BD30_project\README.md to run the smoke tests." -ForegroundColor Green
} else {
    Write-Host "`nBD-30 setup failed - scroll up for the error." -ForegroundColor Red
}
