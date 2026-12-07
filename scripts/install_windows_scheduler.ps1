<#
.SYNOPSIS
    Cài đặt lịch chạy tự động 100% (Zero-Touch Pipeline) trên Windows Task Scheduler
    cho XSMB AI Randomness Arena:
      - 17:00 hàng ngày: python -m src.cli arena-auto-commit
      - 18:35 hàng ngày: python -m src.cli arena-auto-settle

.USAGE
    powershell -ExecutionPolicy Bypass -File scripts\install_windows_scheduler.ps1
    powershell -ExecutionPolicy Bypass -File scripts\install_windows_scheduler.ps1 -Uninstall
#>
param(
    [switch]$Uninstall,
    [string]$CommitTime = "17:00",
    [string]$SettleTime = "18:35"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PythonExe = (Get-Command python).Source

$TaskCommit = "XSMB_Arena_1700_AutoCommit"
$TaskSettle = "XSMB_Arena_1835_AutoSettle"

if ($Uninstall) {
    foreach ($name in @($TaskCommit, $TaskSettle)) {
        if (Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue) {
            Unregister-ScheduledTask -TaskName $name -Confirm:$false
            Write-Host "[OK] Đã gỡ lịch trình $name"
        }
    }
    exit 0
}

$Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable

$ActCommit = New-ScheduledTaskAction -Execute $PythonExe -Argument "-m src.cli arena-auto-commit" -WorkingDirectory $ProjectRoot
$TrigCommit = New-ScheduledTaskTrigger -Daily -At $CommitTime
Register-ScheduledTask -TaskName $TaskCommit -Action $ActCommit -Trigger $TrigCommit -Settings $Settings -Force | Out-Null
Write-Host "[OK] Đã đăng ký $TaskCommit lúc $CommitTime hàng ngày ($ProjectRoot)"

$ActSettle = New-ScheduledTaskAction -Execute $PythonExe -Argument "-m src.cli arena-auto-settle" -WorkingDirectory $ProjectRoot
$TrigSettle = New-ScheduledTaskTrigger -Daily -At $SettleTime
Register-ScheduledTask -TaskName $TaskSettle -Action $ActSettle -Trigger $TrigSettle -Settings $Settings -Force | Out-Null
Write-Host "[OK] Đã đăng ký $TaskSettle lúc $SettleTime hàng ngày ($ProjectRoot)"

Write-Host "`nKiểm tra bằng lệnh: Get-ScheduledTask -TaskName XSMB_Arena_*"
