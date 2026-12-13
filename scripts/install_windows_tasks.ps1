param(
    [string]$Distro = "Ubuntu",
    [string]$RepoPath = "/home/jose/proyectos/fin-agent",
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"

$dailyTaskName = "FinAgent-DailyOps"
$weeklyTaskName = "FinAgent-WeeklyOps"
$taskNames = @($dailyTaskName, $weeklyTaskName)

if ($Uninstall) {
    foreach ($name in $taskNames) {
        $existing = Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue
        if ($null -ne $existing) {
            Unregister-ScheduledTask -TaskName $name -Confirm:$false
            Write-Output "Removed scheduled task: $name"
        } else {
            Write-Output "Scheduled task not found: $name"
        }
    }
    exit 0
}

$currentUser = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$principal = New-ScheduledTaskPrincipal -UserId $currentUser -LogonType Interactive -RunLevel Limited

$settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -RunOnlyIfNetworkAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Hours 1) `
    -MultipleInstances IgnoreNew `
    -RestartCount 2 `
    -RestartInterval (New-TimeSpan -Minutes 10)

$dailyCmd = "wsl.exe -d $Distro -- bash -lc '$RepoPath/scripts/run_scheduled_ops.sh daily'; exit `$LASTEXITCODE"
$weeklyCmd = "wsl.exe -d $Distro -- bash -lc '$RepoPath/scripts/run_scheduled_ops.sh weekly'; exit `$LASTEXITCODE"

$dailyAction = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -WindowStyle Hidden -Command `"$dailyCmd`""

$weeklyAction = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -WindowStyle Hidden -Command `"$weeklyCmd`""

$dailyTrigger = New-ScheduledTaskTrigger `
    -Weekly `
    -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday `
    -At "18:30"

$weeklyTrigger = New-ScheduledTaskTrigger `
    -Weekly `
    -DaysOfWeek Saturday `
    -At "10:00"

Register-ScheduledTask `
    -TaskName $dailyTaskName `
    -Action $dailyAction `
    -Trigger $dailyTrigger `
    -Settings $settings `
    -Principal $principal `
    -Description "fin-agent Fase 5: rutina diaria L-V 18:30 America/Lima (sync, data_health, watcher) con recuperacion al encender." `
    -Force | Out-Null

Register-ScheduledTask `
    -TaskName $weeklyTaskName `
    -Action $weeklyAction `
    -Trigger $weeklyTrigger `
    -Settings $settings `
    -Principal $principal `
    -Description "fin-agent Fase 5: rutina semanal sabados 10:00 (sync 1mo, backup cifrado, TimescaleDB) con recuperacion al encender." `
    -Force | Out-Null

Get-ScheduledTask -TaskName "FinAgent*" | ForEach-Object {
    $info = Get-ScheduledTaskInfo -TaskName $_.TaskName
    [PSCustomObject]@{
        TaskName           = $_.TaskName
        State              = $_.State
        NextRunTime        = $info.NextRunTime
        StartWhenAvailable = $_.Settings.StartWhenAvailable
    }
} | Format-Table -AutoSize
