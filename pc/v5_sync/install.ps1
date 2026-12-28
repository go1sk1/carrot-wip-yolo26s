# Install a per-user, limited Windows task. No admin credentials or keys are copied.
param(
  [Parameter(Mandatory=$true)][string]$Python,
  [string]$Trainer='E:\K5-TurnLab',
  [switch]$CheckOnly
)
$ErrorActionPreference='Stop'
$name='CarrotV5Sync'
$dest=Join-Path $env:LOCALAPPDATA $name
$source=Join-Path $PSScriptRoot 'sync.py'
$publisher=Join-Path $PSScriptRoot 'publisher.py'
$publishing=Join-Path $dest 'publisher.py'
$installed=Join-Path $dest 'sync.py'
$console=(Get-Item -LiteralPath $Python).FullName
$windowless=Join-Path (Split-Path -Parent $console) 'pythonw.exe'
if(!(Test-Path -LiteralPath $windowless -PathType Leaf)){ throw 'pythonw.exe is missing.' }
$Trainer=(Get-Item -LiteralPath $Trainer).FullName
& $console -I -B -c 'import sys; assert sys.version_info >= (3,12)'
if($LASTEXITCODE){ throw 'Python 3.12 or later is required.' }
if(Test-Path -LiteralPath (Join-Path $dest 'publisher.dpapi')){
  & $console -I -B -c 'import cryptography'
  if($LASTEXITCODE){ throw 'Private publication requires cryptography.' }
}
& $console -I -B $source --home $Trainer --inspect
if($LASTEXITCODE){ throw 'Check the training files and automatic collection configuration.' }
$account=[Security.Principal.WindowsIdentity]::GetCurrent().Name
$previous=Get-ScheduledTask -TaskName $name -TaskPath '\' -ErrorAction SilentlyContinue
if($previous -and ($previous.Actions.Count -ne 1 -or !$previous.Actions[0].Arguments.Contains('"' + $installed + '"'))){
  throw 'Another scheduled task uses this name.'
}
if(Test-Path -LiteralPath $dest){
  $folder=Get-Item -LiteralPath $dest
  if(!$folder.PSIsContainer -or $folder.LinkType){ throw 'Invalid installation folder.' }
  if(Test-Path -LiteralPath $publishing){
    $item=Get-Item -LiteralPath $publishing
    if($item.LinkType -or $item.PSIsContainer -or (!$previous -and (Get-FileHash $publisher).Hash -ne (Get-FileHash $publishing).Hash)){
      throw 'Existing publisher.py does not belong to this installation.'
    }
  }
  if(Test-Path -LiteralPath $installed){
    $item=Get-Item -LiteralPath $installed
    if($item.LinkType -or $item.PSIsContainer -or (!$previous -and (Get-FileHash $source).Hash -ne (Get-FileHash $installed).Hash)){
      throw 'Existing sync.py does not belong to this installation.'
    }
  }
}
$action=New-ScheduledTaskAction -Execute $windowless -Argument ('-I -B "'+$installed+'" --home "'+$Trainer+'"') -WorkingDirectory $dest
$repeat=New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 1)
$login=New-ScheduledTaskTrigger -AtLogOn -User $account
$settings=New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 3) -MultipleInstances IgnoreNew
$owner=New-ScheduledTaskPrincipal -UserId $account -LogonType Interactive -RunLevel Limited
if($CheckOnly){return}
if(!(Test-Path -LiteralPath $dest)){New-Item -ItemType Directory -Path $dest | Out-Null}
Copy-Item -LiteralPath $publisher -Destination $publishing
if((Get-FileHash -LiteralPath $publishing).Hash -ne (Get-FileHash -LiteralPath $publisher).Hash){throw 'Publisher mismatch.'}
Copy-Item -LiteralPath $source -Destination $installed
if((Get-FileHash -LiteralPath $installed).Hash -ne (Get-FileHash -LiteralPath $source).Hash){throw 'Installation mismatch.'}
Register-ScheduledTask -TaskName $name -TaskPath '\' -Action $action -Trigger @($login,$repeat) -Settings $settings -Principal $owner -Description 'Send a completed private TurnLab v5 to the paired Comma for owner review. Never select a steering model.' -Force | Out-Null
Start-ScheduledTask -TaskName $name -TaskPath '\'
Get-ScheduledTask -TaskName $name -TaskPath '\' | Select-Object TaskName,State
