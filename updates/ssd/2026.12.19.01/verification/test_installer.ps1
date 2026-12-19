param(
    [Parameter(Mandatory=$true)][string]$Scratch,
    [string]$InstallerRoot=(Split-Path -Parent $PSScriptRoot)
)
$ErrorActionPreference = 'Stop'
$lib=Join-Path $InstallerRoot 'support'
if(-not (Test-Path -LiteralPath $Scratch -PathType Container) -or (Get-ChildItem -LiteralPath $Scratch -Force)) { throw 'Use empty test directory' }
foreach($name in 'settings','disks','network'){. (Join-Path $lib ($name+'.ps1'))}
$syntax=0
foreach($f in Get-ChildItem -LiteralPath $lib -Filter *.ps1){
    $errors=$null
    $null=[System.Management.Automation.Language.Parser]::ParseFile($f.FullName,[ref]$null,[ref]$errors)
    if($errors){throw $errors[0]}
    $syntax++
}
$d=[pscustomobject]@{Number=9;BusType='USB';IsBoot=$false;IsSystem=$false;IsOffline=$false;IsReadOnly=$false;Size=64GB;LogicalSectorSize=512;UniqueId='fixture-nine';SerialNumber='fixture-sn'}
if(-not (Test-InstallDisk $d 40GB 4)){throw 'Fixture rejected'}
Assert-SameDisk $d $d 40GB 4
$tests=2
$cases=@{Number=4;BusType='NVMe';IsBoot=$true;IsSystem=$true;IsOffline=$true;IsReadOnly=$true;Size=39999999999;LogicalSectorSize=4096;UniqueId=''}
foreach($k in $cases.Keys){
    $f=$d.PSObject.Copy()
    $f.$k=$cases[$k]
    if(Test-InstallDisk $f 40GB 4){throw "Missing guard $k"}
    $tests++
}
foreach($k in 'SerialNumber','UniqueId','Number','Size'){
    $f=$d.PSObject.Copy()
    $f.$k=@{SerialNumber='changed';UniqueId='changed';Number=15;Size=72GB}[$k]
    $blocked=$false
    try {Assert-SameDisk $f $d 40GB 4} catch {$blocked=$true}
    if(-not $blocked){throw "Identity mismatch $k"}
    $tests++
}
if(-not (Test-WifiSetting 'fixture' 'test-example') -or (Test-WifiSetting '' 'test-example') -or (Test-WifiSetting 'fixture' 'short')){throw 'Invalid settings checks'}
$wired=[pscustomobject]@{hostname='carrot-jetson-aabbccdd';wifi_enabled=$false;ssid='';password=$null}
if((Get-SetupObject $wired).Count -ne 1){throw 'Unexpected wired field'}
$hotspot=[pscustomobject]@{hostname='carrot-jetson-aabbccdd';wifi_enabled=$true;ssid='시험 네트워크';password=(ConvertTo-SecureString 'temporary-only' -AsPlainText -Force)}
$hotspot | Export-Clixml -LiteralPath (Join-Path $Scratch 'settings.xml') -Encoding UTF8
$path=Write-PrivateSetup $Scratch
$obj=Get-Content -LiteralPath $path -Encoding UTF8 -Raw |ConvertFrom-Json
if($obj.hostname -ne $wired.hostname -or $obj.wifi.ssid -ne $hotspot.ssid -or $obj.wifi.password -ne 'temporary-only'){throw 'Network payload mismatch'}
if(@($obj.PSObject.Properties.Name | Where-Object {$_ -notin @('hostname','wifi')}).Count){throw 'Unexpected private field'}
if((Get-Content -LiteralPath (Join-Path $Scratch 'settings.xml') -Raw) -match 'temporary-only'){throw 'Plaintext password persisted'}
$check=$hotspot.PSObject.Copy()
foreach($bad in @('invalid','carrot-sv-aabbccdd','carrot-jetson-aabbccd','carrot-jetson-aabbccdd0','carrot-jetson-aabbccdg',"carrot-jetson-aabbccdd`n",'carrot-jetson-AABBCCDD')){
    $check.hostname=$bad
    $rejected=$false
    try{$null=Get-SetupObject $check}catch{$rejected=$true}
    if(-not $rejected){throw 'Invalid hostname accepted'}
}
function Read-Host {param([string]$Prompt);return '2'}
$private=Join-Path $Scratch 'clean'
$first=Initialize-PcSettings $private
$second=Initialize-PcSettings $private
foreach($value in $first,$second){
    if($value.hostname -cnotmatch '\Acarrot-jetson-[0-9a-f]{8}\z'){throw 'Unexpected generated hostname'}
}
if($first.hostname -eq $second.hostname -or $second.wifi_enabled){throw 'Stale settings'}
$plain=Write-PrivateSetup $private
$network=Get-Content -LiteralPath $plain -Encoding UTF8 -Raw |ConvertFrom-Json
if(@($network.PSObject.Properties.Name).Count -ne 1 -or $network.hostname -ne $second.hostname){throw 'Unexpected setup'}
if(@(Get-ChildItem -LiteralPath $private -Force).Count -ne 2){throw 'Unexpected credentials created'}
# Resolve a saved name without contacting a real device.
function Read-Host {param([string]$Prompt);return ''}
function Invoke-RestMethod {
    param($Method,$Uri,$TimeoutSec,$MaximumRedirection)
    $script:requested=$Uri
    return @{n16_component=$true;installed='fixture'}
}
foreach($hostname in @($second.hostname,'carrot-sv-aabbccdd')){
    $script:requested=$null
    [pscustomobject]@{hostname=$hostname} | Export-Clixml -LiteralPath (Join-Path $private 'settings.xml') -Encoding UTF8
    Open-JetsonConnection $private
    if($script:requested -cne ('http://'+$hostname+'.local:8787/api/update')){throw 'Unexpected viewer address'}
}
$release=Get-Content -LiteralPath (Join-Path $lib 'release.json') -Raw -Encoding UTF8 |ConvertFrom-Json
foreach($script in 'launcher.ps1','prepare.py','write_ssd.ps1'){
    if(-not (Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $lib $script)).Contains($release.image_sha256)){throw 'Missing hash pin'}
}
[pscustomobject]@{powershell=$PSVersionTable.PSVersion.ToString();parser_files=$syntax;disk_guards=$tests;hostnames='carrot-jetson (8 hex), legacy lookup, 7 invalid inputs';settings='wired and hotspot';pc_credential_files=0;disk_write=$false;version=$release.version} | ConvertTo-Json