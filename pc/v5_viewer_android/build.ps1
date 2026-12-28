param([Parameter(Mandatory=$true)][string]$Out,[string]$SigningKeystore,[string]$KeyAlias,[string]$ViewSource)
$ErrorActionPreference='Stop'
$sdk=if($env:ANDROID_HOME){$env:ANDROID_HOME}else{'C:\Users\goodman\AppData\Local\Android\Sdk'}
$jdk=if($env:JAVA_HOME){$env:JAVA_HOME}else{'C:\Program Files\Android\Android Studio\jbr'}
$bt=Join-Path $sdk 'build-tools\36.0.0'
$android=Join-Path $sdk 'platforms\android-36\android.jar'
New-Item -ItemType Directory -Force -Path $Out,(Join-Path $Out 'classes'),(Join-Path $Out 'dex') | Out-Null
function Native([string]$exe,[string[]]$params){ & $exe @params;if($LASTEXITCODE -ne 0){throw "$exe failed"} }
$sources=@(Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'src') -Recurse -Filter '*.java' | ForEach-Object FullName)
Native "$jdk\bin\javac.exe" (@('--release','8','-encoding','UTF-8','-cp',$android,'-d',"$Out\classes")+$sources)
Native "$jdk\bin\jar.exe" @('--create','--file',"$Out\app.jar",'-C',"$Out\classes",'.')
Native "$jdk\bin\java.exe" @('-cp',"$bt\lib\d8.jar",'com.android.tools.r8.D8','--lib',$android,'--min-api','26','--output',"$Out\dex","$Out\app.jar")
Native "$bt\aapt.exe" @('package','-f','-M',"$PSScriptRoot\AndroidManifest.xml",'-S',"$PSScriptRoot\res",'-I',$android,'-F',"$Out\unsigned.apk")
Add-Type -AssemblyName System.IO.Compression,System.IO.Compression.FileSystem
$zip=[IO.Compression.ZipFile]::Open("$Out\unsigned.apk",[IO.Compression.ZipArchiveMode]::Update)
try{
 [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip,"$Out\dex\classes.dex",'classes.dex')|Out-Null
 if(!$ViewSource){$ViewSource=Join-Path $PSScriptRoot '..\..\openpilot\selfdrive\turnlab'}
 foreach($asset in 'viewer.mjs','viewer.css','viewer.html'){
   [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip,(Join-Path $ViewSource $asset),"assets/$asset")|Out-Null
 }
}finally{$zip.Dispose()}
Native "$bt\zipalign.exe" @('-f','4',"$Out\unsigned.apk","$Out\aligned.apk")
if($SigningKeystore){
 if(!$KeyAlias -or !$env:V5_STORE_PASSWORD){throw 'Signing requires KeyAlias and V5_STORE_PASSWORD.'}
 Native "$jdk\bin\java.exe" @('-jar',"$bt\lib\apksigner.jar",'sign','--ks',$SigningKeystore,'--ks-key-alias',$KeyAlias,'--ks-pass','env:V5_STORE_PASSWORD','--out',"$Out\CarrotV5Viewer-0.3.0.apk","$Out\aligned.apk")
 Native "$jdk\bin\java.exe" @('-jar',"$bt\lib\apksigner.jar",'verify','--verbose','--print-certs',"$Out\CarrotV5Viewer-0.3.0.apk")
}
