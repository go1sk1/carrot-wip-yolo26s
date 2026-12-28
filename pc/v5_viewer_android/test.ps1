param([Parameter(Mandatory=$true)][string]$Out,[Parameter(Mandatory=$true)][string]$SigningKeystore,[Parameter(Mandatory=$true)][string]$KeyAlias,[string]$Serial)
$ErrorActionPreference='Stop'

$j=if($env:JAVA_HOME){Join-Path $env:JAVA_HOME 'bin'}else{'C:\Program Files\Android\Android Studio\jbr\bin'}
$sdk=if($env:ANDROID_HOME){$env:ANDROID_HOME}else{'C:\Users\goodman\AppData\Local\Android\Sdk'}
$bt="$sdk\build-tools\36.0.0"
$android="$sdk\platforms\android-36\android.jar"
New-Item -ItemType Directory -Force -Path "$out\classes","$out\dex" | Out-Null
function Native([string]$exe,[string[]]$params){ & $exe @params; if($LASTEXITCODE -ne 0){throw "$exe failed"} }
$manifest='<manifest xmlns:android="http://schemas.android.com/apk/res/android" package="kr.carrot.v5viewer.tests"><uses-sdk android:minSdkVersion="26" android:targetSdkVersion="35"/><application android:label="Direct comparison tests" android:usesCleartextTraffic="true"/><instrumentation android:name="kr.carrot.v5viewer.V5Instrumentation" android:targetPackage="kr.carrot.v5viewer"/></manifest>'
[IO.File]::WriteAllText("$out\AndroidManifest.xml",$manifest,[Text.UTF8Encoding]::new($false))
Native "$j\javac.exe" @('--release','8','-encoding','UTF-8','-cp',$android,'-d',"$out\classes","$PSScriptRoot/tests/V5Instrumentation.java")
Native "$j\jar.exe" @('--create','--file',"$out\tests.jar",'-C',"$out\classes",'.')
Native "$j\java.exe" @('-cp',"$bt\lib\d8.jar",'com.android.tools.r8.D8','--lib',$android,'--min-api','26','--output',"$out\dex","$out\tests.jar")
Native "$bt\aapt.exe" @('package','-f','-M',"$out\AndroidManifest.xml",'-I',$android,'-F',"$out\tests-unsigned.apk")
Add-Type -AssemblyName System.IO.Compression,System.IO.Compression.FileSystem
$zip=[IO.Compression.ZipFile]::Open("$out\tests-unsigned.apk",[IO.Compression.ZipArchiveMode]::Update)
try{[IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip,"$out\dex\classes.dex",'classes.dex')|Out-Null}finally{$zip.Dispose()}
Native "$bt\zipalign.exe" @('-f','4',"$out\tests-unsigned.apk","$out\tests-aligned.apk")
if(!$SigningKeystore -or !$env:V5_STORE_PASSWORD){throw 'Existing release key and V5_STORE_PASSWORD are required.'}
Native "$j\java.exe" @('-jar',"$bt\lib\apksigner.jar",'sign','--ks',$SigningKeystore,'--ks-key-alias',$KeyAlias,'--ks-pass','env:V5_STORE_PASSWORD','--out',"$out\tests.apk","$out\tests-aligned.apk")

if($Serial){ Native "$sdk\platform-tools\adb.exe" @('-s',$Serial,'install','-r',"$Out\tests.apk"); Native "$sdk\platform-tools\adb.exe" @('-s',$Serial,'shell','am','instrument','-w','kr.carrot.v5viewer.tests/kr.carrot.v5viewer.V5Instrumentation') }
