param([string]$Sdk="C:\VulkanSDK\1.4.370.0")
$ErrorActionPreference="Stop"
$root=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$out=New-Item -ItemType Directory -Force (Join-Path $root "data\bin\vulkan")
foreach ($src in Get-ChildItem -LiteralPath $PSScriptRoot -Filter '*.comp'){
 & "$Sdk\Bin\glslc.exe" -O --target-env=vulkan1.2 "-I$PSScriptRoot" $src.FullName -o (Join-Path $out $($src.BaseName+".spv"))
 if($LASTEXITCODE -ne 0){throw "SPIR-V compile failed: $src"}
 & "$Sdk\Bin\spirv-val.exe" --target-env vulkan1.2 (Join-Path $out $($src.BaseName+".spv"))
 if($LASTEXITCODE -ne 0){throw "SPIR-V validation failed: $src"}
}
$vswhere="${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs=& $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if(!$vs){throw "Visual Studio C++ tools required"}
$vcvars=Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
$src=Join-Path $PSScriptRoot "cloud_vk.cpp"
$exe=Join-Path $root "data\bin\cloud-vulkan.exe"
$clcmd='call "'+$vcvars+'" && cl /nologo /O2 /EHsc /std:c++17 /D_CRT_SECURE_NO_WARNINGS /I"'+$Sdk+'\Include" /Fo"'+(Join-Path $out 'cloud_vk.obj')+'" "'+$src+'" /Fe"'+$exe+'" /link /LIBPATH:"'+$Sdk+'\Lib" vulkan-1.lib'
& cmd.exe /d /s /c $clcmd
if($LASTEXITCODE -ne 0){throw "C++ build failed"}
Get-Item -LiteralPath $exe
