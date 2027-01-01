param(
    [string]$PythonRoot = "$env:LOCALAPPDATA\Programs\Python\Python313",
    [string]$Architecture = "gfx1151"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$sp = Join-Path $PythonRoot "Lib\site-packages"
$core = Join-Path $sp "_rocm_sdk_core\bin"
$devel = Join-Path $sp "_rocm_sdk_devel"
$compiler = Join-Path $PythonRoot "Scripts\hipcc.exe"
if (!(Test-Path -LiteralPath $compiler)) { throw "hipcc not found: $compiler" }
if (!(Test-Path -LiteralPath "$core\amdhip64_7.dll")) { throw "ROCm core runtime not found: $core" }
$out = New-Item -ItemType Directory -Path (Join-Path $root "data\bin") -Force
$env:PATH = "$PythonRoot\Scripts;$PythonRoot;$core;$devel\bin;$devel\lib\llvm\bin;" + $env:PATH
# Windows resolves app-local DLLs before System32. Link, do not replicate, the
# selected ROCm user-space runtime; never overwrite a different version.
Get-ChildItem -LiteralPath $core -Filter '*.dll' | ForEach-Object {
    $dest = Join-Path $out.FullName $_.Name
    if (Test-Path -LiteralPath $dest) {
        if ((Get-FileHash -LiteralPath $dest).Hash -ne (Get-FileHash -LiteralPath $_.FullName).Hash) {
            throw "Mismatched existing runtime DLL: $dest; choose a clean data/bin directory."
        }
    } else {
        New-Item -ItemType HardLink -Path $dest -Target $_.FullName | Out-Null
    }
}
& $compiler -x hip -O3 -ffast-math -std=c++17 "--offload-arch=$Architecture" -D_CRT_SECURE_NO_WARNINGS (Join-Path $root "offline\cloud.cu") -o (Join-Path $out.FullName "cloud-hip.exe")
if ($LASTEXITCODE -ne 0) { throw "HIP build failed: $LASTEXITCODE" }
Get-Item -LiteralPath (Join-Path $out.FullName "cloud-hip.exe") | Select-Object FullName,Length,LastWriteTime
