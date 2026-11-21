# Empaqueta lo necesario para Cronos en lsc5_cronos.zip (sin dataset, sin .git, sin versiones viejas).
# Uso (en tu PC, desde la carpeta del repo):  powershell -ExecutionPolicy Bypass -File cronos\empaquetar.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$stage = Join-Path $env:TEMP "lsc5_stage"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force "$stage\lsc5" | Out-Null
$items = @("lsc5", "cronos", "notebook_parts", "pruebas\tests", "pruebas\experimentos", "documentos",
           "outputs\models", "entregables\submission.csv",
           "train_final.py", "validate_cronos.py", "predecir.py", "README.md", "build_notebook.py", "LSC5_solucion.ipynb",
           "requirements.txt")
foreach ($it in $items) {
    $dst = Join-Path "$stage\lsc5" $it
    New-Item -ItemType Directory -Force (Split-Path -Parent $dst) | Out-Null
    Copy-Item -Recurse -Force $it $dst
}
Get-ChildItem -Recurse -Directory "$stage\lsc5" -Filter "__pycache__" | Remove-Item -Recurse -Force
# modelos intermedios de las pruebas de estrés (se regeneran) y el HTML temporal del reporte
Remove-Item -Force -ErrorAction SilentlyContinue "$stage\lsc5\pruebas\experimentos\robustez\*.pt", "$stage\lsc5\documentos\REPORTE_TECNICO.html"
New-Item -ItemType File -Force "$stage\lsc5\logs\.keep" | Out-Null   # Slurm escribe aquí los .out
# Linux exige fin de línea LF en los scripts de shell
Get-ChildItem -Recurse "$stage\lsc5\cronos" -Include *.sh, *.sbatch | ForEach-Object {
    $t = [IO.File]::ReadAllText($_.FullName) -replace "`r`n", "`n"
    [IO.File]::WriteAllText($_.FullName, $t, (New-Object Text.UTF8Encoding $false))
}
$zip = Join-Path $root "lsc5_cronos.zip"
if (Test-Path $zip) { Remove-Item -Force $zip }
# ZipFile con rutas "/" (Compress-Archive de PowerShell 5.1 usa "\" y unzip de Linux se queja)
Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
$fs = [IO.File]::Open($zip, [IO.FileMode]::Create)
$za = New-Object IO.Compression.ZipArchive($fs, [IO.Compression.ZipArchiveMode]::Create)
Get-ChildItem -Recurse -File $stage | ForEach-Object {
    $rel = $_.FullName.Substring($stage.Length + 1) -replace "\\", "/"
    [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($za, $_.FullName, $rel) | Out-Null
}
$za.Dispose(); $fs.Dispose()
Remove-Item -Recurse -Force $stage
"Listo: $zip ($([math]::Round((Get-Item $zip).Length / 1MB, 1)) MB)"
