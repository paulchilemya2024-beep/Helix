param([ValidateSet('Debug','Release')][string]$Configuration = 'Debug')
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$out = Join-Path $root "build/$Configuration"
New-Item -ItemType Directory -Force $out | Out-Null
$compiler = (Get-Command g++ -ErrorAction Stop).Source
$flags = @('-std=c++20', '-Wall', '-Wextra', '-Wpedantic', '-pthread', '-I', (Join-Path $root 'include'))
if ($Configuration -eq 'Release') { $flags += @('-O3', '-DNDEBUG') }
else { $flags += @('-O0', '-g') }
$sources = @('src/buffer.cpp', 'src/tensor.cpp', 'src/cpu.cpp', 'src/cpu_optimized.cpp') | ForEach-Object { Join-Path $root $_ }
foreach ($target in @(
    @{name='helix_tests'; main='tests/tests.cpp'},
    @{name='helix_demo'; main='examples/demo.cpp'},
    @{name='helix_benchmark'; main='examples/benchmark.cpp'}
)) {
    $output = Join-Path $out ($target.name + '.exe')
    & $compiler @flags @sources (Join-Path $root $target.main) '-o' $output
    if ($LASTEXITCODE -ne 0) { throw "Build failed: $($target.name)" }
}
& (Join-Path $out 'helix_tests.exe')
if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
