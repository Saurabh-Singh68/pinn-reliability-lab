$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$repoDir = Join-Path $PSScriptRoot 'PINNacle'
$toolDir = Join-Path $PSScriptRoot 'tooling'
$uvExe = Join-Path $toolDir 'bin\uv.exe'
$pythonExe = Join-Path $PSScriptRoot 'python\cpython-3.9.25-windows-x86_64-none\python.exe'
$venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$env:UV_CACHE_DIR = Join-Path $PSScriptRoot 'uv-cache'
if (-not (Test-Path $repoDir)) {
    git clone --depth 1 https://github.com/i207M/PINNacle.git $repoDir
    if ($LASTEXITCODE -ne 0) { throw 'PINNacle clone failed.' }
}
git -C $repoDir fetch --depth 1 origin 6f8d69c9c84c41d19644e4ceebdc64c4a11d3adf
if ($LASTEXITCODE -ne 0) { throw 'Could not fetch the recorded PINNacle commit.' }
git -C $repoDir checkout 6f8d69c9c84c41d19644e4ceebdc64c4a11d3adf
if ($LASTEXITCODE -ne 0) { throw 'Could not select the recorded PINNacle commit.' }
if (-not (Test-Path $uvExe)) {
    python -m pip install --target $toolDir uv
    if ($LASTEXITCODE -ne 0) { throw 'Could not install project-local uv.' }
}
if (-not (Test-Path $pythonExe)) {
    & $uvExe python install 3.9.25 --install-dir (Join-Path $PSScriptRoot 'python')
    # On Windows without symlink privileges uv may report a link-directory error
    # after it has extracted the managed Python. Validate the explicit interpreter below.
    if ($LASTEXITCODE -ne 0 -and -not (Test-Path $pythonExe)) { throw 'Managed Python download/extraction failed.' }
}
if (-not (Test-Path $pythonExe)) { throw 'Managed Python 3.9.25 was not extracted.' }
if (-not (Test-Path $venvPython)) {
    & $uvExe venv (Join-Path $PSScriptRoot '.venv') --python $pythonExe
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the project-local environment.' }
}
& $uvExe pip install --python $venvPython -r (Join-Path $PSScriptRoot 'requirements-lock-py39.txt')
if ($LASTEXITCODE -ne 0) { throw 'Could not install the locked benchmark packages.' }
python (Join-Path $PSScriptRoot 'prepare_pinnacle_runner.py')
if ($LASTEXITCODE -ne 0) { throw 'Could not generate the Burgers-only runner.' }
Write-Output 'PINNacle project-local environment is ready.'
