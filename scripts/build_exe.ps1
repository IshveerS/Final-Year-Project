# PowerShell helper to create a single-file executable using PyInstaller (Windows)
# Usage: run from the project root with your virtualenv activated.

if (-not (Get-Command pyinstaller -ErrorAction SilentlyContinue)) {
    Write-Host "PyInstaller not found in current environment — installing..."
    python -m pip install pyinstaller
}

# Adjust these paths if your assets or templates are in different locations.
$assets = "assets;assets"
# PyInstaller expects add-data values differently on Windows: <SRC>;<DEST>
pyinstaller --noconfirm --onefile --add-data "$assets" --name bc_sls main.py

Write-Host "Build finished. Look for dist\bc_sls.exe"