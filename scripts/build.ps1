<#
.SYNOPSIS
  Builds Sweet IME and stages a distributable tree in dist\.

  dist\{x64,x86}\sweet_tsf.dll (the registered entry DLL),
  dist\{x64,x86}\sweet_tsf_core-<version>-<hash>.dll and core.txt naming it (the
  core the entry DLL loads; running apps switch to a new one on focus),
  dist\system.dict,
  dist\sweet-settings.exe, dist\sweet-server.exe, dist\tools\sweet-zenz-pack.exe,
  dist\get-zenz.ps1, dist\licenses\*
  dist\sweet-core-server.exe, dist\sweet-core-broker.exe, dist\core-mode.txt

  By default the installer is out\SweetIME-Setup.exe and core-mode.txt
  selects the AppContainer core broker (legacy mode token `wai`). Pass -NoWai to build
  out\SweetIME-Setup-NoWai.exe with the medium-IL core (`remote`).

  The zenz neural model is NOT bundled (it is CC BY-SA 4.0); users fetch
  it themselves with get-zenz.ps1.
#>
param(
    [switch]$Wai,
    [switch]$NoWai,
    [string]$MozcData = "$PSScriptRoot\..\third_party\mozc-data\src\data\dictionary_oss",
    [string]$Dictionary = '',
    [string]$CargoConfig = ''
)
$ErrorActionPreference = 'Stop'
if ($Wai -and $NoWai) {
    throw 'Specify either -Wai or -NoWai, not both.'
}
$root = (Resolve-Path "$PSScriptRoot\..").Path
$dist = Join-Path $root 'dist'
$env:Path += ";$env:USERPROFILE\.cargo\bin"
$cargoOptions = @()
if ($CargoConfig) {
    $cargoOptions = @('--config', (Resolve-Path -LiteralPath $CargoConfig).Path)
}

Push-Location $root
$stagedDict = $null
try {
    $dictSource = $null
    if ($Dictionary) {
        if (-not (Test-Path -LiteralPath $Dictionary)) { throw "Dictionary not found: $Dictionary" }
        $dictSource = (Resolve-Path -LiteralPath $Dictionary).Path
        $distPrefix = $dist.TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar
        if ($dictSource.StartsWith($distPrefix, [StringComparison]::OrdinalIgnoreCase)) {
            $stagedDict = Join-Path ([IO.Path]::GetTempPath()) ("sweet-ime-dict-" + [Guid]::NewGuid() + '.dict')
            Copy-Item -LiteralPath $dictSource -Destination $stagedDict
            $dictSource = $stagedDict
        }
    }

    $x64Packages = @('-p', 'sweet-tsf', '-p', 'sweet-tsf-shim', '-p', 'sweet-zenz', '-p', 'sweet-settings', '-p', 'sweet-server', '-p', 'sweet-installer', '-p', 'sweet-core-server', '-p', 'sweet-core-broker')
    if (-not $dictSource) {
        $x64Packages += @('-p', 'sweet-dictc')
    }
    cargo @cargoOptions build --locked --release @x64Packages
    if ($LASTEXITCODE) { throw 'x64 build failed' }
    cargo @cargoOptions build --locked --release -p sweet-tsf -p sweet-tsf-shim --target i686-pc-windows-msvc
    if ($LASTEXITCODE) { throw 'x86 build failed' }

    if (Test-Path -LiteralPath $dist) {
        $staging = Get-Item -LiteralPath $dist -Force
        if ($staging.FullName -ne $dist -or !$staging.PSIsContainer -or
            ($staging.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Invalid staging directory: $dist"
        }
        Remove-Item -LiteralPath $dist -Recurse -Force
    }
    New-Item -ItemType Directory -Force "$dist\x64", "$dist\x86", "$dist\tools", "$dist\licenses" | Out-Null
    $version = ((cargo metadata --locked --no-deps --format-version 1 | ConvertFrom-Json).packages |
        Where-Object name -EQ 'sweet-tsf').version
    if (!$version) { throw 'could not read the sweet-tsf version' }
    # A new core file name per build lets running applications load it
    # beside the old one; core.txt tells the entry DLL which to use. The
    # name carries a hash of the DLL, so a rebuild with the same version
    # still gets a new name (a loaded core cannot be replaced in place),
    # while an identical DLL keeps its name and causes no switch.
    foreach ($pair in @(@('x64', 'target\release'), @('x86', 'target\i686-pc-windows-msvc\release'))) {
        $arch, $out = $pair
        $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath "$out\sweet_tsf_core.dll").Hash.Substring(0, 12).ToLowerInvariant()
        $core = "sweet_tsf_core-$version-$hash.dll"
        Copy-Item "$out\sweet_tsf.dll" "$dist\$arch\"
        Copy-Item "$out\sweet_tsf_core.dll" "$dist\$arch\$core"
        [IO.File]::WriteAllText("$dist\$arch\core.txt", $core)
    }
    Copy-Item target\release\sweet-zenz-pack.exe "$dist\tools\"
    Copy-Item target\release\sweet-settings.exe "$dist\"
    Copy-Item target\release\sweet-server.exe "$dist\"
    Copy-Item target\release\sweet-core-server.exe "$dist\"
    Copy-Item target\release\sweet-core-broker.exe "$dist\"
    Copy-Item scripts\get-zenz.ps1 "$dist\"

    if ($dictSource) {
        Copy-Item -LiteralPath $dictSource "$dist\system.dict"
    } else {
        & "$PSScriptRoot\build-dictionary.ps1" -MozcData $MozcData -Output "$dist\system.dict" -Compiler target\release\sweet-dictc.exe
    }
    Copy-Item LICENSE "$dist\licenses\sweet-ime.txt"
    Copy-Item (Join-Path $MozcData 'README.txt') "$dist\licenses\dictionary-oss.txt"
    Copy-Item assets\licenses\english-words.txt "$dist\licenses\english-words.txt"
    Copy-Item assets\licenses\sudachidict.txt "$dist\licenses\sudachidict.txt"
    Copy-Item assets\licenses\gemoji.txt "$dist\licenses\gemoji.txt"
    Copy-Item assets\licenses\emoji-data.txt "$dist\licenses\emoji-data.txt"
    Copy-Item assets\licenses\lucide.txt "$dist\licenses\lucide.txt"
    Copy-Item assets\licenses\libcrux-ml-dsa.txt "$dist\licenses\libcrux-ml-dsa.txt"

    Get-ChildItem -Recurse $dist | Where-Object { -not $_.PSIsContainer } |
        Format-Table FullName, Length -AutoSize

    # core-mode.txt selects the WAI broker + AppContainer core by default, or
    # the medium-IL server when -NoWai is requested.
    $useWai = -not $NoWai
    $coreMode = if ($useWai) { 'wai' } else { 'remote' }
    [IO.File]::WriteAllText("$dist\core-mode.txt", "$coreMode`n")
    $setupName = if ($NoWai) { 'SweetIME-Setup-NoWai.exe' } else { 'SweetIME-Setup.exe' }

    # Single-file graphical installer.
    New-Item -ItemType Directory -Force out | Out-Null
    & target\release\sweet-setup.exe --bundle $dist "out\$setupName" | Out-Host
    if ($LASTEXITCODE) { throw 'installer bundle failed' }
    & "out\$setupName" --verify | Out-Null
    if ($LASTEXITCODE) { throw 'installer verification failed' }
    Write-Host "Installer: $root\out\$setupName"
} finally {
    if ($stagedDict -and (Test-Path -LiteralPath $stagedDict)) {
        Remove-Item -LiteralPath $stagedDict -Force -ErrorAction SilentlyContinue
    }
    Pop-Location
}
