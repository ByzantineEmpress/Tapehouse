$ErrorActionPreference = 'Stop'
$manifest = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'manifest.json') -Raw | ConvertFrom-Json
function Get-ArchiveChecksum([string]$path) {
    $hash = [Security.Cryptography.SHA256]::Create()
    $stream = [IO.File]::OpenRead($path)
    try {
        return [BitConverter]::ToString($hash.ComputeHash($stream)).Replace('-', '')
    } finally {
        $stream.Dispose()
        $hash.Dispose()
    }
}
function Get-ArchivePath([string]$name) {
    if ($name -notmatch '^(Original\.mkv|tape\.json|Clip-[0-9]+\.mp4)(\.part[0-9]+)?$') {
        throw 'Invalid archive filename'
    }
    return Join-Path $PSScriptRoot $name
}
foreach ($entry in $manifest) {
    $file = Get-ArchivePath $entry.file
    if (-not (Test-Path -LiteralPath $file)) {
        foreach ($piece in $entry.pieces) {
            if (-not (Test-Path -LiteralPath (Get-ArchivePath $piece))) { throw "Missing $piece. Copy all discs first." }
        }
        $temporary = "$file.$([Guid]::NewGuid()).partial"
        $outStream = [IO.File]::Open($temporary, [IO.FileMode]::CreateNew)
        try {
            foreach ($piece in $entry.pieces) {
                $source = [IO.File]::OpenRead((Get-ArchivePath $piece))
                try { $source.CopyTo($outStream) } finally { $source.Dispose() }
            }
        } finally { $outStream.Dispose() }
        if ((Get-ArchiveChecksum $temporary) -ne $entry.sha256) {
            throw "Checksum mismatch for $file"
        }
        [IO.File]::Move($temporary, $file)
    } elseif ((Get-ArchiveChecksum $file) -ne $entry.sha256) {
        throw "Checksum mismatch for $file"
    }
    if ($entry.directory) {
        if ($entry.directory -notmatch '^Clean-[0-9a-f]{8}$' -or $entry.file -notmatch '^Clip-[0-9]+\.mp4$') {
            throw 'Invalid clip folder'
        }
        $folder = Join-Path $PSScriptRoot $entry.directory
        [void][IO.Directory]::CreateDirectory($folder)
        $clip = Join-Path $folder $entry.file
        if (-not (Test-Path -LiteralPath $clip)) {
            [IO.File]::Copy($file, $clip)
        }
        if ((Get-ArchiveChecksum $clip) -ne $entry.sha256) { throw "Checksum mismatch for $clip" }
    }
    Write-Output "Verified $file"
}
