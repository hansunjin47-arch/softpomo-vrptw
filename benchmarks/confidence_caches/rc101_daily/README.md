# RC101 daily CV 0.2 confidence caches

These archives contain the Raw training inputs from the instance-level experiment (daily-v1, seed 46, Train80). Each contains 80 scenario confidence files, groups.json, split.json and 59 GPT-5.4 request / response / raw_response records. Both weights use the same daily distribution. Test-only requests may still require additional calls.

Run from the repository root in PowerShell. The default restores both weights. Existing files are preserved.

```powershell
$source = 'benchmarks/confidence_caches/rc101_daily'
$target = 'soft_pomo/rc101_daily'
$manifest = Get-Content "$source/manifest.json" -Raw | ConvertFrom-Json
foreach ($weight in '5','2.5') {
    $file = "cache_$weight.zip"
    if ((Get-FileHash "$source/$file").Hash -ne $manifest.$file.archive_sha256) {
        throw "Checksum mismatch for $file"
    }
    python -c "import pathlib,sys,zipfile; z=zipfile.ZipFile(sys.argv[1]); root=pathlib.Path(sys.argv[2]); conflicts=[n for n in z.namelist() if (root/n).exists() and (root/n).read_bytes()!=z.read(n)]; sys.exit('Conflicting local cache files') if conflicts else z.extractall(root,[n for n in z.namelist() if not (root/n).exists()])" "$source/$file" $target
    if ($LASTEXITCODE) { throw "Restore failed for $file" }
}
```

The training hash in manifest.json is SHA-256 over the concatenated confidence JSON bytes in split.json train order. The original runner at d9c52be0 defaults to weight 5. For weight 2.5 use cache_2.5 and set both the objective and the request late_min to 2.5.
