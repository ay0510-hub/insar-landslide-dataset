$state = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'status.json') -Raw | ConvertFrom-Json
$processId = if ($state.worker) { $state.worker } elseif ($state.queue_pid) { $state.queue_pid } else { $state.pid }
$alive = [bool](Get-Process -Id $processId -ErrorAction SilentlyContinue)
Write-Output "$PSScriptRoot   stage=$($state.stage)   job=$($state.job)   pid=$processId   active=$alive"
$rows = foreach ($item in (Import-Csv -LiteralPath (Join-Path $PSScriptRoot 'run_manifest.csv'))) {
    $dir = $item.output_dir
    $csv = Join-Path $dir 'results.csv'
    $last = if (Test-Path -LiteralPath $csv) {Import-Csv -LiteralPath $csv | Select-Object -Last 1}
    $stage = if (Test-Path -LiteralPath (Join-Path $dir 'eval_test/summary.json')) {'exported'}
        elseif ($state.job -eq $item.run_id) {$state.stage}
        elseif (Test-Path -LiteralPath (Join-Path $dir 'DONE.json')) {'trained'}
        elseif ($last) {'partial'} else {'waiting'}
    [pscustomobject]@{ID=$item.run_id; Model=$item.variant; Seed=$item.seed; Epoch="$([int]$last.epoch)/$($item.epochs)"; Stage=$stage; Val_mAP50_95=$last.'metrics/mAP50-95(B)'}
}
$rows | Format-Table -AutoSize
if ($state.failed) { Write-Output "Failed jobs $($state.failed -join ', ')" }
if ($state.reason) { Write-Output $state.reason }
