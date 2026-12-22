param(
    [ValidateSet('Historical','HistoricalSizing','Manuscript','H4Stored','H4Intervals','H4Spot','H4Full','H4Inventory')]
    [string]$Mode='Manuscript',
    [string]$Python='python',
    [string]$DataRoot,
    [string]$AssetRoot=$PSScriptRoot,
    [ValidateRange(1,16)][int]$Workers=8,
    [ValidateSet(1,2,4,8,16,32)][int]$Tile=32,
    [switch]$Download
)
$ErrorActionPreference='Stop'
$clock=[Diagnostics.Stopwatch]::StartNew()
$root=$PSScriptRoot
function Run-Step([int]$Percent,[string]$Label,[string[]]$Arguments) {
    $remaining=if($Percent -gt 0) { $clock.Elapsed.TotalSeconds * (100-$Percent)/$Percent } else { 0 }
    $end=if($Percent -gt 0) { ('{0:N1}s' -f $remaining) } else { 'pending' }
    $status='[ECHO] {0:HH:mm:ss} {1}% | elapsed {2} | ETA {3} | {4}' -f (Get-Date),$Percent,$clock.Elapsed.ToString('hh\:mm\:ss'),$end,$Label
    Write-Host $status
    Write-Progress -Activity 'CPIKFRPWD reproduction' -PercentComplete $Percent -Status $status
    & $Python -B @Arguments | ForEach-Object {
        $line=[string]$_
        Write-Host $line
        if($line -match '\[ECHO\].*?([0-9]+(?:\.[0-9]+)?)%') {
            $localPercent=[math]::Min(100,[double]$Matches[1])
            Write-Progress -Id 2 -ParentId 0 -Activity $Label -PercentComplete $localPercent -Status $line
        }
    }
    if($LASTEXITCODE -ne 0) { throw "Reproduction stopped at $Label (exit code $LASTEXITCODE)." }
    Write-Progress -Id 2 -Activity $Label -Completed
}

Push-Location -LiteralPath $root
try {
    $localTemp=Join-Path $root 'replay/temp'
    $null=New-Item -ItemType Directory -Path $localTemp -Force
    $env:TEMP=$env:TMP=$localTemp
    $env:TORCH_HOME=Join-Path $localTemp 'torch'
    $env:MPLCONFIGDIR=Join-Path $localTemp 'matplotlib'
    $env:CUDA_CACHE_PATH=Join-Path $localTemp 'cuda'
    Run-Step 0 'Check and unpack the release inputs' @('materialize_data.py')
    switch ($Mode) {
        {$_ -in 'Historical','HistoricalSizing'} {
            $command=@('historical/primary/reproduce_primary.py','--output','replay/historical')
            if($Mode -eq 'HistoricalSizing') { $command+= '--sizing' }
            Run-Step 15 'Rebuild five historical decisions and the external audit' $command
        }
        'Manuscript' {
            Run-Step 25 'Recalculate the manuscript tables and plotted data' @('verify.py','--output','replay/manuscript.json')
        }
        {$_ -in 'H4Stored','H4Intervals'} {
            Run-Step 15 'Refit all H4 predictions and count the stored evaluation events' @('h4/refit_h4.py','both','--source','stored','--tile',"$Tile")
            if($Mode -eq 'H4Intervals') {
                Run-Step 70 'Regenerate component intervals' @('h4/verify_components.py','--source','stored','--tile',"$Tile")
            }
        }
        {$_ -in 'H4Spot','H4Full','H4Inventory'} {
            if(-not $DataRoot) { throw 'Supply a shared photo directory with -DataRoot.' }
            $scope=if($Mode -eq 'H4Spot'){'spot'}else{'full'}
            $prepare=@('h4/prepare_h4.py','--data-root',$DataRoot,'--scope',$scope,'--workers',"$Workers")
            if($Mode -ne 'H4Inventory') { $prepare+=@('--asset-root',$AssetRoot) }
            if($Download) { $prepare+='--download' }
            elseif($Mode -ne 'H4Inventory'){ $prepare+='--size-only' }
            Run-Step 5 'Verify original image bytes and pinned detector assets' $prepare
            if($Mode -ne 'H4Inventory'){
                $raw=@('h4/raw/replay_raw.py','--project-root',$AssetRoot,'--data-root',$DataRoot,'--workers',"$Workers")
                if($Mode -eq 'H4Spot') {
                    Run-Step 25 'Extract spot features and regenerate event bits' ($raw+@('--spot-check','--destination','h4/raw/replay_spot'))
                    if(Test-Path -LiteralPath 'h4/raw/STOP') { throw 'Paused. Remove h4/raw/STOP before resuming.' }
                }
                else {
                    Run-Step 20 'Extract the fitting and calibration image arrays' ($raw+@('--fit-only'))
                    if(Test-Path -LiteralPath 'h4/raw/STOP') { throw 'Paused. Remove h4/raw/STOP before resuming.' }
                    Run-Step 40 'Fit both H4 priors and save the calibration predictions' @('h4/refit_h4.py','fit','--source','raw','--tile',"$Tile")
                    Run-Step 55 'Regenerate the V1 and V2 evaluation event bits' $raw
                    if(Test-Path -LiteralPath 'h4/raw/STOP') { throw 'Paused. Remove h4/raw/STOP before resuming.' }
                    Run-Step 85 'Independently count the V1 and V2 events and decide H4' @('h4/refit_h4.py','evaluate','--source','raw','--tile',"$Tile")
                    Run-Step 92 'Regenerate component intervals from the original photographs' @('h4/verify_components.py','--source','raw','--tile',"$Tile")
                }
            }
        }
    }
    Write-Host ('[ECHO] {0:HH:mm:ss} 100% | elapsed {1} | ETA 0s | {2} complete' -f (Get-Date),$clock.Elapsed.ToString('hh\:mm\:ss'),$Mode)
}
finally {
    Write-Progress -Activity 'CPIKFRPWD reproduction' -Completed
    Pop-Location
}
