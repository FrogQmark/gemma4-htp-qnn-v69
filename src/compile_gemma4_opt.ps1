param(
    [string]$Shards = "1,2,3,4"
)
$ShardList = @($Shards -split ',' | ForEach-Object { [int]$_.Trim() })

$ErrorActionPreference = "Continue"
$QROOT = "G:\moto_temp\qnn_llm\qairt\2.32.0.250228"
$env:PATH = "G:\moto_temp\qnn_llm\.venv310\Scripts;$QROOT\bin\x86_64-windows-msvc;$QROOT\lib\x86_64-windows-msvc;$env:PATH"
$env:PYTHONPATH = "$QROOT\lib\python"
$env:TMPDIR = "E:\moto_temp\qnn_tmp"
$PY = "G:\moto_temp\qnn_llm\.venv310\Scripts\python.exe"
$CONV = "$QROOT\bin\x86_64-windows-msvc\qairt-converter"
$QUANT = "$QROOT\bin\x86_64-windows-msvc\qairt-quantizer"
$CBG = "$QROOT\bin\x86_64-windows-msvc\qnn-context-binary-generator.exe"
$W = "E:\moto_temp\qnn_tmp\g4_opt"
$OUT = "G:\moto_temp\qnn_llm\gemma4_e2b\ctx_v69_opt"
$BE = "G:\moto_temp\qnn_llm\src\htp_backend_g4_opt.json"
$EXP = "G:\moto_temp\qnn_llm\src\export_gemma4_opt.py"
$UNIFY = "G:\moto_temp\qnn_llm\src\unify_g4_shard.py"

New-Item -ItemType Directory -Force -Path $OUT | Out-Null
function Step($m) { Write-Host "### $(Get-Date -Format HH:mm:ss) $m" }
function Chk($w) { if ($LASTEXITCODE -ne 0) { throw "FAILED: $w (exit=$LASTEXITCODE)" } }

function Clean-ExternalWeights() {
    Get-ChildItem $W -File | Where-Object {
        $_.Name -like "layers.*" -or $_.Name -like "norm.*" -or $_.Name -like "lm_head.*" -or $_.Name -like "onnx__*"
    } | Remove-Item -Force -ErrorAction SilentlyContinue
}

function Dump-Enc($name, $cal, $ov, $mm) {
    Step "pass1 enc $name"
    & $PY $CONV --input_network "$W\$name.onnx" --quantization_overrides $ov -o "$W\${name}_p1.dlc" 2>&1 | Select-Object -Last 6
    Chk "p1 conv $name"
    $qa = @($QUANT, "--input_dlc", "$W\${name}_p1.dlc", "--input_list", $cal, "--act_bitwidth", "16", "--weights_bitwidth", "8", "--use_per_channel_quantization", "--dump_encoding_json", "-o", "$W\${name}_q1.dlc")
    if ($mm) { $qa += @("--restrict_quantization_steps", "-0x8000 0x7F7F") }
    & $PY @qa 2>&1 | Select-Object -Last 6
    Chk "p1 quant $name"
    Remove-Item -Force -ErrorAction SilentlyContinue "$W\${name}_p1.dlc", "$W\${name}_q1.dlc"
}

function Prep-Quant($name, $cal, $ov, $mm) {
    Step "pass2 convert+quant $name"
    & $PY $CONV --input_network "$W\$name.onnx" --quantization_overrides $ov -o "$W\$name.dlc" 2>&1 | Select-Object -Last 6
    Chk "conv $name"
    $qa = @($QUANT, "--input_dlc", "$W\$name.dlc", "--input_list", $cal, "--act_bitwidth", "16", "--weights_bitwidth", "8", "--use_per_channel_quantization", "-o", "$W\${name}_q.dlc")
    if ($mm) { $qa += @("--restrict_quantization_steps", "-0x8000 0x7F7F") }
    & $PY @qa 2>&1 | Select-Object -Last 6
    Chk "quant $name"
    Remove-Item -Force -ErrorAction SilentlyContinue "$W\$name.dlc"
}

foreach ($s in $ShardList) {
    if ($s -in 1, 2, 3) {
        if (-not ((Test-Path "$W\shard${s}_ar1.onnx") -and (Test-Path "$W\shard${s}_ar1_base_ov.json"))) {
            Step "export shard$s ar1"
            & $PY -u $EXP --stage "shard$s" --ar 1 2>&1
            Chk "export shard$s ar1"
        } else { Step "reusing existing export shard${s}_ar1" }
        if (-not ((Test-Path "$W\shard${s}_ar32.onnx") -and (Test-Path "$W\shard${s}_ar32_base_ov.json"))) {
            Step "export shard$s ar32"
            & $PY -u $EXP --stage "shard$s" --ar 32 2>&1
            Chk "export shard$s ar32"
        } else { Step "reusing existing export shard${s}_ar32" }

        Dump-Enc "shard${s}_ar1"  "$W\calib_s${s}_ar1.txt"  "$W\shard${s}_ar1_base_ov.json"  $true
        Dump-Enc "shard${s}_ar32" "$W\calib_s${s}_ar32.txt" "$W\shard${s}_ar32_base_ov.json" $true

        Step "unify shard$s"
        & $PY -u $UNIFY --shard $s 2>&1
        Chk "unify shard$s"

        Prep-Quant "shard${s}_ar1"  "$W\calib_s${s}_ar1.txt"  "$W\shard${s}_ar1_pass2_ov.json"  $true
        Prep-Quant "shard${s}_ar32" "$W\calib_s${s}_ar32.txt" "$W\shard${s}_ar32_pass2_ov.json" $true

        # Delete ONNX + external weights BEFORE CBG so E: has max headroom and CBG has clean RAM!
        Remove-Item -Force -ErrorAction SilentlyContinue "$W\shard${s}_ar1.onnx", "$W\shard${s}_ar32.onnx"
        Clean-ExternalWeights

        Step "compile shard${s}_v69.bin (weight-shared AR=1+AR=32)"
        & $CBG --backend QnnHtp.dll --model QnnModelDlc.dll --dlc_path "$W\shard${s}_ar1_q.dlc,$W\shard${s}_ar32_q.dlc" --config_file $BE --output_dir $OUT --binary_file "shard${s}_v69" 2>&1 | Select-Object -Last 8
        Chk "cbg shard$s"

        Remove-Item -Force -ErrorAction SilentlyContinue `
            "$W\shard${s}_ar1_q.dlc", "$W\shard${s}_ar32_q.dlc", `
            "$W\shard${s}_ar1_base_ov.json", "$W\shard${s}_ar32_base_ov.json", `
            "$W\shard${s}_ar1_pass2_ov.json", "$W\shard${s}_ar32_pass2_ov.json", `
            "$W\shard${s}_ar1_q1_encoding.json", "$W\shard${s}_ar32_q1_encoding.json"
    }
    elseif ($s -eq 4) {
        $needExp4 = -not ((Test-Path "$W\shard4_argmax.onnx") -and (Test-Path "$W\shard4_argmax_base_ov.json"))
        if ($needExp4) {
            Step "export shard4"
            & $PY -u $EXP --stage shard4 2>&1
            Chk "export shard4"
        } else {
            Step "reusing existing export for shard4"
        }

        Step "unify shard4"
        & $PY -u $UNIFY --shard 4 2>&1
        Chk "unify shard4"

        Prep-Quant "shard4_argmax" "$W\calib_s4.txt" "$W\shard4_argmax_pass2_ov.json" $false

        Remove-Item -Force -ErrorAction SilentlyContinue "$W\shard4_argmax.onnx"
        Clean-ExternalWeights

        Step "compile shard4_v69.bin (ArgMax)"
        & $CBG --backend QnnHtp.dll --model QnnModelDlc.dll --dlc_path "$W\shard4_argmax_q.dlc" --config_file $BE --output_dir $OUT --binary_file "shard4_v69" 2>&1 | Select-Object -Last 8
        Chk "cbg shard4"

        Remove-Item -Force -ErrorAction SilentlyContinue `
            "$W\shard4_argmax_q.dlc", "$W\shard4_argmax_base_ov.json", "$W\shard4_argmax_pass2_ov.json"
    }
}

Get-ChildItem "$OUT\*.bin" | Select-Object Name, Length | Format-Table -AutoSize
Step "SHARDS BUILT: $($ShardList -join ',')"
