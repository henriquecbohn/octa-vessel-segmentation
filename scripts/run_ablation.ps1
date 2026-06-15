$ErrorActionPreference = "Stop"

$seeds = @(42, 123, 2024)
$policies = @(
    "none",
    "geometric",
    "intensity",
    "geometric_intensity",
    "full"
)

foreach ($seed in $seeds) {
    foreach ($policy in $policies) {
        Write-Host "Executando seed=$seed, policy=$policy"
        python -m scripts.train_multiseed_ablation `
            --seed $seed `
            --policy $policy

        if ($LASTEXITCODE -ne 0) {
            throw "Falha na execução seed=$seed, policy=$policy"
        }
    }
}

python -m scripts.analyze_ablation
