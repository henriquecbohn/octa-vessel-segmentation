# Segmentação de Vasos Retinianos em Imagens de OCTA com U-Net

Código-fonte do trabalho **“Segmentação de Vasos Retinianos em Imagens de OCTA com U-Net: uma análise comparativa de estratégias de treinamento”**, desenvolvido no Programa de Pós-Graduação em Computação Aplicada da Universidade do Vale do Rio dos Sinos — PPGCA/UNISINOS.

## Objetivo

O projeto compara augmentação de dados e transferência de aprendizado para a segmentação 2D de grandes vasos retinianos em imagens de angiografia por tomografia de coerência óptica (OCTA).

Foram avaliadas quatro configurações:

1. U-Net sem pré-treinamento e sem augmentação;
2. U-Net sem pré-treinamento e com augmentação;
3. U-Net com codificador ResNet34 pré-treinado na ImageNet;
4. U-Net com codificador EfficientNet-B0 pré-treinado na ImageNet.

Também foi realizada uma ablação com múltiplas sementes para medir separadamente o efeito das políticas de augmentação.

## Estrutura do repositório

```text
.
├── README.md
├── requirements.txt
├── models/
│   ├── unet.py
│   └── smp\_model.py
├── utils/
│   ├── dataset.py
│   ├── preprocess.py
│   └── visualize.py
├── scripts/
│   ├── train\_rodada1.py
│   ├── train.py
│   ├── train\_smp.py
│   ├── train\_multiseed\_ablation.py
│   ├── run\_ablation.ps1
│   ├── analyze\_ablation.py
│   ├── evaluate.py
│   ├── predict\_single.py
│   └── visualize\_augmentations.py
├── data/
│   └── README.md
├── results/
    ├── summary\_metrics.csv
    ├── ablation\_summary.csv
    └── figures/

```

## Conjunto de dados

Os experimentos usam o subconjunto **OCTA\_6mm** do conjunto público **OCTA-500**:

* 300 sujeitos;
* mapas B5 com resolução de 400 × 400 pixels;
* máscaras `GT\_LargeVessel`;
* divisão por sujeito em 210 imagens de treinamento, 45 de validação e 45 de teste.

O conjunto OCTA-500 não é redistribuído neste repositório. Ele deve ser obtido na fonte oficial e utilizado de acordo com seus termos.

Estrutura esperada após o pré-processamento:

```text
data/
└── processed/
    └── OCTA\_6mm/
        ├── images/
        │   ├── 10001.bmp
        │   └── ...
        └── masks/
            ├── 10001.bmp
            └── ...
```

## Instalação

A implementação original utilizou Python 3.10 e PyTorch 2.7.1.

No Windows:

```powershell
python -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> Para usar GPU NVIDIA, instale a variante do PyTorch adequada à versão do CUDA disponível no computador.

## Preparação dos dados

Supondo que o OCTA-500 esteja extraído em `C:\\Dados\\OCTA-500`:

```powershell
python -m utils.preprocess --dataset-root "C:\\Dados\\OCTA-500"
```

Esse comando copia os mapas B5 e as máscaras para `data/processed/OCTA\_6mm`.

## Execução

Todos os comandos abaixo devem ser executados na raiz do repositório.

### Rodada 1 — U-Net sem augmentação

```powershell
python -m scripts.train\_rodada1
```

### Rodada 2 — U-Net com augmentação

```powershell
python -m scripts.train
```

### Rodada 3 — ResNet34

```powershell
python -m scripts.train\_smp --encoder resnet34
```

### Rodada 4 — EfficientNet-B0

```powershell
python -m scripts.train\_smp --encoder efficientnet-b0
```

### Ablação com múltiplas sementes

Uma execução individual:

```powershell
python -m scripts.train\_multiseed\_ablation --seed 42 --policy geometric
```

Políticas aceitas:

```text
none
geometric
intensity
geometric\_intensity
full
```

Para executar automaticamente as cinco políticas com as sementes 42, 123 e 2024:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\\run\_ablation.ps1
```

Para analisar um CSV já produzido:

```powershell
python -m scripts.analyze\_ablation
```

### Avaliação dos checkpoints

Coloque os checkpoints na pasta `results/` com os nomes esperados pelo arquivo `scripts/evaluate.py` e execute:

```powershell
python -m scripts.evaluate
```

Checkpoints esperados:

```text
results/best\_model\_rod1.pth
results/best\_model\_r2plus.pth
results/best\_model\_rod3\_resnet34.pth
results/best\_model\_rod4\_efficientnet-b0.pth
```

Os checkpoints não são incluídos no GitHub devido ao tamanho.

### Predição em uma imagem

```powershell
python -m scripts.predict\_single "C:\\caminho\\imagem\_octa.png"
```

É possível indicar outro checkpoint e arquivo de saída:

```powershell
python -m scripts.predict\_single "C:\\caminho\\imagem\_octa.png" `
    --checkpoint "C:\\caminho\\modelo.pth" `
    --output "results\\prediction.png"
```

## Configuração experimental

A configuração principal usa:

* Adam;
* batch size 4;
* perda BCE + Dice;
* limiar de avaliação 0,5;
* `ReduceLROnPlateau`;
* parada antecipada;
* divisão 70/15/15 por sujeito.

A configuração com augmentação também usa `weight\_decay=1e-5` e gradient clipping com norma máxima 1,0.

As transformações incluem rotação, espelhamentos, brilho/contraste, ruído gaussiano e deformação elástica. Elas são aplicadas somente ao conjunto de treinamento e de forma sincronizada à imagem e à máscara.

## Métricas

* Dice;
* Intersection over Union (IoU);
* precisão;
* revocação.

## Resultados principais

|Configuração|Dice|IoU|Precisão|Revocação|
|-|-:|-:|-:|-:|
|U-Net sem augmentação|0,869 ± 0,034|0,770 ± 0,049|0,883|0,857|
|U-Net com augmentação|**0,887 ± 0,034**|**0,799 ± 0,050**|**0,891**|0,886|
|U-Net + ResNet34|0,871 ± 0,035|0,774 ± 0,051|0,867|0,878|
|U-Net + EfficientNet-B0|0,878 ± 0,036|0,784 ± 0,052|0,869|**0,889**|

Na ablação com três sementes, a augmentação completa apresentou ganho médio de aproximadamente `+0,007` em Dice. O ganho foi produzido principalmente pelas transformações geométricas.

Os valores também estão disponíveis em:

* `results/summary\_metrics.csv`;
* `results/ablation\_summary.csv`.

## Observações sobre reprodutibilidade

* Os dados e checkpoints não são versionados.
* As sementes da ablação são 42, 123 e 2024.
* Os caminhos do projeto são detectados automaticamente.
* Os comandos devem ser executados a partir da raiz do repositório.
* A comparação com valores da literatura é indireta, pois os protocolos podem ser diferentes.

## Autor

**Henrique Christoph Bohn**  
Programa de Pós-Graduação em Computação Aplicada — PPGCA  
Universidade do Vale do Rio dos Sinos — UNISINOS

