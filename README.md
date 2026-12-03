# Guia de Configuração, Fine-Tuning e Execução — AASIST

## 1. Clonar o Repositório
```bash
git clone [https://github.com/mgabrielgc27/aasist.git](https://github.com/mgabrielgc27/aasist.git)
cd aasist

```

## 2. Criar e ativar o ambiente virtual

### Linux

```bash
python3 -m venv .venv
source .venv/bin/activate

```

### Windows

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

```

## 3. Instalar dependências

> **Obs:** Execute a segunda linha (`--index-url .../cpu`) somente se não tiver GPU NVIDIA com suporte a CUDA.

```bash
pip install --upgrade pip
pip install torch torchaudio --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install -r requirements.txt

```

## 4. Validar a instalação

Os pesos pré-treinados oficiais (`AASIST.pth` e `AASIST-L.pth`) e os checkpoints ajustados (`*_ft.pth`) já estão incluídos em `./models/weights/`. Execute o teste rápido abaixo para validar o ambiente:

```bash
python -c "
import torch
import json
from models.AASIST import Model

with open('config/AASIST.conf', 'r') as f:
    config = json.load(f)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = Model(config['model_config']).to(device)
model.load_state_dict(torch.load('models/weights/AASIST.pth', map_location=device))
model.eval()

# Simula 1 áudio de 64.600 amostras (~4 segundos)
dummy_audio = torch.randn(1, 64600).to(device)
with torch.no_grad():
    _, output = model(dummy_audio)

print(f'Sucesso! Rodando em: {device}')
print(f'Logits de saída [spoof, bona-fide]: {output.cpu().numpy()}')
"

```

## 5. Download dos datasets e conversão para compatibilidade com o modelo

### 5.1 Download dos datasets

Baixe o [Fake-BrAccent](https://www.kaggle.com/datasets/erickmiguelsantos/fake-braccent) e o [The Fake or Real (FoR) — for-original](https://www.kaggle.com/datasets/mohammedabdeldayem/the-fake-or-real-dataset?select=for-original) e extraia ambos na raiz do projeto.

A pasta extraída do `for-original` deve seguir a estrutura:
`./for-original/{training,validation,testing}/{real,fake}/*.(wav|mp3|flac)`

Já a pasta extraída do `Fake_BrAccent` deve seguir a estrutura:
`./Fake_BrAccent/<Sotaque>/<Feminino|Masculino>/<FAKE|REAL>/*.(wav|mp3)`

### 5.2 Conversão dos áudios e geração dos protocolos

Execute o script para converter os áudios para **16 kHz mono `.flac**` e gerar os arquivos `protocol_*.txt`:

```bash
# Execução local
python prepare_custom_datasets.py

# Execução no Kaggle
python prepare_custom_datasets.py --env kaggle

```

### 5.3 Particionamento Speaker-Disjoint (Fake-BrAccent)

Para reproduzir os experimentos de *fine-tuning* e avaliação sem vazamento de identidade vocal entre treino, validação e teste no `Fake-BrAccent`, gere os splits estratificados disjuntos por locutor (70% treino / 15% validação / 15% teste):

```bash
python create_braccent_splits.py

```

Isso criará os arquivos `protocol_train_split.txt`, `protocol_val_split.txt` e `protocol_test_split.txt` dentro de `./DATA_BRACCENT/`.

## 6. Avaliação (Zero-Shot e Fine-Tuned)

### 6.1 Avaliação Zero-Shot (Pesos Originais)

Substitua `{modelo}` por `AASIST` ou `AASIST-L`:

```bash
# Fake-BrAccent (split de teste speaker-disjoint)
python eval_external.py --config ./config/{modelo}.conf --data_dir ./DATA_BRACCENT/ --protocol ./DATA_BRACCENT/protocol_test_split.txt --batch_size 8

# Fake-or-Real (split oficial de teste)
python eval_external.py --config ./config/{modelo}.conf --data_dir ./DATA_FOR_ORIGINAL/ --protocol ./DATA_FOR_ORIGINAL/protocol_testing.txt --batch_size 8

```

### 6.2 Avaliação Pós-Fine-Tuning (Pesos Ajustados)

Os arquivos de configuração em `./config/` já apontam para os checkpoints ajustados em `./models/weights/`:

```bash
# Fake-BrAccent (Fine-Tuned)
python eval_external.py --config ./config/{modelo}_braccent_ft.conf --data_dir ./DATA_BRACCENT/ --protocol ./DATA_BRACCENT/protocol_test_split.txt --batch_size 8

# Fake-or-Real (Fine-Tuned)
python eval_external.py --config ./config/{modelo}_for_ft.conf --data_dir ./DATA_FOR_ORIGINAL/ --protocol ./DATA_FOR_ORIGINAL/protocol_testing.txt --batch_size 8

```

## 7. (Opcional) Treinar Fine-Tuning do Zero

Caso queira reexecutar o ajuste fino (recomendado em GPU com suporte a AMP FP16):

```bash
# Exemplo: Fine-tuning no Fake-BrAccent
python finetune_external.py \
    --config ./config/AASIST-L.conf \
    --data_dir ./DATA_BRACCENT/ \
    --train_proto ./DATA_BRACCENT/protocol_train_split.txt \
    --val_proto ./DATA_BRACCENT/protocol_val_split.txt \
    --save_path ./models/weights/AASIST-L_braccent_ft.pth \
    --epochs 20 --batch_size 16 --lr 3e-5

# Exemplo: Fine-tuning no Fake-or-Real
python finetune_external.py \
    --config ./config/AASIST-L.conf \
    --data_dir ./DATA_FOR_ORIGINAL/ \
    --train_proto ./DATA_FOR_ORIGINAL/protocol_training.txt \
    --val_proto ./DATA_FOR_ORIGINAL/protocol_validation.txt \
    --save_path ./models/weights/AASIST-L_for_ft.pth \
    --epochs 5 --batch_size 32 --lr 1e-5

```

## 8. Resultados Experimentais Consolidados

| Base de Dados | Cenário / Idioma | Modelo | Zero-Shot EER (%) | Zero-Shot AUC | Fine-Tuned EER (%) | Fine-Tuned AUC |
| --- | --- | --- | --- | --- | --- | --- |
| **ASVspoof 2019 LA** *(artigo)* | *In-domain* / Inglês | AASIST (297K) | 0,83% | -- | -- | -- |
| **ASVspoof 2019 LA** *(artigo)* | *In-domain* / Inglês | AASIST-L (85K) | 0,99% | -- | -- | -- |
| **Fake-BrAccent** *(test split)* | *Cross-lingual* / Português | **AASIST-L (85K)** | 44,84% | 0,5724 | **20,46%** | **0,8682** |
| **Fake-BrAccent** *(test split)* | *Cross-lingual* / Português | **AASIST (297K)** | 40,44% | 0,6596 | **27,07%** | **0,8255** |
| **Fake-or-Real** *(testing)* | *Cross-dataset* / Inglês | **AASIST-L (85K)** | **10,03%** | **0,9656** | 12,24% | 0,9514 |
| **Fake-or-Real** *(testing)* | *Cross-dataset* / Inglês | **AASIST (297K)** | **15,82%** | **0,9287** | 16,53% | 0,9188 |

## 9. (Opcional) Avaliação no Dataset Original (ASVspoof 2019 LA)

1. Baixe a pasta `LA` do [ASVspoof 2019 Dataset](https://www.kaggle.com/datasets/awsaf49/asvpoof-2019-dataset?select=LA) e extraia em `./LA/` na raiz do projeto.
2. Execute a avaliação oficial:

```bash
python main.py --eval --config ./config/AASIST.conf

```