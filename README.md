# Guia de Configuração e Execução — AASIST

## 1. Clonar o Repositório
```bash
git clone https://github.com/mgabrielgc27/aasist.git
cd aasist
```

## 2. Criar e ativar o ambiente virtual
### Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
```
### Windows
```bash
python -m venv .venv 
.\.venv\Scripts\Activate.ps1
```

## 3. Instalar dependências

Obs: Executar a segunda linha somente se não tiver GPU Nvidia com suporte a CUDA

```bash
pip install --upgrade pip
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## 4. Validar a instalação 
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

## 5.1 Download dos datasets

Baixe [Fake BrAccent](https://www.kaggle.com/datasets/erickmiguelsantos/fake-braccent) e [The Fake or Real (FoR) - for-original](https://www.kaggle.com/datasets/mohammedabdeldayem/the-fake-or-real-dataset?select=for-original) e extraia dentro do projeto.

A pasta extraída do arquivo zip for-original deve ter essa estrutura ./for-original/{training,validation,testing}/{real,fake}/\*.(wav|mp3|flac), ja o zip do Fake BrAccent deve ter essa estrutura ./Fake_BrAccent/<Sotaque>/<Feminino|Masculino>/<FAKE|REAL>/\*.(wav|mp3)

## 5.2 Conversão dos áudios geração dos protocolos de texto para avaliação

Execute o script para preparar os datasets externos e deixa-los compatíveis com o que o modelo espera ter de entrada

```bash
python prepare_custom_datasets.py
```

## 6. Evaluation

Substitua {modelo} por AASIST ou AASIST-L, {dir_dataset} pelo diretorio do dataset DATA_BRACCENT ou DATA_FOR_ORIGINAL,  

```bash
python eval_external.py --config ./config/{modelo}.conf --data_dir ./{dir_dataset}/ --protocol ./{dir_dataset}/protocol_testing.txt --batch_size 8
```

## (Opcional) 

## Fazer o download do dataset original

Baixar [LA.zip](https://www.kaggle.com/datasets/awsaf49/asvpoof-2019-dataset?select=LA) e extrair dentro do projeto

## Rodar Avaliação no Dataset ASVspoof 2019 LA
```bash
python main.py --eval --config ./config/AASIST.conf
```