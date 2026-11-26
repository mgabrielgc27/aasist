# Guia de Configuração e Execução — AASIST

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
```bash
python -m venv .venv .\.venv\Scripts\Activate.ps1
```

## 3. Instalar dependências
### Executar a segunda linha somente se não tiver GPU Nvidia com suporte a CUDA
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

## (Opcional) Fazer o download do dataset original

### Baixar LA.zip de https://www.kaggle.com/datasets/awsaf49/asvpoof-2019-dataset?select=LA e extrair dentro do projeto

## 6. (Opcional) Rodar Avaliação no Dataset ASVspoof 2019 LA
```bash
python main.py --eval --config ./config/AASIST.conf
```