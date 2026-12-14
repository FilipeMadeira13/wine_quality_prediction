# Wine Quality Prediction

Este projeto realiza análise exploratória e modelagem preditiva para o dataset `WineQT.csv`, que contém características químicas de vinhos e notas de qualidade.

## Objetivo

- entender os principais determinantes de qualidade do vinho
- tratar desequilíbrios entre classes de qualidade
- treinar e comparar modelos de classificação
- apresentar resultados com métricas claras e interpretação profissional

## Estrutura do projeto

- `data/WineQT.csv` - dataset original
- `notebook/main.ipynb` - notebook de análise inicial
- `notebook/main_analysis.py` - script Python com análise refinada e pipeline completo
- `requirements.txt` - dependências do projeto

## Principais insights

- o dataset contém notas de qualidade entre 3 e 8, com pouca representatividade nas classes extremas
- agrupar as notas em três classes (`ruim`, `médio`, `bom`) torna o problema mais robusto e melhora a generalização
- o uso de `SMOTE` em um pipeline com `RandomForestClassifier` reduz o impacto do desbalanceamento
- a métrica de recall ponderado é indicada para avaliar modelos em presença de classes desiguais

## Requisitos

- Python 3.11 ou superior (exigido pelo `pandas` 3.x; testado com Python 3.13)
- Dependências listadas em `requirements.txt`: `numpy`, `pandas`, `scikit-learn`, `seaborn`, `matplotlib`, `imbalanced-learn`, `xgboost` e `jupyter`

## Como usar

Todos os comandos abaixo devem ser executados na pasta raiz do projeto.

### 1. Crie e ative um ambiente virtual

**Linux / macOS / WSL**

```bash
python3 -m venv venv
source venv/bin/activate
```

> No Debian/Ubuntu, se aparecer o erro `ensurepip is not available`, instale o pacote do venv antes: `sudo apt install python3-venv`.

**Windows (PowerShell)**

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

> Se o PowerShell bloquear a execução do script, rode uma vez `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

**Windows (Prompt de Comando — cmd)**

```bat
python -m venv venv
venv\Scripts\activate.bat
```

Com o ambiente ativo, o prompt do terminal passa a começar com `(venv)`.

### 2. Instale as dependências

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Execute a análise

```bash
python notebook/main_analysis.py
```

O script abre os gráficos em janelas do `matplotlib`; a execução continua quando cada janela é fechada.

Para explorar o notebook:

```bash
jupyter notebook notebook/main.ipynb
```

### 4. Desative o ambiente (opcional)

```bash
deactivate
```

## Resultados esperados

- análise descritiva das variáveis
- distribuição de classes antes e depois do agrupamento
- comparação de modelos por validação cruzada
- relatório de desempenho no conjunto de teste
- visão clara sobre os fatores mais importantes para a qualidade do vinho
