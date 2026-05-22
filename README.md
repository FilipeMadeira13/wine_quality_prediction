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

## Como usar

1. Crie e ative um ambiente virtual:

```bash
python -m venv venv
venv\Scripts\activate
```

2. Instale as dependências:

```bash
pip install -r requirements.txt
```

3. Execute a análise:

```bash
python notebook/main_analysis.py
```

## Requisitos

- Python 3.11+ recomendado
- `pandas`, `numpy`, `scikit-learn`, `seaborn`, `matplotlib`, `imbalanced-learn`, `xgboost`

## Resultados esperados

- análise descritiva das variáveis
- distribuição de classes antes e depois do agrupamento
- comparação de modelos por validação cruzada
- relatório de desempenho no conjunto de teste
- visão clara sobre os fatores mais importantes para a qualidade do vinho
