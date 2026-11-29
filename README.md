# Detecção de intrusão em redes com NSL-KDD

Trabalho em competição de Inteligência Artificial da professora Cristiane Neri Nobre. O Grupo 5 classifica cada conexão como `normal` ou `anomaly`. A professora calcula o F1-macro oficial com os rótulos de teste.

## Entrega de 28/11/2026

| Material | Conteúdo |
|---|---|
| [Notebook final](entrega/Trabalho_Final_Grupo_5.ipynb) · [abrir no Colab](https://colab.research.google.com/github/IzadoraGalarza/TP1_G5_IA/blob/etapa-4-entrega-final/entrega/Trabalho_Final_Grupo_5.ipynb) | Código completo e executado: diagnóstico, triagem de vazamento de cada atributo, 7 estratégias de limpeza, codificação, normalização, balanceamento, PCA, 5 algoritmos × 4 estratégias, ajuste do modelo e do limiar, explicabilidade e geração da submissão (62 combinações na tabela comparativa) |
| [Relatório final](entrega/Relatorio_Final_Grupo_5.pdf) | Cinco páginas no formato da PUC Minas, com as justificativas, as tabelas comparativas e a declaração do uso de IA |
| [Previsões para o Canvas](entrega/submissao_5.csv) | Uma previsão para cada uma das 24.333 conexões, na ordem do modelo oficial |
| [Planilha de resultados](entrega/Resultados_Grupo_5.xlsx) | Excel com a submissão, a tabela comparativa completa e o F1-macro por algoritmo e estratégia |
| [Apresentação](entrega/Apresentacao_Grupo_5.pptx) | Seis slides para a exposição dos resultados em sala |
| [Saídas](output/etapa_4/) | Tabela comparativa completa, gráficos, importâncias e `configuracao_final.json` |

**Modelo final:** limpeza F (sem os três campos pós-evento, sem redundâncias, sem duplicatas e sem os 1.702 pares
com rótulos trocados no treino) → imputação mediana/moda → One-Hot com níveis raros agrupados → StandardScaler →
Random Forest com 500 árvores e `max_features=0.3` → limiar de decisão 0,35 escolhido por validação cruzada.

**Desempenho estimado (validação cruzada agrupada, 3 dobras):** F1-macro **0,9810 ± 0,0066**
em conexões únicas e sem conflito, como as do teste (limiar escolhido de forma aninhada). Na classe `anomaly`,
precisão 0,970 e recall 0,957. Avaliando também duplicatas e pares
conflitantes, o mesmo modelo obtém 0,8798. A submissão classifica 1.196 das 24.333 conexões
como `anomaly`.

## Reprodução a partir da raiz do repositório

Use Python 3.11. O notebook usa os três CSVs oficiais de `data/` e, no Colab, clona este repositório
automaticamente. Pela linha de comando (≈ 25 min em 8 núcleos):

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 entrega/Trabalho_Final_Grupo_5.ipynb
python -m unittest discover -s tests -v
```

A execução regenera `entrega/submissao_5.csv` byte a byte. SHA-256 da submissão entregue:

```text
c601e1bd162bb584673e7b07c5914761f373be2d3dc468fee79452fb5a2b6e43
```

## Revisão da entrega (28/11)

A primeira versão desta entrega (commit `d91a6a2`) usava Random Forest de 100 árvores com SMOTENC e
avaliava todas as linhas de validação, inclusive duplicatas e os pares com rótulos trocados (F1-macro 0,8755).
A revisão manteve as decisões contra vazamento e mudou três pontos:

| Problema | Correção |
|---|---|
| A validação incluía 1.702 pares que nenhum modelo acerta (piso de erros), o que encobria as diferenças entre candidatos | A seleção é feita em conexões únicas e sem conflito, como as do teste; o protocolo com todas as linhas continua reportado (Seção 9.1) |
| Nenhum ajuste de hiperparâmetros nem do limiar de decisão | Grade de `max_features`, peso de classe e SMOTENC com 500 árvores, e limiar escolhido por validação aninhada |
| Tabela comparativa com uma estratégia por algoritmo | 5 algoritmos × 4 estratégias, 7 estratégias de limpeza e comparações isoladas de codificação, normalização, balanceamento e PCA |

Nas mesmas dobras, o modelo novo supera o anterior nos dois protocolos: 0,880 × 0,876 em todas as linhas e
0,978 × 0,973 em conexões únicas (`src/comparacao_entrega_anterior.py`).

## Proveniência das branches e das etapas

A revisão de 28/11 consultou as seis branches locais e atualizou as referências das quatro branches do GitHub. As branches locais `main` e `parte-1-eda-baseline` estavam em `cbbc8b1`. A remota `origin/main` estava em `08ae6ba`, com o notebook integrado completo da Etapa 2. A `origin/Develop` trazia a integração parcial em `c17ae8b`. A remota `origin/parte-1-eda-baseline` corresponde ao trabalho anterior de codificação. A branch `parte-3-rede-neural-samuel` e sua remota reuniam a rede neural e a integração de Develop em `f0acc10`, ponto de partida de `etapa-4-entrega-final`. Os backups locais `backup/local-main` e `backup/parte-1-eda-baseline-local` contêm, respectivamente, o enunciado e um protótipo de EDA, baseline e validação do contrato de dados.

| Etapa anterior | Material de consulta |
|---|---|
| 1. Análise exploratória | [Notebook](Trabalho_IA_Etapa_1.ipynb) e [relatório da EDA](docs/Relatorio_Analise_Exploratoria_NSL_KDD_Etapa_1_entrega.PDF) |
| 2. Pré-processamento | [Notebook integrado completo](Trabalho_IA_Etapa_2_integrado_v7_11.ipynb), [relatório](docs/Relatorio_Preprocessamento_NSL_KDD_Etapa_2_entrega.pdf), [tabela integrada dos experimentos](output/etapa_2/tabela_final_etapa2.csv) e [estudo individual de codificação](notebooks/parte2_codificacao.ipynb) |
| 3. Classificadores | [Notebook da rede neural](notebooks/parte3_rede_neural.ipynb), [discussão das 18 configurações](docs/parte3_rede_neural.md) e [resultados](output/etapa_3/) |

As métricas históricas descrevem o protocolo de cada etapa. Para estimar o desempenho da submissão, consulte a comparação do notebook final.
