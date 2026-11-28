# Detecção de intrusão em redes com NSL-KDD

Trabalho em competição de Inteligência Artificial da professora Cristiane Neri Nobre. O Grupo 5 classifica cada conexão como `normal` ou `anomaly`. A professora calcula o F1-macro oficial com os rótulos de teste.

## Entrega de 28/11/2026

| Material | Conteúdo |
|---|---|
| [Notebook final](entrega/Trabalho_Final_Grupo_5.ipynb) | Código completo, saídas executadas, associação dos 49 atributos com a classe, comparação experimental, métricas por classe, explicabilidade e geração da submissão |
| [Relatório final](entrega/Relatorio_Final_Grupo_5.pdf) | Quatro páginas com decisões metodológicas, comparação das dez configurações, resultados e declaração do uso de IA |
| [Previsões para o Canvas](entrega/submissao_5.csv) | Uma previsão para cada uma das 24.333 conexões, na ordem do modelo oficial |
| [Apresentação](entrega/Apresentacao_Grupo_5.pptx) | Seis slides para a exposição dos resultados em sala |

O [enunciado da competição](docs/Enunciado_Trabalho_Competicao_IA_23-10-26.pdf) especifica os três arquivos de entrega e a apresentação dos resultados.

A floresta aleatória com SMOTENC alcançou **F1-macro de 0,8755 ± 0,0050** (média e desvio-padrão entre três dobras). Na classe anomalia, a precisão média foi 0,7535 e o recall médio foi 0,7786. A configuração final previu 23.158 conexões normais e 1.175 anomalias no teste oficial.

## Reprodução a partir da raiz do repositório

Use Python 3.11. O notebook contém todo o código e usa os três CSVs oficiais de `data/`. Também funciona em uma pasta separada contendo apenas o notebook e os três CSVs. Os primeiros ajustes são feitos exclusivamente com `treino.csv`. No JupyterLab, abra o notebook final e execute todas as células em ordem. Pela linha de comando, use:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 entrega/Trabalho_Final_Grupo_5.ipynb
```

O comando grava as saídas no notebook e regenera `entrega/submissao_5.csv`. As verificações da última célula comparam a submissão ao modelo fornecido e exibem seu SHA-256. A [lista de dependências](requirements.txt) fixa as versões usadas no cálculo.

Duas execuções independentes, uma delas em ambiente recém-instalado com o notebook e os três CSVs, geraram arquivos idênticos byte a byte. SHA-256 da submissão conferida:

```text
1d74f987d9b875b76ab5c3d5d6dfbd641804611e0ebd2777210ad1ba3e5f0bcf
```

Para conferir o contrato de IDs e classes, a correspondência do CSV com a saída salva do notebook e os testes da rede neural, execute `python -m unittest discover -s tests -v`.

## Revisão para a entrega

### O que faltava e como foi resolvido

| Pendência encontrada | Evidência na entrega |
|---|---|
| Um ponto de entrada reproduzível sem o Colab compartilhado | Notebook autocontido na pasta de entrega |
| Seleção conjunta dos classificadores | Dez configurações de árvore, floresta, regressão logística e MLP nas mesmas três dobras |
| Explicação do modelo escolhido | Importância por permutação nas validações, matriz de confusão e métricas de cada classe |
| Previsões oficiais, relatório curto e material de apresentação | Quatro arquivos na pasta de entrega |

### O que precisava melhorar

| Problema observado | Correção e verificação |
|---|---|
| As etapas anteriores excluíam linhas conflitantes antes de avaliar o modelo | A limpeza de linhas consulta apenas o ajuste de cada dobra. Todas as 69.833 linhas recebem previsão de validação |
| Dobras históricas com embaralhamento e protocolos diferentes | Na comparação final, as dobras agrupam assinaturas idênticas, usam `shuffle=False` e são compartilhadas por toda a grade |
| O relatório anterior apontava risco de informação posterior ao evento | A auditoria do treino registra associação por atributo. Três sinais operacionais ficam fora de todos os candidatos |
| Links provisórios e caminhos dependentes da pasta de execução | Entrada única com links locais e execução documentada em ambiente limpo |

## Proveniência das branches e das etapas

A revisão de 28/11 consultou as seis branches locais e atualizou as referências das quatro branches do GitHub. As branches locais `main` e `parte-1-eda-baseline` estavam em `cbbc8b1`. A remota `origin/main` estava em `08ae6ba`, com o notebook integrado completo da Etapa 2. A `origin/Develop` trazia a integração parcial em `c17ae8b`. A remota `origin/parte-1-eda-baseline` corresponde ao trabalho anterior de codificação. A branch `parte-3-rede-neural-samuel` e sua remota reuniam a rede neural e a integração de Develop em `f0acc10`, ponto de partida de `etapa-4-entrega-final`. Os backups locais `backup/local-main` e `backup/parte-1-eda-baseline-local` contêm, respectivamente, o enunciado e um protótipo de EDA, baseline e validação do contrato de dados.

| Etapa anterior | Material de consulta |
|---|---|
| 1. Análise exploratória | [Notebook](Trabalho_IA_Etapa_1.ipynb) e [relatório da EDA](docs/Relatorio_Analise_Exploratoria_NSL_KDD_Etapa_1_entrega.PDF) |
| 2. Pré-processamento | [Notebook integrado completo](Trabalho_IA_Etapa_2_integrado_v7_11.ipynb), [relatório](docs/Relatorio_Preprocessamento_NSL_KDD_Etapa_2_entrega.pdf), [tabela integrada dos experimentos](output/etapa_2/tabela_final_etapa2.csv) e [estudo individual de codificação](notebooks/parte2_codificacao.ipynb) |
| 3. Classificadores | [Notebook da rede neural](notebooks/parte3_rede_neural.ipynb), [discussão das 18 configurações](docs/parte3_rede_neural.md) e [resultados](output/etapa_3/) |

As métricas históricas descrevem o protocolo de cada etapa. Para estimar o desempenho da submissão, consulte a comparação do notebook final.
