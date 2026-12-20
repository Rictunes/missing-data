# Missing Data: regressão × bootstrap × IA (LLM local)

Projeto de estatística que compara três formas de preencher dados numéricos ausentes e mede o efeito
de cada uma numa regressão de previsão. A pergunta central: **um LLM local, recebendo o próprio conjunto
de dados como exemplos no prompt, preenche os valores ausentes tão bem quanto os métodos estatísticos?**

## Dados

`gerar_dados.py` cria um conjunto **fictício** de pacientes: idade, sexo, fumante, atividade física,
IMC, colesterol, glicose e pressão sistólica (a variável alvo). 20% das linhas vão para teste.
Parte dos valores de IMC, colesterol e glicose é apagada por um mecanismo MAR: a chance de faltar
depende de variáveis observadas. Os valores verdadeiros ficam em `dados/n<N>/dados_verdade.csv` e
servem só para medir o erro de cada imputação.

**O tamanho da amostra é escolhido com `--n`** (padrão 2000, definido em `comum.py`). Cada tamanho tem
suas próprias pastas, `dados/n<N>/` e `resultados/n<N>/`, então uma rodada nova não apaga as anteriores.
O relatório de cada rodada inclui uma tabela comparando todos os tamanhos já rodados.

## Métodos

| Rotina | Imputação | Previsão |
|---|---|---|
| `01_regressao.py` | Regressão encadeada (chained equations), determinística | OLS |
| `02_bootstrap.py` | 200 reamostragens bootstrap com imputação estocástica, combinadas pelas regras de Rubin | OLS + intervalos |
| `03_llm_ollama.py` | Qwen3 14B via Ollama, com linhas completas do treino no prompt e resposta forçada a JSON | OLS |

Todas são comparadas com três referências: casos completos, imputação pela média e o modelo ajustado
com os dados verdadeiros (oráculo).

O LLM só recebe as linhas que cabem na janela de contexto (`--contexto`, padrão 24.576 tokens, o que
cabe em 16 GB de VRAM com o `qwen3:14b`). A rotina mede quantos tokens cada linha ocupa e, se nem
todas couberem, sorteia o máximo possível.

## Resultados

RMSE/DP é o erro da imputação dividido pelo desvio-padrão da variável: 1,00 equivale a chutar a média.

| n | Método | RMSE/DP IMC | RMSE/DP colesterol | RMSE/DP glicose | RMSE previsão (mmHg) | R² |
|---|---|---|---|---|---|---|
| 300 | Média | 1,018 | 1,011 | 1,001 | 7,20 | 0,657 |
| 300 | 1 – Regressão | 0,997 | 0,848 | 0,886 | 7,24 | 0,654 |
| 300 | 2 – Bootstrap | 1,003 | 0,850 | 0,894 | 7,26 | 0,651 |
| 300 | 3 – Qwen3 14B | **0,934** | 0,977 | **0,860** | 7,18 | 0,659 |
| 2000 | Média | 1,037 | 1,025 | 1,004 | 7,45 | 0,701 |
| 2000 | 1 – Regressão | **0,816** | **0,726** | 0,771 | 7,38 | 0,706 |
| 2000 | 2 – Bootstrap | **0,816** | 0,727 | **0,770** | 7,38 | 0,706 |
| 2000 | 3 – Qwen3 14B | 0,978 | 0,810 | 0,852 | 7,40 | 0,705 |

Com n = 300 o Qwen3 ficou estatisticamente empatado com a regressão. Com n = 2000 a regressão e o
bootstrap aproveitaram a amostra maior e passaram a ser **significativamente melhores** que o LLM, que
viu só 823 das 1.089 linhas completas do treino e quase não melhorou. Na previsão da pressão, nenhuma
diferença entre os métodos foi significativa: o ruído do próprio modelo (cerca de 7 mmHg) domina.

Relatórios completos, com o passo a passo de cada método:
[`n = 2000`](resultados/n2000/Relatorio_Missing_Data_n2000.pdf) ·
[`n = 300`](resultados/n300/Relatorio_Missing_Data_n300.pdf)

## Como rodar

```powershell
pip install -r requirements.txt
python gerar_dados.py --n 2000
python 01_regressao.py --n 2000
python 02_bootstrap.py --n 2000
python 03_llm_ollama.py --n 2000     # requer o Ollama aberto com o modelo qwen3:14b
python gerar_relatorio.py --n 2000
```

Sem `--n`, todas as rotinas usam o padrão de `comum.py` (`N_PADRAO = 2000`).

As respostas do LLM ficam em `resultados/n<N>/metodo3_cache.jsonl`. Se a execução parar, ela continua
de onde parou. Para refazer as perguntas do zero, apague esse arquivo.
