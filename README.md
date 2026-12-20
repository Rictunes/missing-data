# Missing Data: regressão × bootstrap × IA (LLM local)

Projeto de estatística que compara três formas de preencher dados numéricos ausentes e mede o efeito
de cada uma numa regressão de previsão. A pergunta central: **um LLM local, recebendo o próprio conjunto
de dados como exemplos no prompt, preenche os valores ausentes tão bem quanto os métodos estatísticos?**

## Dados

`gerar_dados.py` cria um conjunto **fictício** de 300 pacientes (240 de treino, 60 de teste):
idade, sexo, fumante, atividade física, IMC, colesterol, glicose e pressão sistólica (a variável alvo).
Cerca de 13% dos valores de IMC, colesterol e glicose são apagados por um mecanismo MAR: a chance de
faltar depende de variáveis observadas. Os valores verdadeiros ficam em `dados/dados_verdade.csv` e
servem só para medir o erro de cada imputação.

## Métodos

| Rotina | Imputação | Previsão |
|---|---|---|
| `01_regressao.py` | Regressão encadeada (chained equations), determinística | OLS |
| `02_bootstrap.py` | 200 reamostragens bootstrap com imputação estocástica, combinadas pelas regras de Rubin | OLS + intervalos |
| `03_llm_ollama.py` | Qwen3 14B via Ollama, com as linhas completas do treino no prompt e resposta forçada a JSON | OLS |

Todas são comparadas com três referências: casos completos, imputação pela média e o modelo ajustado
com os dados verdadeiros.

## Resultados

| Método | RMSE IMC | RMSE colesterol | RMSE glicose | RMSE previsão | R² |
|---|---|---|---|---|---|
| Média (referência) | 3,28 | 19,65 | 10,82 | 7,20 | 0,657 |
| 1 – Regressão encadeada | 3,21 | **16,48** | 9,57 | 7,24 | 0,654 |
| 2 – Bootstrap (200) | 3,23 | 16,53 | 9,66 | 7,26 | 0,651 |
| 3 – Qwen3 14B (Ollama) | **3,01** | 19,00 | **9,29** | 7,18 | 0,659 |

O Qwen3 ficou estatisticamente empatado com a regressão e melhor que a média, mas não informa a
incerteza dos valores preenchidos. O bootstrap dá intervalos de 95% por valor preenchido. O passo a
passo completo está em [`resultados/Relatorio_Missing_Data.pdf`](resultados/Relatorio_Missing_Data.pdf).

## Como rodar

```powershell
pip install -r requirements.txt
python gerar_dados.py
python 01_regressao.py
python 02_bootstrap.py
python 03_llm_ollama.py      # requer o Ollama aberto com o modelo qwen3:14b
python gerar_relatorio.py
```

As respostas do LLM ficam em `resultados/metodo3_cache.jsonl`. Se a execução parar, ela continua de
onde parou. Para refazer as perguntas do zero, apague esse arquivo.
