"""
Gera um conjunto de dados FICTÍCIO de saúde com valores ausentes (missing) nas variáveis numéricas.

Uso:  python gerar_dados.py            (n = N_PADRAO de comum.py, hoje 2000)
      python gerar_dados.py --n 5000  (qualquer tamanho; 20% vira teste)

Saídas (pasta dados/n<N>/):
  dados_com_missing.csv  -> o que os métodos enxergam (com NaN)
  dados_verdade.csv      -> os valores verdadeiros, usados SOMENTE para avaliar a imputação
                            (no mundo real esse arquivo não existe; aqui ele permite medir o erro)

Mecanismo de ausência: MAR (Missing At Random) - a chance de faltar depende de variáveis observadas:
  imc        -> falta mais em pessoas mais velhas
  colesterol -> falta mais em fumantes
  glicose    -> falta mais em quem pratica pouca atividade física
"""
import argparse

import numpy as np
import pandas as pd

from comum import DADOS as PASTA, N, N_PADRAO, N_TESTE

SEMENTE = 42


def logistica(x):
    return 1 / (1 + np.exp(-x))


def main():
    p = argparse.ArgumentParser(description='Gera os dados fictícios com ausência.')
    p.add_argument('--n', type=int, default=N_PADRAO, help=f'tamanho da amostra (padrão {N_PADRAO})')
    p.parse_args()
    rng = np.random.default_rng(SEMENTE)
    PASTA.mkdir(parents=True, exist_ok=True)

    idade = rng.integers(25, 76, N)
    sexo = rng.choice(['F', 'M'], N)
    fumante = rng.binomial(1, 0.25, N)
    atividade = np.round(rng.gamma(2.0, 1.6, N), 1)          # horas de atividade física por semana

    imc = np.clip(22 + 0.06 * idade - 0.35 * atividade + rng.normal(0, 3, N), 16, 45)
    glicose = 70 + 0.4 * idade + 1.6 * imc + 6 * fumante + rng.normal(0, 10, N)
    colesterol = 140 + 0.7 * idade + 1.5 * imc + 12 * fumante - 2 * atividade + rng.normal(0, 18, N)
    pressao = (85 + 0.45 * idade + 0.9 * imc + 0.08 * colesterol + 0.12 * glicose
               + 7 * fumante + 4 * (sexo == 'M') - 0.8 * atividade + rng.normal(0, 7, N))

    verdade = pd.DataFrame({
        'id': np.arange(1, N + 1),
        'idade': idade,
        'sexo': sexo,
        'fumante': fumante,
        'atividade_h_sem': atividade,
        'imc': np.round(imc, 1),
        'colesterol': np.round(colesterol, 0),
        'glicose': np.round(glicose, 0),
        'pressao_sistolica': np.round(pressao, 0),
    })
    teste = rng.choice(N, N_TESTE, replace=False)
    verdade['conjunto'] = 'treino'
    verdade.loc[teste, 'conjunto'] = 'teste'

    # Probabilidades de ausência (MAR)
    p_imc = logistica(-3.2 + 0.045 * (idade - 25))
    p_col = logistica(-2.2 + 1.3 * fumante)
    p_gli = logistica(-1.4 - 0.35 * atividade)

    com_missing = verdade.copy()
    com_missing.loc[rng.random(N) < p_imc, 'imc'] = np.nan
    com_missing.loc[rng.random(N) < p_col, 'colesterol'] = np.nan
    com_missing.loc[rng.random(N) < p_gli, 'glicose'] = np.nan

    verdade.to_csv(PASTA / 'dados_verdade.csv', index=False)
    com_missing.to_csv(PASTA / 'dados_com_missing.csv', index=False)

    print('Pasta:', PASTA)
    print('Linhas:', N, '| treino:', (verdade.conjunto == 'treino').sum(), '| teste:', N_TESTE)
    print('Valores ausentes por variável:')
    print(com_missing[['imc', 'colesterol', 'glicose']].isna().sum().to_string())
    print('Linhas com ao menos um ausente:', com_missing[['imc', 'colesterol', 'glicose']].isna().any(axis=1).sum())


if __name__ == '__main__':
    main()
