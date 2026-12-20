"""Funções compartilhadas pelas três rotinas (leitura, modelo de previsão, métricas e imputação por regressão).

TAMANHO DA AMOSTRA
  Todas as rotinas aceitam --n (padrão N_PADRAO). Cada tamanho tem suas próprias pastas:
    dados/n<N>/       -> dados gerados por gerar_dados.py --n <N>
    resultados/n<N>/  -> resultados, figuras e o PDF Relatorio_Missing_Data_n<N>.pdf
  Assim, rodar com outro tamanho nunca apaga os resultados anteriores. Exemplo:
    python gerar_dados.py --n 5000
    python 01_regressao.py --n 5000
    ...
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

N_PADRAO = 2000          # tamanho da amostra usado quando --n não é informado
PROPORCAO_TESTE = 0.20   # fração das linhas separada para teste


def ler_tamanho():
    """Lê --n da linha de comando (ignora os demais argumentos, que cada rotina trata)."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--n', type=int, default=N_PADRAO)
    n = p.parse_known_args()[0].n
    if n < 50:
        raise SystemExit('--n precisa ser pelo menos 50.')
    return n


N = ler_tamanho()
N_TESTE = int(round(N * PROPORCAO_TESTE))
N_TREINO = N - N_TESTE

RAIZ = Path(__file__).resolve().parent
DADOS = RAIZ / 'dados' / f'n{N}'
RESULTADOS = RAIZ / 'resultados' / f'n{N}'
FIGURAS = RESULTADOS / 'figuras'

ALVO = 'pressao_sistolica'
COM_MISSING = ['imc', 'colesterol', 'glicose']                # variáveis numéricas com ausência
COMPLETAS = ['idade', 'sexo_M', 'fumante', 'atividade_h_sem']  # sempre observadas
PREDITORES = COMPLETAS + COM_MISSING                           # usados no modelo de previsão
CASAS = {'imc': 1, 'colesterol': 0, 'glicose': 0}


def preparar(df):
    df = df.copy()
    df['sexo_M'] = (df['sexo'] == 'M').astype(int)
    return df


def carregar():
    if not (DADOS / 'dados_com_missing.csv').exists():
        raise SystemExit(f'Não há dados para n={N} em {DADOS}. Rode antes: python gerar_dados.py --n {N}')
    FIGURAS.mkdir(parents=True, exist_ok=True)
    dados = preparar(pd.read_csv(DADOS / 'dados_com_missing.csv'))
    verdade = preparar(pd.read_csv(DADOS / 'dados_verdade.csv'))
    return dados, verdade


# ---------------------------------------------------------------- imputação por regressão encadeada
def imputar_encadeado(df, linhas_ajuste, n_iter=10, rng=None):
    """Imputação por regressão encadeada (chained equations), versão de uma única imputação.

    df            : DataFrame com NaN em COM_MISSING
    linhas_ajuste : máscara booleana das linhas usadas para AJUSTAR os modelos (ex.: só o treino)
    rng           : se informado, soma à previsão um resíduo sorteado do próprio modelo (imputação
                    estocástica). Sem rng a imputação é determinística (valor previsto pela reta).

    Para cada variável v com ausência: v ~ variáveis completas + demais variáveis com ausência
    (já preenchidas na iteração anterior). Repete n_iter vezes até estabilizar.
    A variável resposta (pressão) NÃO entra, para que o teste não use informação do alvo.
    Retorna (df_imputado, coeficientes_finais).
    """
    df = df.copy()
    faltando = {v: df[v].isna().to_numpy() for v in COM_MISSING}
    ajuste = np.asarray(linhas_ajuste)
    for v in COM_MISSING:                                     # ponto de partida: média do ajuste
        df.loc[faltando[v], v] = df.loc[ajuste & ~faltando[v], v].mean()

    coeficientes = {}
    for it in range(n_iter):
        ultima = it == n_iter - 1
        for v in COM_MISSING:
            if not faltando[v].any():
                continue
            xs = COMPLETAS + [u for u in COM_MISSING if u != v]
            X = np.column_stack([np.ones(len(df)), df[xs].to_numpy(float)])
            y = df[v].to_numpy(float)
            uso = ajuste & ~faltando[v]
            beta, *_ = np.linalg.lstsq(X[uso], y[uso], rcond=None)
            previsto = X[faltando[v]] @ beta
            if rng is not None and ultima:
                residuos = y[uso] - X[uso] @ beta
                previsto = previsto + rng.choice(residuos, faltando[v].sum(), replace=True)
            df.loc[faltando[v], v] = previsto
            if ultima:
                coeficientes[v] = dict(zip(['const'] + xs, beta.round(4).tolist()))
    return df, coeficientes


# ---------------------------------------------------------------- modelo de previsão e métricas
def ajustar_previsao(treino):
    X = sm.add_constant(treino[PREDITORES].astype(float))
    return sm.OLS(treino[ALVO].astype(float), X).fit()


def prever(modelo, df):
    return modelo.predict(sm.add_constant(df[PREDITORES].astype(float), has_constant='add'))


def metricas_previsao(y, previsto):
    y, previsto = np.asarray(y, float), np.asarray(previsto, float)
    erro = y - previsto
    return {
        'rmse': float(np.sqrt(np.mean(erro ** 2))),
        'mae': float(np.mean(np.abs(erro))),
        'r2': float(1 - np.sum(erro ** 2) / np.sum((y - y.mean()) ** 2)),
    }


def metricas_imputacao(imputado, verdade, dados):
    """Compara os valores preenchidos com os verdadeiros, só nas células que estavam ausentes."""
    saida = {}
    for v in COM_MISSING:
        m = dados[v].isna().to_numpy()
        erro = imputado.loc[m, v].to_numpy(float) - verdade.loc[m, v].to_numpy(float)
        dp = float(verdade.loc[m, v].std())
        saida[v] = {
            'n': int(m.sum()),
            'rmse': float(np.sqrt(np.mean(erro ** 2))),
            'mae': float(np.mean(np.abs(erro))),
            'vies': float(np.mean(erro)),
            'rmse_relativo_dp': float(np.sqrt(np.mean(erro ** 2)) / dp),   # < 1 = melhor que chutar a média
        }
    return saida


def tabela_coeficientes(modelo):
    ic = modelo.conf_int()
    return [{'termo': t, 'coef': float(modelo.params[t]), 'ep': float(modelo.bse[t]),
             'p': float(modelo.pvalues[t]), 'ic_inf': float(ic.loc[t, 0]), 'ic_sup': float(ic.loc[t, 1])}
            for t in modelo.params.index]


def vif(df):
    X = sm.add_constant(df[PREDITORES].astype(float))
    return {c: float(variance_inflation_factor(X.values, i)) for i, c in enumerate(X.columns) if c != 'const'}


def linha_de_base(dados, verdade):
    """Duas referências simples: casos completos e imputação pela média."""
    treino, teste = dados.conjunto == 'treino', dados.conjunto == 'teste'
    base = {}

    cc = dados[treino].dropna(subset=COM_MISSING)
    modelo = ajustar_previsao(cc)
    teste_cc = dados[teste].dropna(subset=COM_MISSING)
    base['casos_completos'] = {
        'n_treino': int(len(cc)), 'n_teste_avaliado': int(len(teste_cc)),
        'previsao': metricas_previsao(teste_cc[ALVO], prever(modelo, teste_cc)),
        'coeficientes': tabela_coeficientes(modelo),
        'obs': 'Descarta toda linha com ausência; no teste só consegue prever as linhas completas.',
    }

    media = dados.copy()
    for v in COM_MISSING:
        media[v] = media[v].fillna(dados.loc[treino, v].mean())
    modelo = ajustar_previsao(media[treino])
    base['media'] = {
        'imputacao': metricas_imputacao(media, verdade, dados),
        'previsao': metricas_previsao(media.loc[teste, ALVO], prever(modelo, media[teste])),
        'coeficientes': tabela_coeficientes(modelo),
    }

    modelo = ajustar_previsao(verdade[treino])
    base['oraculo'] = {
        'previsao': metricas_previsao(verdade.loc[teste, ALVO], prever(modelo, verdade[teste])),
        'coeficientes': tabela_coeficientes(modelo),
        'obs': 'Modelo com os dados verdadeiros (sem ausência): o melhor resultado possível.',
    }
    return base


def salvar_json(nome, conteudo):
    with open(RESULTADOS / nome, 'w', encoding='utf-8') as f:
        json.dump(conteudo, f, ensure_ascii=False, indent=2)


def arredondar(df):
    df = df.copy()
    for v, c in CASAS.items():
        df[v] = df[v].round(c)
    return df
