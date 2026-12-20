"""
ROTINA 2 - Imputação por BOOTSTRAP (regressão estocástica em B reamostragens) + previsão combinada

Ideia: em vez de uma única reta de imputação, reamostramos o treino B vezes. Em cada reamostragem b:
  a. ajustamos a regressão encadeada na amostra bootstrap (isso captura a incerteza dos coeficientes);
  b. preenchemos os ausentes do treino e do teste com a previsão + um resíduo sorteado
     (isso captura a variabilidade natural do dado ausente);
  c. ajustamos a regressão de previsão no treino preenchido e prevemos o teste.
Ao final combinamos as B versões:
  - valor imputado = média das B imputações, com intervalo percentil de 95%;
  - coeficientes combinados pelas regras de Rubin (variância dentro + entre imputações);
  - previsão = média das B previsões, com intervalo de previsão por percentis.

Uso: python 02_bootstrap.py          (n = N_PADRAO de comum.py)
     python 02_bootstrap.py --n 300   (outro tamanho; gere os dados antes com gerar_dados.py --n 300)
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from comum import (ALVO, CASAS, COM_MISSING, FIGURAS, RESULTADOS, ajustar_previsao, carregar,
                   imputar_encadeado, metricas_imputacao, metricas_previsao, prever, salvar_json)

B = 200
SEMENTE = 2026


def main():
    dados, verdade = carregar()
    rng = np.random.default_rng(SEMENTE)
    treino, teste = (dados.conjunto == 'treino').to_numpy(), (dados.conjunto == 'teste').to_numpy()
    idx_treino = np.flatnonzero(treino)
    faltando = {v: dados[v].isna().to_numpy() for v in COM_MISSING}

    imputacoes = {v: np.empty((B, faltando[v].sum())) for v in COM_MISSING}
    previsoes = np.empty((B, teste.sum()))
    previsoes_ruido = np.empty((B, teste.sum()))
    coefs, variancias = [], []

    for b in range(B):
        amostra = rng.choice(idx_treino, len(idx_treino), replace=True)
        # empilha: [amostra bootstrap] + [dados originais]; ajusta só na amostra, preenche os originais
        bloco = pd.concat([dados.iloc[amostra], dados], ignore_index=True)
        ajuste = np.r_[np.ones(len(amostra), bool), np.zeros(len(dados), bool)]
        preenchido, _ = imputar_encadeado(bloco, ajuste, n_iter=10, rng=rng)
        preenchido = preenchido.iloc[len(amostra):].reset_index(drop=True)
        for v in COM_MISSING:
            imputacoes[v][b] = preenchido.loc[faltando[v], v].to_numpy()

        modelo = ajustar_previsao(preenchido[treino])
        coefs.append(modelo.params.to_numpy())
        variancias.append(modelo.bse.to_numpy() ** 2)
        p = prever(modelo, preenchido[teste]).to_numpy()
        previsoes[b] = p
        previsoes_ruido[b] = p + rng.choice(modelo.resid.to_numpy(), len(p))
        if (b + 1) % 50 == 0:
            print(f'  bootstrap {b + 1}/{B}')
    termos = list(modelo.params.index)

    # Combinação das imputações -------------------------------------------------------------------
    imputado = dados.copy()
    cobertura_imput, largura_imput, linhas = {}, {}, []
    for v in COM_MISSING:
        media = imputacoes[v].mean(axis=0)
        inf, sup = np.percentile(imputacoes[v], [2.5, 97.5], axis=0)
        imputado.loc[faltando[v], v] = media
        real = verdade.loc[faltando[v], v].to_numpy()
        cobertura_imput[v] = float(np.mean((real >= inf) & (real <= sup)))
        largura_imput[v] = float(np.mean(sup - inf))
        linhas.append(pd.DataFrame({'id': dados.loc[faltando[v], 'id'].to_numpy(), 'variavel': v,
                                    'imputado': media.round(CASAS[v]), 'ic95_inf': inf.round(CASAS[v]),
                                    'ic95_sup': sup.round(CASAS[v])}))
    pd.concat(linhas).sort_values(['id', 'variavel']).to_csv(RESULTADOS / 'metodo2_intervalos_imputacao.csv', index=False)
    for v, c in CASAS.items():
        imputado[v] = imputado[v].round(c)
    imputado.drop(columns='sexo_M').to_csv(RESULTADOS / 'metodo2_dados_imputados.csv', index=False)
    aval_imput = metricas_imputacao(imputado, verdade, dados)
    for v in COM_MISSING:
        aval_imput[v]['cobertura_ic95'] = cobertura_imput[v]
        aval_imput[v]['largura_media_ic95'] = largura_imput[v]

    # Regras de Rubin para os coeficientes --------------------------------------------------------
    Q, U = np.array(coefs), np.array(variancias)
    qbar, ubar, bvar = Q.mean(0), U.mean(0), Q.var(0, ddof=1)
    total = ubar + (1 + 1 / B) * bvar
    r = (1 + 1 / B) * bvar / ubar
    gl = (B - 1) * (1 + 1 / r) ** 2
    ep = np.sqrt(total)
    tcrit = stats.t.ppf(0.975, gl)
    rubin = [{'termo': t, 'coef': float(qbar[i]), 'ep': float(ep[i]),
              'p': float(2 * stats.t.sf(abs(qbar[i] / ep[i]), gl[i])),
              'ic_inf': float(qbar[i] - tcrit[i] * ep[i]), 'ic_sup': float(qbar[i] + tcrit[i] * ep[i]),
              'fmi': float((r[i] + 2 / (gl[i] + 3)) / (r[i] + 1))}          # fração de informação perdida
             for i, t in enumerate(termos)]
    # Intervalo bootstrap percentil dos coeficientes (alternativa sem suposição de normalidade)
    pct = np.percentile(Q, [2.5, 97.5], axis=0)
    for i, linha in enumerate(rubin):
        linha['boot_inf'], linha['boot_sup'] = float(pct[0, i]), float(pct[1, i])

    # Previsão combinada --------------------------------------------------------------------------
    y_teste = dados.loc[teste, ALVO].to_numpy()
    prev = previsoes.mean(0)
    inf, sup = np.percentile(previsoes_ruido, [2.5, 97.5], axis=0)
    cobertura = float(np.mean((y_teste >= inf) & (y_teste <= sup)))
    saida = dados.loc[teste, ['id', ALVO]].copy()
    saida['previsto'], saida['ip95_inf'], saida['ip95_sup'] = prev.round(1), inf.round(1), sup.round(1)
    saida.to_csv(RESULTADOS / 'metodo2_previsoes_teste.csv', index=False)

    # Figuras -------------------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for a, v in zip(ax, COM_MISSING):
        real = verdade.loc[faltando[v], v].to_numpy()
        media = imputacoes[v].mean(0)
        li, ls = np.percentile(imputacoes[v], [2.5, 97.5], axis=0)
        ordem = np.argsort(real)
        a.errorbar(real[ordem], media[ordem], yerr=[media[ordem] - li[ordem], ls[ordem] - media[ordem]],
                   fmt='o', ms=3, color='#d9822b', ecolor='#f0c08a', elinewidth=1)
        lim = [real.min(), real.max()]
        a.plot(lim, lim, color='#999', lw=1, ls='--')
        a.set_title(f'{v} (cobertura {cobertura_imput[v]:.0%})')
        a.set_xlabel('valor verdadeiro'); a.set_ylabel('imputado (média ± IC95%)')
    fig.suptitle(f'Método 2 - bootstrap (B={B})')
    fig.tight_layout(); fig.savefig(FIGURAS / 'm2_imputado_vs_verdade.png', dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    for a, t in zip(ax, ['imc', 'colesterol', 'glicose']):
        i = termos.index(t)
        a.hist(Q[:, i], bins=25, color='#d9822b', alpha=.85)
        a.axvline(qbar[i], color='k', lw=1)
        a.set_title(f'coeficiente de {t}'); a.set_xlabel('valor nas B reamostragens')
    fig.tight_layout(); fig.savefig(FIGURAS / 'm2_distribuicao_coeficientes.png', dpi=150); plt.close(fig)

    resultado = {
        'metodo': f'Bootstrap (B={B}) + regressão encadeada estocástica + regras de Rubin',
        'B': B,
        'imputacao': aval_imput,
        'modelo_previsao': {'coeficientes': rubin},
        'previsao': {**metricas_previsao(y_teste, prev), 'cobertura_ip95': cobertura,
                     'largura_media_ip95': float(np.mean(sup - inf)), 'n_teste': int(teste.sum())},
    }
    salvar_json('metodo2.json', resultado)
    print('Imputação (RMSE):', {v: round(aval_imput[v]['rmse'], 2) for v in COM_MISSING})
    print('Cobertura IC95 imputação:', cobertura_imput)
    print('Previsão no teste:', {k: round(v, 3) for k, v in resultado['previsao'].items()})


if __name__ == '__main__':
    main()
