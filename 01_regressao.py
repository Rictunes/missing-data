"""
ROTINA 1 - Imputação por REGRESSÃO + regressão para previsão

Passos
  1. Análise exploratória: padrão de ausência e correlações.
  2. Regressão pertinente com casos completos: pressão sistólica ~ preditores (diagnóstico inicial).
  3. Imputação: regressão encadeada ajustada só no treino; preenche treino e teste.
  4. Regressão de previsão ajustada nos dados de treino já preenchidos (passo 3).
  5. Previsão no conjunto de teste e avaliação (imputação vs. verdade e previsão vs. pressão real).

Uso: python 01_regressao.py          (n = N_PADRAO de comum.py)
     python 01_regressao.py --n 300   (outro tamanho; gere os dados antes com gerar_dados.py --n 300)
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from comum import (ALVO, COM_MISSING, FIGURAS, RESULTADOS, PREDITORES, ajustar_previsao, arredondar,
                   carregar, imputar_encadeado, linha_de_base, metricas_imputacao, metricas_previsao,
                   prever, salvar_json, tabela_coeficientes, vif)


def main():
    dados, verdade = carregar()
    treino, teste = (dados.conjunto == 'treino').to_numpy(), (dados.conjunto == 'teste').to_numpy()

    # 1. Exploração ------------------------------------------------------------------------------
    padrao = (dados[COM_MISSING].isna().astype(int).astype(str).agg(''.join, axis=1)
              .value_counts().rename_axis('padrao').reset_index(name='linhas'))
    correlacao = dados[PREDITORES + [ALVO]].corr().round(3)
    # teste simples de MAR: a idade média difere entre quem tem e quem não tem IMC?
    mar = {v: {c: {'com_valor': float(dados.loc[dados[v].notna(), c].mean()),
                   'ausente': float(dados.loc[dados[v].isna(), c].mean())}
               for c in ['idade', 'fumante', 'atividade_h_sem']} for v in COM_MISSING}

    # 2. Regressão de casos completos ------------------------------------------------------------
    cc = dados[treino].dropna(subset=COM_MISSING)
    modelo_cc = ajustar_previsao(cc)

    # 3. Imputação por regressão encadeada -------------------------------------------------------
    imputado, coef_imput = imputar_encadeado(dados, treino, n_iter=10)
    imputado = arredondar(imputado)
    imputado.drop(columns='sexo_M').to_csv(RESULTADOS / 'metodo1_dados_imputados.csv', index=False)
    aval_imput = metricas_imputacao(imputado, verdade, dados)

    # 4. Regressão de previsão nos dados preenchidos ---------------------------------------------
    modelo = ajustar_previsao(imputado[treino])
    residuos = modelo.resid
    from statsmodels.stats.diagnostic import het_breuschpagan
    from scipy import stats
    bp = het_breuschpagan(residuos, modelo.model.exog)
    sw = stats.shapiro(residuos)

    # 5. Previsão no teste -----------------------------------------------------------------------
    prev = modelo.get_prediction(
        __import__('statsmodels.api', fromlist=['add_constant']).add_constant(
            imputado.loc[teste, PREDITORES].astype(float), has_constant='add')).summary_frame(alpha=0.05)
    y_teste = imputado.loc[teste, ALVO].to_numpy()
    cobertura = float(np.mean((y_teste >= prev['obs_ci_lower']) & (y_teste <= prev['obs_ci_upper'])))
    saida_prev = imputado.loc[teste, ['id', ALVO]].copy()
    saida_prev['previsto'] = prev['mean'].round(1).to_numpy()
    saida_prev['ip95_inf'] = prev['obs_ci_lower'].round(1).to_numpy()
    saida_prev['ip95_sup'] = prev['obs_ci_upper'].round(1).to_numpy()
    saida_prev.to_csv(RESULTADOS / 'metodo1_previsoes_teste.csv', index=False)

    # Figuras ------------------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for a, v in zip(ax, COM_MISSING):
        m = dados[v].isna()
        a.scatter(verdade.loc[m, v], imputado.loc[m, v], s=14, color='#2a6fdb')
        lim = [verdade.loc[m, v].min(), verdade.loc[m, v].max()]
        a.plot(lim, lim, color='#999', lw=1, ls='--')
        a.set_title(v); a.set_xlabel('valor verdadeiro'); a.set_ylabel('valor imputado')
    fig.suptitle('Método 1 - imputado x verdadeiro (células ausentes)')
    fig.tight_layout(); fig.savefig(FIGURAS / 'm1_imputado_vs_verdade.png', dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].scatter(modelo.fittedvalues, residuos, s=10, color='#2a6fdb'); ax[0].axhline(0, color='#999', lw=1)
    ax[0].set_xlabel('valor ajustado'); ax[0].set_ylabel('resíduo'); ax[0].set_title('Resíduos x ajustados')
    stats.probplot(residuos, plot=ax[1]); ax[1].set_title('QQ-plot dos resíduos')
    ax[1].get_lines()[0].set_markersize(3)
    fig.tight_layout(); fig.savefig(FIGURAS / 'm1_diagnostico.png', dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    im = ax.imshow(correlacao.values, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(len(correlacao))); ax.set_xticklabels(correlacao.columns, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(correlacao))); ax.set_yticklabels(correlacao.columns, fontsize=8)
    for i in range(len(correlacao)):
        for j in range(len(correlacao)):
            ax.text(j, i, f'{correlacao.values[i, j]:.2f}', ha='center', va='center', fontsize=6.5)
    fig.colorbar(im, fraction=0.046); ax.set_title('Correlações (pares observados)')
    fig.tight_layout(); fig.savefig(FIGURAS / 'correlacoes.png', dpi=150); plt.close(fig)

    resultado = {
        'metodo': 'Regressão encadeada (imputação determinística) + OLS',
        'exploracao': {'padrao_ausencia': padrao.to_dict('records'),
                       'ausentes': {v: int(dados[v].isna().sum()) for v in COM_MISSING},
                       'linhas_com_ausencia': int(dados[COM_MISSING].isna().any(axis=1).sum()),
                       'mar': mar, 'correlacao_com_alvo': correlacao[ALVO].drop(ALVO).to_dict()},
        'casos_completos': {'n': int(len(cc)), 'r2': float(modelo_cc.rsquared),
                            'r2_ajustado': float(modelo_cc.rsquared_adj),
                            'coeficientes': tabela_coeficientes(modelo_cc)},
        'modelos_imputacao': coef_imput,
        'imputacao': aval_imput,
        'modelo_previsao': {'n': int(treino.sum()), 'r2': float(modelo.rsquared),
                            'r2_ajustado': float(modelo.rsquared_adj), 'f_p': float(modelo.f_pvalue),
                            'sigma': float(np.sqrt(modelo.scale)), 'coeficientes': tabela_coeficientes(modelo),
                            'vif': vif(imputado[treino]), 'breusch_pagan_p': float(bp[1]),
                            'shapiro_p': float(sw.pvalue)},
        'previsao': {**metricas_previsao(y_teste, prev['mean']), 'cobertura_ip95': cobertura,
                     'n_teste': int(teste.sum())},
        'linha_de_base': linha_de_base(dados, verdade),
    }
    salvar_json('metodo1.json', resultado)

    print('Imputação (RMSE):', {v: round(aval_imput[v]['rmse'], 2) for v in COM_MISSING})
    print('Previsão no teste:', {k: round(v, 3) for k, v in resultado['previsao'].items()})
    print('R² treino:', round(modelo.rsquared, 3))


if __name__ == '__main__':
    main()
