"""
Gera o PDF com os resultados dos três métodos: resultados/n<N>/Relatorio_Missing_Data_n<N>.pdf

Uso: python gerar_relatorio.py  (ou --n 300 para outro tamanho de amostra)
Lê resultados/metodo1.json, metodo2.json e (se existir) metodo3.json.
Requer: reportlab, matplotlib, pandas, numpy.
"""
import json
from datetime import date

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from comum import ALVO, COM_MISSING, DADOS, FIGURAS, N, N_TESTE, N_TREINO, RESULTADOS, carregar

COR = {'m1': '#2a6fdb', 'm2': '#d9822b', 'm3': '#7b3fbf', 'base': '#8a8f98'}
NOMES_TERMOS = {'const': 'intercepto', 'idade': 'idade', 'sexo_M': 'sexo (M)', 'fumante': 'fumante',
                'atividade_h_sem': 'atividade (h/sem)', 'imc': 'IMC', 'colesterol': 'colesterol',
                'glicose': 'glicose'}

# ------------------------------------------------------------------------------------ estilos
base = getSampleStyleSheet()
S = {
    'titulo': ParagraphStyle('t', parent=base['Title'], fontSize=20, leading=24, spaceAfter=6),
    'sub': ParagraphStyle('s', parent=base['Normal'], fontSize=10.5, textColor=colors.HexColor('#555555'),
                          alignment=TA_CENTER, spaceAfter=14),
    'h1': ParagraphStyle('h1', parent=base['Heading1'], fontSize=15, leading=19, spaceBefore=10, spaceAfter=6,
                         textColor=colors.HexColor('#1d2b4f'), keepWithNext=1),
    'h2': ParagraphStyle('h2', parent=base['Heading2'], fontSize=12, leading=15, spaceBefore=8, spaceAfter=4,
                         textColor=colors.HexColor('#1d2b4f'), keepWithNext=1),
    'p': ParagraphStyle('p', parent=base['Normal'], fontSize=10, leading=14, spaceAfter=6),
    'leg': ParagraphStyle('l', parent=base['Normal'], fontSize=8.5, leading=11, textColor=colors.HexColor('#555555'),
                          alignment=TA_CENTER, spaceAfter=8),
    'cel': ParagraphStyle('c', parent=base['Normal'], fontSize=8.5, leading=10.5),
    'code': ParagraphStyle('code', parent=base['Code'], fontSize=7.5, leading=9.5, backColor=colors.HexColor('#f4f5f7'),
                           borderPadding=5, spaceAfter=8),
    'aviso': ParagraphStyle('a', parent=base['Normal'], fontSize=10, leading=14, backColor=colors.HexColor('#fff4e0'),
                            borderPadding=8, borderColor=colors.HexColor('#d9822b'), borderWidth=0.8, spaceAfter=10),
}


def P(texto, estilo='p'):
    return Paragraph(sobrescrito(texto), S[estilo])


def sobrescrito(texto):
    return texto.replace('²', '<super>2</super>')


def tabela(linhas, larguras=None, destaque_col0=False):
    cab = ParagraphStyle('ch', parent=S['cel'], textColor=colors.white, fontName='Helvetica-Bold')
    dados = [[c if not isinstance(c, str) else Paragraph(sobrescrito(c), cab if i == 0 else S['cel']) for c in l]
             for i, l in enumerate(linhas)]
    t = Table(dados, colWidths=larguras, repeatRows=1, hAlign='LEFT')
    estilo = [('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1d2b4f')),
              ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
              ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
              ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f4f5f7')]),
              ('LINEBELOW', (0, 0), (-1, -1), 0.25, colors.HexColor('#d0d4da')),
              ('TOPPADDING', (0, 0), (-1, -1), 3), ('BOTTOMPADDING', (0, 0), (-1, -1), 3)]
    t.setStyle(TableStyle(estilo))
    return t


def figura(nome, largura=16.5, legenda=None):
    caminho = FIGURAS / nome
    if not caminho.exists():
        return []
    img = Image(str(caminho))
    proporcao = img.imageHeight / img.imageWidth
    img.drawWidth, img.drawHeight = largura * cm, largura * cm * proporcao
    itens = [img]
    if legenda:
        itens.append(P(legenda, 'leg'))
    return [KeepTogether(itens)]


def f(x, c=2):
    return f'{x:,.{c}f}'.replace(',', 'X').replace('.', ',').replace('X', '.')


def fp(p):
    return '< 0,001' if p < 0.001 else f(p, 3)


def ler(nome):
    caminho = RESULTADOS / nome
    return json.loads(caminho.read_text(encoding='utf-8')) if caminho.exists() else None


def tabela_coefs(coefs, extra=None):
    cab = ['Termo', 'Coef.', 'Erro-padrão', 'p-valor', 'IC 95%']
    if extra:
        cab += [e[0] for e in extra]
    linhas = [cab]
    for c in coefs:
        l = [NOMES_TERMOS.get(c['termo'], c['termo']), f(c['coef'], 3), f(c['ep'], 3), fp(c['p']),
             f'[{f(c["ic_inf"], 2)} ; {f(c["ic_sup"], 2)}]']
        if extra:
            l += [e[1](c) for e in extra]
        linhas.append(l)
    return linhas


def tabela_imput(aval, extra=False):
    cab = ['Variável', 'n ausentes', 'RMSE', 'MAE', 'Viés', 'RMSE / DP']
    if extra:
        cab += ['Cobertura IC95%', 'Largura IC95%']
    linhas = [cab]
    for v in COM_MISSING:
        a = aval[v]
        l = [v, str(a['n']), f(a['rmse']), f(a['mae']), f(a['vies']), f(a['rmse_relativo_dp'])]
        if extra:
            l += [f'{a["cobertura_ic95"] * 100:.0f}%'.replace('.', ','), f(a['largura_media_ic95'], 1)]
        linhas.append(l)
    return linhas


# ------------------------------------------------------------------------------------ comparações pareadas
def erros_padronizados(arquivo, dados, verdade, media_treino=None):
    """Erro de cada célula ausente dividido pelo DP verdadeiro da variável (para juntar as 3 variáveis)."""
    if media_treino is not None:
        imp = dados.copy()
        for v in COM_MISSING:
            imp[v] = imp[v].fillna(media_treino[v])
    else:
        imp = pd.read_csv(RESULTADOS / arquivo)
    z = []
    for v in COM_MISSING:
        m = dados[v].isna().to_numpy()
        dp = verdade.loc[m, v].std()
        z.append((imp.loc[m, v].to_numpy(float) - verdade.loc[m, v].to_numpy(float)) / dp)
    return np.concatenate(z)


def bootstrap_diferenca(e_a, e_b, n=5000, semente=1):
    """IC95% para RMSE(a) - RMSE(b), reamostrando os mesmos itens (comparação pareada)."""
    rng = np.random.default_rng(semente)
    idx = rng.integers(0, len(e_a), (n, len(e_a)))
    d = np.sqrt((e_a[idx] ** 2).mean(1)) - np.sqrt((e_b[idx] ** 2).mean(1))
    return float(np.sqrt((e_a ** 2).mean()) - np.sqrt((e_b ** 2).mean())), *np.percentile(d, [2.5, 97.5])


def texto_contexto_m3(m3):
    if not m3:
        return '<b>as linhas completas do treino</b> (ou o máximo delas que couber na janela de contexto)'
    cf = m3['config']
    total = cf.get('linhas_completas_treino', cf['linhas_contexto'])
    if cf['linhas_contexto'] >= total:
        return f'<b>todas as {total} linhas completas do treino</b>'
    return f'<b>{cf["linhas_contexto"]} das {total} linhas completas do treino</b>, sorteadas ao acaso'


def limite_contexto_m3(m3):
    if not m3:
        return ''
    cf = m3['config']
    if cf['linhas_contexto'] >= cf.get('linhas_completas_treino', cf['linhas_contexto']):
        return ''
    return (f' Nem todas as linhas cabem na janela de contexto do modelo (num_ctx = {f(cf["num_ctx"], 0)} tokens; '
            f'cada linha ocupa cerca de {f(cf["tokens_por_linha"], 1)} tokens), enquanto a regressão e o bootstrap '
            'usam todas. Essa é uma limitação real da abordagem: o "aprendizado" do LLM não escala com o tamanho do '
            'conjunto de dados.')


def texto_ganho_por_variavel(media, m1):
    ganho = {v: 1 - m1[v]['rmse_relativo_dp'] / media[v]['rmse_relativo_dp'] for v in COM_MISSING}
    ordem = sorted(COM_MISSING, key=lambda v: -ganho[v])
    partes = ', '.join(f'{v} {ganho[v] * 100:.0f}%' for v in ordem)
    texto = f'Redução do erro da regressão em relação à média, por variável: {partes}.'
    fracas = [v for v in COM_MISSING if ganho[v] < 0.05]
    if fracas:
        texto += (f' Em {", ".join(fracas)} as demais variáveis explicam pouco com esta amostra, e nenhum método '
                  'supera muito a média.')
    return texto


def secao_tamanhos():
    """Compara os resultados de todos os tamanhos de amostra já rodados (pastas resultados/n<N>)."""
    rodadas = []
    for pasta in (RESULTADOS.parent).glob('n*'):
        if not pasta.name[1:].isdigit():
            continue
        js = {m: (json.loads((pasta / f'{m}.json').read_text(encoding='utf-8'))
                  if (pasta / f'{m}.json').exists() else None) for m in ('metodo1', 'metodo2', 'metodo3')}
        if js['metodo1'] and js['metodo2']:
            rodadas.append((int(pasta.name[1:]), js))
    if len(rodadas) < 2:
        return []
    rodadas.sort(key=lambda r: r[0])
    linhas = [['n', 'Método', 'RMSE/DP IMC', 'RMSE/DP colest.', 'RMSE/DP glicose', 'RMSE previsão', 'R²']]
    for n, js in rodadas:
        base = js['metodo1']['linha_de_base']
        itens = [('Média', base['media']['imputacao'], base['media']['previsao']),
                 ('M1 Regressão', js['metodo1']['imputacao'], js['metodo1']['previsao']),
                 ('M2 Bootstrap', js['metodo2']['imputacao'], js['metodo2']['previsao'])]
        if js['metodo3']:
            itens.append(('M3 Qwen3 (IA)', js['metodo3']['imputacao'], js['metodo3']['previsao']))
        itens.append(('Oráculo', None, base['oraculo']['previsao']))
        for nome, imp, prev in itens:
            linhas.append([f(n, 0), nome] + ([f(imp[v]['rmse_relativo_dp'], 3) for v in COM_MISSING] if imp
                                              else ['-'] * 3) + [f(prev['rmse']), f(prev['r2'], 3)])
    return [P('9. Efeito do tamanho da amostra', 'h1'),
            P('Resultados de todas as rodadas já feitas neste projeto, uma por tamanho de amostra (mesma semente '
              'e mesmo mecanismo de ausência). O RMSE/DP permite comparar entre tamanhos: 1,000 equivale a chutar a '
              'média. Com amostras maiores os coeficientes de imputação ficam mais precisos e os testes ganham poder '
              'para distinguir os métodos.'),
            tabela(linhas, [1.4 * cm, 3.2 * cm, 2.3 * cm, 2.5 * cm, 2.5 * cm, 2.4 * cm, 1.6 * cm]),
            Spacer(1, 6), P(texto_evolucao(rodadas))]


def texto_evolucao(rodadas):
    def media_rel(imp):
        return float(np.mean([imp[v]['rmse_relativo_dp'] for v in COM_MISSING]))
    (n0, a), (n1, b) = rodadas[0], rodadas[-1]
    partes = [f'regressão de {f(media_rel(a["metodo1"]["imputacao"]), 3)} para '
              f'{f(media_rel(b["metodo1"]["imputacao"]), 3)}',
              f'bootstrap de {f(media_rel(a["metodo2"]["imputacao"]), 3)} para '
              f'{f(media_rel(b["metodo2"]["imputacao"]), 3)}']
    if a['metodo3'] and b['metodo3']:
        partes.append(f'Qwen3 de {f(media_rel(a["metodo3"]["imputacao"]), 3)} para '
                      f'{f(media_rel(b["metodo3"]["imputacao"]), 3)}')
    return (f'<b>Leitura.</b> De n = {f(n0, 0)} para n = {f(n1, 0)}, o RMSE/DP médio das três variáveis foi: '
            + '; '.join(partes) + '. Os métodos estatísticos aproveitam toda a amostra adicional para estimar '
            'melhor as relações; o LLM recebe apenas o que cabe na janela de contexto e não ajusta parâmetros, '
            'então não ganha na mesma proporção.')


# ------------------------------------------------------------------------------------ relatório
def main():
    m1, m2, m3 = ler('metodo1.json'), ler('metodo2.json'), ler('metodo3.json')
    if not (m1 and m2):
        raise SystemExit(f'Rode antes 01_regressao.py --n {N} e 02_bootstrap.py --n {N}.')
    B = m2['B']
    pct_aus = {v: 100 * m1['exploracao']['ausentes'][v] / N for v in COM_MISSING}
    base = m1['linha_de_base']
    dados, verdade = carregar()
    treino = dados.conjunto == 'treino'
    media_treino = {v: dados.loc[treino, v].mean() for v in COM_MISSING}

    # ---- comparação de imputação (erro padronizado agrupado) e de previsão (pareada no teste)
    z = {'media': erros_padronizados(None, dados, verdade, media_treino),
         'm1': erros_padronizados('metodo1_dados_imputados.csv', dados, verdade),
         'm2': erros_padronizados('metodo2_dados_imputados.csv', dados, verdade)}
    if m3:
        z['m3'] = erros_padronizados('metodo3_dados_imputados.csv', dados, verdade)
    rmse_z = {k: float(np.sqrt((v ** 2).mean())) for k, v in z.items()}
    y = pd.read_csv(RESULTADOS / 'metodo1_previsoes_teste.csv')
    erro_prev = {'m1': y[ALVO] - y['previsto'],
                 'm2': (lambda d: d[ALVO] - d['previsto'])(pd.read_csv(RESULTADOS / 'metodo2_previsoes_teste.csv'))}
    if m3:
        erro_prev['m3'] = (lambda d: d[ALVO] - d['previsto'])(pd.read_csv(RESULTADOS / 'metodo3_previsoes_teste.csv'))
    erro_prev = {k: v.to_numpy(float) for k, v in erro_prev.items()}

    # ---- figura comparativa
    metodos = [('Média', 'media', COR['base']), ('M1 Regressão', 'm1', COR['m1']), ('M2 Bootstrap', 'm2', COR['m2'])]
    if m3:
        metodos.append(('M3 Qwen3 (IA)', 'm3', COR['m3']))
    aval = {'media': base['media']['imputacao'], 'm1': m1['imputacao'], 'm2': m2['imputacao']}
    prevs = {'Casos completos': base['casos_completos']['previsao'], 'Média': base['media']['previsao'],
             'M1 Regressão': m1['previsao'], 'M2 Bootstrap': m2['previsao']}
    if m3:
        aval['m3'] = m3['imputacao']
        prevs['M3 Qwen3 (IA)'] = m3['previsao']
    prevs['Oráculo (sem ausência)'] = base['oraculo']['previsao']

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={'width_ratios': [1.5, 1]})
    largura = 0.8 / len(metodos)
    for i, (nome, chave, cor) in enumerate(metodos):
        vals = [aval[chave][v]['rmse_relativo_dp'] for v in COM_MISSING]
        ax[0].bar(np.arange(3) + (i - (len(metodos) - 1) / 2) * largura, vals, largura, label=nome, color=cor)
    ax[0].axhline(1, color='#555', lw=0.8, ls=':')
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels(COM_MISSING)
    ax[0].set_ylabel('RMSE / DP (menor = melhor)'); ax[0].set_title('Erro de imputação')
    ax[0].legend(fontsize=8, frameon=False, loc='upper center', ncol=len(metodos), bbox_to_anchor=(0.5, -0.12))
    ax[0].set_ylim(0, max(1.1, ax[0].get_ylim()[1]))
    nomes = list(prevs)
    cores = [COR['base'], COR['base'], COR['m1'], COR['m2']] + ([COR['m3']] if m3 else []) + ['#2e2e2e']
    ax[1].barh(nomes, [prevs[n]['rmse'] for n in nomes], color=cores)
    ax[1].invert_yaxis(); ax[1].set_xlabel('RMSE no teste (mmHg)'); ax[1].set_title('Erro de previsão da pressão')
    lo = min(p['rmse'] for p in prevs.values())
    ax[1].set_xlim(lo * 0.9, max(p['rmse'] for p in prevs.values()) * 1.03)
    for s in ('top', 'right'):
        ax[0].spines[s].set_visible(False); ax[1].spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(FIGURAS / 'comparacao.png', dpi=150); plt.close(fig)

    # ================================================================== conteúdo
    el = []
    el += [Spacer(1, 1.5 * cm), P('IA para preencher dados ausentes?', 'titulo'),
           P('Regressão, bootstrap e um modelo de linguagem local (Qwen3 14B via Ollama) comparados num '
             f'conjunto de dados fictício com n = {f(N, 0)} &nbsp;·&nbsp; {date.today().strftime("%d/%m/%Y")}', 'sub')]

    el += [P('1. Objetivo e hipótese', 'h1'),
           P('Dados ausentes (<i>missing data</i>) são um problema clássico da estatística. As técnicas usuais '
             'preenchem os buracos aprendendo as relações entre as variáveis nos próprios dados: a <b>regressão</b> '
             'prevê o valor que falta a partir das demais colunas e o <b>bootstrap</b> repete esse processo em '
             'muitas reamostragens para medir a incerteza.'),
           P('A hipótese testada aqui é que um <b>modelo de linguagem (IA)</b>, recebendo o próprio conjunto de '
             'dados como exemplos dentro do prompt, sem nenhum treino adicional, consegue preencher os ausentes '
             'com qualidade comparável. Para julgar isso de forma objetiva, os três métodos seguem o mesmo roteiro: '
             '(1) preencher os ausentes; (2) ajustar a mesma regressão de previsão da pressão sistólica nos dados '
             'preenchidos; (3) prever um conjunto de teste que o modelo nunca viu.')]

    ex = m1['exploracao']
    el += [P('2. Os dados', 'h1'),
           P(f'Foram simuladas {f(N, 0)} pessoas ({f(N_TREINO, 0)} de treino, {f(N_TESTE, 0)} de teste) com sete variáveis explicativas e uma '
             f'resposta, a pressão arterial sistólica (mmHg). As relações verdadeiras são conhecidas porque os '
             f'dados foram gerados por nós (arquivo <font face="Courier">gerar_dados.py</font>). Três variáveis '
             f'numéricas têm ausência: IMC ({ex["ausentes"]["imc"]} valores), colesterol '
             f'({ex["ausentes"]["colesterol"]}) e glicose ({ex["ausentes"]["glicose"]}), atingindo '
             f'{ex["linhas_com_ausencia"]} das {f(N, 0)} linhas ({100 * ex["linhas_com_ausencia"] / N:.0f}%).'),
           tabela([['Variável', 'Tipo', 'Ausência', 'Descrição'],
                   ['idade', 'numérica', '-', 'anos (25 a 75)'],
                   ['sexo', 'categórica', '-', 'F / M'],
                   ['fumante', 'binária', '-', '0 = não, 1 = sim'],
                   ['atividade_h_sem', 'numérica', '-', 'horas de atividade física por semana'],
                   ['imc', 'numérica', f'{ex["ausentes"]["imc"]} ({pct_aus["imc"]:.0f}%)', 'kg/m²; falta mais em pessoas mais velhas'],
                   ['colesterol', 'numérica', f'{ex["ausentes"]["colesterol"]} ({pct_aus["colesterol"]:.0f}%)', 'mg/dL; falta mais em fumantes'],
                   ['glicose', 'numérica', f'{ex["ausentes"]["glicose"]} ({pct_aus["glicose"]:.0f}%)', 'mg/dL; falta mais em sedentários'],
                   ['pressao_sistolica', 'numérica', '-', 'mmHg; variável a prever']],
                  [3.4 * cm, 2.2 * cm, 2.4 * cm, 8.5 * cm]),
           Spacer(1, 6),
           P('<b>Mecanismo de ausência.</b> A chance de faltar depende de variáveis observadas, o que se chama '
             'MAR (<i>Missing At Random</i>). Nesse cenário, descartar as linhas incompletas ou preencher pela média '
             'distorce os resultados, enquanto métodos que usam as outras colunas conseguem corrigir. A tabela '
             'abaixo mostra a evidência nos próprios dados:')]
    mar = ex['mar']
    el += [tabela([['Comparação', 'Com valor', 'Ausente'],
                   ['idade média: IMC', f(mar['imc']['idade']['com_valor'], 1), f(mar['imc']['idade']['ausente'], 1)],
                   ['% fumantes: colesterol', f(100 * mar['colesterol']['fumante']['com_valor'], 0) + '%',
                    f(100 * mar['colesterol']['fumante']['ausente'], 0) + '%'],
                   ['atividade média: glicose', f(mar['glicose']['atividade_h_sem']['com_valor'], 2),
                    f(mar['glicose']['atividade_h_sem']['ausente'], 2)]], [6 * cm, 3 * cm, 3 * cm]),
           Spacer(1, 6)]
    el += figura('correlacoes.png', 10.5, 'Figura 1 - Correlações entre as variáveis (pares observados). '
                 'IMC, idade e colesterol são os preditores mais associados à pressão.')

    el += [P('3. Como os métodos são avaliados', 'h1'),
           P('Como os dados são fictícios, guardamos os valores verdadeiros que foram apagados '
             '(<font face="Courier">dados_verdade.csv</font>). Esse arquivo <b>nunca</b> é mostrado aos métodos; '
             'serve apenas para medir o erro. Usamos duas famílias de métricas:'),
           P('<b>Qualidade da imputação</b>: RMSE (raiz do erro quadrático médio), MAE (erro absoluto médio) e viés, '
             'calculados só nas células que estavam ausentes. A coluna <b>RMSE / DP</b> divide o RMSE pelo desvio-padrão '
             'da variável: 1,00 equivale a chutar a média; quanto menor, melhor.'),
           P('<b>Qualidade da previsão</b>: o modelo de previsão é sempre o mesmo, uma regressão linear (MQO): '
             '<font face="Courier">pressão ~ idade + sexo + fumante + atividade + IMC + colesterol + glicose</font>, '
             f'ajustada nos {f(N_TREINO, 0)} de treino já preenchidos e avaliada nos {f(N_TESTE, 0)} de teste (RMSE, MAE e R²). Os ausentes do '
             'teste também são preenchidos, usando apenas o que foi aprendido no treino.'),
           P('<b>Referências</b>: (a) <i>casos completos</i>, que descarta as linhas incompletas; (b) <i>média</i>, que '
             'preenche com a média do treino; (c) <i>oráculo</i>, que usa os dados verdadeiros sem ausência, o '
             'melhor resultado possível. A pressão (alvo) não é usada para imputar, para não vazar informação do '
             'teste.'),
           PageBreak()]

    # ------------------------------------------------------------ Método 1
    cc, mp = m1['casos_completos'], m1['modelo_previsao']
    el += [P('4. Método 1: imputação por regressão', 'h1'),
           P('<b>Passo 1. Regressão pertinente com os casos completos.</b> Antes de imputar, ajustamos a regressão '
             f'da pressão só nas {cc["n"]} linhas de treino sem ausência (de {f(N_TREINO, 0)}). Ela mostra quais variáveis importam e '
             f'serve de diagnóstico inicial (R² = {f(cc["r2"], 3)}; R² ajustado = {f(cc["r2_ajustado"], 3)}).'),
           tabela(tabela_coefs(cc['coeficientes']), [3.2 * cm, 2.2 * cm, 2.6 * cm, 2.2 * cm, 4.2 * cm]),
           Spacer(1, 6),
           P('Descartar linhas joga fora '
             f'{N_TREINO - cc["n"]} observações ({100 * (N_TREINO - cc["n"]) / N_TREINO:.0f}% do treino) e, sob MAR, pode enviesar os '
             'coeficientes. Por isso imputamos.'),
           P('<b>Passo 2. Modelos de imputação (regressão encadeada).</b> Para cada variável com ausência ajustamos '
             'uma regressão dela contra todas as outras explicativas: as completas e as demais com ausência. '
             'Começamos preenchendo com a média e repetimos o ciclo 10 vezes. A cada volta, cada variável é prevista '
             'usando as versões mais recentes das outras, até os valores estabilizarem. Os modelos são ajustados '
             'só no treino. Equações finais:')]
    for v, coefs in m1['modelos_imputacao'].items():
        termos = ' '.join(f'{"+" if b >= 0 else "-"} {f(abs(b), 3)}·{NOMES_TERMOS.get(t, t)}'
                          for t, b in coefs.items() if t != 'const')
        el.append(P(f'<font face="Courier" size="8">{v} = {f(coefs["const"], 2)} {termos}</font>'))
    el += [P('<b>Passo 3. Preenchimento e qualidade da imputação.</b> Cada valor ausente recebe o valor previsto '
             'pela equação correspondente (imputação determinística).'),
           tabela(tabela_imput(m1['imputacao']), [3 * cm, 2.3 * cm, 2 * cm, 2 * cm, 2 * cm, 2.4 * cm])]
    el += figura('m1_imputado_vs_verdade.png', 16, 'Figura 2 - Valores imputados pela regressão contra os '
                 'verdadeiros. Os pontos ficam numa faixa estreita: a imputação determinística "encolhe" a variabilidade.')
    el += [P(f'<b>Passo 4. Regressão de previsão nos dados preenchidos.</b> Com o treino completo ({f(N_TREINO, 0)} linhas), '
             f'ajustamos o modelo de previsão: R² = {f(mp["r2"], 3)}, R² ajustado = {f(mp["r2_ajustado"], 3)}, '
             f'erro-padrão residual = {f(mp["sigma"], 2)} mmHg, teste F p {fp(mp["f_p"])}.'),
           tabela(tabela_coefs(mp['coeficientes'], [('VIF', lambda c: f(mp['vif'][c['termo']], 2)
                                                       if c['termo'] in mp['vif'] else '-')]),
                  [3.2 * cm, 2 * cm, 2.4 * cm, 2 * cm, 4 * cm, 1.6 * cm]),
           Spacer(1, 6),
           P(f'<b>Diagnóstico.</b> VIF máximo = {f(max(mp["vif"].values()), 2)} (abaixo de 5, sem multicolinearidade '
             f'preocupante); Breusch-Pagan p = {fp(mp["breusch_pagan_p"])} '
             f'({"sem evidência de" if mp["breusch_pagan_p"] > 0.05 else "há indício de"} heterocedasticidade); '
             f'Shapiro-Wilk dos resíduos p = {fp(mp["shapiro_p"])} '
             f'({"compatível com" if mp["shapiro_p"] > 0.05 else "desvio da"} normalidade).')]
    el += figura('m1_diagnostico.png', 13, 'Figura 3 - Resíduos do modelo de previsão (Método 1).')
    pv = m1['previsao']
    el += [P(f'<b>Passo 5. Previsão no teste.</b> Os {f(N_TESTE, 0)} pacientes de teste têm seus ausentes preenchidos pelas '
             'equações do passo 2 e, em seguida, a pressão é prevista. Resultado: '
             f'RMSE = {f(pv["rmse"])} mmHg, MAE = {f(pv["mae"])} mmHg, R² = {f(pv["r2"], 3)}. '
             f'O intervalo de previsão de 95% contém a pressão real em {pv["cobertura_ip95"] * 100:.0f}% dos casos.')]

    # ------------------------------------------------------------ Método 2
    pv2 = m2['previsao']
    el += [P('5. Método 2: imputação por bootstrap', 'h1'),
           P('A imputação do Método 1 trata o valor preenchido como se fosse conhecido com certeza. O bootstrap '
             'corrige isso gerando muitas versões plausíveis dos dados e combinando-as. É a lógica da '
             '<i>imputação múltipla</i>.'),
           P(f'<b>Passo 1. Reamostragem.</b> Sorteamos, com reposição, {f(N_TREINO, 0)} linhas do treino; repetimos '
             f'B = {m2["B"]} vezes. Cada amostra bootstrap dá coeficientes de imputação ligeiramente diferentes, '
             'refletindo a incerteza sobre as equações.'),
           P('<b>Passo 2. Imputação estocástica.</b> Em cada amostra ajustamos a mesma regressão encadeada do '
             'Método 1 e preenchemos os ausentes do treino e do teste originais com o valor previsto <b>mais um '
             'resíduo sorteado</b> do próprio modelo. Isso devolve aos dados preenchidos a variabilidade natural '
             'que a reta sozinha apaga.'),
           P(f'<b>Passo 3. Combinação das imputações.</b> Cada célula ausente terá {B} valores; usamos a média '
             'como estimativa e os percentis 2,5% e 97,5% como intervalo de 95%. Como sabemos a verdade, '
             'verificamos a <b>cobertura</b>: a fração de células em que o valor real caiu dentro do intervalo, '
             'que deveria ficar perto de 95%.'),
           tabela(tabela_imput(m2['imputacao'], extra=True),
                  [2.4 * cm, 1.8 * cm, 1.6 * cm, 1.6 * cm, 1.6 * cm, 2 * cm, 2.6 * cm, 2.4 * cm])]
    el += figura('m2_imputado_vs_verdade.png', 16, f'Figura 4 - Imputação bootstrap: média das {B} imputações e '
                 'intervalo de 95% de cada célula, contra o valor verdadeiro.')
    el += [P(f'<b>Passo 4. Regressão de previsão em cada versão e regras de Rubin.</b> Ajustamos a regressão da '
             'pressão em cada uma das {B} versões preenchidas do treino. Os coeficientes são combinados pelas '
             'regras de Rubin: o erro-padrão final soma a variância <i>dentro</i> de cada ajuste e a variância '
             '<i>entre</i> as versões. A coluna FMI (fração de informação perdida) indica quanto da incerteza de '
             'cada coeficiente vem dos dados ausentes. Também mostramos o IC bootstrap percentil.'),
           tabela(tabela_coefs(m2['modelo_previsao']['coeficientes'],
                               [('FMI', lambda c: f(c['fmi'], 2)),
                                ('IC bootstrap', lambda c: f'[{f(c["boot_inf"], 2)} ; {f(c["boot_sup"], 2)}]')]),
                  [2.7 * cm, 1.6 * cm, 1.9 * cm, 1.7 * cm, 3.3 * cm, 1.2 * cm, 3.3 * cm])]
    el += figura('m2_distribuicao_coeficientes.png', 15, 'Figura 5 - Distribuição bootstrap dos coeficientes das '
                 'variáveis imputadas no modelo de previsão.')
    el += [P(f'<b>Passo 5. Previsão no teste.</b> A previsão final de cada paciente é a média das {B} previsões. '
             'O intervalo de previsão vem dos percentis das previsões somadas a um resíduo sorteado. '
             f'Resultado: RMSE = {f(pv2["rmse"])} mmHg, MAE = {f(pv2["mae"])} mmHg, R² = {f(pv2["r2"], 3)}; '
             f'cobertura do intervalo de 95% = {pv2["cobertura_ip95"] * 100:.0f}% (largura média '
             f'{f(pv2["largura_media_ip95"], 1)} mmHg).')]

    # ------------------------------------------------------------ Método 3
    el += [P('6. Método 3: imputação com IA (Qwen3 14B local via Ollama)', 'h1'),
           P('<b>Passo 1. Contexto de aprendizado.</b> O modelo não é treinado. Ele recebe no prompt, como tabela '
             f'CSV, {texto_contexto_m3(m3)}, com as mesmas colunas usadas pelos outros métodos '
             '(sem a pressão). Esse é o "aprendizado" com o próprio conjunto de dados, chamado <i>in-context '
             'learning</i>.' + limite_contexto_m3(m3)),
           P('<b>Passo 2. Uma pergunta por paciente incompleto.</b> Para cada uma das linhas com ausência '
             '(treino e teste), o paciente é enviado com os valores faltantes marcados por "?". A resposta é '
             'forçada a um JSON com exatamente as chaves pedidas, pelo parâmetro <font face="Courier">format</font> '
             'do Ollama. É o mesmo padrão do projeto Agent Office: <font face="Courier">/api/chat</font>, '
             '<font face="Courier">think: false</font> para o Qwen3 e temperatura 0 para respostas reprodutíveis.'),
           P('<b>Passo 3. Validação.</b> Cada número precisa estar numa faixa plausível (60% do mínimo a 140% do '
             'máximo observado). Se não estiver, a pergunta é refeita até 2 vezes; persistindo a falha, usa-se a '
             'média do treino e a falha é contabilizada.'),
           P('<b>Passo 4. Mesma regressão de previsão</b> nos dados preenchidos pela IA e avaliação no teste.')]
    if m3:
        ex3, cf3, pv3 = m3['execucao'], m3['config'], m3['previsao']
        el += [tabela([['Configuração', 'Valor'], ['Modelo', cf3['modelo']],
                       ['Linhas no contexto', str(cf3['linhas_contexto'])],
                       ['Tokens de prompt (média por chamada)', f(ex3['tokens_prompt_medio'], 0)],
                       ['Chamadas / falhas / novas tentativas', f'{ex3["chamadas"]} / {ex3["falhas"]} / {ex3["retentativas"]}'],
                       ['Tempo total / médio por chamada', f'{f(ex3["segundos_total"] / 60, 1)} min / {f(ex3["segundos_medio"], 1)} s'],
                       ['Temperatura / thinking', f'{cf3["temperatura"]} / {"ligado" if cf3["pensar"] else "desligado"}']],
                      [7 * cm, 7 * cm]),
               Spacer(1, 6), P('<b>Exemplo de interação</b> (início da tabela, pergunta e resposta do modelo):'),
               Preformatted(m3['exemplo_prompt']['usuario_inicio'][:420] + '\n[...]\n\n' +
                            m3['exemplo_prompt']['usuario_fim'] + '\n\nResposta: ' +
                            m3['exemplo_prompt']['resposta'], S['code'], maxLineLength=110),
               P('<b>Qualidade da imputação pela IA:</b>'),
               tabela(tabela_imput(m3['imputacao']), [3 * cm, 2.3 * cm, 2 * cm, 2 * cm, 2 * cm, 2.4 * cm])]
        el += figura('m3_imputado_vs_verdade.png', 16, 'Figura 6 - Valores imputados pelo Qwen3 contra os verdadeiros.')
        el += [P(f'<b>Previsão no teste:</b> RMSE = {f(pv3["rmse"])} mmHg, MAE = {f(pv3["mae"])} mmHg, '
                 f'R² = {f(pv3["r2"], 3)}.')]
    else:
        el += [P('<b>Resultados pendentes.</b> O Qwen3 14B roda no Ollama do seu computador, que não é acessível '
                 'do ambiente onde este relatório foi gerado. Para completar esta seção, com o Ollama aberto, rode '
                 'no PowerShell, dentro da pasta do projeto:<br/><font face="Courier">python 03_llm_ollama.py<br/>'
                 'python gerar_relatorio.py</font><br/>O relatório será refeito com os resultados da IA e a '
                 'comparação completa.', 'aviso')]
    # ------------------------------------------------------------ Comparação
    el += [P('7. Comparação dos métodos', 'h1'),
           P('<b>Imputação.</b> RMSE por variável (nas unidades de cada uma) e, na última coluna, o RMSE padronizado '
             'agrupado, que junta as três variáveis dividindo cada erro pelo desvio-padrão da variável.')]
    linhas = [['Método', 'IMC', 'Colesterol', 'Glicose', 'RMSE padronizado']]
    for nome, chave, _ in metodos:
        linhas.append([nome] + [f(aval[chave][v]['rmse']) for v in COM_MISSING] + [f(rmse_z[chave], 3)])
    el += [tabela(linhas, [4 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 3.2 * cm]), Spacer(1, 8),
           P(f'<b>Previsão da pressão no teste</b> ({f(N_TESTE, 0)} pacientes; casos completos só consegue prever '
             f'{base["casos_completos"]["n_teste_avaliado"]} deles):')]
    linhas = [['Método', 'RMSE (mmHg)', 'MAE (mmHg)', 'R²']]
    for nome, p in prevs.items():
        linhas.append([nome, f(p['rmse']), f(p['mae']), f(p['r2'], 3)])
    el += [tabela(linhas, [5 * cm, 3 * cm, 3 * cm, 2.4 * cm]), Spacer(1, 6)]
    el += figura('comparacao.png', 16.5, 'Figura 7 - Esquerda: erro de imputação relativo ao desvio-padrão '
                 '(linha pontilhada = chutar a média). Direita: erro de previsão da pressão no teste.')

    # diferenças pareadas com IC bootstrap
    comparacoes = [('M2 Bootstrap', 'm2'), ('Média', 'media')] + ([('M3 Qwen3 (IA)', 'm3')] if m3 else [])
    linhas = [['Comparação contra M1 Regressão', 'Diferença', 'IC 95% (bootstrap pareado)']]
    difs = {}
    for nome, chave in comparacoes:
        d, lo, hi = bootstrap_diferenca(z[chave], z['m1'])
        difs[('imp', chave)] = (d, lo, hi)
        linhas.append([f'Imputação: {nome}', f(d, 3), f'[{f(lo, 3)} ; {f(hi, 3)}]'])
    for nome, chave in [c for c in comparacoes if c[1] != 'media']:
        d, lo, hi = bootstrap_diferenca(erro_prev[chave], erro_prev['m1'])
        difs[('prev', chave)] = (d, lo, hi)
        linhas.append([f'Previsão (mmHg): {nome}', f(d, 3), f'[{f(lo, 3)} ; {f(hi, 3)}]'])
    el += [P('<b>As diferenças são reais ou acaso?</b> Diferença de RMSE contra o Método 1 (valor positivo = pior '
             'que a regressão), com intervalo de 95% obtido reamostrando as mesmas células/pacientes. Se o '
             'intervalo contém zero, a diferença não é distinguível do acaso com esta amostra.'),
           tabela(linhas, [7 * cm, 3 * cm, 5 * cm])]

    # ------------------------------------------------------------ Conclusões
    el += [P('8. Conclusões', 'h1')]

    def veredito(chave, tipo):
        d, lo, hi = difs[(tipo, chave)]
        if hi < 0:
            return 'melhor que a regressão, com diferença significativa'
        if lo > 0:
            return 'pior que a regressão, com diferença significativa'
        return 'estatisticamente empatado com a regressão'

    sig_media = difs[('imp', 'media')][1] > 0
    el.append(P(f'<b>Regressão e bootstrap {"preenchem" if sig_media else "tendem a preencher"} melhor que a média.</b> O RMSE padronizado cai de '
                f'{f(rmse_z["media"], 3)} (média) para {f(rmse_z["m1"], 3)} (regressão), uma diferença '
                f'{"significativa" if sig_media else "que ainda não é significativa com esta amostra"}. '
                + texto_ganho_por_variavel(base['media']['imputacao'], m1['imputacao'])))
    el.append(P(f'<b>O bootstrap acerta o mesmo, mas informa a incerteza.</b> Na estimativa pontual, o bootstrap '
                f'ficou {veredito("m2", "imp")}. Sua vantagem é outra: intervalos de 95% por célula com cobertura '
                f'próxima da nominal (IMC {m2["imputacao"]["imc"]["cobertura_ic95"] * 100:.0f}%, colesterol '
                f'{m2["imputacao"]["colesterol"]["cobertura_ic95"] * 100:.0f}%, glicose '
                f'{m2["imputacao"]["glicose"]["cobertura_ic95"] * 100:.0f}%) e erros-padrão dos coeficientes que '
                'levam em conta os dados ausentes (regras de Rubin). É a escolha recomendada quando o objetivo é '
                'inferência, como testes e intervalos de confiança.'))
    if m3:
        z3 = rmse_z['m3']
        posicao = ('abaixo' if z3 < rmse_z['media'] else 'acima')
        el.append(P(f'<b>A hipótese da IA.</b> O Qwen3 14B obteve RMSE padronizado de {f(z3, 3)}, '
                    f'{posicao} da imputação pela média ({f(rmse_z["media"], 3)}), e ficou '
                    f'{veredito("m3", "imp")} na imputação. Na previsão final ficou {veredito("m3", "prev")}. '
                    f'Custo: {f(m3["execucao"]["segundos_total"] / 60, 1)} min de GPU e cerca de '
                    f'{f(m3["execucao"]["tokens_prompt_medio"], 0)} tokens por pergunta, contra menos de um segundo '
                    'da regressão. Além disso, a IA não fornece uma medida de incerteza e pode usar conhecimento '
                    'prévio sobre saúde, e não apenas o que está na tabela.'
                    + (f' Com n = {f(N, 0)}, só {m3["config"]["linhas_contexto"]} das '
                       f'{m3["config"]["linhas_completas_treino"]} linhas completas do treino couberam no prompt; '
                       'a regressão usa todas.'
                       if m3['config'].get('linhas_completas_treino', 0) > m3['config']['linhas_contexto'] else '')))
    else:
        el.append(P('<b>A hipótese da IA</b> será avaliada aqui assim que a rotina 3 for executada. A comparação e '
                    'os testes pareados acima serão completados automaticamente.'))
    sig_prev = [nome for nome, chave in comparacoes if chave != 'media'
                and (difs[('prev', chave)][1] > 0 or difs[('prev', chave)][2] < 0)]
    sigma = m1['modelo_previsao']['sigma']
    oraculo = base['oraculo']['previsao']['rmse']
    texto = (f'<b>Sobre a previsão.</b> O ruído residual do modelo é de {f(sigma, 1)} mmHg, e esse é o piso de erro '
             f'de qualquer método: até o oráculo, com os dados verdadeiros, tem RMSE de {f(oraculo, 2)} mmHg. Com '
             f'{f(N_TESTE, 0)} pacientes de teste, ')
    if sig_prev:
        texto += (f'a diferença de previsão contra a regressão foi significativa para: {", ".join(sig_prev)}, '
                  'embora pequena em mmHg. ')
    else:
        texto += 'nenhuma diferença de previsão contra a regressão foi significativa. '
    texto += (f'Com {min(pct_aus.values()):.0f}% a {max(pct_aus.values()):.0f}% de ausência por variável, o maior '
              'impacto do método de imputação está na <b>qualidade dos valores preenchidos e da inferência</b>, não '
              'na precisão preditiva.')
    el.append(P(texto))
    el += secao_tamanhos()

    # ------------------------------------------------------------ Apêndice
    el += [P('Apêndice: arquivos e execução', 'h1'),
           tabela([['Arquivo', 'Função'],
                   ['gerar_dados.py', 'Cria dados/n&lt;N&gt;/dados_com_missing.csv e dados_verdade.csv'],
                   ['comum.py', 'Leitura, imputação encadeada, modelo de previsão e métricas'],
                   ['01_regressao.py', 'Método 1: resultados/n&lt;N&gt;/metodo1.json, dados imputados e previsões'],
                   ['02_bootstrap.py', 'Método 2: resultados/n&lt;N&gt;/metodo2.json, intervalos por célula e previsões'],
                   ['03_llm_ollama.py', 'Método 3: chama o Ollama (qwen3:14b); cache em metodo3_cache.jsonl'],
                   ['gerar_relatorio.py', 'Gera este PDF a partir dos resultados'],
                   ['requirements.txt', 'Dependências Python']], [4.2 * cm, 12.3 * cm]),
           Spacer(1, 6),
           P(f'Este relatório usa n = {N}. Todas as rotinas aceitam <font face="Courier">--n</font> para escolher o '
             'tamanho da amostra; cada tamanho grava em <font face="Courier">dados/n&lt;N&gt;</font> e '
             '<font face="Courier">resultados/n&lt;N&gt;</font>, sem apagar os anteriores.'),
           Preformatted(f'pip install -r requirements.txt\npython gerar_dados.py --n {N}\n'
                        f'python 01_regressao.py --n {N}\npython 02_bootstrap.py --n {N}\n'
                        f'python 03_llm_ollama.py --n {N}   # Ollama aberto, modelo qwen3:14b instalado\n'
                        f'python gerar_relatorio.py --n {N}', S['code'])]

    def rodape(canvas, doc):
        canvas.saveState()
        canvas.setFont('Helvetica', 8)
        canvas.setFillColor(colors.HexColor('#888888'))
        canvas.drawString(2 * cm, 1.2 * cm, f'IA para preencher dados ausentes - dados fictícios, n = {N}')
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f'página {doc.page}')
        canvas.restoreState()

    destino = RESULTADOS / f'Relatorio_Missing_Data_n{N}.pdf'
    doc = SimpleDocTemplate(str(destino), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.8 * cm, title='IA para preencher dados ausentes')
    doc.build(el, onFirstPage=rodape, onLaterPages=rodape)
    print('PDF gerado:', destino)


if __name__ == '__main__':
    main()
