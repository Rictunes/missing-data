"""
ROTINA 3 - Imputação com IA (LLM local via Ollama, Qwen3 14B) + mesma regressão de previsão

A hipótese testada: um modelo de linguagem, recebendo o próprio conjunto de dados como "exemplos de
aprendizado" (in-context learning, sem treino), consegue preencher os valores ausentes tão bem quanto
(ou melhor que) os métodos estatísticos?

Passos
  1. Monta o contexto: as linhas COMPLETAS do treino (sem a pressão, como nos outros métodos). Se todas
     não couberem na janela de contexto (num_ctx), mede quantos tokens cada linha ocupa e usa uma amostra
     aleatória com o máximo de linhas que cabe (a escolha fica registrada no metodo3.json e no PDF).
  2. Para cada linha com ausência (treino e teste), pergunta ao modelo os valores que faltam.
     A resposta é forçada a JSON pelo parâmetro "format" do Ollama (mesmo padrão do Agent Office).
  3. Valida a resposta (número dentro de uma faixa plausível); refaz até 2 vezes; se falhar, usa a média
     do treino e registra a falha.
  4. Ajusta a mesma regressão de previsão nos dados preenchidos e avalia no teste.

As respostas ficam em resultados/n<N>/metodo3_cache.jsonl: se a execução parar, rode de novo que ela continua
de onde parou. Para refazer do zero, apague esse arquivo.

Uso (PowerShell, com o Ollama aberto):
  python 03_llm_ollama.py                       (n = N_PADRAO de comum.py)
  python 03_llm_ollama.py --n 300               (usa dados/n300 e resultados/n300)
  python 03_llm_ollama.py --modelo qwen3:14b --contexto 24576 --temperatura 0
"""
import argparse
import json
import time
import urllib.error
import urllib.request

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from comum import (ALVO, CASAS, COM_MISSING, FIGURAS, N, N_PADRAO, RESULTADOS, ajustar_previsao, carregar,
                   metricas_imputacao, metricas_previsao, prever, salvar_json, tabela_coeficientes)

COLUNAS_CONTEXTO = ['idade', 'sexo', 'fumante', 'atividade_h_sem', 'imc', 'colesterol', 'glicose']
CACHE = RESULTADOS / 'metodo3_cache.jsonl'

SISTEMA = (
    'Você é um estatístico especialista em dados ausentes. Você recebe uma tabela de pacientes com dados '
    'completos e depois um paciente com alguns valores ausentes (marcados com ?). Estime cada valor ausente '
    'a partir dos padrões e relações entre as variáveis nessa tabela. '
    'Colunas: idade (anos), sexo (F/M), fumante (0=não, 1=sim), atividade_h_sem (horas de atividade física '
    'por semana), imc (kg/m2), colesterol (mg/dL), glicose (mg/dL). '
    'Responda somente com o JSON pedido, com números.'
)


# ---------------------------------------------------------------------------------- Ollama
class Ollama:
    def __init__(self, url):
        self.url = url.rstrip('/')
        # ignora proxies do sistema, como o Agent Office (trust_env=False)
        self.abridor = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def requisitar(self, caminho, corpo=None, timeout=600):
        dados = None if corpo is None else json.dumps(corpo).encode('utf-8')
        req = urllib.request.Request(self.url + caminho, data=dados,
                                     headers={'Content-Type': 'application/json'},
                                     method='GET' if corpo is None else 'POST')
        try:
            with self.abridor.open(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode('utf-8'))
        except urllib.error.URLError as erro:
            raise SystemExit(f'Não consegui falar com o Ollama em {self.url}: {erro}. '
                             'Abra o Ollama e tente de novo.') from erro

    def modelos(self):
        return [m['name'] for m in self.requisitar('/api/tags').get('models', [])]

    def chat(self, modelo, mensagens, esquema, opcoes, pensar):
        corpo = {'model': modelo, 'messages': mensagens, 'stream': False, 'format': esquema, 'options': opcoes}
        if not pensar and modelo.startswith('qwen3'):
            corpo['think'] = False
        return self.requisitar('/api/chat', corpo)


# ---------------------------------------------------------------------------------- prompts
def texto_contexto(completos):
    tabela = completos[COLUNAS_CONTEXTO].to_csv(index=False, lineterminator='\n')
    return (f'Tabela de referência com {len(completos)} pacientes completos (CSV):\n{tabela}')


def texto_paciente(linha, faltam):
    partes = []
    for c in COLUNAS_CONTEXTO:
        valor = '?' if c in faltam else linha[c]
        if isinstance(valor, float) and c not in ('imc', 'atividade_h_sem'):
            valor = int(round(valor))
        partes.append(f'{c}={valor}')
    return ('Paciente com valores ausentes:\n' + ', '.join(partes) +
            f'\nEstime: {", ".join(faltam)}. Devolva um JSON com exatamente essas chaves.')


def esquema(faltam):
    return {'type': 'object', 'properties': {v: {'type': 'number'} for v in faltam},
            'required': list(faltam), 'additionalProperties': False}


def medir_tokens_por_linha(ollama, modelo, completos, opcoes, amostra=60):
    """Conta, no próprio Ollama, quantos tokens uma linha da tabela ocupa (diferença entre dois prompts)."""
    linhas = completos.head(min(amostra, len(completos)))
    contagens = []
    for k in (len(linhas) // 2, len(linhas)):
        r = ollama.requisitar('/api/generate', {'model': modelo, 'prompt': texto_contexto(linhas.head(k)),
                                                 'stream': False, 'raw': True,
                                                 'options': {**opcoes, 'num_predict': 1}})
        contagens.append(r.get('prompt_eval_count') or 0)
    por_linha = (contagens[1] - contagens[0]) / (len(linhas) - len(linhas) // 2)
    return max(por_linha, 1.0) * 1.05            # 5% de folga


def ler_cache():
    if not CACHE.exists():
        return {}
    saida = {}
    with open(CACHE, encoding='utf-8') as f:
        for linha in f:
            if linha.strip():
                item = json.loads(linha)
                saida[item['id']] = item
    return saida


# ---------------------------------------------------------------------------------- principal
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n', type=int, default=N_PADRAO, help=f'tamanho da amostra (padrão {N_PADRAO})')
    p.add_argument('--modelo', default='qwen3:14b')
    p.add_argument('--url', default='http://127.0.0.1:11434')
    p.add_argument('--contexto', type=int, default=24576,
                   help='num_ctx do Ollama (24576 cabe em 16 GB de VRAM com o qwen3:14b)')
    p.add_argument('--temperatura', type=float, default=0.0)
    p.add_argument('--pensar', action='store_true', help='liga o modo "thinking" do Qwen3 (bem mais lento)')
    p.add_argument('--linhas-contexto', type=int, default=0,
                   help='0 = automático: todas as linhas completas do treino ou o máximo que couber no contexto')
    p.add_argument('--reserva', type=int, default=1200,
                   help='tokens reservados para instruções, paciente e resposta')
    args = p.parse_args()

    dados, verdade = carregar()
    treino, teste = (dados.conjunto == 'treino').to_numpy(), (dados.conjunto == 'teste').to_numpy()

    ollama = Ollama(args.url)
    instalados = ollama.modelos()
    if args.modelo not in instalados:
        raise SystemExit(f'O modelo {args.modelo} não está instalado. Instalados: {", ".join(instalados)}')

    todos_completos = dados[treino].dropna(subset=COM_MISSING)
    opcoes = {'num_ctx': args.contexto, 'num_predict': 256, 'temperature': args.temperatura, 'seed': 42}
    tokens_por_linha = medir_tokens_por_linha(ollama, args.modelo, todos_completos, opcoes)
    cabem = int((args.contexto - args.reserva) // tokens_por_linha)
    alvo = args.linhas_contexto or cabem
    if args.linhas_contexto and args.linhas_contexto > cabem:
        print(f'Aviso: {args.linhas_contexto} linhas não cabem em num_ctx={args.contexto}; usando {cabem}.')
        alvo = cabem
    completos = (todos_completos if alvo >= len(todos_completos)
                 else todos_completos.sample(alvo, random_state=7).sort_values('id'))
    contexto = texto_contexto(completos)
    faixa = {v: (todos_completos[v].min() * 0.6, todos_completos[v].max() * 1.4) for v in COM_MISSING}
    medias = {v: float(todos_completos[v].mean()) for v in COM_MISSING}
    print(f'n={N} | contexto: {len(completos)} de {len(todos_completos)} linhas completas do treino '
          f'(~{tokens_por_linha:.1f} tokens/linha, ~{len(completos) * tokens_por_linha:.0f} tokens; '
          f'num_ctx={args.contexto}). Modelo: {args.modelo}')

    cache = ler_cache()
    pendentes = dados[dados[COM_MISSING].isna().any(axis=1)]
    print(f'Linhas com ausência: {len(pendentes)} | já respondidas no cache: '
          f'{sum(int(i) in cache for i in pendentes.id)}')

    with open(CACHE, 'a', encoding='utf-8') as arquivo_cache:
        for n, (_, linha) in enumerate(pendentes.iterrows(), 1):
            ident = int(linha['id'])
            if ident in cache:
                continue
            faltam = [v for v in COM_MISSING if np.isnan(linha[v])]
            mensagens = [{'role': 'system', 'content': SISTEMA},
                         {'role': 'user', 'content': contexto + '\n\n' + texto_paciente(linha, faltam)}]
            registro = {'id': ident, 'faltam': faltam, 'tentativas': 0, 'falhou': False}
            inicio = time.time()
            for tentativa in range(3):
                registro['tentativas'] = tentativa + 1
                resp = ollama.chat(args.modelo, mensagens, esquema(faltam), opcoes, args.pensar)
                bruto = resp.get('message', {}).get('content', '')
                try:
                    valores = json.loads(bruto)
                    valores = {v: float(valores[v]) for v in faltam}
                    if all(faixa[v][0] <= valores[v] <= faixa[v][1] for v in faltam):
                        break
                except (ValueError, KeyError, TypeError):
                    pass
                valores = None
            if valores is None:
                registro['falhou'] = True
                valores = {v: medias[v] for v in faltam}
            registro.update({'valores': valores, 'resposta_bruta': bruto, 'segundos': round(time.time() - inicio, 2),
                             'tokens_prompt': resp.get('prompt_eval_count'), 'tokens_saida': resp.get('eval_count')})
            arquivo_cache.write(json.dumps(registro, ensure_ascii=False) + '\n')
            arquivo_cache.flush()
            cache[ident] = registro
            print(f'  [{n}/{len(pendentes)}] id {ident}: {valores}  ({registro["segundos"]}s)')

    # Preenche e avalia ---------------------------------------------------------------------------
    imputado = dados.copy()
    for _, linha in pendentes.iterrows():
        item = cache[int(linha['id'])]
        for v, valor in item['valores'].items():
            imputado.loc[imputado.id == linha['id'], v] = round(valor, CASAS[v])
    imputado.drop(columns='sexo_M').to_csv(RESULTADOS / 'metodo3_dados_imputados.csv', index=False)
    aval_imput = metricas_imputacao(imputado, verdade, dados)

    modelo = ajustar_previsao(imputado[treino])
    y_teste = imputado.loc[teste, ALVO].to_numpy()
    prev = prever(modelo, imputado[teste]).to_numpy()
    saida = imputado.loc[teste, ['id', ALVO]].copy()
    saida['previsto'] = prev.round(1)
    saida.to_csv(RESULTADOS / 'metodo3_previsoes_teste.csv', index=False)

    usados = [cache[int(i)] for i in pendentes.id]
    tempos = [u['segundos'] for u in usados]

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for a, v in zip(ax, COM_MISSING):
        m = dados[v].isna()
        a.scatter(verdade.loc[m, v], imputado.loc[m, v], s=14, color='#7b3fbf')
        lim = [verdade.loc[m, v].min(), verdade.loc[m, v].max()]
        a.plot(lim, lim, color='#999', lw=1, ls='--')
        a.set_title(v); a.set_xlabel('valor verdadeiro'); a.set_ylabel('valor imputado')
    fig.suptitle(f'Método 3 - {args.modelo} via Ollama: imputado x verdadeiro')
    fig.tight_layout(); fig.savefig(FIGURAS / 'm3_imputado_vs_verdade.png', dpi=150); plt.close(fig)

    resultado = {
        'metodo': f'LLM local ({args.modelo}) com o conjunto de dados como contexto + OLS',
        'config': {'modelo': args.modelo, 'num_ctx': args.contexto, 'temperatura': args.temperatura,
                   'pensar': args.pensar, 'linhas_contexto': int(len(completos)),
                   'linhas_completas_treino': int(len(todos_completos)),
                   'tokens_por_linha': float(tokens_por_linha),
                   'tokens_contexto_aprox': int(len(completos) * tokens_por_linha)},
        'execucao': {'chamadas': len(usados), 'falhas': sum(u['falhou'] for u in usados),
                     'retentativas': sum(u['tentativas'] - 1 for u in usados),
                     'segundos_total': float(np.sum(tempos)), 'segundos_medio': float(np.mean(tempos)),
                     'tokens_prompt_medio': float(np.mean([u['tokens_prompt'] or 0 for u in usados])),
                     'tokens_saida_medio': float(np.mean([u['tokens_saida'] or 0 for u in usados]))},
        'exemplo_prompt': {'sistema': SISTEMA,
                           'usuario_inicio': contexto[:600] + '\n[...]',
                           'usuario_fim': texto_paciente(pendentes.iloc[0], [v for v in COM_MISSING
                                                                            if np.isnan(pendentes.iloc[0][v])]),
                           'resposta': cache[int(pendentes.iloc[0]['id'])]['resposta_bruta']},
        'imputacao': aval_imput,
        'modelo_previsao': {'r2': float(modelo.rsquared), 'coeficientes': tabela_coeficientes(modelo)},
        'previsao': {**metricas_previsao(y_teste, prev), 'n_teste': int(teste.sum())},
    }
    salvar_json('metodo3.json', resultado)
    print('\nImputação (RMSE):', {v: round(aval_imput[v]['rmse'], 2) for v in COM_MISSING})
    print('Previsão no teste:', {k: round(v, 3) for k, v in resultado['previsao'].items()})
    print(f'Falhas: {resultado["execucao"]["falhas"]} | tempo total: {resultado["execucao"]["segundos_total"]:.0f}s')
    print('Pronto. Agora rode: python gerar_relatorio.py')


if __name__ == '__main__':
    main()
