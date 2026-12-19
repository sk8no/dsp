"""Detecção, enquadramento, alinhamento, rejeição e promediação dos batimentos."""

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from item_a.utils import cor_canal


# ============================ Passo 1: detecção ============================

def derivada(x):
    """Calcula a derivada por diferença central.

    d[n] = (x[n+1] - x[n-1]) / 2, que realça as subidas e descidas rápidas (QRS).
    As duas pontas ficam em zero.

    Args:
        x: Vetor de amostras.

    Returns:
        Vetor com a derivada, do mesmo tamanho de x (por amostra).
    """
    d = np.zeros(len(x))
    d[1:-1] = (x[2:] - x[:-2]) / 2
    return d


def calcular_sinal_deteccao(canais, fs, duracao_media=0.040):
    """Monta o sinal de detecção: energia das derivadas dos canais, suavizada.

    Decisões de projeto:
    - Soma dos quadrados das derivadas dos canais: o QRS aparece em pelo menos
      um deles, qualquer que seja a direção da atividade elétrica.
    - Média móvel de 40 ms: junta os vários picos do QRS num "morro" só.

    Args:
        canais: Dicionário {"X", "Y", "Z"} com os canais (sinal original, 1000 Hz).
        fs: Frequência de amostragem, em Hz.
        duracao_media: Duração da média móvel, em segundos.

    Returns:
        Tupla (derivadas, s_bruto, s_det, n_media): derivadas por canal, soma dos
        quadrados, sinal suavizado e número de amostras da média móvel.
    """
    derivadas = {nome: derivada(x) for nome, x in canais.items()}
    s_bruto = sum(d ** 2 for d in derivadas.values())     # dX² + dY² + dZ² (ou só os canais que houver)
    n_media = int(duracao_media * fs)
    # np.convolve com np.ones(n)/n = média móvel; mode="same" mantém o tamanho (centrada)
    s_det = np.convolve(s_bruto, np.ones(n_media) / n_media, mode="same")
    return derivadas, s_bruto, s_det, n_media


def detectar_batimentos(s_det, fs, fracao=0.3, duracao_bloco=2.0, duracao_refratario=0.250):
    """Detecta os batimentos no sinal de detecção.

    Decisões de projeto:
    - Limiar robusto: o maior valor de cada bloco de 2 s é quase sempre um QRS; a
      mediana desses máximos ignora os poucos blocos com artefato. Limiar = 30% dela.
    - Em cada região acima do limiar, a marca é o ponto mais alto (topo do "morro").
    - Período refratário de 250 ms: depois de um batimento, ignora novos picos.

    Args:
        s_det: Sinal de detecção suavizado.
        fs: Frequência de amostragem, em Hz.
        fracao: Fração da altura típica de um QRS usada como limiar.
        duracao_bloco: Duração dos blocos para o limiar, em segundos.
        duracao_refratario: Período refratário, em segundos.

    Returns:
        Tupla (picos, limiar): índices das marcas e o limiar usado.
    """
    n_bloco = int(duracao_bloco * fs)
    # equivale a: para cada bloco de 2 s, guarda o máximo do bloco
    maximos = [np.max(s_det[i:i + n_bloco]) for i in range(0, len(s_det) - n_bloco, n_bloco)]
    limiar = fracao * np.median(maximos)
    refratario = int(duracao_refratario * fs)

    picos = []
    n = 0
    while n < len(s_det):
        if s_det[n] > limiar:
            fim = n
            while fim < len(s_det) and s_det[fim] > limiar:   # percorre a região acima do limiar
                fim = fim + 1
            k = n + np.argmax(s_det[n:fim])                    # ponto mais alto da região
            picos.append(k)
            n = max(fim, k + refratario)
        else:
            n = n + 1
    return np.array(picos), limiar


def plotar_deteccao_etapas(t, canais, derivadas, s_bruto, s_det, n_media, limiar, picos,
                           t_ini, t_fim, arquivo):
    """Salva as etapas da detecção: canais, derivadas, soma dos quadrados e suavizado.

    Coluna da esquerda: o intervalo pedido; coluna da direita: zoom de 300 ms no
    primeiro batimento do intervalo.

    Args:
        t, canais: Eixo de tempo e canais originais.
        derivadas, s_bruto, s_det, n_media: Saídas de ``calcular_sinal_deteccao``.
        limiar, picos: Saídas de ``detectar_batimentos``.
        t_ini, t_fim: Intervalo mostrado, em segundos.
        arquivo: Caminho do PNG (None: só devolve a figura).
    """
    j = (t >= t_ini) & (t <= t_fim)
    pj = picos[(t[picos] >= t_ini) & (t[picos] <= t_fim)]       # batimentos dentro da janela
    jz = (t >= t[pj[0]] - 0.15) & (t <= t[pj[0]] + 0.15)        # zoom de 300 ms no primeiro

    soma_txt = " + ".join(f"d{nome}²" for nome in canais)      # dX² + dY² + dZ² (ou os que houver)
    fig, axs = plt.subplots(4, 2, figsize=(14, 11), sharex="col")
    for col, jj in enumerate([j, jz]):
        pp = picos[jj[picos]]                                   # batimentos dentro desta coluna
        for nome in canais:
            axs[0, col].plot(t[jj], canais[nome][jj], color=cor_canal(nome), linewidth=0.8, label=nome)
            axs[1, col].plot(t[jj], derivadas[nome][jj], color=cor_canal(nome), linewidth=0.8,
                             label=f"d{nome}")
        axs[2, col].plot(t[jj], s_bruto[jj], color="tab:gray", linewidth=0.8, label=soma_txt)
        axs[3, col].plot(t[jj], s_det[jj], color="tab:purple", linewidth=1,
                         label=f"média móvel {n_media} ms")
        axs[3, col].axhline(limiar, color="tab:red", linestyle="--", linewidth=0.8, label="limiar")
        axs[3, col].plot(t[pp], s_det[pp], "v", color="tab:red", label="batimento detectado")
        axs[3, col].set_xlabel("Tempo (s)")
        for lin in range(4):
            axs[lin, col].legend(loc="upper right", fontsize=8)
            axs[lin, col].grid(True, alpha=0.3)
    axs[0, 0].set_title(f"{t_ini:.0f} a {t_fim:.0f} s")
    axs[0, 1].set_title("Zoom de 300 ms em um batimento")
    axs[0, 0].set_ylabel("a) canais")
    axs[1, 0].set_ylabel("b) derivadas")
    axs[2, 0].set_ylabel("c) soma dos quadrados")
    axs[3, 0].set_ylabel("d) suavizado")
    plt.tight_layout()
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig


# ============================ Passo 2: enquadramento ============================

def recortar(canais_4k, marcas, n_antes, n_depois):
    """Recorta uma janela em torno de cada marca, em todos os canais.

    Args:
        canais_4k: Canais interpolados.
        marcas: Índices das marcas no sinal interpolado.
        n_antes, n_depois: Amostras antes e depois da marca.

    Returns:
        Dicionário de canal para matriz (batimentos × amostras).
    """
    # equivale a:
    #     matriz = np.zeros((len(marcas), n_antes + n_depois))
    #     for i in range(len(marcas)):
    #         matriz[i, :] = x4[marcas[i] - n_antes : marcas[i] + n_depois]
    return {nome: np.array([x4[m - n_antes:m + n_depois] for m in marcas])
            for nome, x4 in canais_4k.items()}


def enquadrar(canais_4k, marcas_4k_todas, n_antes, n_depois):
    """Enquadra os batimentos, descartando os que não cabem na gravação.

    Decisões de projeto:
    - Janela de -250 a +450 ms: contém o PQRST inteiro (P começa ~150–200 ms antes
      da marca; T termina perto de +420 ms) e é menor que o menor RR (731 ms), então
      nenhum recorte invade o batimento vizinho.
    - Recorte no sinal de 4000 Hz, para o alinhamento usar a resolução de 0,25 ms.
    - Os canais usam as mesmas posições, para continuarem sincronizados.

    Args:
        canais_4k: Canais interpolados.
        marcas_4k_todas: Marcas de todos os batimentos no sinal interpolado.
        n_antes, n_depois: Amostras antes e depois da marca.

    Returns:
        Tupla (marcas_4k, quadros, n_descartados).
    """
    n_total = len(next(iter(canais_4k.values())))
    # máscara: só as marcas cuja janela inteira cabe na gravação. Equivale a:
    #     for m in marcas_4k_todas:
    #         if m - n_antes >= 0 and m + n_depois <= n_total: -> guarda a marca
    completos = (marcas_4k_todas - n_antes >= 0) & (marcas_4k_todas + n_depois <= n_total)
    marcas_4k = marcas_4k_todas[completos]
    quadros = recortar(canais_4k, marcas_4k, n_antes, n_depois)
    return marcas_4k, quadros, int(np.sum(~completos))


def plotar_enquadramento(t, canais, t_4k, marcas_4k, antes, depois, t_ini, t_fim, arquivo):
    """Salva os canais com uma faixa amarela em cada janela de enquadramento.

    Args:
        t, canais: Eixo de tempo e canais originais.
        t_4k: Eixo de tempo do sinal interpolado.
        marcas_4k: Marcas enquadradas.
        antes, depois: Limites da janela, em segundos.
        t_ini, t_fim: Intervalo mostrado, em segundos.
        arquivo: Caminho do PNG (None: só devolve a figura).
    """
    j = (t >= t_ini) & (t <= t_fim)
    fig, ax = plt.subplots(figsize=(14, 4.5))
    for nome in canais:
        ax.plot(t[j], canais[nome][j], color=cor_canal(nome), linewidth=0.8, label=nome)
    primeira = True
    for m in marcas_4k:
        tm = t_4k[m]
        if t_ini <= tm <= t_fim:
            # Só a primeira faixa recebe nome, para a legenda mostrar "janela" uma vez só
            rotulo = f"janela de {(antes + depois) * 1000:.0f} ms" if primeira else None
            primeira = False
            ax.axvspan(tm - antes, tm + depois, color="gold", alpha=0.3, label=rotulo)
            ax.axvline(tm, color="tab:red", linestyle=":", linewidth=1)
    ax.set_xlim(t_ini, t_fim)
    ax.set_title(f"Enquadramento: janela de -{antes * 1000:.0f} a +{depois * 1000:.0f} ms em volta "
                 f"de cada batimento ({t_ini:.0f} a {t_fim:.0f} s)")
    ax.set_xlabel("Tempo (s)")
    ax.set_ylabel("Amplitude")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig


# ============================ Passo 3: alinhamento ============================

def trecho_qrs(canais_4k, m, s, qrs_ini, qrs_fim):
    """Trecho do QRS dos canais emendados, para a marca m deslocada de s amostras.

    Args:
        canais_4k: Canais interpolados.
        m: Marca do batimento.
        s: Deslocamento, em amostras.
        qrs_ini, qrs_fim: Limites do trecho em relação à marca, em amostras.

    Returns:
        Vetor com os trechos de todos os canais emendados.
    """
    return np.concatenate([x4[m + s + qrs_ini:m + s + qrs_fim] for x4 in canais_4k.values()])


def alinhar(canais_4k, quadros, marcas_4k, n_antes, n_depois, qrs_ini, qrs_fim, desloc_max):
    """Alinha cada batimento a um modelo por máxima correlação.

    Decisões de projeto:
    - Modelo: a MEDIANA dos recortes (não é puxada por batimentos muito diferentes).
    - Região comparada: só o QRS (-50 a +70 ms), onde 1 ms de erro muda muito o sinal.
    - Um deslocamento só para todos os canais juntos (trechos emendados), para manter
      os canais sincronizados.
    - Deslocamentos de -10 a +10 ms, de amostra em amostra (0,25 ms).
    - Medida de semelhança: coeficiente de correlação de Pearson. O melhor valor de
      cada batimento também é usado na rejeição.

    Args:
        canais_4k: Canais interpolados.
        quadros: Recortes do enquadramento.
        marcas_4k: Marcas enquadradas.
        n_antes, n_depois: Amostras antes e depois da marca.
        qrs_ini, qrs_fim: Região do QRS em relação à marca, em amostras.
        desloc_max: Deslocamento máximo testado, em amostras.

    Returns:
        Dicionário com modelo, deslocamentos testados, deslocamento e correlação
        ótimos de cada batimento, marcas alinhadas e recortes alinhados.
    """
    deslocamentos = np.arange(-desloc_max, desloc_max + 1)
    modelo = np.concatenate([np.median(quadros[nome], axis=0)[n_antes + qrs_ini:n_antes + qrs_fim]
                             for nome in canais_4k])
    desloc_melhor = np.zeros(len(marcas_4k), dtype=int)
    rho_melhor = np.zeros(len(marcas_4k))
    for i, m in enumerate(marcas_4k):
        rhos = [np.corrcoef(trecho_qrs(canais_4k, m, s, qrs_ini, qrs_fim), modelo)[0, 1]
                for s in deslocamentos]
        k = np.argmax(rhos)                   # deslocamento com a maior correlação
        desloc_melhor[i] = deslocamentos[k]
        rho_melhor[i] = rhos[k]
    marcas_alinhadas = marcas_4k + desloc_melhor
    return {"modelo": modelo,
            "deslocamentos": deslocamentos,
            "desloc_melhor": desloc_melhor,
            "rho_melhor": rho_melhor,
            "marcas_alinhadas": marcas_alinhadas,
            "quadros_alinhados": recortar(canais_4k, marcas_alinhadas, n_antes, n_depois)}


def plotar_alinhamento(quadros, quadros_alinhados, t_quadro, arquivo, zoom=None):
    """Salva os recortes sobrepostos antes e depois do alinhamento.

    Args:
        quadros, quadros_alinhados: Recortes antes e depois do alinhamento.
        t_quadro: Eixo de tempo dentro do recorte, em ms.
        arquivo: Caminho do PNG (None: só devolve a figura).
        zoom: Tupla (início, fim) em ms para ampliar o QRS, ou None.
    """
    zq = np.ones(len(t_quadro), dtype=bool) if zoom is None else \
        (t_quadro >= zoom[0]) & (t_quadro <= zoom[1])
    sufixo = "" if zoom is None else " (zoom no QRS)"
    fig, axs = plt.subplots(len(quadros), 2, figsize=(14, 3.3 * len(quadros)), sharex=True, squeeze=False)
    for lin, nome in enumerate(quadros):
        for col, (q, titulo) in enumerate([(quadros, "enquadrado (sem alinhar)"),
                                           (quadros_alinhados, "alinhado")]):
            ax = axs[lin, col]
            for quadro in q[nome]:                       # uma curva por batimento
                ax.plot(t_quadro[zq], quadro[zq], color=cor_canal(nome), linewidth=0.4, alpha=0.15)
            if zoom is None:
                ax.axvline(0, color="tab:red", linestyle=":", linewidth=1)
            ax.set_title(f"Canal {nome}: {titulo}{sufixo}")
            ax.grid(True, alpha=0.3)
        axs[lin, 0].set_ylabel("Amplitude")
    for col in range(2):
        axs[-1, col].set_xlabel("Tempo em relação à marca (ms)")
    plt.tight_layout()
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig


def plotar_alinhamento_exemplo(canais_4k, marcas_4k, t_4k, alinhamento, qrs_ini, qrs_fim,
                               desloc_max, fs_novo, arquivo):
    """Salva o alinhamento passo a passo de um batimento com deslocamento grande.

    Exemplo: o primeiro batimento parecido com o modelo (correlação > 0,9) com um
    deslocamento grande (pelo menos 3/4 do maior deslocamento entre esses batimentos).

    Args:
        canais_4k, marcas_4k, t_4k: Canais interpolados, marcas e eixo de tempo.
        alinhamento: Saída de ``alinhar``.
        qrs_ini, qrs_fim, desloc_max: Parâmetros do alinhamento, em amostras.
        fs_novo: Frequência do sinal interpolado, em Hz.
        arquivo: Caminho do PNG (None: só devolve a figura).
    """
    modelo = alinhamento["modelo"]
    deslocamentos = alinhamento["deslocamentos"]
    desloc_melhor = alinhamento["desloc_melhor"]
    rho_melhor = alinhamento["rho_melhor"]
    parecidos = rho_melhor > 0.9
    grande = np.abs(desloc_melhor) >= 0.75 * np.max(np.abs(desloc_melhor[parecidos]))
    ex = np.where(parecidos & grande)[0][0]
    m_ex = marcas_4k[ex]
    s_ex = desloc_melhor[ex]
    t_qrs = np.arange(qrs_ini, qrs_fim) / fs_novo * 1000
    n_qrs = qrs_fim - qrs_ini
    rhos_ex = [np.corrcoef(trecho_qrs(canais_4k, m_ex, s, qrs_ini, qrs_fim), modelo)[0, 1]
               for s in deslocamentos]
    antes_ex = trecho_qrs(canais_4k, m_ex, 0, qrs_ini, qrs_fim)
    depois_ex = trecho_qrs(canais_4k, m_ex, s_ex, qrs_ini, qrs_fim)

    fig, axs = plt.subplots(3, 1, figsize=(11, 11))
    for c, nome in enumerate(canais_4k):
        parte = slice(c * n_qrs, (c + 1) * n_qrs)      # pedaço do canal no vetor emendado
        axs[0].plot(t_qrs, modelo[parte], "--", color=cor_canal(nome), linewidth=1.5, label=f"modelo {nome}")
        axs[0].plot(t_qrs, antes_ex[parte], color=cor_canal(nome), linewidth=1, label=f"batimento {nome}")
        axs[2].plot(t_qrs, modelo[parte], "--", color=cor_canal(nome), linewidth=1.5, label=f"modelo {nome}")
        axs[2].plot(t_qrs, depois_ex[parte], color=cor_canal(nome), linewidth=1, label=f"batimento {nome}")
    axs[0].set_title(f"1) Batimento de {t_4k[m_ex]:.2f} s ANTES do alinhamento x modelo "
                     f"(correlação = {rhos_ex[desloc_max]:.4f})")
    axs[2].set_title(f"3) DEPOIS de deslocar {s_ex / fs_novo * 1000:+.2f} ms "
                     f"(correlação = {rho_melhor[ex]:.4f})")
    for ax in (axs[0], axs[2]):
        ax.set_xlabel("Tempo em relação à marca (ms)")
        ax.set_ylabel("Amplitude")
        ax.legend(loc="lower left", fontsize=7, ncol=3)
    axs[1].plot(deslocamentos / fs_novo * 1000, rhos_ex, "o-", markersize=3)
    axs[1].plot(s_ex / fs_novo * 1000, rho_melhor[ex], "o", color="tab:red", markersize=9,
                label=f"máximo em {s_ex / fs_novo * 1000:+.2f} ms")
    axs[1].set_title("2) Correlação com o modelo para cada deslocamento testado")
    axs[1].set_xlabel("Deslocamento (ms)")
    axs[1].set_ylabel("Correlação")
    axs[1].legend(loc="lower right", fontsize=8)
    for ax in axs:
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig


# ============================ Passo 4: rejeição ============================

def batimentos_mascarados(mascara, t_bat, antes, depois, fs):
    """Diz quais batimentos têm alguma amostra não confiável dentro da janela.

    Args:
        mascara: Saída de ``criar_mascara`` do item A (canal -> vetor booleano a fs).
        t_bat: Instante de cada batimento (marca já alinhada), em segundos.
        antes, depois: Janela em volta da marca, em segundos (a mesma do enquadramento).
        fs: Frequência de amostragem da máscara, em Hz.

    Returns:
        Tupla (mascarado, ms_mascarados): booleano por batimento e quantos ms da
        janela estão mascarados (somando os canais com máscara, pelo maior deles).
    """
    qualquer = np.any(np.stack(list(mascara.values())), axis=0)   # mascarado em algum canal
    n = len(qualquer)
    ms_mascarados = np.zeros(len(t_bat))
    for k, tb in enumerate(t_bat):
        ini = max(int(round((tb - antes) * fs)), 0)
        fim = min(int(round((tb + depois) * fs)), n)
        ms_mascarados[k] = np.sum(qualquer[ini:fim]) / fs * 1000
    return ms_mascarados > 0, ms_mascarados


def rejeitar(quadros_alinhados, rho_melhor, limiar_rho=0.98, fator_rms=2.5, mascarados=None,
             t_bat=None, decisoes_manuais=None, tolerancia=0.100, n_perto=3, prematuros=None):
    """Decide quais batimentos entram na promediação.

    Decisões de projeto (quatro critérios automáticos que olham coisas diferentes):
    1) FORMA do QRS: correlação com o modelo >= 0,98 (valor usual em ECG de alta
       resolução). Pega extrassístoles e artefatos.
    2) RUÍDO na janela inteira: RMS da diferença para a mediana dos alinhados (todos os canais)
       <= 2,5 vezes o RMS típico. Pega batimentos com a forma certa, mas com ruído (ex.:
       o de 68,8 s, com ruído muscular em Z depois do QRS), que a correlação, só no QRS,
       não vê. Antes do RMS, tiramos da diferença de cada batimento, em cada canal, a reta
       que melhor se ajusta a ela: um deslocamento ou uma inclinação lenta é linha de
       base, que decidimos não tratar como defeito (o sinal não é alterado; a reta sai
       só da comparação). Sem isso, o de 195,4 s (forma normal, linha de base 0,5 abaixo
       em Y) era rejeitado, e as diferenças de nível inflavam o limite e escondiam o ruído.
    3) MÁSCARA: nenhuma amostra da janela pode estar marcada como não confiável
       (saturação e folga, item A).
    4) TEMPO: o batimento não pode ser prematuro (extrassístole, classificação do item C).
       Uma extrassístole supraventricular tem o QRS normal e passaria na correlação, mas
       a onda P é outra e a janela pega a T do batimento anterior mais cedo: não entra
       na média da forma do batimento sinusal.
    Depois dos automáticos, as decisões manuais (se houver) têm a palavra final.

    Ordem ("gravidade"): quanto cada um passa do limite. Para cada critério, uma razão
    que vale 1 exatamente no limite:
        correlação: (1 - rho) / (1 - limiar_rho)      RMS: rms / limiar_rms
    A gravidade é a maior das duas; batimentos com máscara ou prematuros vão para o
    topo (infinito).

    Args:
        quadros_alinhados: Recortes alinhados.
        rho_melhor: Correlação ótima de cada batimento com o modelo.
        limiar_rho: Correlação mínima.
        fator_rms: Múltiplo da mediana dos RMS usado como limite.
        mascarados: Booleano por batimento (de ``batimentos_mascarados``), ou None.
        t_bat: Instante de cada batimento, em s (necessário para as decisões manuais).
        decisoes_manuais: Dicionário {tempo_s: True (aceitar) / False (rejeitar)}, guardado
            no arquivo de sessão (ver ``analise.py``).
        tolerancia: Distância máxima, em s, entre o instante salvo e o batimento.
        n_perto: Quantos aceitos mais perto do limite listar (para revisão).
        prematuros: Booleano por batimento enquadrado (item C), ou None.

    Returns:
        Dicionário com: aceitos (decisão final), rms_dif, limiar_rms, mediana_alinhada,
        motivos (texto final por batimento, vazio = aceito sem ressalva), motivos_auto (só
        os critérios automáticos), gravidade, ordem (rejeitados na decisão final, do pior
        para o menos grave), sugeridos (rejeitados pelos critérios automáticos, do pior
        para o menos grave), pendentes (sugeridos ainda sem decisão manual), perto (aceitos
        pelos critérios mais perto do limite) e manuais (índices decididos à mão).
    """
    mediana_alinhada = {nome: np.median(q, axis=0) for nome, q in quadros_alinhados.items()}
    n_amostras = next(iter(quadros_alinhados.values())).shape[1]
    A = np.column_stack([np.ones(n_amostras), np.arange(n_amostras)])   # reta: a + b·n
    diferencas = []
    for nome, q in quadros_alinhados.items():
        d = q - mediana_alinhada[nome]                   # batimentos x amostras
        # Mínimos quadrados de todos os batimentos de uma vez (equivale ao laço:
        # for k: coef = lstsq(A, d[k]); d[k] = d[k] - A @ coef)
        coef = np.linalg.lstsq(A, d.T, rcond=None)[0]    # 2 x batimentos
        diferencas.append(d - (A @ coef).T)
    rms_dif = np.sqrt(np.mean(np.concatenate(diferencas, axis=1) ** 2, axis=1))
    limiar_rms = fator_rms * np.median(rms_dif)
    if mascarados is None:
        mascarados = np.zeros(len(rho_melhor), dtype=bool)
    if prematuros is None:
        prematuros = np.zeros(len(rho_melhor), dtype=bool)
    falha_rho = rho_melhor < limiar_rho
    falha_rms = rms_dif > limiar_rms
    aceitos = ~falha_rho & ~falha_rms & ~mascarados & ~prematuros
    # motivos, por batimento (equivale ao laço: for i: junta os critérios que falharam)
    motivos = [", ".join(m for m, f in [("correlação", a), ("RMS", b), ("máscara", c),
                                        ("prematuro", d)] if f)
               for a, b, c, d in zip(falha_rho, falha_rms, mascarados, prematuros)]
    sem_mascara = np.maximum((1 - rho_melhor) / (1 - limiar_rho), rms_dif / limiar_rms)
    gravidade = np.where(mascarados | prematuros, np.inf, sem_mascara)
    # Sugestão automática (antes das decisões manuais): o que a revisão mostra
    motivos_auto = list(motivos)
    auto_rejeitados = np.where(~aceitos)[0]
    sugeridos = auto_rejeitados[np.lexsort((-sem_mascara[auto_rejeitados], -gravidade[auto_rejeitados]))]
    auto_aceitos = np.where(aceitos)[0]
    perto = auto_aceitos[np.argsort(-gravidade[auto_aceitos])][:n_perto]

    manuais = []
    for tempo, aceitar in (decisoes_manuais or {}).items():
        k = int(np.argmin(np.abs(t_bat - tempo)))
        if abs(t_bat[k] - tempo) > tolerancia:
            print(f"   aviso: decisão manual em {tempo:.3f} s não corresponde a nenhum batimento")
            continue
        automatico = motivos[k] or "nenhum"
        aceitos[k] = aceitar
        motivos[k] = f"manual: {'aceito' if aceitar else 'rejeitado'} (automático: {automatico})"
        manuais.append(k)

    rejeitados = np.where(~aceitos)[0]
    # do pior para o menos grave; empate entre mascarados: pela razão sem a máscara
    ordem = rejeitados[np.lexsort((-sem_mascara[rejeitados], -gravidade[rejeitados]))]
    pendentes = np.array([i for i in sugeridos if i not in manuais], dtype=int)
    return {"aceitos": aceitos, "rms_dif": rms_dif, "limiar_rms": limiar_rms,
            "mediana_alinhada": mediana_alinhada, "motivos": motivos, "motivos_auto": motivos_auto,
            "gravidade": gravidade, "ordem": ordem, "sugeridos": sugeridos, "pendentes": pendentes,
            "perto": perto, "manuais": np.array(manuais, dtype=int)}


def _eixos_criterios(eixos, rejeicao, rho_melhor, limiar_rho, ms_mascarados, t_bat):
    """Desenha os três critérios ao longo do registro (x = rejeitado) em três eixos."""
    aceitos, rms_dif = rejeicao["aceitos"], rejeicao["rms_dif"]
    criterios = [(rho_melhor, limiar_rho, "1) Correlação do QRS com o modelo", "Correlação"),
                 (rms_dif, rejeicao["limiar_rms"], "2) RMS da diferença para a mediana", "RMS"),
                 (ms_mascarados, None, "3) Máscara: ms não confiáveis na janela", "ms")]
    for ax, (valor, limiar, titulo, rotulo) in zip(eixos, criterios):
        ax.plot(t_bat[aceitos], valor[aceitos], "o", markersize=3, label="aceito")
        ax.plot(t_bat[~aceitos], valor[~aceitos], "x", color="tab:red", markersize=9, label="rejeitado")
        if limiar is not None:
            ax.axhline(limiar, color="tab:red", linestyle="--", linewidth=0.8, label=f"limiar = {limiar:.3g}")
        if rotulo == "RMS":
            ax.set_ylim(0, 3 * limiar)                  # corta os muito grandes para ver os outros
        ax.set_title(titulo, fontsize=10)
        ax.set_xlabel("Instante do batimento (s)")
        ax.set_ylabel(rotulo)
        ax.legend(loc="best", fontsize=7)
        ax.grid(True, alpha=0.3)


def plotar_criterios(rejeicao, rho_melhor, limiar_rho, ms_mascarados, t_bat, arquivo):
    """Salva os três critérios de rejeição ao longo do registro (correlação, RMS e máscara).

    Args:
        rejeicao: Saída de ``rejeitar``.
        rho_melhor: Correlação de cada batimento com o modelo.
        limiar_rho: Correlação mínima.
        ms_mascarados: ms mascarados na janela de cada batimento.
        t_bat: Instante de cada batimento, em s.
        arquivo: Caminho do PNG (None: só devolve a figura).
    """
    fig, eixos = plt.subplots(1, 3, figsize=(17, 4.5))
    _eixos_criterios(eixos, rejeicao, rho_melhor, limiar_rho, ms_mascarados, t_bat)
    plt.tight_layout()
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig


def plotar_rejeicao(quadros_alinhados, rejeicao, rho_melhor, limiar_rho, ms_mascarados, t_bat,
                    t_quadro, mascara, fs, arquivo, posicao=1, max_linhas=15):
    """Tela da rejeição: os três critérios, a lista de rejeitados e um batimento escolhido.

    Em cima: correlação, RMS e ms mascarados ao longo do registro (x = rejeitado) e a
    tabela: os rejeitados, do pior para o menos grave, e depois (em cinza) os aceitos
    mais perto do limite, para revisão. Embaixo: o batimento da ``posicao`` escolhida
    na tabela (1 = o pior rejeitado) em todos os canais, sobre a mediana dos alinhados,
    com o trecho mascarado em cinza. Na interface, ``posicao`` vira um seletor e um
    clique alterna aceito/rejeitado (``Analise.decidir_batimento``).

    Args:
        quadros_alinhados: Recortes alinhados.
        rejeicao: Saída de ``rejeitar``.
        rho_melhor: Correlação de cada batimento com o modelo.
        limiar_rho: Correlação mínima.
        ms_mascarados: ms mascarados na janela de cada batimento.
        t_bat: Instante de cada batimento (marca alinhada), em segundos.
        t_quadro: Eixo de tempo dentro do recorte, em ms.
        mascara: Máscara do item A (canal -> vetor booleano a fs).
        fs: Frequência de amostragem da máscara, em Hz.
        arquivo: Caminho do PNG (None: só devolve a figura).
        posicao: Qual linha da tabela mostrar embaixo (1 = o pior rejeitado).
        max_linhas: Máximo de linhas da tabela.
    """
    aceitos, rms_dif = rejeicao["aceitos"], rejeicao["rms_dif"]
    ordem, motivos = rejeicao["ordem"], rejeicao["motivos"]
    lista = np.concatenate([ordem[:max_linhas], rejeicao["perto"]]).astype(int)   # linhas da tabela
    fig = plt.figure(figsize=(19, 10))
    grade = fig.add_gridspec(2, 1, height_ratios=[1, 1.25])
    cima = grade[0].subgridspec(1, 4, width_ratios=[1, 1, 1, 1.25])
    baixo = grade[1].subgridspec(1, len(quadros_alinhados))

    _eixos_criterios([fig.add_subplot(cima[col]) for col in range(3)], rejeicao, rho_melhor, limiar_rho,
                     ms_mascarados, t_bat)

    ax = fig.add_subplot(cima[3])
    ax.axis("off")
    linhas = [[f"{k + 1}", f"{t_bat[i]:.1f}", f"{rho_melhor[i]:.3f}", f"{rms_dif[i]:.3f}",
               f"{ms_mascarados[i]:.0f}", motivos[i] or "aceito (perto do limite)"]
              for k, i in enumerate(lista)]
    n_rej_tabela = min(len(ordem), max_linhas)
    if len(ordem) > max_linhas:
        linhas.insert(n_rej_tabela, ["…", f"e mais {len(ordem) - max_linhas}", "", "", "", ""])
    if linhas:
        tabela = ax.table(cellText=linhas, colLabels=["nº", "tempo (s)", "corr.", "RMS", "másc. (ms)", "motivos"],
                          colWidths=[0.06, 0.12, 0.10, 0.10, 0.13, 0.53], loc="upper center", cellLoc="center")
        tabela.auto_set_font_size(False)
        tabela.set_fontsize(8)
        tabela.scale(1, 1.4)
        for (lin, col), cel in tabela.get_celld().items():
            if lin == 0:
                cel.set_facecolor("#e0e0e0")
            elif lin == posicao:
                cel.set_facecolor("#f4b6b6")              # o batimento mostrado embaixo
            elif lin > n_rej_tabela + (len(ordem) > max_linhas):
                cel.set_facecolor("#eeeeee")              # aceitos perto do limite
    ax.set_title(f"Rejeitados ({len(ordem)} de {len(aceitos)}), do pior para o menos grave;\n"
                 f"em cinza, os {len(rejeicao['perto'])} aceitos mais perto do limite", fontsize=10)

    if not len(lista):
        plt.tight_layout()
        if arquivo is not None:
            fig.savefig(arquivo, dpi=150)
        return fig
    posicao = min(max(posicao, 1), len(lista))
    i = lista[posicao - 1]
    situacao = "rejeitado" if not aceitos[i] else "aceito"
    n_mascara = len(next(iter(mascara.values())))
    idx = np.clip(np.round((t_bat[i] + t_quadro / 1000) * fs).astype(int), 0, n_mascara - 1)
    for col, nome in enumerate(quadros_alinhados):
        mascarado_aqui = mascara[nome][idx]               # máscara deste canal, no eixo do recorte
        ax = fig.add_subplot(baixo[col])
        ax.plot(t_quadro, rejeicao["mediana_alinhada"][nome], color="black", linewidth=1.5,
                label="mediana dos alinhados")
        ax.plot(t_quadro, quadros_alinhados[nome][i], color="tab:red", linewidth=0.8,
                label=f"batimento {situacao}")
        if mascarado_aqui.any():
            ax.fill_between(t_quadro, 0, 1, where=mascarado_aqui, color="tab:gray", alpha=0.3,
                            transform=ax.get_xaxis_transform(), label="trecho mascarado neste canal")
        ax.set_title(f"Canal {nome}", fontsize=10)
        ax.set_xlabel("Tempo em relação à marca (ms)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=7)
        if col == 0:
            ax.set_ylabel("Amplitude")
    fig.text(0.5, 0.535, f"Linha {posicao} da tabela: batimento de {t_bat[i]:.1f} s ({situacao}) | "
             f"correlação {rho_melhor[i]:.3f} | RMS {rms_dif[i]:.3f} | "
             f"motivos: {motivos[i] or 'nenhum'}",
             ha="center", fontsize=11, weight="bold")
    plt.tight_layout(rect=(0, 0, 1, 1), h_pad=4)
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig


# ============================ Passo 5: promediação ============================

def promediar(quadros_alinhados, aceitos):
    """Média, instante por instante, dos batimentos aceitos e alinhados.

    Por que a média e não a mediana: com os batimentos ruins já rejeitados, a média
    é a que mais reduz o ruído aleatório (a mediana deixa ~25% mais ruído). Para
    ruído aleatório, o RMS cai com a raiz do número de batimentos.

    Args:
        quadros_alinhados: Recortes alinhados.
        aceitos: Máscara dos batimentos aceitos.

    Returns:
        Dicionário de canal para o batimento promediado.
    """
    return {nome: np.mean(q[aceitos], axis=0) for nome, q in quadros_alinhados.items()}


def calcular_vetor_magnitude(sinais):
    """Vetor magnitude: raiz(X² + Y² + Z²), instante por instante.

    Args:
        sinais: Dicionário {"X", "Y", "Z"}.

    Returns:
        Vetor com o módulo em cada instante.
    """
    return np.sqrt(sinais["X"] ** 2 + sinais["Y"] ** 2 + sinais["Z"] ** 2)   # só com X, Y e Z


def plotar_marca_x_picos(promediado, vm_sem_filtro, t_quadro, fs_novo, fator, arquivo):
    """Salva onde cai a marca dos batimentos no batimento promediado.

    Painel 1: picos de cada canal e do vetor magnitude em relação à marca (0 ms).
    Painel 2: o sinal de detecção calculado no próprio promediado, mostrando que a
    marca fica no topo do "morro" suavizado.

    Args:
        promediado: Batimento promediado, por canal.
        vm_sem_filtro: Vetor magnitude do promediado, ou None (sem X, Y e Z).
        t_quadro: Eixo de tempo dentro do recorte, em ms.
        fs_novo: Frequência do sinal interpolado, em Hz.
        fator: Fator de interpolação (para pôr a derivada na escala de 1000 Hz).
        arquivo: Caminho do PNG (None: só devolve a figura).
    """
    zq = (t_quadro >= -60) & (t_quadro <= 80)
    der_prom = {nome: derivada(promediado[nome]) * fator for nome in promediado}
    s_bruto_prom = sum(d ** 2 for d in der_prom.values())
    soma_txt = " + ".join(f"d{nome}²" for nome in der_prom)
    n_media_4k = int(0.040 * fs_novo)
    s_det_prom = np.convolve(s_bruto_prom, np.ones(n_media_4k) / n_media_4k, mode="same")

    fig, axs = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
    curvas = [(nome, promediado[nome], cor_canal(nome)) for nome in promediado]
    if vm_sem_filtro is not None:
        curvas.append(("VM", vm_sem_filtro, "black"))
    for nome, sinal_c, cor in curvas:
        k = np.argmax(sinal_c[zq])
        t_pico = t_quadro[zq][k]
        axs[0].plot(t_quadro[zq], sinal_c[zq], color=cor, linewidth=1.2 if nome == "VM" else 1)
        axs[0].plot(t_pico, sinal_c[zq][k], "o", color=cor, markersize=7,
                    label=f"pico de {nome}: {t_pico:+.2f} ms")
    axs[0].axvline(0, color="tab:red", linestyle=":", linewidth=1.2, label="marca do batimento (0 ms)")
    axs[0].set_title("Batimento promediado: onde cai o pico de cada canal e do vetor magnitude")
    axs[0].set_ylabel("Amplitude")
    axs[0].legend(loc="lower right", fontsize=8)

    k_bruto = np.argmax(s_bruto_prom[zq])
    k_det = np.argmax(s_det_prom[zq])
    axs[1].plot(t_quadro[zq], s_bruto_prom[zq], color="tab:gray", linewidth=0.8, label=soma_txt)
    axs[1].plot(t_quadro[zq], s_det_prom[zq], color="tab:purple", linewidth=1.5, label="suavizado (40 ms)")
    axs[1].plot(t_quadro[zq][k_bruto], s_bruto_prom[zq][k_bruto], "o", color="tab:gray", markersize=7,
                label=f"maior derivada: {t_quadro[zq][k_bruto]:+.2f} ms")
    axs[1].plot(t_quadro[zq][k_det], s_det_prom[zq][k_det], "o", color="tab:purple", markersize=7,
                label=f"topo do suavizado: {t_quadro[zq][k_det]:+.2f} ms")
    axs[1].axvline(0, color="tab:red", linestyle=":", linewidth=1.2)
    axs[1].set_title("Sinal de detecção calculado no batimento promediado")
    axs[1].set_xlabel("Tempo em relação à marca (ms)")
    axs[1].legend(loc="upper right", fontsize=8)
    for ax in axs:
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig


def plotar_promediado(quadros_alinhados, mediana_alinhada, promediado, aceitos, t_quadro, arquivo):
    """Salva o promediado com a mediana e um batimento isolado para comparação.

    Args:
        quadros_alinhados, mediana_alinhada, promediado: Recortes, mediana e média.
        aceitos: Máscara dos aceitos.
        t_quadro: Eixo de tempo dentro do recorte, em ms.
        arquivo: Caminho do PNG (None: só devolve a figura).
    """
    exemplo = np.where(aceitos)[0][0]         # um batimento aceito qualquer
    fig, axs = plt.subplots(len(promediado), 1, figsize=(11, 3.3 * len(promediado)), sharex=True,
                            squeeze=False)
    axs = axs[:, 0]
    for ax, nome in zip(axs, promediado):
        ax.plot(t_quadro, quadros_alinhados[nome][exemplo], color=cor_canal(nome), linewidth=0.6,
                alpha=0.5, label="um batimento isolado")
        ax.plot(t_quadro, mediana_alinhada[nome], "--", color="tab:gray", linewidth=1, label="mediana")
        ax.plot(t_quadro, promediado[nome], color="black", linewidth=1.2,
                label=f"promediado ({np.sum(aceitos)} batimentos)")
        ax.set_title(f"Canal {nome}")
        ax.set_ylabel("Amplitude")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)
    axs[-1].set_xlabel("Tempo em relação à marca (ms)")
    plt.tight_layout()
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig


# ============================ Passo 6: ruído residual ============================

def estimar_ruido(quadros_alinhados, aceitos, promediado, t_quadro, seg_iso=(-250, -170)):
    """Estima o ruído residual do promediado por três métodos.

    1) TEORIA: ruído de um batimento isolado dividido por raiz(N).
    2) MÉDIA COM SINAIS ALTERNADOS (+ - + - ...): o PQRST se cancela e sobra só ruído,
       do mesmo tamanho do que ficou na média normal. Vale para a janela inteira.
    3) SEGMENTO ISOELÉTRICO (antes da onda P): desvio padrão depois de tirar uma reta.

    Args:
        quadros_alinhados: Recortes alinhados.
        aceitos: Máscara dos aceitos.
        promediado: Batimento promediado.
        t_quadro: Eixo de tempo dentro do recorte, em ms.
        seg_iso: Trecho isoelétrico (início, fim) em ms.

    Returns:
        Dicionário de canal para {"um_batimento", "teoria", "alternada" (sinal),
        "valor" (RMS da alternada), "isoeletrico"}.
    """
    iso = (t_quadro >= seg_iso[0]) & (t_quadro <= seg_iso[1])
    n_ac = int(np.sum(aceitos))
    sinais_alternados = np.where(np.arange(n_ac) % 2 == 0, 1.0, -1.0)   # +1, -1, +1, ...
    ruido = {}
    for nome, q in quadros_alinhados.items():
        aceitos_nome = q[aceitos]
        ruido_1 = np.std(aceitos_nome - promediado[nome])
        media_alternada = np.mean(aceitos_nome * sinais_alternados[:, None], axis=0)
        trecho = promediado[nome][iso]
        reta = np.polyval(np.polyfit(t_quadro[iso], trecho, 1), t_quadro[iso])
        ruido[nome] = {"um_batimento": ruido_1,
                       "teoria": ruido_1 / np.sqrt(n_ac),
                       "alternada": media_alternada,
                       "valor": np.std(media_alternada),
                       "isoeletrico": np.std(trecho - reta)}
    return ruido


def plotar_ruido(promediado, ruido, t_quadro, arquivo, seg_iso=(-250, -170)):
    """Salva o promediado e a média com sinais alternados (só ruído).

    Args:
        promediado: Batimento promediado.
        ruido: Saída de ``estimar_ruido``.
        t_quadro: Eixo de tempo dentro do recorte, em ms.
        arquivo: Caminho do PNG (None: só devolve a figura).
        seg_iso: Trecho isoelétrico (início, fim) em ms.
    """
    iso = (t_quadro >= seg_iso[0]) & (t_quadro <= seg_iso[1])
    fig, axs = plt.subplots(len(promediado), 1, figsize=(11, 3.3 * len(promediado)), sharex=True,
                            squeeze=False)
    axs = axs[:, 0]
    for ax, nome in zip(axs, promediado):
        ax.plot(t_quadro, promediado[nome] - np.mean(promediado[nome][iso]), color="black",
                linewidth=1, label="promediado (média normal)")
        ax.plot(t_quadro, ruido[nome]["alternada"], color=cor_canal(nome), linewidth=0.8,
                label=f"média com sinais alternados: só ruído (RMS = {ruido[nome]['valor']:.4f})")
        ax.axvspan(seg_iso[0], seg_iso[1], color="gold", alpha=0.3, label="segmento isoelétrico")
        ax.set_ylim(-0.3, 0.3)                   # zoom vertical para enxergar o ruído
        ax.set_title(f"Canal {nome} (eixo vertical ampliado: o PQRST passa do limite)")
        ax.set_ylabel("Amplitude")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)
    axs[-1].set_xlabel("Tempo em relação à marca (ms)")
    plt.tight_layout()
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig


# ============================ Passo 7: passa-altas e vetor magnitude ============================

def calcular_vetores_magnitude(promediado, ruido, cortes, fs_novo, ordem=4):
    """Filtra o promediado com passa-altas e calcula o vetor magnitude.

    Decisões de projeto:
    - Butterworth de 4ª ordem (IIR), o usado em ECG de alta resolução.
    - Aplicado nos dois sentidos (filtfilt): fase nula, não desloca o fim do QRS.
      Efeito colateral: a atenuação fica dobrada.
    - O ruído residual é medido de novo depois do filtro, aplicando o mesmo filtro
      na média com sinais alternados.

    Args:
        promediado: Batimento promediado.
        ruido: Saída de ``estimar_ruido``.
        cortes: Frequências de corte, em Hz.
        fs_novo: Frequência de amostragem, em Hz.
        ordem: Ordem do Butterworth.

    Returns:
        Tupla (filtrados, vm, ruido_vm), cada um indexado pela frequência de corte.
    """
    filtrados, vm, ruido_vm = {}, {}, {}
    for fc in cortes:
        b_pa, a_pa = signal.butter(ordem, fc, btype="highpass", fs=fs_novo)
        filtrados[fc] = {nome: signal.filtfilt(b_pa, a_pa, x) for nome, x in promediado.items()}
        vm[fc] = calcular_vetor_magnitude(filtrados[fc])
        ruido_f = {nome: signal.filtfilt(b_pa, a_pa, ruido[nome]["alternada"]) for nome in promediado}
        ruido_vm[fc] = np.sqrt(np.mean(ruido_f["X"] ** 2 + ruido_f["Y"] ** 2 + ruido_f["Z"] ** 2))
    return filtrados, vm, ruido_vm


def plotar_vetor_magnitude(vm_sem_filtro, vm, ruido_vm, t_quadro, arquivo):
    """Salva o vetor magnitude sem filtro e com cada passa-altas.

    Args:
        vm_sem_filtro: Vetor magnitude do promediado sem filtro.
        vm, ruido_vm: Vetores magnitude e ruído residual por frequência de corte.
        t_quadro: Eixo de tempo dentro do recorte, em ms.
        arquivo: Caminho do PNG (None: só devolve a figura).
    """
    fig, axs = plt.subplots(len(vm) + 1, 1, figsize=(11, 12), sharex=True)
    axs[0].plot(t_quadro, vm_sem_filtro, color="black", linewidth=1)
    axs[0].set_title("Vetor magnitude SEM filtro")
    axs[0].set_ylabel("VM")
    axs[0].grid(True, alpha=0.3)
    for ax, fc in zip(axs[1:], vm):
        ax.plot(t_quadro, vm[fc], color="black", linewidth=1)
        ax.axhline(ruido_vm[fc], color="tab:red", linestyle="--", linewidth=0.8,
                   label=f"ruído residual = {ruido_vm[fc]:.4f}")
        ax.set_title(f"Vetor magnitude com passa-altas de {fc} Hz")
        ax.set_ylabel("VM")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)
    axs[-1].set_xlabel("Tempo em relação à marca (ms)")
    plt.tight_layout()
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig
