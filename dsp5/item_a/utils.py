"""Leitura do arquivo ECG_XYZ e interpolação polifásica."""

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal, stats
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

from dsp_utils import espectro   # FFT normalizada (exercício 4)

CORES = {"X": "tab:blue", "Y": "tab:orange", "Z": "tab:green"}
_CORES_EXTRAS = ["tab:red", "tab:purple", "tab:brown", "tab:pink", "tab:olive", "tab:cyan"]


def cor_canal(nome):
    """Cor de um canal: X, Y e Z têm cor fixa; outros nomes ganham a próxima cor livre.

    O programa não supõe quais canais existem (1 canal da cinta, 3 do Frank, ...): os
    canais circulam sempre como um dicionário {nome: sinal}.
    """
    if nome not in CORES:
        CORES[nome] = _CORES_EXTRAS[(len(CORES) - 3) % len(_CORES_EXTRAS)]
    return CORES[nome]


def carregar_ecg(arquivo):
    """Lê o arquivo de ECG e devolve o eixo de tempo e os canais (X, Y e Z).

    O arquivo tem uma linha de cabeçalho e as colunas: SamplingInterval (tempo),
    RefChXGain1000Inverted (canal de referência, não usado), ChXGain5000,
    ChYGain5000 e ChZGain5000.

    Args:
        arquivo: Caminho do arquivo de texto.

    Returns:
        Tupla (t, canais, fs, t_arquivo): eixo de tempo em segundos (montado
        pelo índice), dicionário {"X", "Y", "Z"} com os canais, frequência de
        amostragem em Hz e a coluna de tempo como está no arquivo (usada na
        verificação da regularidade da amostragem).
    """
    dados = np.loadtxt(arquivo, skiprows=1)          # pula a linha de cabeçalho
    t_arquivo = dados[:, 0]                          # SamplingInterval: tempo (s)
    canais = {"X": dados[:, 2],                      # ChXGain5000
              "Y": dados[:, 3],                      # ChYGain5000
              "Z": dados[:, 4]}                      # ChZGain5000
    # (a coluna 1, RefChXGain1000Inverted, é um canal de referência e não entra aqui)
    fs = round(1 / (t_arquivo[1] - t_arquivo[0]))   # 1000 Hz
    # Eixo de tempo montado pelo índice: a coluna de tempo do arquivo tem pouca precisão
    t = np.arange(len(t_arquivo)) / fs
    return t, canais, fs, t_arquivo


def _trechos_iguais(x, tamanho_minimo):
    """Trechos em que o sinal repete o mesmo valor por várias amostras seguidas.

    Args:
        x: Vetor de amostras.
        tamanho_minimo: Menor número de amostras iguais seguidas que conta como trecho.

    Returns:
        Lista de tuplas (início, fim) com os índices de cada trecho (fim exclusivo).
    """
    igual = np.diff(x) == 0                          # True onde a amostra seguinte é igual
    # bordas dos trechos de True: +1 onde começa, -1 onde termina
    bordas = np.diff(np.concatenate([[0], igual.astype(int), [0]]))
    inicios = np.where(bordas == 1)[0]
    fins = np.where(bordas == -1)[0] + 1             # +1: o trecho inclui a amostra final
    return [(i, f) for i, f in zip(inicios, fins) if f - i >= tamanho_minimo]


def verificar_qualidade(t_arquivo, canais, fs, duracao_saturacao=0.010, duracao_parado=0.020,
                        duracao_bloco=2.0, fator_salto=2.0, corte_base=0.5, f_rede=(50, 60)):
    """Verificações automáticas da qualidade do sinal carregado.

    Testes (por canal, exceto a amostragem):
    - Valores inválidos: NaN ou infinito.
    - Saturação: amostras presas no máximo ou no mínimo do canal por 10 ms ou mais,
      sinal de que o conversor chegou ao limite. (Com resolução de 0,001, repetir o
      mesmo valor por 3 a 5 amostras é normal, por isso o mínimo de 10 ms.)
    - Trechos parados: o mesmo valor repetido por 20 ms ou mais (eletrodo solto,
      falha de aquisição). Os trechos de saturação não entram aqui.
    - Saltos bruscos: em blocos de 2 s, a maior variação entre amostras vizinhas; um
      bloco com mais que 2 vezes a mediana dos blocos indica artefato impulsivo.
    - Resolução: o menor passo entre valores diferentes (quantização).
    - Rede elétrica: o maior valor do espectro a ±0,5 Hz de 50 (e de 60) Hz, comparado
      com o mesmo cálculo feito em 50±1, 50±2, ..., 50±5 Hz (mediana desses valores), em dB.
      Comparar máximo com máximo evita que o ruído comum do espectro pareça um pico.
    - Linha de base: componente lenta (passa-baixas de 0,5 Hz, fase nula); faixa
      ocupada por ela. É só uma estimativa: inclui também a parte lenta das ondas.
    - Ruído de alta frequência: fração da potência acima de 100 Hz.
    - Linha de base no espectro: fração da potência abaixo de 0,5 Hz.
    - Faixa do equipamento: primeira frequência acima de 70 Hz em que o espectro
      (mediana móvel de 2 Hz) cai 10 dB abaixo do nível típico de 55 a 70 Hz. Uma
      queda brusca indica o filtro passa-baixas do aparelho de aquisição.
    - Picos estreitos: acima de 10 Hz, pontos do espectro que ficam 15 dB ou mais acima do
      nível local (mediana móvel de 4 Hz), com pelo menos 1 Hz entre eles. São separados
      em "rede" (a até 0,5 Hz de um múltiplo de 50 Hz) e "outros". Para os outros, a
      mediana do espaçamento entre picos vizinhos (se regular, indica uma interferência
      periódica com essa frequência fundamental).
    - Amostragem: passos da coluna de tempo e a fs que ela indica.

    Args:
        t_arquivo: Coluna de tempo como está no arquivo, em segundos.
        canais: Dicionário {"X", "Y", "Z"}.
        fs: Frequência de amostragem nominal, em Hz.
        duracao_saturacao: Duração mínima de uma saturação, em segundos.
        duracao_parado: Duração mínima de um trecho parado, em segundos.
        duracao_bloco: Duração dos blocos do teste de saltos, em segundos.
        fator_salto: Múltiplo da mediana que caracteriza um salto.
        corte_base: Corte do passa-baixas da linha de base, em Hz.
        f_rede: Frequências da rede testadas, em Hz.

    Returns:
        Dicionário com "amostragem" (passos e contagens, fs estimada, duração) e
        "canais" (um dicionário de resultados por canal, com os índices a marcar).
    """
    passos, contagens = np.unique(np.round(np.diff(t_arquivo), 6), return_counts=True)
    duracao_coluna = t_arquivo[-1] - t_arquivo[0]
    resultado = {"amostragem": {"passos": passos, "contagens": contagens,
                                "fs_coluna": (len(t_arquivo) - 1) / duracao_coluna,
                                "duracao_coluna": duracao_coluna,
                                "duracao_indice": (len(t_arquivo) - 1) / fs},
                 "canais": {}}
    b_base, a_base = signal.butter(2, corte_base, fs=fs)
    n_bloco = int(duracao_bloco * fs)
    for nome, x in canais.items():
        r = {"invalidos": int(np.sum(~np.isfinite(x)))}

        # Saturação: trechos de 10 ms ou mais exatamente no máximo ou no mínimo do canal
        trechos = _trechos_iguais(x, int(duracao_saturacao * fs))
        sat = [(i, f) for i, f in trechos if x[i] in (np.max(x), np.min(x))]
        r["saturacao"] = sat
        r["n_saturadas"] = int(sum(f - i for i, f in sat))

        # Trechos parados (fora a saturação)
        r["parados"] = [(i, f) for i, f in _trechos_iguais(x, int(duracao_parado * fs))
                        if (i, f) not in sat]

        # Saltos bruscos: maior |x[n+1] - x[n]| em cada bloco, comparado com a mediana dos blocos
        dx = np.abs(np.diff(x))
        maximos = np.array([dx[i:i + n_bloco].max() for i in range(0, len(dx) - n_bloco + 1, n_bloco)])
        razao = maximos / np.median(maximos)
        r["blocos_salto"] = [(k * n_bloco, (k + 1) * n_bloco) for k in np.where(razao > fator_salto)[0]]
        r["maior_razao_salto"] = float(razao.max())

        r["resolucao"] = float(np.min(np.diff(np.unique(x))))

        # Rede elétrica: máximo em f0 ± 0,5 Hz x mediana dos máximos em f0 ± k Hz (k = 1..5)
        f, amp = espectro(x, fs)

        def maximo_perto(fc):
            return amp[(f > fc - 0.5) & (f < fc + 0.5)].max()

        r["rede_db"] = {}
        for f0 in f_rede:
            vizinhos = [maximo_perto(f0 + k) for k in (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5)]
            r["rede_db"][f0] = 20 * np.log10(maximo_perto(f0) / np.median(vizinhos))

        # Linha de base: componente abaixo de 0,5 Hz
        base = signal.filtfilt(b_base, a_base, x - np.mean(x)) + np.mean(x)
        r["linha_base"] = base
        r["faixa_base"] = float(base.max() - base.min())

        potencia = amp ** 2
        total = potencia[f > 0].sum()
        r["potencia_acima_100"] = float(100 * potencia[f > 100].sum() / total)
        r["potencia_abaixo_base"] = float(100 * potencia[(f > 0) & (f < corte_base)].sum() / total)

        # Faixa do equipamento: espectro suavizado (mediana móvel de 2 Hz) x nível de 55-70 Hz
        suave = median_filter(amp, size=int(2 / f[1]) | 1)          # | 1: tamanho ímpar
        nivel = np.median(amp[(f >= 55) & (f <= 70)])
        abaixo = np.where((f > 70) & (suave < nivel / 10 ** (10 / 20)))[0]
        r["borda_faixa"] = float(f[abaixo[0]]) if len(abaixo) else None
        r["espectro"] = (f, amp)

        # Picos estreitos: espectro / nível local (mediana móvel de 4 Hz), em dB
        local = median_filter(amp, size=int(4 / f[1]) | 1)
        acima_db = 20 * np.log10(amp / local)
        acima_db[f <= 10] = 0                                        # ignora a região dos harmônicos do batimento
        picos, _ = find_peaks(acima_db, height=15, distance=int(1 / f[1]))
        da_rede = np.abs(f[picos] - 50 * np.round(f[picos] / 50)) <= 0.5
        r["picos_rede"] = picos[da_rede]
        r["picos_outros"] = picos[~da_rede]
        r["picos_db"] = acima_db
        # Espaçamento típico entre os outros picos: se for regular, eles são harmônicos
        # de uma mesma interferência periódica (frequência fundamental = espaçamento)
        difs = np.diff(f[r["picos_outros"]])
        difs = difs[difs < 6]
        r["espacamento_outros"] = float(np.median(difs)) if len(difs) >= 3 else None
        resultado["canais"][nome] = r
    return resultado


# Índices de qualidade de sinal (SQI) clássicos da literatura de ECG, com os critérios
# de "trecho bom" usados como referência (o de linha de base foi adaptado, ver abaixo).
CRITERIOS_SQI = {
    "kSQI": ("curtose > 5", lambda v: v > 5),
    "pSQI": ("0,5 a 0,8", lambda v: (v >= 0.5) & (v <= 0.8)),
    "basSQI": ("≥ 0,95", lambda v: v >= 0.95),
    "bSQI": ("≥ 0,9", lambda v: v >= 0.9),
}


def _detectar_qrs_energia(x, fs):
    """Detector 1 (para o bSQI): energia da derivada suavizada em 40 ms, num só canal."""
    d = np.zeros(len(x))
    d[1:-1] = (x[2:] - x[:-2]) / 2
    e = np.convolve(d ** 2, np.ones(int(0.040 * fs)) / int(0.040 * fs), mode="same")
    n_bloco = int(2 * fs)
    maximos = [e[i:i + n_bloco].max() for i in range(0, len(e) - n_bloco, n_bloco)]
    picos, _ = find_peaks(e, height=0.3 * np.median(maximos), distance=int(0.25 * fs))
    return picos


def _detectar_qrs_banda(x, fs):
    """Detector 2 (para o bSQI): módulo do sinal filtrado em 5 a 25 Hz, num só canal."""
    b, a = signal.butter(3, [5, 25], btype="bandpass", fs=fs)
    y = np.abs(signal.filtfilt(b, a, x))
    n_bloco = int(2 * fs)
    maximos = [y[i:i + n_bloco].max() for i in range(0, len(y) - n_bloco, n_bloco)]
    picos, _ = find_peaks(y, height=0.3 * np.median(maximos), distance=int(0.25 * fs))
    return picos


def calcular_indices_qualidade(canais, fs, duracao_janela=10.0, limite_base=0.5, tolerancia=0.150):
    """Calcula índices de qualidade de sinal (SQI) em janelas de tempo, por canal.

    Índices (todos calculados em janelas de 10 s):
    - kSQI: curtose do sinal. O ECG limpo é "pontudo" (QRS altos e estreitos sobre uma
      linha quase parada), com curtose alta; ruído e artefato baixam a curtose.
    - pSQI: potência de 5 a 15 Hz dividida pela de 5 a 40 Hz. Mede se a energia está
      na faixa do QRS; ruído muscular (alta frequência) ou falta de QRS mudam a razão.
    - basSQI: 1 - (potência abaixo do limite / potência de 0 a 40 Hz). Perto de 1 =
      pouca deriva de linha de base. Na literatura o limite é 1 Hz; aqui foi adaptado
      para 0,5 Hz, porque com FC de ~59 bpm o fundamental do batimento (~0,98 Hz) cai
      abaixo de 1 Hz e seria contado como "linha de base".
    - bSQI: concordância entre dois detectores de QRS diferentes (energia da derivada
      e passa-faixa de 5 a 25 Hz): batimentos em comum / total de batimentos distintos,
      com tolerância de 150 ms. Se dois métodos diferentes concordam, o trecho é confiável.

    Args:
        canais: Dicionário {"X", "Y", "Z"}.
        fs: Frequência de amostragem, em Hz.
        duracao_janela: Duração de cada janela, em segundos.
        limite_base: Limite superior da faixa de linha de base do basSQI, em Hz.
        tolerancia: Tolerância para casar batimentos dos dois detectores, em segundos.

    Returns:
        Dicionário com "inicio_janelas" (s), "duracao_janela" e, por canal, um dicionário
        de índice para o vetor de valores por janela.
    """
    n_janela = int(duracao_janela * fs)
    n_tol = int(tolerancia * fs)
    inicios = np.arange(0, len(next(iter(canais.values()))) - n_janela + 1, n_janela)
    resultado = {"inicio_janelas": inicios / fs, "duracao_janela": duracao_janela}
    for nome, x in canais.items():
        p1, p2 = _detectar_qrs_energia(x, fs), _detectar_qrs_banda(x, fs)
        indices = {k: np.zeros(len(inicios)) for k in CRITERIOS_SQI}
        for j, i in enumerate(inicios):
            w = x[i:i + n_janela]
            # Welch com a janela inteira num pedaço só: resolução de 0,1 Hz (separa 0,5 Hz)
            f, P = signal.welch(w - np.mean(w), fs, nperseg=n_janela)
            indices["kSQI"][j] = stats.kurtosis(w, fisher=False)
            indices["pSQI"][j] = P[(f >= 5) & (f <= 15)].sum() / P[(f >= 5) & (f <= 40)].sum()
            indices["basSQI"][j] = 1 - P[f <= limite_base].sum() / P[f <= 40].sum()
            q1 = p1[(p1 >= i) & (p1 < i + n_janela)]
            q2 = p2[(p2 >= i) & (p2 < i + n_janela)]
            # batimentos do detector 1 que têm um par no detector 2 (até 150 ms)
            comuns = sum(np.min(np.abs(q2 - b)) <= n_tol for b in q1) if len(q2) else 0
            total = len(q1) + len(q2) - comuns
            indices["bSQI"][j] = comuns / total if total else np.nan
        resultado[nome] = indices
    return resultado


def _texto_abaixo_da_tabela(fig, ax, tabela, txt, folga=0.04):
    """Põe o texto logo abaixo da tabela (a altura da tabela depende do número de canais
    e do tamanho da figura, então a posição só é conhecida depois de desenhar)."""
    fig.canvas.draw()
    caixa = tabela.get_window_extent().transformed(ax.transAxes.inverted())
    txt.set_y(caixa.y0 - folga)


def _fmt(v, casas=2):
    """Número com vírgula decimal; None vira travessão."""
    return "—" if v is None else f"{v:.{casas}f}".replace(".", ",")


def quadro_tempo(qualidade, sqi, fs):
    """Quadro das verificações no tempo: uma linha por teste, uma coluna por canal.

    Devolve os dados do quadro (a interface mostra como tabela; ``plotar_quadro`` desenha
    para o PNG): título, colunas, linhas (textos), destaque (True = célula em vermelho:
    encontrou problema) e uma nota com a amostragem da coluna de tempo.
    """
    res = qualidade["canais"]
    nomes = list(res)
    linhas = [
        ("Valores inválidos (NaN)", [str(res[n]["invalidos"]) for n in nomes], True),
        ("Amostras saturadas", [str(res[n]["n_saturadas"]) for n in nomes], True),
        ("Trechos parados (≥ 20 ms)", [str(len(res[n]["parados"])) for n in nomes], True),
        ("Blocos com salto brusco", [str(len(res[n]["blocos_salto"])) for n in nomes], True),
        ("Resolução (passo)", [_fmt(res[n]["resolucao"], 3) for n in nomes], False),
        ("Linha de base: faixa", [_fmt(res[n]["faixa_base"]) for n in nomes], False),
    ]
    textos = [[t_] + v for t_, v, _ in linhas]
    # contagens: vermelho quando diferente de zero (equivale ao laço por célula)
    destaque = [[False] + [alerta and v != "0" for v in vals] for _, vals, alerta in linhas]
    # SQI: mediana das janelas e quantas janelas estão dentro do critério; vermelho se alguma fora
    for k, (texto, ok) in CRITERIOS_SQI.items():
        dentro = [int(np.sum(ok(sqi[n][k]))) for n in nomes]
        total = [len(sqi[n][k]) for n in nomes]
        textos.append([f"{k} ({texto})"] + [f"{_fmt(np.nanmedian(sqi[n][k]), 2)} | {d}/{t_}"
                                             for n, d, t_ in zip(nomes, dentro, total)])
        destaque.append([False] + [d < t_ for d, t_ in zip(dentro, total)])
    a = qualidade["amostragem"]
    nota = "Amostragem (coluna de tempo):\n" + "\n".join(
        f"   {c} passos de {_fmt(p * 1000, 1)} ms" for p, c in zip(a["passos"], a["contagens"]))
    nota += (f"\n   fs pela coluna = {_fmt(a['fs_coluna'], 2)} Hz (nominal {fs} Hz)"
             f"\n   duração: {_fmt(a['duracao_coluna'], 3)} s pela coluna, "
             f"{_fmt(a['duracao_indice'], 3)} s pelo índice")
    return {"titulo": "Verificações no tempo", "colunas": ["Teste"] + nomes, "linhas": textos,
            "destaque": destaque, "nota": nota}


def quadro_frequencia(qualidade, titulo="Verificações em frequência"):
    """Quadro das verificações em frequência (mesmo formato de ``quadro_tempo``)."""
    res = qualidade["canais"]
    nomes = list(res)
    linhas = [
        ("Rede 50 Hz (dB acima)", [res[n]["rede_db"][50] for n in nomes], 1),
        ("Rede 60 Hz (dB acima)", [res[n]["rede_db"][60] for n in nomes], 1),
        ("Potência < 0,5 Hz (%)", [res[n]["potencia_abaixo_base"] for n in nomes], 1),
        ("Potência > 100 Hz (%)", [res[n]["potencia_acima_100"] for n in nomes], 3),
        ("Queda de 10 dB (Hz)", [res[n]["borda_faixa"] for n in nomes], 0),
        ("Picos da rede (≥ 15 dB)", [len(res[n]["picos_rede"]) for n in nomes], None),
        ("Outros picos (≥ 15 dB)", [len(res[n]["picos_outros"]) for n in nomes], None),
        ("Espaçamento dos outros (Hz)", [res[n]["espacamento_outros"] for n in nomes], 2),
    ]
    textos, destaque = [], []
    for nome_t, vals, casas in linhas:
        textos.append([nome_t] + [str(v) if casas is None else _fmt(v, casas) for v in vals])
        if nome_t.startswith("Rede"):
            marca = [v > 3 for v in vals]                # pico de rede: mais de 3 dB acima dos vizinhos
        elif nome_t.startswith("Outros picos"):
            marca = [v != 0 for v in vals]               # pico estreito que não é da rede
        else:
            marca = [False] * len(vals)
        destaque.append([False] + marca)
    nota = ("Rede: pico a ±0,5 Hz da frequência, comparado com o mesmo cálculo 1 a 5 Hz ao lado (dB acima).\n"
            "Queda de 10 dB: onde o espectro suavizado cai 10 dB abaixo do nível de 55 a 70 Hz\n"
            "   (filtro do aparelho?).\n"
            "Picos estreitos: acima de 10 Hz, 15 dB ou mais acima do nível local (mediana de 4 Hz).\n"
            "   Rede = até 0,5 Hz de um múltiplo de 50 Hz. Espaçamento regular entre os outros =\n"
            "   harmônicos de uma interferência periódica.")
    return {"titulo": titulo, "colunas": ["Teste"] + nomes, "linhas": textos, "destaque": destaque,
            "nota": nota}


def plotar_quadro(quadro, arquivo):
    """Desenha um quadro de verificações (de ``quadro_tempo`` ou ``quadro_frequencia``) para o PNG."""
    n_col = len(quadro["colunas"])
    n_lin = len(quadro["linhas"])
    n_nota = quadro["nota"].count("\n") + 1
    fig = plt.figure(figsize=(4 + 1.6 * (n_col - 1), 0.6 + 0.36 * (n_lin + 1) + 0.16 * n_nota))
    ax = fig.add_subplot(1, 1, 1)
    ax.axis("off")
    tabela = ax.table(cellText=quadro["linhas"], colLabels=quadro["colunas"], loc="upper center",
                      cellLoc="center", colWidths=[0.46] + [0.54 / (n_col - 1)] * (n_col - 1))
    tabela.auto_set_font_size(False)
    tabela.set_fontsize(9)
    tabela.scale(1, 1.6)
    for (lin, col), cel in tabela.get_celld().items():
        if lin == 0:
            cel.set_facecolor("#dddddd")
        elif col == 0:
            cel.set_text_props(ha="left")
        elif quadro["destaque"][lin - 1][col]:
            cel.set_facecolor("#f4b6b6")
    txt = ax.text(0.0, 0.3, quadro["nota"], transform=ax.transAxes, fontsize=8.5, va="top", family="monospace")
    ax.set_title(quadro["titulo"], fontsize=11)
    plt.tight_layout()
    _texto_abaixo_da_tabela(fig, ax, tabela, txt)
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig


def plotar_qualidade(t, canais, qualidade, sqi, fs, arquivo, mascara=None):
    """Salva o sinal carregado com os problemas marcados (o quadro dos testes é ``quadro_tempo``).

    Marcas no gráfico: linha de base estimada (preto), amostras saturadas (vermelho),
    trechos parados (laranja) e blocos com salto brusco (faixa vermelha).

    Args:
        t: Eixo de tempo, em segundos.
        canais: Dicionário {"X", "Y", "Z"}.
        qualidade: Saída de ``verificar_qualidade``.
        sqi: Saída de ``calcular_indices_qualidade`` (vira uma faixa colorida embaixo:
            verde = janela dentro do critério, vermelho = fora).
        fs: Frequência de amostragem, em Hz.
        arquivo: Caminho do PNG (None: só devolve a figura).
        mascara: Saída de ``criar_mascara`` (sombreada em cinza), ou None.
    """
    nomes = list(canais)
    n = len(nomes)
    res = qualidade["canais"]
    fig = plt.figure(figsize=(16, 3 * n + 2.5))
    grade = fig.add_gridspec(n + 1, 1, height_ratios=[1] * n + [0.9])
    eixos = [fig.add_subplot(grade[i, 0]) for i in range(n + 1)]   # um por canal + o dos SQI
    for ax in eixos[1:]:
        ax.sharex(eixos[0])
    for ax, nome in zip(eixos[:n], nomes):
        x, r = canais[nome], res[nome]
        ax.plot(t, x, color=cor_canal(nome), linewidth=0.4, label=f"canal {nome}")
        ax.plot(t, r["linha_base"], color="black", linewidth=1, label="linha de base estimada (< 0,5 Hz)")
        for k, (i, f) in enumerate(r["saturacao"]):
            ax.plot(t[i:f], x[i:f], "o", color="tab:red", markersize=4,
                    label="saturação" if k == 0 else None)
        for k, (i, f) in enumerate(r["parados"]):
            ax.axvspan(t[i], t[f - 1], color="tab:orange", alpha=0.4,
                       label="trecho parado" if k == 0 else None)
        if mascara is not None and mascara[nome].any():
            m = mascara[nome].astype(int)
            bordas = np.diff(np.concatenate([[0], m, [0]]))
            for k, (i, f) in enumerate(zip(np.where(bordas == 1)[0], np.where(bordas == -1)[0])):
                ax.axvspan(t[i], t[f - 1], color="tab:gray", alpha=0.3,
                           label=f"máscara (saturação + folga): {(f - i) / fs:.2f} s" if k == 0 else None)
        for k, (i, f) in enumerate(r["blocos_salto"]):
            ax.axvspan(t[i], t[min(f, len(t) - 1)], color="tab:red", alpha=0.15,
                       label="salto brusco" if k == 0 else None)
        ax.set_title(f"Canal {nome}", loc="left", fontsize=10)
        ax.set_ylabel("Amplitude")
        ax.legend(loc="upper right", fontsize=7)
        ax.grid(True, alpha=0.3)
    # Faixa dos SQI: uma linha por (canal, índice), uma coluna por janela; verde = ok
    from matplotlib.colors import ListedColormap
    rotulos, mapa = [], []
    for nome in nomes:
        for k, (_, ok) in CRITERIOS_SQI.items():
            rotulos.append(f"{nome} {k}")
            mapa.append(ok(sqi[nome][k]).astype(float))
    ini, dur = sqi["inicio_janelas"], sqi["duracao_janela"]
    ax_sqi = eixos[n]
    ax_sqi.imshow(np.array(mapa), aspect="auto", interpolation="nearest",
                  cmap=ListedColormap(["#e06666", "#93c47d"]), vmin=0, vmax=1,
                  extent=[ini[0], ini[-1] + dur, len(rotulos) - 0.5, -0.5])
    ax_sqi.set_yticks(range(len(rotulos)))
    ax_sqi.set_yticklabels(rotulos, fontsize=7)
    for k in range(1, n):                            # linha branca entre os canais
        ax_sqi.axhline(k * len(CRITERIOS_SQI) - 0.5, color="white", linewidth=2)
    ax_sqi.set_title(f"Índices de qualidade em janelas de {dur:.0f} s "
                     "(verde: dentro do critério, vermelho: fora)", loc="left", fontsize=10)
    ax_sqi.set_xlabel("Tempo (s)")
    ax_sqi.set_xlim(t[0], t[-1])                   # a última janela incompleta fica sem cor
    plt.tight_layout()
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig


def plotar_espectro(canais, fs, qualidade, arquivo, f_rede=(50, 60), corte_base=0.5,
                    titulo="Espectro de amplitude do sinal carregado"):
    """Salva o espectro de cada canal (o quadro dos testes é ``quadro_frequencia``).

    Colunas: espectro inteiro (0 a fs/2, log), zoom de 0 a 6 Hz (linear: linha de base
    e harmônicos do batimento) e zoom de 40 a 70 Hz (log: rede elétrica). Marcas: faixa
    acima de 100 Hz, borda da faixa do equipamento, faixa abaixo de 0,5 Hz e
    frequências da rede.

    Args:
        canais: Dicionário {"X", "Y", "Z"}.
        fs: Frequência de amostragem, em Hz.
        qualidade: Saída de ``verificar_qualidade`` (traz o espectro de cada canal).
        arquivo: Caminho do PNG (None: só devolve a figura).
        f_rede: Frequências da rede marcadas.
        corte_base: Limite da faixa de linha de base, em Hz.
        titulo: Título da figura (a mesma figura é feita antes e depois do filtro da rede).
    """
    nomes = list(canais)
    n = len(nomes)
    res = qualidade["canais"]
    fig = plt.figure(figsize=(17, max(10 * n / 3, 4.5)))
    grade = fig.add_gridspec(n, 3, width_ratios=[1.5, 1.1, 1.1])
    zooms = [(0, fs / 2, "log"), (0, 6, "linear"), (40, 70, "log")]
    for lin, nome in enumerate(nomes):
        f, amp = res[nome]["espectro"]
        for col, (f_min, f_max, escala) in enumerate(zooms):
            ax = fig.add_subplot(grade[lin, col])
            sel = (f > max(f_min, 0)) & (f <= f_max)      # sem o DC (zerado ao tirar a média)
            ax.plot(f[sel], amp[sel], color=cor_canal(nome), linewidth=0.5)
            ax.set_yscale(escala)
            if col == 0:
                ax.axvspan(100, f_max, color="tab:gray", alpha=0.12,
                           label=f"> 100 Hz: {res[nome]['potencia_acima_100']:.3f}% da potência")
                for idx, cor, rotulo in [(res[nome]["picos_rede"], "tab:red", "pico da rede (50 Hz e múltiplos)"),
                                         (res[nome]["picos_outros"], "black", "outro pico estreito")]:
                    if len(idx):
                        ax.plot(f[idx], amp[idx], "o", markersize=4, markerfacecolor="none",
                                color=cor, label=f"{rotulo}: {len(idx)}")
                if res[nome]["borda_faixa"] is not None:
                    ax.axvline(res[nome]["borda_faixa"], color="black", linestyle="--", linewidth=0.8,
                               label=f"queda de 10 dB: {res[nome]['borda_faixa']:.0f} Hz")
                ax.set_ylabel(f"Canal {nome}\nAmplitude")
            elif col == 1:
                ax.axvspan(0, corte_base, color="tab:purple", alpha=0.15,
                           label=f"< {corte_base} Hz: {res[nome]['potencia_abaixo_base']:.1f}% da potência")
            else:
                for f0 in f_rede:
                    # marca discreta no topo do gráfico (uma linha vertical esconderia o pico)
                    ax.plot(f0, 0.97, "v", color="tab:red", markersize=7,
                            transform=ax.get_xaxis_transform(),
                            label=f"{f0} Hz: {res[nome]['rede_db'][f0]:+.1f} dB")
            ax.legend(loc="upper right", fontsize=7)
            ax.grid(True, alpha=0.3)
            if lin == 0:
                ax.set_title(["Espectro inteiro", "Zoom 0 a 6 Hz (linha de base e batimento)",
                              "Zoom 40 a 70 Hz (rede elétrica)"][col], fontsize=10)
            if lin == len(nomes) - 1:
                ax.set_xlabel("Frequência (Hz)")

    fig.suptitle(titulo)
    plt.tight_layout()
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig


# ============================ Filtro da rede elétrica (LMS) ============================

def escolher_frequencia_rede(qualidade, canais, fs, modo="auto", limiar_db=3.0, f_rede=(50, 60)):
    """Decide se há rede a remover e estima a frequência exata.

    No modo "auto", usa o diagnóstico de ``verificar_qualidade``: soma, em todos os canais,
    os dB do pico acima da vizinhança em 50 e em 60 Hz e escolhe a frequência com mais
    evidência, desde que ela passe de ``limiar_db`` em pelo menos um canal.

    A frequência exata é o pico do espectro a ±0,5 Hz da nominal, no canal com mais
    rede (aqui dá 49,97 Hz, e não 50). Ela importa: a referência do LMS é uma senoide
    gerada pelo programa, e uma diferença de frequência vira uma fase que gira e que o
    filtro precisaria perseguir o tempo todo.

    Args:
        qualidade: Saída de ``verificar_qualidade``.
        canais: Dicionário {"X", "Y", "Z"}.
        fs: Frequência de amostragem, em Hz.
        modo: "auto", uma frequência nominal em Hz (força) ou None (sem filtro).
        limiar_db: Altura mínima do pico, em dB, para considerar a rede presente.
        f_rede: Frequências nominais candidatas, em Hz.

    Returns:
        Tupla (f0, motivo): frequência exata em Hz (ou None) e um texto explicando.
    """
    res = qualidade["canais"]
    if modo is None:
        return None, "filtro da rede desligado pelo parâmetro"
    if modo == "auto":
        evidencia = {f: sum(r["rede_db"][f] for r in res.values()) for f in f_rede}
        nominal = max(evidencia, key=evidencia.get)
        picos = " / ".join(f"{nome} {r['rede_db'][nominal]:.1f}" for nome, r in res.items())
        if max(r["rede_db"][nominal] for r in res.values()) < limiar_db:
            return None, f"nenhum pico de rede passa de {limiar_db} dB ({nominal} Hz: {picos} dB): sem filtro"
        motivo = f"rede detectada em {nominal} Hz ({picos} dB acima da vizinhança)"
    else:
        nominal = modo
        motivo = f"frequência forçada pelo parâmetro: {nominal} Hz"
    canal = max(res, key=lambda n: res[n]["rede_db"].get(nominal, 0))
    f, amp = espectro(canais[canal], fs)
    perto = np.abs(f - nominal) <= 0.5
    f0 = float(f[perto][np.argmax(amp[perto])])
    return f0, motivo + f" | frequência exata: {f0:.2f} Hz (pico no canal {canal})"


def mascara_qrs(marcas, n_amostras, fs, antes=0.100, depois=0.150):
    """Marca os trechos em volta de cada QRS, onde o LMS não deve aprender.

    O QRS tem energia em 50 Hz. Se o LMS aprendesse ali, tomaria essa parte do QRS
    por rede, ajustaria os pesos e depois "desaprenderia" devagar: o resultado é uma
    oscilação de 50 Hz presa a cada batimento (o mesmo defeito do notch).
    De -100 a +150 ms cobre o QRS com folga, inclusive o das extrassístoles, mais largo.

    Args:
        marcas: Índices das marcas dos batimentos (detecção no sinal bruto).
        n_amostras: Número de amostras do sinal.
        fs: Frequência de amostragem, em Hz.
        antes, depois: Trecho em volta da marca, em segundos.

    Returns:
        Vetor booleano (True = não aprender nesta amostra).
    """
    m = np.zeros(n_amostras, dtype=bool)
    for k in marcas:
        m[max(k - int(antes * fs), 0):min(k + int(depois * fs), n_amostras)] = True
    return m


def filtrar_rede_lms(canais, f0, fs, tau, congelar):
    """Remove a rede com o cancelador adaptativo LMS de Widrow (Módulo G, Figuras 3, 11 e 12).

    Notação da aula:
        y_k  sinal contaminado (o canal de ECG)
        x_k  referência: aqui, X_k = [cos(2·pi·f0·k/fs), sin(2·pi·f0·k/fs)], gerada pelo
             programa (não gravamos a rede, mas sabemos a frequência). Com um cosseno e
             um seno, os 2 pesos representam qualquer amplitude e fase de rede.
        ñ_k  = W_kᵀ·X_k, a estimativa da rede
        e_k  = y_k - ñ_k, o erro, que é também a saída (o ECG limpo)
        W_k+1 = W_k + 2·mu·e_k·X_k

    Decisões de projeto:
    - mu pela constante de tempo: com cosseno e seno de amplitude 1, cada componente tem
      potência 1/2, e os pesos se aproximam do valor ótimo como (1 - mu)^k, ou seja,
      constante de tempo de ~1/mu amostras. Então mu = 1 / (tau·fs). Com tau = 1 s,
      mu = 1/1000: acompanha as variações da rede em Z (com 3 s, o pico de 50 Hz em Z
      ficava 6 dB acima dos vizinhos; com 1 s, 1 dB). A condição da aula,
      0 < mu < 1/lambda_max = 2, fica folgada.
    - Variação nossa (não está na aula): nas amostras de ``congelar`` (os QRS) o filtro
      continua subtraindo a rede (e_k = y_k - ñ_k), mas não atualiza os pesos. Sem isso
      o LMS se comporta como um notch e deforma o QRS.
    - Os pesos aprendem só com a parte RÁPIDA do erro. Antes do laço, tiramos do sinal a
      sua média móvel de exatamente um período da rede (20 ms em 50 Hz): essa média
      contém a linha de base e a onda T, mas não contém a rede (a média de um período
      inteiro de uma senoide é zero). Sem isso, a T e a linha de base "empurram" os pesos
      a cada batimento, e o filtro deforma o promediado (pior quanto mais rápido for o LMS).
      A saída continua sendo o sinal completo menos a rede estimada: e_k = y_k - ñ_k.
    - Os pesos começam em zero: o primeiro ~tau segundos é o tempo de aprender (a figura
      mostra).

    Args:
        canais: Dicionário {"X", "Y", "Z"}.
        f0: Frequência exata da rede, em Hz.
        fs: Frequência de amostragem, em Hz.
        tau: Constante de tempo da adaptação, em segundos.
        congelar: Vetor booleano (True = não atualizar os pesos nesta amostra).

    Returns:
        Tupla (limpos, amplitude): canais sem a rede e, por canal, a amplitude da rede
        estimada a cada amostra (raiz de w1² + w2²), para acompanhar a adaptação.
    """
    mu = 1 / (tau * fs)
    k = np.arange(len(congelar))
    x1 = np.cos(2 * np.pi * f0 * k / fs)          # X_k = [x1_k, x2_k]
    x2 = np.sin(2 * np.pi * f0 * k / fs)
    n_periodo = int(round(fs / f0))                # amostras em um período da rede
    limpos, amplitude = {}, {}
    for nome, y in canais.items():
        # parte rápida: sinal menos a média móvel de um período (sai a T e a linha de base)
        y_rapido = y - np.convolve(y, np.ones(n_periodo) / n_periodo, mode="same")
        e = np.empty(len(y))
        w1_hist = np.empty(len(y))
        w2_hist = np.empty(len(y))
        w1 = w2 = 0.0                              # W_0 = 0
        # Laço explícito, como o código da Figura 12 (amostra a amostra: o peso de agora
        # depende do erro de antes, então não dá para vetorizar).
        for i in range(len(y)):
            n_est = w1 * x1[i] + w2 * x2[i]        # ñ_k = W_kᵀ·X_k
            e[i] = y[i] - n_est                    # e_k = y_k - ñ_k (saída)
            if not congelar[i]:
                g = 2 * mu * (y_rapido[i] - n_est)  # 2·mu·e_k, com a parte rápida do erro
                w1 += g * x1[i]                    # W_k+1 = W_k + 2·mu·e_k·X_k
                w2 += g * x2[i]
            w1_hist[i], w2_hist[i] = w1, w2
        limpos[nome] = e
        amplitude[nome] = np.hypot(w1_hist, w2_hist)
    return limpos, amplitude


def criar_mascara(qualidade, n_amostras, fs, folga):
    """Máscara das amostras em que o sinal não é confiável, por canal.

    Marca as amostras saturadas e uma folga de cada lado. O sinal não é alterado: as
    etapas seguintes consultam a máscara (ex.: rejeitar batimentos marcados).

    Args:
        qualidade: Saída de ``verificar_qualidade``.
        n_amostras: Número de amostras do sinal.
        fs: Frequência de amostragem, em Hz.
        folga: Folga de cada lado, em segundos.

    Returns:
        Dicionário de canal para vetor booleano (True = não confiável).
    """
    n_folga = int(np.ceil(folga * fs))
    mascara = {}
    for nome, r in qualidade["canais"].items():
        m = np.zeros(n_amostras, dtype=bool)
        for i, f in r["saturacao"]:
            m[max(i - n_folga, 0):min(f + n_folga, n_amostras)] = True
        mascara[nome] = m
    return mascara


def _amplitude_rede(x, fs, f0):
    """Amplitude da senoide em f0 (FFT com janela de Hann, maior valor a ±0,5 Hz)."""
    x = x - np.mean(x)
    w = np.hanning(len(x))
    f = np.fft.rfftfreq(len(x), 1 / fs)
    amp = 2 * np.abs(np.fft.rfft(x * w)) / np.sum(w)
    return float(np.max(amp[np.abs(f - f0) <= 0.5]))


def plotar_lms(t, canais, limpos, amplitude, congelar, f0, fs, arquivo, meia_janela=0.6):
    """Salva a figura do filtro LMS: adaptação, espectros e um trecho antes e depois.

    Painéis:
    1) amplitude da rede estimada pelo LMS ao longo do registro, por canal (mostra o
       tempo de aprender no início e o salto de Z aos 170 s);
    2) espectro de cada canal antes (preto) e depois, a ±5 Hz da rede;
    3) o trecho de ~1,2 s em que o filtro mais removeu (canal e instante escolhidos
       pelos dados), com os trechos de QRS em que ele não aprende.

    Args:
        t: Eixo de tempo, em segundos.
        canais, limpos: Canais antes e depois do LMS.
        amplitude: Amplitude da rede estimada, por canal (de ``filtrar_rede_lms``).
        congelar: Vetor booleano dos trechos sem adaptação.
        f0: Frequência da rede, em Hz.
        fs: Frequência de amostragem, em Hz.
        arquivo: Caminho do PNG (None: só devolve a figura).
        meia_janela: Metade da duração do trecho do painel 3, em segundos.
    """
    fig = plt.figure(figsize=(17, 12))
    grade = fig.add_gridspec(3, len(canais), height_ratios=[0.9, 1, 1.1])   # meio: um por canal

    ax = fig.add_subplot(grade[0, :])
    passo = int(fs / 10)                               # 10 pontos por segundo bastam
    for nome, a in amplitude.items():
        ax.plot(t[::passo], a[::passo], color=cor_canal(nome), linewidth=1, label=f"canal {nome}")
    ax.set_title(f"Amplitude da rede ({f0:.2f} Hz) estimada pelo LMS: raiz de w1² + w2²")
    ax.set_xlabel("Tempo (s)")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(t[0], t[-1])
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)

    for col, (nome, x) in enumerate(canais.items()):
        ax = fig.add_subplot(grade[1, col])
        for sinal_, cor, rotulo in [(x, "black", "antes"), (limpos[nome], cor_canal(nome), "depois")]:
            fe, amp = espectro(sinal_, fs)
            s_ = np.abs(fe - f0) <= 5                  # ±5 Hz em volta da rede
            ax.plot(fe[s_], amp[s_], color=cor, linewidth=0.6, label=rotulo)
        ax.set_yscale("log")
        ax.set_title(f"Canal {nome}: rede {_amplitude_rede(x, fs, f0):.3f} -> "
                     f"{_amplitude_rede(limpos[nome], fs, f0):.3f}")
        ax.set_xlabel("Frequência (Hz)")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

    removido = {nome: x - limpos[nome] for nome, x in canais.items()}
    canal = max(removido, key=lambda n: np.std(removido[n]))
    n_jan = int(2 * meia_janela * fs)
    energia = np.convolve(removido[canal] ** 2, np.ones(n_jan), mode="same")
    centro = t[np.argmax(energia)]
    sel = (t >= centro - meia_janela) & (t <= centro + meia_janela)
    ax = fig.add_subplot(grade[2, :])
    ax.plot(t[sel], canais[canal][sel], color="tab:gray", linewidth=0.8, label="antes")
    ax.plot(t[sel], limpos[canal][sel], color=cor_canal(canal), linewidth=1, label="depois do LMS")
    deslocamento = np.min(canais[canal][sel]) - 0.5
    ax.plot(t[sel], removido[canal][sel] + deslocamento, color="tab:red", linewidth=0.8,
            label="rede estimada e subtraída (deslocada para baixo)")
    c_sel = congelar[sel].astype(int)
    bordas = np.diff(np.concatenate([[0], c_sel, [0]]))
    t_sel = t[sel]
    for k, (i, f) in enumerate(zip(np.where(bordas == 1)[0], np.where(bordas == -1)[0])):
        ax.axvspan(t_sel[i], t_sel[f - 1], color="gold", alpha=0.25,
                   label="QRS: o LMS subtrai, mas não aprende" if k == 0 else None)
    ax.set_title(f"Canal {canal}: trecho de {2 * meia_janela:.1f} s em que o filtro mais removeu")
    ax.set_xlabel("Tempo (s)")
    ax.set_ylabel("Amplitude")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=8)   # fora do traçado
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig


def interpolar_polifasica(canais, fator):
    """Interpola cada canal por um fator inteiro (interpolação polifásica).

    Insere fator - 1 zeros entre as amostras e aplica um passa-baixas FIR que
    remove as imagens espectrais (scipy.signal.resample_poly). A média é tirada
    antes e devolvida depois, para que o nível DC não gere imagens.

    Args:
        canais: Dicionário de nome do canal para o vetor de amostras.
        fator: Fator de interpolação L (4: de 1000 para 4000 Hz).

    Returns:
        Dicionário com os canais interpolados.
    """
    canais_novos = {}
    for nome, x in canais.items():
        m = np.mean(x)                               # tira o nível DC antes
        canais_novos[nome] = signal.resample_poly(x - m, fator, 1, padtype="line") + m
    return canais_novos


def plotar_janela(t, canais, fs, t_novo, canais_novos, fs_novo, t_ini, t_fim, arquivo,
                  tam_orig, tam_novo):
    """Salva os canais original e interpolado num intervalo de tempo.

    Args:
        t, canais, fs: Eixo de tempo, canais e frequência do sinal original.
        t_novo, canais_novos, fs_novo: O mesmo para o sinal interpolado.
        t_ini, t_fim: Intervalo mostrado, em segundos.
        arquivo: Caminho do PNG (None: só devolve a figura).
        tam_orig, tam_novo: Tamanho dos marcadores das amostras.
    """
    j1 = (t >= t_ini) & (t <= t_fim)
    j4 = (t_novo >= t_ini) & (t_novo <= t_fim)
    fig, axs = plt.subplots(len(canais), 1, figsize=(13, 3 * len(canais)), sharex=True, squeeze=False)
    axs = axs[:, 0]
    for ax, (nome, x) in zip(axs, canais.items()):
        x4 = canais_novos[nome]
        ax.plot(t_novo[j4], x4[j4], ".", markersize=tam_novo, color="tab:orange",
                label=f"interpolado ({fs_novo:.0f} Hz): {j4.sum()} amostras")
        ax.plot(t[j1], x[j1], "o", markersize=tam_orig, markerfacecolor="none", color="tab:blue",
                label=f"original ({fs:.0f} Hz): {j1.sum()} amostras")
        ax.set_title(f"Canal {nome}")
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    axs[-1].set_xlabel("Tempo (s)")
    plt.tight_layout()
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig
