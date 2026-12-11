"""Leitura do arquivo ECG_XYZ e interpolação polifásica."""

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal, stats
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

from dsp_utils import espectro   # FFT normalizada (exercício 4)

CORES = {"X": "tab:blue", "Y": "tab:orange", "Z": "tab:green"}


def carregar_ecg(arquivo):
    """Lê o arquivo de ECG e devolve o eixo de tempo e os três canais.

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


def plotar_qualidade(t, canais, qualidade, sqi, fs, arquivo):
    """Salva o sinal carregado com os problemas marcados e um quadro com os testes.

    Marcas no gráfico: linha de base estimada (preto), amostras saturadas (vermelho),
    trechos parados (laranja) e blocos com salto brusco (faixa vermelha).

    Args:
        t: Eixo de tempo, em segundos.
        canais: Dicionário {"X", "Y", "Z"}.
        qualidade: Saída de ``verificar_qualidade``.
        sqi: Saída de ``calcular_indices_qualidade`` (vira uma faixa colorida embaixo:
            verde = janela dentro do critério, vermelho = fora).
        fs: Frequência de amostragem, em Hz.
        arquivo: Caminho do PNG.
    """
    nomes = list(canais)
    res = qualidade["canais"]
    fig = plt.figure(figsize=(19, 11.5))
    grade = fig.add_gridspec(4, 2, width_ratios=[2.6, 1], height_ratios=[1, 1, 1, 0.9])
    eixos = [fig.add_subplot(grade[i, 0]) for i in range(4)]
    for ax in eixos[1:]:
        ax.sharex(eixos[0])
    for ax, nome in zip(eixos[:3], nomes):
        x, r = canais[nome], res[nome]
        ax.plot(t, x, color=CORES[nome], linewidth=0.4, label=f"canal {nome}")
        ax.plot(t, r["linha_base"], color="black", linewidth=1, label="linha de base estimada (< 0,5 Hz)")
        for k, (i, f) in enumerate(r["saturacao"]):
            ax.plot(t[i:f], x[i:f], "o", color="tab:red", markersize=4,
                    label="saturação" if k == 0 else None)
        for k, (i, f) in enumerate(r["parados"]):
            ax.axvspan(t[i], t[f - 1], color="tab:orange", alpha=0.4,
                       label="trecho parado" if k == 0 else None)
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
    eixos[3].imshow(np.array(mapa), aspect="auto", interpolation="nearest",
                    cmap=ListedColormap(["#e06666", "#93c47d"]), vmin=0, vmax=1,
                    extent=[ini[0], ini[-1] + dur, len(rotulos) - 0.5, -0.5])
    eixos[3].set_yticks(range(len(rotulos)))
    eixos[3].set_yticklabels(rotulos, fontsize=7)
    for lin in (3.5, 7.5):
        eixos[3].axhline(lin, color="white", linewidth=2)
    eixos[3].set_title(f"Índices de qualidade em janelas de {dur:.0f} s "
                       "(verde: dentro do critério, vermelho: fora)", loc="left", fontsize=10)
    eixos[3].set_xlabel("Tempo (s)")
    eixos[3].set_xlim(t[0], t[-1])                   # a última janela incompleta fica sem cor

    # Quadro com os testes: uma linha por teste, uma coluna por canal
    def fmt(v, casas=2):
        return f"{v:.{casas}f}".replace(".", ",")
    linhas = [
        ("Valores inválidos (NaN)", [str(res[n]["invalidos"]) for n in nomes]),
        ("Amostras saturadas", [str(res[n]["n_saturadas"]) for n in nomes]),
        ("Trechos parados (≥ 20 ms)", [str(len(res[n]["parados"])) for n in nomes]),
        ("Blocos com salto brusco", [str(len(res[n]["blocos_salto"])) for n in nomes]),
        ("Resolução (passo)", [fmt(res[n]["resolucao"], 3) for n in nomes]),
        ("Linha de base: faixa", [fmt(res[n]["faixa_base"]) for n in nomes]),
    ]
    # SQI: mediana das janelas e quantas janelas estão dentro do critério
    for k, (texto, ok) in CRITERIOS_SQI.items():
        linhas.append((f"{k} ({texto})", [
            f"{fmt(np.nanmedian(sqi[n][k]), 2)} | {int(np.sum(ok(sqi[n][k])))}/{len(sqi[n][k])}"
            for n in nomes]))
    alerta = {"Valores inválidos (NaN)", "Amostras saturadas", "Trechos parados (≥ 20 ms)",
              "Blocos com salto brusco"}
    ax_t = fig.add_subplot(grade[:, 1])
    ax_t.axis("off")
    tabela = ax_t.table(cellText=[[nome_t] + vals for nome_t, vals in linhas],
                        colLabels=["Teste"] + nomes, loc="upper center", cellLoc="center",
                        colWidths=[0.40, 0.20, 0.20, 0.20])
    tabela.auto_set_font_size(False)
    tabela.set_fontsize(9)
    tabela.scale(1, 1.8)
    for (lin, col), cel in tabela.get_celld().items():
        if lin == 0:
            cel.set_facecolor("#dddddd")
        elif col == 0:
            cel.set_text_props(ha="left")
        elif linhas[lin - 1][0] in alerta and cel.get_text().get_text() != "0":
            cel.set_facecolor("#f4b6b6")              # destaca o que encontrou problema
        elif "|" in cel.get_text().get_text():
            bons, total = cel.get_text().get_text().split("|")[1].split("/")
            if int(bons) < int(total):
                cel.set_facecolor("#f4b6b6")          # algum SQI fora do critério
    a = qualidade["amostragem"]
    texto = "Amostragem (coluna de tempo):\n" + "\n".join(
        f"   {c} passos de {fmt(p * 1000, 1)} ms" for p, c in zip(a["passos"], a["contagens"]))
    texto += (f"\n   fs pela coluna = {fmt(a['fs_coluna'], 2)} Hz (nominal {fs} Hz)"
              f"\n   duração: {fmt(a['duracao_coluna'], 3)} s pela coluna, "
              f"{fmt(a['duracao_indice'], 3)} s pelo índice")
    ax_t.text(0.0, 0.42, texto, transform=ax_t.transAxes, fontsize=9, va="top", family="monospace")
    ax_t.set_title("Verificações no tempo", fontsize=11)
    plt.tight_layout()
    fig.savefig(arquivo, dpi=150)


def plotar_espectro(canais, fs, qualidade, arquivo, f_rede=(50, 60), corte_base=0.5):
    """Salva o espectro de cada canal com as verificações em frequência.

    Colunas: espectro inteiro (0 a fs/2, log), zoom de 0 a 6 Hz (linear: linha de base
    e harmônicos do batimento) e zoom de 40 a 70 Hz (log: rede elétrica). À direita,
    um quadro com os testes. Marcas: faixa acima de 100 Hz, borda da faixa do
    equipamento, faixa abaixo de 0,5 Hz e frequências da rede.

    Args:
        canais: Dicionário {"X", "Y", "Z"}.
        fs: Frequência de amostragem, em Hz.
        qualidade: Saída de ``verificar_qualidade`` (traz o espectro de cada canal).
        arquivo: Caminho do PNG.
        f_rede: Frequências da rede marcadas.
        corte_base: Limite da faixa de linha de base, em Hz.
    """
    nomes = list(canais)
    res = qualidade["canais"]
    fig = plt.figure(figsize=(21, 10))
    grade = fig.add_gridspec(3, 4, width_ratios=[1.5, 1.1, 1.1, 1.25])
    zooms = [(0, fs / 2, "log"), (0, 6, "linear"), (40, 70, "log")]
    for lin, nome in enumerate(nomes):
        f, amp = res[nome]["espectro"]
        for col, (f_min, f_max, escala) in enumerate(zooms):
            ax = fig.add_subplot(grade[lin, col])
            sel = (f > max(f_min, 0)) & (f <= f_max)      # sem o DC (zerado ao tirar a média)
            ax.plot(f[sel], amp[sel], color=CORES[nome], linewidth=0.5)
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

    def fmt(v, casas):
        return "—" if v is None else f"{v:.{casas}f}".replace(".", ",")
    linhas = [
        ("Rede 50 Hz (dB acima)", [fmt(res[n]["rede_db"][50], 1) for n in nomes]),
        ("Rede 60 Hz (dB acima)", [fmt(res[n]["rede_db"][60], 1) for n in nomes]),
        ("Potência < 0,5 Hz (%)", [fmt(res[n]["potencia_abaixo_base"], 1) for n in nomes]),
        ("Potência > 100 Hz (%)", [fmt(res[n]["potencia_acima_100"], 3) for n in nomes]),
        ("Queda de 10 dB (Hz)", [fmt(res[n]["borda_faixa"], 0) for n in nomes]),
        ("Picos da rede (≥ 15 dB)", [str(len(res[n]["picos_rede"])) for n in nomes]),
        ("Outros picos (≥ 15 dB)", [str(len(res[n]["picos_outros"])) for n in nomes]),
        ("Espaçamento dos outros (Hz)", [fmt(res[n]["espacamento_outros"], 2) for n in nomes]),
    ]
    ax_t = fig.add_subplot(grade[:, 3])
    ax_t.axis("off")
    tabela = ax_t.table(cellText=[[t_] + v for t_, v in linhas], colLabels=["Teste"] + nomes,
                        loc="upper center", cellLoc="center", colWidths=[0.52, 0.16, 0.16, 0.16])
    tabela.auto_set_font_size(False)
    tabela.set_fontsize(9)
    tabela.scale(1, 1.8)
    for (lin, col), cel in tabela.get_celld().items():
        if lin == 0:
            cel.set_facecolor("#dddddd")
        elif col == 0:
            cel.set_text_props(ha="left")
        elif lin <= 2 and float(cel.get_text().get_text().replace(",", ".")) > 3:
            cel.set_facecolor("#f4b6b6")              # pico de rede: mais de 3 dB acima dos vizinhos
        elif linhas[lin - 1][0].startswith("Outros picos") and cel.get_text().get_text() != "0":
            cel.set_facecolor("#f4b6b6")              # pico estreito que não é da rede
    ax_t.text(0.0, 0.52,
              "Rede: pico a ±0,5 Hz da frequência, comparado com o\n"
              "mesmo cálculo 1 a 5 Hz ao lado (dB acima).\n\n"
              "Queda de 10 dB: onde o espectro suavizado cai 10 dB\n"
              "abaixo do nível de 55 a 70 Hz (filtro do aparelho?).\n\n"
              "Picos estreitos: acima de 10 Hz, 15 dB ou mais acima\n"
              "do nível local (mediana de 4 Hz). Rede = até 0,5 Hz\n"
              "de um múltiplo de 50 Hz. Espaçamento regular entre os\n"
              "outros = harmônicos de uma interferência periódica.",
              transform=ax_t.transAxes, fontsize=8.5, va="top")
    ax_t.set_title("Verificações em frequência", fontsize=11)
    fig.suptitle("Espectro de amplitude do sinal carregado")
    plt.tight_layout()
    fig.savefig(arquivo, dpi=150)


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
    """Salva os três canais original e interpolado num intervalo de tempo.

    Args:
        t, canais, fs: Eixo de tempo, canais e frequência do sinal original.
        t_novo, canais_novos, fs_novo: O mesmo para o sinal interpolado.
        t_ini, t_fim: Intervalo mostrado, em segundos.
        arquivo: Caminho do PNG.
        tam_orig, tam_novo: Tamanho dos marcadores das amostras.
    """
    j1 = (t >= t_ini) & (t <= t_fim)
    j4 = (t_novo >= t_ini) & (t_novo <= t_fim)
    fig, axs = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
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
    fig.savefig(arquivo, dpi=150)
