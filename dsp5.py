import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import signal
from scipy.interpolate import CubicSpline
from dsp_utils import resposta_frequencia   # nossa função (exercício 3): ganho |H(f)|

# ---------------- Leitura do arquivo ----------------
pasta = Path(__file__).parent
dados = np.loadtxt(pasta / "ECG_XYZ.txt", skiprows=1)   # pula a linha de cabeçalho

t_arquivo = dados[:, 0]                   # SamplingInterval: tempo (s)
canais = {"X": dados[:, 2],               # ChXGain5000
          "Y": dados[:, 3],               # ChYGain5000
          "Z": dados[:, 4]}               # ChZGain5000
# (a coluna 1, RefChXGain1000Inverted, é um canal de referência e não entra aqui)

fs = round(1 / (t_arquivo[1] - t_arquivo[0]))   # 1000 Hz
t = np.arange(len(t_arquivo)) / fs        # eixo de tempo montado pelo índice (mais preciso)
print(f"{len(t)} amostras | fs = {fs:.0f} Hz | duração = {len(t) / fs:.1f} s ({len(t) / fs / 60:.1f} min)")

# ---------------- (a) Interpolação: 1000 -> 4000 amostras/s ----------------
L = 4                                     # fator de interpolação
fs_novo = fs * L
canais_4k = {}
for nome, x in canais.items():
    m = np.mean(x)                        # tira o nível DC antes (evita imagens do DC)
    canais_4k[nome] = signal.resample_poly(x - m, L, 1, padtype="line") + m
t_4k = np.arange(len(canais_4k["X"])) / fs_novo
print(f"Interpolado: {len(t_4k)} amostras | fs = {fs_novo:.0f} Hz")

# ---------------- Gráfico: 3:00 a 3:10 ----------------
def grafico_janela(t_ini, t_fim, arquivo, tam_orig, tam_novo):
    j1 = (t >= t_ini) & (t <= t_fim)
    j4 = (t_4k >= t_ini) & (t_4k <= t_fim)
    fig, axs = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    for ax, (nome, x) in zip(axs, canais.items()):
        x4 = canais_4k[nome]
        ax.plot(t_4k[j4], x4[j4], ".", markersize=tam_novo, color="tab:orange",
                label=f"interpolado ({fs_novo:.0f} Hz): {j4.sum()} amostras")
        ax.plot(t[j1], x[j1], "o", markersize=tam_orig, markerfacecolor="none", color="tab:blue",
                label=f"original ({fs:.0f} Hz): {j1.sum()} amostras")
        ax.set_title(f"Canal {nome}")
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    axs[-1].set_xlabel("Tempo (s)")
    plt.tight_layout()
    plt.savefig(arquivo, dpi=150)

grafico_janela(180, 190, "ecg_xyz_3m00_3m10.png", tam_orig=2, tam_novo=1)
grafico_janela(180.45, 180.55, "ecg_xyz_zoom.png", tam_orig=5, tam_novo=3)   # zoom de 100 ms

# ---------------- (b) Passo 1: detecção dos batimentos ----------------
def derivada(x):
    # Diferença central: (x[n+1] - x[n-1]) / 2 -> realça as subidas e descidas rápidas (QRS)
    d = np.zeros(len(x))
    d[1:-1] = (x[2:] - x[:-2]) / 2
    return d

derivadas = {nome: derivada(x) for nome, x in canais.items()}

# Sinal de detecção: soma dos quadrados das derivadas dos 3 canais
s_bruto = derivadas["X"] ** 2 + derivadas["Y"] ** 2 + derivadas["Z"] ** 2

# Suaviza com média móvel de 40 ms (junta os picos do QRS num "morro" só)
n_media = int(0.040 * fs)
s_det = np.convolve(s_bruto, np.ones(n_media) / n_media, mode="same")

# Limiar robusto: o maior valor de cada bloco de 2 s é quase sempre um QRS.
# A mediana desses máximos ignora os poucos blocos com artefato (ruído forte).
n_bloco = int(2 * fs)
maximos = [np.max(s_det[i:i + n_bloco]) for i in range(0, len(s_det) - n_bloco, n_bloco)]
limiar = 0.3 * np.median(maximos)        # 30% da altura típica de um QRS
refratario = int(0.250 * fs)             # 250 ms: depois de um batimento, ignora novos picos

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
picos = np.array(picos)

RR = np.diff(picos) / fs                  # intervalos entre batimentos (s)
print(f"\nBatimentos detectados: {len(picos)}")
print(f"Frequência cardíaca média: {60 / np.mean(RR):.1f} bpm | RR de {RR.min() * 1000:.0f} a {RR.max() * 1000:.0f} ms")

# ---------------- Figura: as etapas da detecção ----------------
j = (t >= 180) & (t <= 190)                          # 3:00 a 3:10
pj = picos[(t[picos] >= 180) & (t[picos] <= 190)]    # batimentos dentro dessa janela
jz = (t >= t[pj[0]] - 0.15) & (t <= t[pj[0]] + 0.15) # zoom de 300 ms no primeiro deles
cores = {"X": "tab:blue", "Y": "tab:orange", "Z": "tab:green"}

fig, axs = plt.subplots(4, 2, figsize=(14, 11), sharex="col")
for col, jj in enumerate([j, jz]):
    pp = picos[jj[picos]]                            # batimentos dentro desta coluna
    for nome in canais:
        axs[0, col].plot(t[jj], canais[nome][jj], color=cores[nome], linewidth=0.8, label=nome)
        axs[1, col].plot(t[jj], derivadas[nome][jj], color=cores[nome], linewidth=0.8, label=f"d{nome}")
    axs[2, col].plot(t[jj], s_bruto[jj], color="tab:gray", linewidth=0.8, label="dX² + dY² + dZ²")
    axs[3, col].plot(t[jj], s_det[jj], color="tab:purple", linewidth=1, label=f"média móvel {n_media} ms")
    axs[3, col].axhline(limiar, color="tab:red", linestyle="--", linewidth=0.8, label="limiar")
    axs[3, col].plot(t[pp], s_det[pp], "v", color="tab:red", label="batimento detectado")
    axs[3, col].set_xlabel("Tempo (s)")
    for lin in range(4):
        axs[lin, col].legend(loc="upper right", fontsize=8)
        axs[lin, col].grid(True, alpha=0.3)
axs[0, 0].set_title("3:00 a 3:10")
axs[0, 1].set_title("Zoom de 300 ms em um batimento")
axs[0, 0].set_ylabel("a) canais")
axs[1, 0].set_ylabel("b) derivadas")
axs[2, 0].set_ylabel("c) soma dos quadrados")
axs[3, 0].set_ylabel("d) suavizado")
plt.tight_layout()
plt.savefig("deteccao_etapas.png", dpi=150)


# ---------------- (b) Passo 2: enquadramento ----------------
# Recorta uma janela de tamanho fixo em volta de cada batimento detectado, nos 3 canais.
#
# Decisões de projeto:
# 1) Tamanho da janela: precisa conter o complexo PQRST inteiro.
#    No ECG_XYZ, a onda P começa ~150 a 200 ms antes da marca da detecção,
#    e a onda T tem o pico ~270 ms depois e termina perto de ~420 ms.
#    -> janela de 250 ms antes a 450 ms depois da marca (com folga dos dois lados).
# 2) Não invadir o batimento vizinho: o menor RR do sinal é 731 ms.
#    A janela tem 700 ms no total, menor que isso, então nenhum recorte pega o próximo batimento.
# 3) Sinal recortado: o interpolado a 4000 Hz, porque o alinhamento (próximo passo)
#    vai usar a resolução de 0,25 ms. A marca foi achada a 1000 Hz:
#    no sinal de 4000 Hz, a posição dela é o índice multiplicado por L (= 4).
# 4) Batimentos nas bordas da gravação, cuja janela ficaria incompleta, são descartados.
# 5) Os 3 canais usam exatamente as mesmas posições de recorte, para continuarem
#    sincronizados entre si (necessário para o vetor magnitude no final).

antes = 0.250                             # s antes da marca
depois = 0.450                            # s depois da marca
n_antes = int(antes * fs_novo)            # 1000 amostras a 4000 Hz
n_depois = int(depois * fs_novo)          # 1800 amostras a 4000 Hz
n_janela = n_antes + n_depois             # 2800 amostras por recorte

# Posição de cada marca no sinal de 4000 Hz: o índice achado a 1000 Hz vezes L (= 4)
marcas_4k_todas = picos * L

# Só aceita as marcas cuja janela inteira cabe dentro da gravação.
# "completos" é uma máscara (True/False para cada marca). Equivale a:
#     for m in marcas_4k_todas:
#         if m - n_antes >= 0 and m + n_depois <= len(t_4k):   -> guarda a marca
completos = (marcas_4k_todas - n_antes >= 0) & (marcas_4k_todas + n_depois <= len(t_4k))
marcas_4k = marcas_4k_todas[completos]
n_descartados = len(marcas_4k_todas) - len(marcas_4k)

print(f"\nEnquadramento: janela de -{antes * 1000:.0f} a +{depois * 1000:.0f} ms "
      f"({n_janela} amostras a {fs_novo:.0f} Hz)")
print(f"Batimentos enquadrados: {len(marcas_4k)} | descartados nas bordas: {n_descartados}")

# Matriz de recortes de cada canal: uma linha por batimento, uma coluna por instante.
# A linha com "for m in marcas_4k" dentro dos colchetes recorta a janela de cada marca
# e empilha os recortes (todos com 2800 amostras) numa matriz. Equivale a:
#     matriz = np.zeros((len(marcas_4k), n_janela))
#     for i in range(len(marcas_4k)):
#         matriz[i, :] = x4[marcas_4k[i] - n_antes : marcas_4k[i] + n_depois]
quadros = {}
for nome in canais:
    x4 = canais_4k[nome]
    quadros[nome] = np.array([x4[m - n_antes:m + n_depois] for m in marcas_4k])
# Eixo de tempo DENTRO do recorte, em ms, com o zero na marca da detecção (-250 a +450 ms)
t_quadro = (np.arange(n_janela) - n_antes) / fs_novo * 1000

print(f"Matriz de cada canal: {quadros['X'].shape[0]} batimentos x {quadros['X'].shape[1]} amostras")

# ---------------- Figura: as janelas sobre o sinal (3:00 a 3:10) ----------------
fig, ax = plt.subplots(figsize=(14, 4.5))
for nome in canais:
    ax.plot(t[j], canais[nome][j], color=cores[nome], linewidth=0.8, label=nome)

primeira = True
for m in marcas_4k:
    tm = t_4k[m]                                          # instante da marca (s)
    if 180 <= tm <= 190:                                  # só as marcas dentro de 3:00 a 3:10
        # Só a primeira faixa recebe nome, para a legenda mostrar "janela" uma vez só
        if primeira:
            rotulo = f"janela de {(antes + depois) * 1000:.0f} ms"
            primeira = False
        else:
            rotulo = None
        ax.axvspan(tm - antes, tm + depois, color="gold", alpha=0.3, label=rotulo)   # faixa amarela
        ax.axvline(tm, color="tab:red", linestyle=":", linewidth=1)                   # marca da detecção

ax.set_xlim(180, 190)
ax.set_title("Enquadramento: janela de -250 a +450 ms em volta de cada batimento (3:00 a 3:10)")
ax.set_xlabel("Tempo (s)")
ax.set_ylabel("Amplitude")
ax.legend(loc="upper right", fontsize=8)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("enquadramento_janelas.png", dpi=150)

# ---------------- (b) Passo 3: alinhamento fino ----------------
# Ideia: comparar cada batimento com um batimento-modelo e deslocá-lo até ficar
# o mais parecido possível com ele (máxima correlação, como no exercício 1).
#
# Decisões de projeto:
# 1) Modelo: a MEDIANA dos recortes, coluna a coluna. Diferente da média, ela não é
#    puxada por batimentos muito diferentes (como o de 35,3 s, que satura o canal Y).
# 2) Região comparada: só o QRS (-50 a +70 ms), que é a parte com subidas e descidas
#    rápidas. Um erro de 1 ms quase não muda as ondas P e T, mas muda muito o QRS.
# 3) Um deslocamento só para os 3 canais juntos (os 3 trechos são emendados num vetor),
#    para os canais continuarem sincronizados entre si.
# 4) Deslocamentos testados: de -10 a +10 ms, de 0,25 em 0,25 ms (uma amostra a 4000 Hz).
#    O erro da detecção é de poucos ms, então 10 ms dá folga.
# 5) Medida de semelhança: coeficiente de correlação (Pearson), de -1 a +1.
#    O melhor valor de cada batimento também vai servir para a rejeição (próximo passo).
qrs_ini = int(-0.050 * fs_novo)           # -200 amostras em relação à marca
qrs_fim = int(0.070 * fs_novo)            # +280 amostras
desloc_max = int(0.010 * fs_novo)         # 40 amostras = 10 ms
deslocamentos = np.arange(-desloc_max, desloc_max + 1)   # -40 ... +40 (81 valores)

# Modelo: mediana dos recortes, só na região do QRS, com os 3 canais emendados
modelo = np.concatenate([np.median(quadros[nome], axis=0)[n_antes + qrs_ini:n_antes + qrs_fim]
                         for nome in canais])

def trecho_qrs(m, s):
    # Trecho do QRS dos 3 canais emendados, para a marca m deslocada de s amostras
    return np.concatenate([canais_4k[nome][m + s + qrs_ini:m + s + qrs_fim] for nome in canais])

desloc_melhor = np.zeros(len(marcas_4k), dtype=int)
rho_melhor = np.zeros(len(marcas_4k))
for i, m in enumerate(marcas_4k):
    rhos = [np.corrcoef(trecho_qrs(m, s), modelo)[0, 1] for s in deslocamentos]
    k = np.argmax(rhos)                   # deslocamento com a maior correlação
    desloc_melhor[i] = deslocamentos[k]
    rho_melhor[i] = rhos[k]

# Recorta de novo, agora com as marcas corrigidas
marcas_alinhadas = marcas_4k + desloc_melhor
quadros_alinhados = {}
for nome in canais:
    x4 = canais_4k[nome]
    quadros_alinhados[nome] = np.array([x4[m - n_antes:m + n_depois] for m in marcas_alinhadas])

print(f"\nAlinhamento: deslocamentos de {desloc_melhor.min() / fs_novo * 1000:+.2f} a "
      f"{desloc_melhor.max() / fs_novo * 1000:+.2f} ms | mediana {np.median(desloc_melhor) / fs_novo * 1000:+.2f} ms")
print(f"Correlação com o modelo: mediana {np.median(rho_melhor):.4f} | mínima {rho_melhor.min():.4f}")

# ---------------- Figura: antes x depois do alinhamento (janela completa) ----------------
fig, axs = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
for lin, nome in enumerate(canais):
    # coluna 0: recortes do enquadramento | coluna 1: recortes alinhados
    for col, (q, titulo) in enumerate([(quadros, "enquadrado (sem alinhar)"),
                                       (quadros_alinhados, "alinhado")]):
        ax = axs[lin, col]
        for quadro in q[nome]:                       # uma curva por batimento
            ax.plot(t_quadro, quadro, color=cores[nome], linewidth=0.4, alpha=0.15)
        ax.axvline(0, color="tab:red", linestyle=":", linewidth=1)
        ax.set_title(f"Canal {nome}: {titulo}")
        ax.grid(True, alpha=0.3)
    axs[lin, 0].set_ylabel("Amplitude")
for col in range(2):
    axs[-1, col].set_xlabel("Tempo em relação à marca (ms)")
plt.tight_layout()
plt.savefig("alinhamento_antes_depois.png", dpi=150)

# ---------------- Figura: antes x depois, zoom no QRS (onde o alinhamento faz diferença) ----------------
zq = (t_quadro >= -60) & (t_quadro <= 80)            # máscara: só de -60 a +80 ms
fig, axs = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
for lin, nome in enumerate(canais):
    for col, (q, titulo) in enumerate([(quadros, "enquadrado (sem alinhar)"),
                                       (quadros_alinhados, "alinhado")]):
        ax = axs[lin, col]
        for quadro in q[nome]:
            ax.plot(t_quadro[zq], quadro[zq], color=cores[nome], linewidth=0.4, alpha=0.15)
        ax.set_title(f"Canal {nome}: {titulo} (zoom no QRS)")
        ax.grid(True, alpha=0.3)
    axs[lin, 0].set_ylabel("Amplitude")
for col in range(2):
    axs[-1, col].set_xlabel("Tempo em relação à marca (ms)")
plt.tight_layout()
plt.savefig("alinhamento_zoom_qrs.png", dpi=150)

# ---------------- Figura: o alinhamento passo a passo em UM batimento ----------------
# Escolhe como exemplo o primeiro batimento que precisou de um deslocamento grande
# (do grupo "-4 ms"), e que é parecido com o modelo (correlação > 0,9).
ex = np.where((desloc_melhor <= -12) & (rho_melhor > 0.9))[0][0]
m_ex = marcas_4k[ex]
s_ex = desloc_melhor[ex]
t_qrs = np.arange(qrs_ini, qrs_fim) / fs_novo * 1000          # eixo do trecho do QRS (ms)
n_qrs = qrs_fim - qrs_ini                                     # amostras de cada canal no trecho

# Correlação com o modelo para cada deslocamento testado (a mesma conta do alinhamento)
rhos_ex = [np.corrcoef(trecho_qrs(m_ex, s), modelo)[0, 1] for s in deslocamentos]

antes_ex = trecho_qrs(m_ex, 0)                                # sem deslocar
depois_ex = trecho_qrs(m_ex, s_ex)                            # com o deslocamento escolhido

fig, axs = plt.subplots(3, 1, figsize=(11, 11))
for c, nome in enumerate(canais):
    parte = slice(c * n_qrs, (c + 1) * n_qrs)                  # pedaço do canal no vetor emendado
    axs[0].plot(t_qrs, modelo[parte], "--", color=cores[nome], linewidth=1.5, label=f"modelo {nome}")
    axs[0].plot(t_qrs, antes_ex[parte], color=cores[nome], linewidth=1, label=f"batimento {nome}")
    axs[2].plot(t_qrs, modelo[parte], "--", color=cores[nome], linewidth=1.5, label=f"modelo {nome}")
    axs[2].plot(t_qrs, depois_ex[parte], color=cores[nome], linewidth=1, label=f"batimento {nome}")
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
plt.savefig("alinhamento_exemplo.png", dpi=150)

# ---------------- (b) Passo 4: rejeição ----------------
# Decide quais batimentos entram na promediação. Dois critérios, que olham coisas diferentes:
#
# 1) FORMA do QRS: a correlação com o modelo, calculada no alinhamento (rho_melhor).
#    Um batimento com formato diferente (extrassístole, artefato) tem correlação baixa.
#    Limiar: 0,98, valor usual em ECG de alta resolução. No ECG_XYZ, todos os batimentos
#    ficam acima de 0,987, menos o de 35,3 s (0,08).
# 2) RUÍDO na janela inteira: a diferença entre o batimento alinhado e a mediana dos
#    alinhados, medida como valor RMS (raiz da média dos quadrados), nos 3 canais.
#    Pega batimentos com o formato certo, mas com muito ruído ou com a linha de base
#    deslocada (que a correlação, olhando só o QRS, não vê).
#    Limiar: 2,5 vezes o RMS típico (a mediana dos RMS de todos os batimentos).
limiar_rho = 0.98
fator_rms = 2.5

# Mediana dos batimentos JÁ alinhados (um modelo mais nítido que o do alinhamento)
mediana_alinhada = {nome: np.median(quadros_alinhados[nome], axis=0) for nome in canais}

# RMS da diferença de cada batimento para a mediana, juntando os 3 canais
diferencas = np.concatenate([quadros_alinhados[nome] - mediana_alinhada[nome] for nome in canais], axis=1)
rms_dif = np.sqrt(np.mean(diferencas ** 2, axis=1))      # um valor por batimento
limiar_rms = fator_rms * np.median(rms_dif)

aceitos = (rho_melhor >= limiar_rho) & (rms_dif <= limiar_rms)
n_aceitos = np.sum(aceitos)
n_rejeitados = len(aceitos) - n_aceitos

print(f"\nRejeição: correlação >= {limiar_rho} e RMS da diferença <= {limiar_rms:.3f} "
      f"({fator_rms} x {np.median(rms_dif):.3f})")
print(f"Batimentos aceitos: {n_aceitos} | rejeitados: {n_rejeitados}")
for i in np.where(~aceitos)[0]:
    print(f"   rejeitado: {t_4k[marcas_4k[i]]:6.1f} s | correlação = {rho_melhor[i]:.4f} | "
          f"RMS = {rms_dif[i]:.3f}")

# ---------------- Figura: os critérios de rejeição ----------------
fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
t_bat = t_4k[marcas_4k]                                   # instante de cada batimento (s)
axs[0].plot(t_bat[aceitos], rho_melhor[aceitos], "o", markersize=3, label="aceito")
axs[0].plot(t_bat[~aceitos], rho_melhor[~aceitos], "x", color="tab:red", markersize=9, label="rejeitado")
axs[0].axhline(limiar_rho, color="tab:red", linestyle="--", linewidth=0.8, label=f"limiar = {limiar_rho}")
axs[0].set_title("1) Correlação do QRS com o modelo")
axs[0].set_ylabel("Correlação")
axs[1].plot(t_bat[aceitos], rms_dif[aceitos], "o", markersize=3, label="aceito")
axs[1].plot(t_bat[~aceitos], rms_dif[~aceitos], "x", color="tab:red", markersize=9, label="rejeitado")
axs[1].axhline(limiar_rms, color="tab:red", linestyle="--", linewidth=0.8,
               label=f"limiar = {limiar_rms:.3f}")
axs[1].set_title("2) RMS da diferença para a mediana (janela inteira)")
axs[1].set_ylabel("RMS")
axs[1].set_ylim(0, 3 * limiar_rms)                       # corta o de 35,3 s para ver os outros
axs[0].legend(loc="center right", fontsize=8)
axs[1].legend(loc="upper right", fontsize=8)
for ax in axs:
    ax.set_xlabel("Instante do batimento (s)")
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("rejeicao_criterios.png", dpi=150)

# ---------------- Figura: os batimentos rejeitados x medianas ----------------
mediana_antes = {nome: np.median(quadros[nome], axis=0) for nome in canais}   # antes do alinhamento
rejeitados = np.where(~aceitos)[0]

fig, axs = plt.subplots(3, len(rejeitados), figsize=(7 * len(rejeitados), 10), sharex=True, squeeze=False)
for col, i in enumerate(rejeitados):
    for lin, nome in enumerate(canais):
        ax = axs[lin, col]
        ax.plot(t_quadro, mediana_antes[nome], "--", color="tab:gray", linewidth=1,
                label="mediana antes do alinhamento")
        ax.plot(t_quadro, mediana_alinhada[nome], color="black", linewidth=1.5,
                label="mediana depois do alinhamento")
        ax.plot(t_quadro, quadros_alinhados[nome][i], color="tab:red", linewidth=0.8,
                label="batimento rejeitado")
        ax.set_title(f"Canal {nome}: batimento de {t_4k[marcas_4k[i]]:.1f} s "
                     f"(correlação {rho_melhor[i]:.3f}, RMS {rms_dif[i]:.2f})")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=7)
    axs[-1, col].set_xlabel("Tempo em relação à marca (ms)")
for lin in range(3):
    axs[lin, 0].set_ylabel("Amplitude")
plt.tight_layout()
plt.savefig("rejeitados.png", dpi=150)

# ---------------- (b) Passo 5: promediação ----------------
# A média, instante por instante, dos batimentos aceitos e alinhados, em cada canal.
# O que é igual em todos os batimentos (o PQRST) se mantém; o ruído, que é diferente
# em cada um e não está sincronizado com o batimento, vai se cancelando.
# Para ruído aleatório, o RMS do ruído cai com a raiz do número de batimentos:
# com 290 batimentos, cerca de raiz(290) = 17 vezes menor que num batimento isolado.
#
# Por que a MÉDIA, e não a mediana: com os batimentos ruins já rejeitados, a média é
# a que mais reduz o ruído aleatório (a mediana deixa ~25% mais ruído). A mediana foi
# útil antes, como modelo, justamente por não ser puxada pelos batimentos ruins.
promediado = {}
for nome in canais:
    promediado[nome] = np.mean(quadros_alinhados[nome][aceitos], axis=0)   # média de cada coluna

print(f"\nPromediação: {n_aceitos} batimentos incluídos | {n_rejeitados} rejeitados")
for nome in canais:
    dif = np.max(np.abs(promediado[nome] - mediana_alinhada[nome]))
    print(f"   canal {nome}: maior diferença entre média e mediana = {dif:.3f}")

# VM sem filtro: o mesmo cálculo, direto nos canais promediados
vm_sem_filtro = np.sqrt(promediado["X"] ** 2 + promediado["Y"] ** 2 + promediado["Z"] ** 2)

# ---------------- Figura: onde cai a marca dos batimentos, no batimento promediado ----------------
# Painel 1: os picos de cada canal e do vetor magnitude, em relação à marca (0 ms).
# Painel 2: o sinal de detecção (energia das derivadas) calculado no próprio batimento
#           promediado, para mostrar que a marca fica no topo do "morro" suavizado,
#           e não no pico de algum canal nem no ponto de maior derivada.
zq = (t_quadro >= -60) & (t_quadro <= 80)

# Sinal de detecção no promediado (mesmas etapas do passo 1, agora a 4000 Hz)
der_prom = {nome: derivada(promediado[nome]) * L for nome in canais}   # x L: mesma escala de 1000 Hz
s_bruto_prom = der_prom["X"] ** 2 + der_prom["Y"] ** 2 + der_prom["Z"] ** 2
n_media_4k = int(0.040 * fs_novo)                                      # 40 ms = 160 amostras
s_det_prom = np.convolve(s_bruto_prom, np.ones(n_media_4k) / n_media_4k, mode="same")

fig, axs = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
curvas = [(nome, promediado[nome], cores[nome]) for nome in canais] + [("VM", vm_sem_filtro, "black")]
for nome, sinal_c, cor in curvas:
    k = np.argmax(sinal_c[zq])                                         # pico dentro do zoom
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
axs[1].plot(t_quadro[zq], s_bruto_prom[zq], color="tab:gray", linewidth=0.8, label="dX² + dY² + dZ²")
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
plt.savefig("marca_x_picos.png", dpi=150)

# ---------------- Figura: sinal promediado ----------------
exemplo = np.where(aceitos)[0][0]         # um batimento aceito qualquer, para comparação
fig, axs = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
for ax, nome in zip(axs, canais):
    ax.plot(t_quadro, quadros_alinhados[nome][exemplo], color=cores[nome], linewidth=0.6, alpha=0.5,
            label="um batimento isolado")
    ax.plot(t_quadro, mediana_alinhada[nome], "--", color="tab:gray", linewidth=1, label="mediana")
    ax.plot(t_quadro, promediado[nome], color="black", linewidth=1.2,
            label=f"promediado ({n_aceitos} batimentos)")
    ax.set_title(f"Canal {nome}")
    ax.set_ylabel("Amplitude")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
axs[-1].set_xlabel("Tempo em relação à marca (ms)")
plt.tight_layout()
plt.savefig("promediado.png", dpi=150)

# ---------------- (b) Passo 6: estimativa do ruído residual ----------------
# Quanto ruído sobrou no sinal promediado? Três formas de estimar, que devem concordar:
#
# 1) TEORIA: ruído de um batimento isolado dividido por raiz(N).
#    O ruído de um batimento é o desvio padrão da diferença batimento - média (todos os
#    instantes, todos os batimentos aceitos).
# 2) MÉDIA COM SINAIS ALTERNADOS (+ - + - ...): soma os batimentos trocando o sinal de
#    um a cada dois. O PQRST, igual em todos, se cancela; o ruído, aleatório, não.
#    Sobra só ruído, do mesmo tamanho do que ficou na média normal. Vale para a janela inteira.
# 3) SEGMENTO ISOELÉTRICO: no promediado, um trecho onde o coração está "em repouso"
#    (antes da onda P, de -250 a -170 ms). O que varia ali é ruído.
#    Tira-se uma reta (tendência lenta) antes de medir o desvio padrão.
seg_iso = (t_quadro >= -250) & (t_quadro <= -170)
N_ac = n_aceitos
sinais_alternados = np.where(np.arange(N_ac) % 2 == 0, 1.0, -1.0)   # +1, -1, +1, -1, ...

ruido = {}
print(f"\nRuído residual (N = {N_ac} batimentos):")
print("canal | 1 batimento | teoria (/raiz N) | média +/- | segmento isoelétrico")
for nome in canais:
    aceitos_nome = quadros_alinhados[nome][aceitos]                  # (N x 2800)
    ruido_1 = np.std(aceitos_nome - promediado[nome])                 # ruído de um batimento
    ruido_teoria = ruido_1 / np.sqrt(N_ac)

    media_alternada = np.mean(aceitos_nome * sinais_alternados[:, None], axis=0)
    ruido_alternado = np.std(media_alternada)

    trecho = promediado[nome][seg_iso]
    reta = np.polyval(np.polyfit(t_quadro[seg_iso], trecho, 1), t_quadro[seg_iso])
    ruido_iso = np.std(trecho - reta)

    ruido[nome] = {"alternada": media_alternada, "valor": ruido_alternado}
    print(f"  {nome}   |   {ruido_1:.4f}    |      {ruido_teoria:.5f}     |  {ruido_alternado:.5f} |"
          f"      {ruido_iso:.5f}")

# ---------------- Figura: o ruído que sobrou ----------------
fig, axs = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
for ax, nome in zip(axs, canais):
    ax.plot(t_quadro, promediado[nome] - np.mean(promediado[nome][seg_iso]), color="black",
            linewidth=1, label="promediado (média normal)")
    ax.plot(t_quadro, ruido[nome]["alternada"], color=cores[nome], linewidth=0.8,
            label=f"média com sinais alternados: só ruído (RMS = {ruido[nome]['valor']:.4f})")
    ax.axvspan(-250, -170, color="gold", alpha=0.3, label="segmento isoelétrico")
    ax.set_ylim(-0.3, 0.3)                       # zoom vertical para enxergar o ruído
    ax.set_title(f"Canal {nome} (eixo vertical ampliado: o PQRST passa do limite)")
    ax.set_ylabel("Amplitude")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
axs[-1].set_xlabel("Tempo em relação à marca (ms)")
plt.tight_layout()
plt.savefig("ruido_residual.png", dpi=150)


# ---------------- (b) Passo 7: filtros passa-altas e vetor magnitude ----------------
# Vetor magnitude: VM(t) = raiz(X(t)² + Y(t)² + Z(t)²), instante por instante.
# Junta os 3 canais num sinal só, que não depende da direção da atividade elétrica.
#
# Antes, cada canal promediado passa por um filtro passa-altas, que remove a parte
# lenta do sinal (a maior parte do QRS normal, as ondas P e T e a linha de base) e
# deixa só as componentes rápidas. É nelas que aparecem os "potenciais tardios":
# sinais pequenos e rápidos no fim do QRS, que o QRS normal esconderia.
# Quanto maior a frequência de corte, mais do QRS normal é removido.
#
# Decisões de projeto:
# 1) Filtro Butterworth de 4ª ordem (IIR), o usado em ECG de alta resolução.
#    O projeto (os coeficientes b e a) vem do scipy.signal.butter.
# 2) Aplicado nos dois sentidos (filtfilt): para frente e depois de trás para frente.
#    O atraso de fase da ida é desfeito pela volta, então o filtro não desloca nem
#    deforma o fim do QRS (o IIR sozinho tem fase não linear, como no Butterworth do
#    exercício 3). Efeito colateral: a atenuação fica dobrada (o filtro age duas vezes).
# 3) Os 3 canais passam pelo mesmo filtro, e o ruído residual é medido de novo
#    depois do filtro (na média com sinais alternados filtrada).
cortes = [25, 40, 80]                     # frequências de corte do passa-altas (Hz)
ordem = 4

filtrados = {}                            # filtrados[fc][nome] = canal promediado filtrado
vm = {}                                   # vm[fc] = vetor magnitude
ruido_vm = {}                             # ruído residual no vetor magnitude, depois do filtro
for fc in cortes:
    b_pa, a_pa = signal.butter(ordem, fc, btype="highpass", fs=fs_novo)
    filtrados[fc] = {nome: signal.filtfilt(b_pa, a_pa, promediado[nome]) for nome in canais}
    vm[fc] = np.sqrt(filtrados[fc]["X"] ** 2 + filtrados[fc]["Y"] ** 2 + filtrados[fc]["Z"] ** 2)

    # Ruído: o mesmo filtro aplicado na média com sinais alternados (que só tem ruído)
    ruido_f = {nome: signal.filtfilt(b_pa, a_pa, ruido[nome]["alternada"]) for nome in canais}
    ruido_vm[fc] = np.sqrt(np.mean(ruido_f["X"] ** 2 + ruido_f["Y"] ** 2 + ruido_f["Z"] ** 2))

print("\nVetor magnitude (filtro passa-altas Butterworth de 4ª ordem, nos dois sentidos):")
for fc in cortes:
    print(f"   {fc:2d} Hz: pico do VM = {vm[fc].max():.3f} | ruído residual no VM = {ruido_vm[fc]:.5f}")

# ---------------- Figura: vetor magnitude sem filtro e com os 3 cortes ----------------
fig, axs = plt.subplots(len(cortes) + 1, 1, figsize=(11, 12), sharex=True)
axs[0].plot(t_quadro, vm_sem_filtro, color="black", linewidth=1)
axs[0].set_title("Vetor magnitude SEM filtro")
axs[0].set_ylabel("VM")
axs[0].grid(True, alpha=0.3)
for ax, fc in zip(axs[1:], cortes):
    ax.plot(t_quadro, vm[fc], color="black", linewidth=1)
    ax.axhline(ruido_vm[fc], color="tab:red", linestyle="--", linewidth=0.8,
               label=f"ruído residual = {ruido_vm[fc]:.4f}")
    ax.set_title(f"Vetor magnitude com passa-altas de {fc} Hz")
    ax.set_ylabel("VM")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
axs[-1].set_xlabel("Tempo em relação à marca (ms)")
plt.tight_layout()
plt.savefig("vetor_magnitude.png", dpi=150)

# ---------------- (c) Intervalos RR ----------------
# Instante de cada batimento: parte da detecção (resolução de 1 ms) e, onde existe,
# usa a posição corrigida pelo alinhamento (resolução de 0,25 ms).
#
# Decisões de projeto:
# 1) Entram TODOS os batimentos detectados, inclusive a extrassístole de 35,3 s:
#    ela foi rejeitada da promediação por causa da FORMA, mas é um batimento real,
#    e o intervalo RR dela (adiantado, seguido de pausa) faz parte do ritmo.
# 2) A posição corrigida só é usada nos batimentos aceitos na promediação. Na
#    extrassístole o alinhamento não faz sentido (ela não se parece com o modelo),
#    e no batimento da borda (não enquadrado) não há correção: nesses fica a marca
#    da detecção.
# 3) A marca do alinhamento não é exatamente o pico do R, mas é o MESMO ponto do
#    batimento em todos eles. Para o RR isso basta: a diferença entre dois batimentos
#    não depende de qual ponto do batimento foi usado, desde que seja sempre o mesmo.
t_bat_todos = picos / fs                              # instantes da detecção (s), 293 batimentos

# Troca pelos instantes corrigidos, nos batimentos aceitos
marcas_det_4k = picos * L                             # mesma escala das marcas do alinhamento
for i in np.where(aceitos)[0]:
    k = np.where(marcas_det_4k == marcas_4k[i])[0][0] # qual dos 293 é o batimento i
    t_bat_todos[k] = marcas_alinhadas[i] / fs_novo

RR_ms = np.diff(t_bat_todos) * 1000                   # intervalos RR consecutivos (ms)
t_RR = t_bat_todos[1:]                                # cada RR é marcado no instante do 2º batimento

# Batimentos ectópicos (extrassístoles): os rejeitados pela FORMA (correlação baixa).
# Os rejeitados só por ruído (RMS) são batimentos normais e não entram aqui.
ectopicos = np.zeros(len(t_bat_todos), dtype=bool)
for i in np.where(rho_melhor < limiar_rho)[0]:
    k = np.where(marcas_det_4k == marcas_4k[i])[0][0] # qual dos 293 é o batimento i
    ectopicos[k] = True

# Um RR envolve um ectópico se o batimento em que ele começa OU o em que termina for ectópico.
# O RR número j vai do batimento j ao j+1.
envolve_ext = ectopicos[:-1] | ectopicos[1:]
print(f"Batimentos ectópicos: {np.sum(ectopicos)} "
      f"(em {', '.join(f'{x:.1f} s' for x in t_bat_todos[ectopicos])})")

print(f"\nIntervalos RR: {len(RR_ms)} intervalos de {len(t_bat_todos)} batimentos")
print(f"   média = {np.mean(RR_ms):.1f} ms | desvio padrão = {np.std(RR_ms):.1f} ms | "
      f"mín = {RR_ms.min():.1f} ms | máx = {RR_ms.max():.1f} ms")
normais = RR_ms[~envolve_ext]
print(f"   sem os 2 intervalos da extrassístole: média = {np.mean(normais):.1f} ms | "
      f"desvio padrão = {np.std(normais):.1f} ms | mín = {normais.min():.1f} | máx = {normais.max():.1f} ms")

# ---------------- Figura: RR x tempo ----------------
fig, ax = plt.subplots(figsize=(13, 4.5))
ax.plot(t_RR, RR_ms, "o-", markersize=2.5, linewidth=0.7, label="intervalo RR")
ax.plot(t_RR[envolve_ext], RR_ms[envolve_ext], "o", color="tab:red", markersize=7,
        label="intervalos com batimento ectópico")
ax.set_title(f"Intervalos RR ao longo do registro ({len(RR_ms)} intervalos)")
ax.set_xlabel("Tempo (s)")
ax.set_ylabel("RR (ms)")
ax.legend(loc="upper right", fontsize=8)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("RR_tempo.png", dpi=150)

# ---------------- (d) Passo 1: início do QRS no batimento promediado ----------------
# Começamos pelo batimento promediado (quase sem ruído) para montar o algoritmo;
# depois o mesmo algoritmo vai ser aplicado em cada batimento.
#
# Ideia: partindo da marca (0 ms, no meio do QRS), andar PARA TRÁS enquanto o sinal
# ainda estiver mudando depressa. O primeiro ponto em que a mudança fica pequena é o
# início do QRS.
#
# Decisões de projeto:
# 1) "Mudança" = energia das derivadas dos 3 canais (dX² + dY² + dZ²), a mesma ideia
#    da detecção. O início do QRS é um só para os 3 canais: é o primeiro instante em
#    que QUALQUER direção começa a se ativar (cada canal pode começar um pouco depois).
# 2) Suavização curta, de 5 ms (e não 40 ms como na detecção): aqui queremos achar
#    uma borda com precisão, e uma média longa "borraria" essa borda.
# 3) Limiar: 1% do máximo da energia. No segmento PR (antes do QRS) a energia
#    chega no máximo a ~0,1% do máximo, então 1% fica 10 vezes acima do nível de
#    "repouso". Com 2% ou 5%, o início caía em -23 ou -19 ms, pulando a parte
#    inicial e lenta do QRS (o Z começa a subir em ~-37 ms).
def energia_derivadas(batimento, n_suave):
    # batimento = {"X": ..., "Y": ..., "Z": ...}; devolve dX² + dY² + dZ² suavizado
    e = sum((derivada(batimento[nome]) * L) ** 2 for nome in canais)
    return np.convolve(e, np.ones(n_suave) / n_suave, mode="same")

def inicio_qrs(batimento, fracao=0.01):
    e = energia_derivadas(batimento, int(0.005 * fs_novo))
    limiar_e = fracao * np.max(e)
    k = n_antes                           # começa na marca (0 ms)
    while k > 0 and e[k] > limiar_e:      # anda para trás enquanto a energia está alta
        k = k - 1
    return k, e, limiar_e

k_ini, e_prom, limiar_ini = inicio_qrs(promediado)
print(f"\nInício do QRS no promediado: {t_quadro[k_ini]:.2f} ms em relação à marca")

# ---------------- Figura: início do QRS ----------------
zi = (t_quadro >= -80) & (t_quadro <= 30)
fig, axs = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
for nome in canais:
    axs[0].plot(t_quadro[zi], promediado[nome][zi], color=cores[nome], linewidth=1, label=nome)
axs[0].set_title("Batimento promediado: início do QRS")
axs[0].set_ylabel("Amplitude")
axs[1].plot(t_quadro[zi], e_prom[zi], color="tab:purple", linewidth=1.2,
            label="energia das derivadas (suavizada 5 ms)")
axs[1].axhline(limiar_ini, color="tab:red", linestyle="--", linewidth=0.8, label="limiar (1% do máximo)")
axs[1].set_yscale("log")                  # escala log: para ver o nível baixo do segmento PR
axs[1].set_title("Energia das derivadas (escala logarítmica)")
axs[1].set_xlabel("Tempo em relação à marca (ms)")
for ax in axs:
    ax.axvline(t_quadro[k_ini], color="black", linestyle=":", linewidth=1.2,
               label=f"início do QRS ({t_quadro[k_ini]:.1f} ms)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("qt_inicio_qrs.png", dpi=150)

# ---------------- (d) Passo 2: fim da onda T pelo método da tangente ----------------
# Decisão: o início do QRS é o do promediado (-36,5 ms em relação à marca) para todos
# os batimentos, porque eles estão alinhados ao modelo. O que é detectado batimento a
# batimento é o fim da onda T.
#
# Método da tangente, em cada canal:
#  a) Linha de base: o nível médio do segmento PR (antes do QRS). O sinal NÃO é alterado;
#     o nível só serve de referência horizontal para a tangente.
#  b) Pico da onda T: o ponto mais afastado da linha de base, depois do QRS.
#     (Usa a distância em módulo, para funcionar com T positiva ou negativa.)
#  c) Ponto de descida mais rápida: depois do pico, onde a derivada é mais forte
#     no sentido de volta à linha de base.
#  d) Tangente: a reta que passa por esse ponto com essa inclinação.
#     O fim da T é onde a tangente cruza a linha de base.
#
# Decisões de projeto:
# 1) Segmento PR: de 40 a 10 ms antes do início do QRS (-76,5 a -46,5 ms em relação
#    à marca), onde a energia das derivadas está no nível de repouso.
# 2) Antes de derivar, o canal é suavizado com média móvel de 20 ms: a onda T é lenta
#    (dura ~200 ms), então isso não a deforma, mas tira o ruído que a derivada amplificaria.
# 3) Procura do pico da T: de +100 ms (depois do QRS) até o fim da janela (+450 ms).
t_ini_qrs = t_quadro[k_ini]                                # -36,5 ms
seg_pr = (t_quadro >= t_ini_qrs - 40) & (t_quadro <= t_ini_qrs - 10)
n_suave_t = int(0.020 * fs_novo)                           # 20 ms = 80 amostras
busca_t = t_quadro >= 100

def fim_onda_t(x):
    # x = um canal de um batimento; devolve o fim da T (ms) e os pontos usados
    base = np.mean(x[seg_pr])                              # a) linha de base
    xs = np.convolve(x, np.ones(n_suave_t) / n_suave_t, mode="same")   # suavizado
    dx = derivada(xs) * fs_novo / 1000                     # derivada em amplitude por ms

    idx_busca = np.where(busca_t)[0]
    k_pico = idx_busca[np.argmax(np.abs(xs[idx_busca] - base))]        # b) pico da T
    polaridade = np.sign(xs[k_pico] - base)                # +1: T positiva, -1: T negativa

    depois = np.arange(k_pico, len(x) - n_suave_t)         # do pico até perto do fim da janela
    k_tan = depois[np.argmin(polaridade * dx[depois])]     # c) descida mais rápida
    inclinacao = dx[k_tan]

    t_fim = t_quadro[k_tan] + (base - xs[k_tan]) / inclinacao          # d) tangente cruza a base
    return t_fim, base, k_pico, k_tan, inclinacao, xs

print("\nFim da onda T no promediado (método da tangente):")
fim_t_prom = {}
pontos_t = {}
for nome in canais:
    t_fim, base, k_pico, k_tan, incl, xs = fim_onda_t(promediado[nome])
    fim_t_prom[nome] = t_fim
    pontos_t[nome] = (base, k_pico, k_tan, incl, xs)
    print(f"   canal {nome}: pico da T em {t_quadro[k_pico]:.1f} ms | fim da T em {t_fim:.1f} ms | "
          f"QT = {t_fim - t_ini_qrs:.1f} ms")
qt_prom = max(fim_t_prom.values()) - t_ini_qrs
print(f"   QT global (maior dos 3 canais) = {qt_prom:.1f} ms")

# ---------------- Figura: método da tangente no promediado ----------------
fig, axs = plt.subplots(3, 1, figsize=(11, 11), sharex=True)
for ax, nome in zip(axs, canais):
    base, k_pico, k_tan, incl, xs = pontos_t[nome]
    ax.plot(t_quadro, promediado[nome], color=cores[nome], linewidth=1, label=f"canal {nome}")
    ax.axhline(base, color="gray", linestyle="--", linewidth=0.8, label="linha de base (segmento PR)")
    ax.axvspan(t_quadro[seg_pr][0], t_quadro[seg_pr][-1], color="gold", alpha=0.3, label="segmento PR")
    ax.plot(t_quadro[k_pico], xs[k_pico], "o", color="black", markersize=6, label="pico da T")
    ax.plot(t_quadro[k_tan], xs[k_tan], "s", color="tab:red", markersize=6, label="descida mais rápida")
    t_reta = np.linspace(t_quadro[k_tan] - 40, fim_t_prom[nome] + 20, 50)
    ax.plot(t_reta, xs[k_tan] + incl * (t_reta - t_quadro[k_tan]), color="tab:red", linewidth=1,
            label="tangente")
    ax.axvline(t_ini_qrs, color="black", linestyle=":", linewidth=1, label=f"início do QRS ({t_ini_qrs:.1f} ms)")
    ax.axvline(fim_t_prom[nome], color="tab:red", linestyle=":", linewidth=1.2,
               label=f"fim da T ({fim_t_prom[nome]:.1f} ms)")
    ax.set_ylim(np.min(promediado[nome]) - 0.5, np.max(promediado[nome]) + 0.5)
    ax.set_title(f"Canal {nome}: QT = {fim_t_prom[nome] - t_ini_qrs:.1f} ms")
    ax.set_ylabel("Amplitude")
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)
axs[-1].set_xlabel("Tempo em relação à marca (ms)")
plt.tight_layout()
plt.savefig("qt_tangente_promediado.png", dpi=150)

# ---------------- (d) Passo 3: QRS, QT e QTc do batimento promediado ----------------
# Fim do QRS (ponto J): mesma ideia do início, andando PARA A FRENTE a partir da marca,
# até a energia das derivadas cair abaixo de 1% do máximo.
# (Testado: entre 0,5% e 2% o fim fica entre +50,5 e +55,3 ms; no segmento ST a energia
#  fica abaixo de 0,1% do máximo, então 1% separa bem o fim do QRS do ST.)
def fim_qrs(batimento, fracao=0.01):
    e = energia_derivadas(batimento, int(0.005 * fs_novo))
    limiar_e = fracao * np.max(e)
    k = n_antes                           # começa na marca (0 ms)
    while k < len(e) - 1 and e[k] > limiar_e:   # anda para a frente enquanto a energia está alta
        k = k + 1
    return k

k_fim_qrs = fim_qrs(promediado)
t_fim_qrs = t_quadro[k_fim_qrs]
qrs_prom = t_fim_qrs - t_ini_qrs

# RR usado na correção: a média dos intervalos RR normais (sem os que envolvem ectópicos),
# que representa o ritmo dos batimentos que entraram na promediação
RR_medio = np.mean(RR_ms[~envolve_ext])   # ms
RR_s = RR_medio / 1000                    # s
FC = 60 / RR_s                            # bpm

# Fórmulas de correção do QT (QT em ms, RR em s)
def qtc_todas(qt, rr_s):
    return {"Bazett":     qt / np.sqrt(rr_s),
            "Fridericia": qt / rr_s ** (1 / 3),
            "Framingham": qt + 154 * (1 - rr_s),
            "Hodges":     qt + 1.75 * (60 / rr_s - 60)}

print(f"\nBatimento promediado ({n_aceitos} batimentos):")
print(f"   início do QRS = {t_ini_qrs:.2f} ms | fim do QRS = {t_fim_qrs:.2f} ms | "
      f"duração do QRS = {qrs_prom:.1f} ms")
print(f"   RR médio = {RR_medio:.1f} ms ({FC:.1f} bpm)")
print("   QT e QTc (ms):")
print("   canal  |   QT   | Bazett | Fridericia | Framingham | Hodges")
for nome in list(canais) + ["global"]:
    qt = (fim_t_prom[nome] - t_ini_qrs) if nome != "global" else qt_prom
    c = qtc_todas(qt, RR_s)
    print(f"   {nome:6s} | {qt:6.1f} | {c['Bazett']:6.1f} | {c['Fridericia']:10.1f} | "
          f"{c['Framingham']:10.1f} | {c['Hodges']:6.1f}")

# ---------------- Figura: resumo do promediado ----------------
fig, ax = plt.subplots(figsize=(12, 5))
for nome in canais:
    ax.plot(t_quadro, promediado[nome], color=cores[nome], linewidth=1, label=f"canal {nome}")
    ax.axvline(fim_t_prom[nome], color=cores[nome], linestyle=":", linewidth=1.2)
ax.axvspan(t_ini_qrs, t_fim_qrs, color="gold", alpha=0.3, label=f"QRS ({qrs_prom:.1f} ms)")
ax.annotate("", xy=(t_ini_qrs + qt_prom, -7.2), xytext=(t_ini_qrs, -7.2),
            arrowprops=dict(arrowstyle="<->", color="black"))
ax.text(t_ini_qrs + qt_prom / 2, -6.9, f"QT = {qt_prom:.1f} ms  |  QTc (Bazett) = "
        f"{qtc_todas(qt_prom, RR_s)['Bazett']:.1f} ms", ha="center", fontsize=9)
ax.set_ylim(-7.8, 8.5)
ax.set_title("Batimento promediado: duração do QRS e intervalo QT (linhas pontilhadas: fim da T em cada canal)")
ax.set_xlabel("Tempo em relação à marca (ms)")
ax.set_ylabel("Amplitude")
ax.legend(loc="upper left", fontsize=8)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("qt_promediado_resumo.png", dpi=150)

# ---------------- (d) Passo 4: QT e QTc de cada batimento ----------------
# Para cada batimento aceito (fora a extrassístole e o batimento ruidoso):
#  - início do QRS: o do promediado (-36,5 ms), porque os batimentos estão alinhados;
#  - fim da T: método da tangente, em cada canal, no batimento alinhado;
#  - QT global: o maior dos 3 canais;
#  - QTc: com o RR ANTERIOR ao batimento (o ciclo que "preparou" aquela repolarização).
# Batimentos cujo RR anterior envolve um ectópico ficam sem QTc.
idx_aceitos = np.where(aceitos)[0]
qt_bat = {nome: np.zeros(len(idx_aceitos)) for nome in canais}
t_qt = np.zeros(len(idx_aceitos))                      # instante de cada batimento (s)
rr_ant = np.full(len(idx_aceitos), np.nan)             # RR anterior (ms); nan = não disponível

for j, i in enumerate(idx_aceitos):
    for nome in canais:
        t_fim = fim_onda_t(quadros_alinhados[nome][i])[0]
        qt_bat[nome][j] = t_fim - t_ini_qrs
    k = np.where(marcas_det_4k == marcas_4k[i])[0][0]  # posição entre os 293 batimentos
    t_qt[j] = t_bat_todos[k]
    if k > 0 and not envolve_ext[k - 1]:               # RR que termina neste batimento
        rr_ant[j] = RR_ms[k - 1]

qt_global = np.maximum(np.maximum(qt_bat["X"], qt_bat["Y"]), qt_bat["Z"])
ok = ~np.isnan(rr_ant)
qtc_bat = qtc_todas(qt_global[ok], rr_ant[ok] / 1000)  # dicionário: uma série por fórmula

print(f"\nQT de cada batimento ({len(idx_aceitos)} batimentos; {np.sum(ok)} com RR anterior válido):")
for nome in canais:
    print(f"   canal {nome}: QT = {np.mean(qt_bat[nome]):.1f} ± {np.std(qt_bat[nome]):.1f} ms "
          f"(de {qt_bat[nome].min():.1f} a {qt_bat[nome].max():.1f})")
print(f"   global : QT = {np.mean(qt_global):.1f} ± {np.std(qt_global):.1f} ms")

# Comparação das correções: uma boa correção deixa o QTc SEM relação com o RR.
# Mede-se pela inclinação da reta QTc x RR (ideal: zero).
print("\n   correção   |  QTc médio ± desvio  | inclinação QTc x RR (ms por 100 ms de RR)")
incl_qt = np.polyfit(rr_ant[ok], qt_global[ok], 1)[0]
print(f"   (sem)      | {np.mean(qt_global[ok]):6.1f} ± {np.std(qt_global[ok]):4.1f} ms     | {incl_qt * 100:+.2f}")
for nome_f, serie in qtc_bat.items():
    incl = np.polyfit(rr_ant[ok], serie, 1)[0]
    print(f"   {nome_f:10s} | {np.mean(serie):6.1f} ± {np.std(serie):4.1f} ms     | {incl * 100:+.2f}")

# ---------------- Figura: QT de cada batimento ao longo do tempo ----------------
fig, axs = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
for nome in canais:
    axs[0].plot(t_qt, qt_bat[nome], ".", color=cores[nome], markersize=3, label=f"QT canal {nome}")
axs[0].plot(t_qt, qt_global, "-", color="black", linewidth=0.7, label="QT global (maior dos 3)")
axs[0].set_title("Intervalo QT de cada batimento")
axs[0].set_ylabel("QT (ms)")
axs[0].legend(loc="lower right", fontsize=8, ncol=4)
axs[1].plot(t_qt[ok], rr_ant[ok], ".-", color="tab:gray", markersize=3, linewidth=0.6)
axs[1].set_title("RR anterior a cada batimento")
axs[1].set_ylabel("RR (ms)")
axs[1].set_xlabel("Tempo (s)")
for ax in axs:
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("qt_batimentos_tempo.png", dpi=150)

# ---------------- Figura: QT e QTc x RR (quanto cada correção depende do RR) ----------------
fig, axs = plt.subplots(1, 5, figsize=(18, 4), sharey=True)
series = [("QT sem correção", qt_global[ok])] + [(f"QTc {n}", s) for n, s in qtc_bat.items()]
rr_reta = np.linspace(rr_ant[ok].min(), rr_ant[ok].max(), 10)
for ax, (titulo, serie) in zip(axs, series):
    coef = np.polyfit(rr_ant[ok], serie, 1)                  # reta: serie = a·RR + b
    ax.plot(rr_ant[ok], serie, ".", markersize=3, alpha=0.6)
    ax.plot(rr_reta, np.polyval(coef, rr_reta), color="tab:red", linewidth=1.2,
            label=f"{coef[0] * 100:+.1f} ms / 100 ms de RR")
    ax.set_title(titulo)
    ax.set_xlabel("RR anterior (ms)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
axs[0].set_ylabel("ms")
plt.tight_layout()
plt.savefig("qtc_x_rr.png", dpi=150)


# ===================== (e) Passo 1: filtro MA de 3 termos no RR =====================
# Decisões de projeto:
#  - Sinal RR "original" = os 292 intervalos, INCLUINDO os dois da extrassístole
#    (é o sinal original; o efeito do ectópico faz parte da análise).
#  - Filtro: média móvel causal de 3 termos  y[n] = (x[n] + x[n-1] + x[n-2]) / 3.
#    Aqui a "amostragem" é 1 amostra por batimento, então frequência = ciclos/batimento.
#  - Atraso: FIR simétrico de N coeficientes atrasa (N-1)/2 amostras -> 1 batimento.
#    y[n] representa o batimento n-1. Corrigimos colocando y[n] no instante t_RR[n-1].
#  - Transitório: y[0] e y[1] não têm 3 valores reais -> descartados (mode="valid").
from dsp_utils import resposta_frequencia   # nossa função (exercício 3): ganho |H(f)|

h_ma = np.ones(3) / 3

# np.convolve(..., mode="valid") devolve só as saídas com os 3 termos completos:
#   rr_filt[m] = (RR[m] + RR[m+1] + RR[m+2]) / 3        m = 0 .. 289
# equivale ao laço:
#   for n in range(2, len(RR_ms)):
#       y[n] = (RR_ms[n] + RR_ms[n-1] + RR_ms[n-2]) / 3
# A saída rr_filt[m] é a saída causal y[n] com n = m+2 (sai no instante t_RR[m+2]).
rr_filt = np.convolve(RR_ms, h_ma, mode="valid")
t_filt_sem_corr = t_RR[2:]          # instante em que a saída SAI do filtro (com atraso)
t_filt = t_RR[1:-1]                 # atraso corrigido: n-1 = m+1 -> batimento do meio
# Com a correção, cada valor filtrado é a média do batimento com seus 2 vizinhos,
# ou seja, o mesmo que a média CENTRADA (x[n-1] + x[n] + x[n+1]) / 3.

# Resposta em frequência da MA-3 (fs = 1 amostra/batimento -> f em ciclos/batimento)
f_rr = np.linspace(0, 0.5, 201)
ganho_ma = resposta_frequencia(h_ma, 1, f_rr)
# teoria: |H(f)| = |1 + 2·cos(2πf)| / 3  -> 1 em f=0, 1/3 em f=1/4, 0 em f=1/3

print(f"\nFiltro MA-3: {len(RR_ms)} RR originais -> {len(rr_filt)} filtrados "
      f"(2 transitórios descartados), atraso = 1 batimento")

# ---------------- Figura: RR original e filtrado ----------------
fig, axs = plt.subplots(3, 1, figsize=(13, 10), gridspec_kw={"height_ratios": [2, 2, 1.4]})
axs[0].plot(t_RR, RR_ms, ".-", color="tab:gray", markersize=3, linewidth=0.6, label="RR original")
axs[0].plot(t_filt, rr_filt, "-", color="tab:blue", linewidth=1.3, label="RR filtrado (MA-3, atraso corrigido)")
for minuto in range(1, 5):
    axs[0].axvline(60 * minuto, color="black", linestyle="--", linewidth=0.8)
axs[0].set_title("Intervalos RR: original e filtrado (linhas tracejadas = limites de cada minuto)")
axs[0].set_xlabel("Tempo (s)")
axs[0].set_ylabel("RR (ms)")
axs[0].legend(loc="lower right", fontsize=8)

zoom = (t_RR >= 28) & (t_RR <= 50)
zf = (t_filt >= 28) & (t_filt <= 50)
zs = (t_filt_sem_corr >= 28) & (t_filt_sem_corr <= 50)
axs[1].plot(t_RR[zoom], RR_ms[zoom], "o-", color="tab:gray", markersize=4, linewidth=0.8, label="RR original")
axs[1].plot(t_filt_sem_corr[zs], rr_filt[zs], "s--", color="tab:red", markersize=4, linewidth=0.9,
            label="filtrado SEM corrigir atraso (1 batimento atrasado)")
axs[1].plot(t_filt[zf], rr_filt[zf], "o-", color="tab:blue", markersize=4, linewidth=1.3,
            label="filtrado COM atraso corrigido")
axs[1].set_title("Zoom 28–50 s: extrassístole e o efeito do atraso")
axs[1].set_xlabel("Tempo (s)")
axs[1].set_ylabel("RR (ms)")
axs[1].legend(loc="lower right", fontsize=8)

axs[2].plot(f_rr, ganho_ma, color="tab:blue")
for f_marca, texto in [(0.25, "respiração (~4 bat./ciclo)"), (1 / 3, "zero (3 bat./ciclo)")]:
    axs[2].axvline(f_marca, color="tab:red", linestyle=":", linewidth=1)
    axs[2].text(f_marca + 0.005, 0.85, texto, fontsize=8, color="tab:red")
axs[2].set_title("Resposta em frequência da média móvel de 3 termos")
axs[2].set_xlabel("Frequência (ciclos por batimento)")
axs[2].set_ylabel("Ganho")
for ax in axs:
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("rr_filtrado.png", dpi=150)

# ===================== (e) Passo 2: estatísticas em 5 min e por minuto =====================
# Decisões de projeto:
#  - Cada valor entra no minuto do SEU batimento (para o filtrado, o instante corrigido).
#  - Desvio padrão e variância AMOSTRAIS (ddof=1, divide por N-1).
#  - RMS = sqrt(média(x²)). Atenção: RMS² = média² + variância(com N),
#    então para o RR (média ~1020, dp ~40) o RMS fica quase igual à média.
def estatisticas(x):
    return {"média": np.mean(x),
            "dp": np.std(x, ddof=1),
            "variância": np.var(x, ddof=1),
            "RMS": np.sqrt(np.mean(x ** 2))}

# janelas: (rótulo, início, fim) em segundos; a última fecha em 300 s
janelas = [("0–5 min", 0, 300)] + [(f"{m}–{m + 1} min", 60 * m, 60 * (m + 1)) for m in range(5)]
sinais_rr = {"original": (t_RR, RR_ms), "filtrado": (t_filt, rr_filt)}

tabela = {}
for nome_sinal, (tt, xx) in sinais_rr.items():
    for rotulo, ini, fim in janelas:
        sel = (tt >= ini) & (tt < fim)
        tabela[(nome_sinal, rotulo)] = (np.sum(sel), estatisticas(xx[sel]))

for nome_sinal in sinais_rr:
    print(f"\nRR {nome_sinal} (ms; variância em ms²):")
    print(f"   {'janela':<10}{'N':>4}{'média':>9}{'dp':>8}{'variância':>11}{'RMS':>9}")
    for rotulo, _, _ in janelas:
        n, e = tabela[(nome_sinal, rotulo)]
        print(f"   {rotulo:<10}{n:>4}{e['média']:>9.1f}{e['dp']:>8.1f}{e['variância']:>11.1f}{e['RMS']:>9.1f}")

# ===================== (f) Seleção dos RR na faixa M ± 2σ =====================
# Decisões de projeto:
#  - O símbolo do enunciado é σ (desvio padrão): manter  M - 2σ < RR < M + 2σ.
#  - M e σ dos 5 minutos inteiros (os mesmos da tabela do item e, σ com ddof=1).
#  - Feito para o RR original e para o filtrado, cada um com sua própria M e σ.
#  - Objetivo: limpar a série para o espectro do item (g). Um ectópico funciona como
#    um impulso no tacograma, e um impulso espalha energia por TODAS as frequências.
#  - Limitação: a regra é só estatística; também remove variações fisiológicas
#    extremas (ex.: a turbulência depois da extrassístole). E o próprio outlier
#    infla o σ, alargando a faixa (sem os ectópicos o σ do original seria 39,0 ms).
selecao = {}
for nome_sinal, (tt, xx) in sinais_rr.items():
    M = tabela[(nome_sinal, "0–5 min")][1]["média"]
    sigma = tabela[(nome_sinal, "0–5 min")][1]["dp"]
    dentro = (xx > M - 2 * sigma) & (xx < M + 2 * sigma)   # máscara booleana
    selecao[nome_sinal] = {"M": M, "sigma": sigma, "dentro": dentro}
    print(f"\nSeleção M ± 2σ, RR {nome_sinal}: faixa {M - 2 * sigma:.1f} a {M + 2 * sigma:.1f} ms")
    print(f"   ficam {np.sum(dentro)} de {len(xx)}, saem {np.sum(~dentro)}")
    print(f"   removidos (tempo s: RR ms): " +
          ", ".join(f"{t_:.1f}: {x_:.0f}" for t_, x_ in zip(tt[~dentro], xx[~dentro])))
    # Só para conferência (o enunciado não pede): como ficam média e σ depois da seleção
    e = estatisticas(xx[dentro])
    print(f"   depois da seleção: média = {e['média']:.1f} ms | dp = {e['dp']:.1f} ms")

# ---------------- Figura: faixa M ± 2σ e pontos removidos ----------------
fig, axs = plt.subplots(2, 1, figsize=(13, 7), sharex=True, sharey=True)
for ax, (nome_sinal, (tt, xx)) in zip(axs, sinais_rr.items()):
    M = selecao[nome_sinal]["M"]
    sigma = selecao[nome_sinal]["sigma"]
    dentro = selecao[nome_sinal]["dentro"]
    ax.axhspan(M - 2 * sigma, M + 2 * sigma, color="tab:green", alpha=0.12, label="faixa M ± 2σ")
    ax.axhline(M, color="tab:green", linewidth=0.8, label=f"M = {M:.1f} ms")
    ax.plot(tt, xx, "-", color="tab:gray", linewidth=0.6)
    ax.plot(tt[dentro], xx[dentro], ".", color="tab:blue", markersize=4,
            label=f"selecionados ({np.sum(dentro)})")
    ax.plot(tt[~dentro], xx[~dentro], "o", color="tab:red", markersize=6,
            label=f"removidos ({np.sum(~dentro)})")
    ax.set_title(f"RR {nome_sinal}: σ = {sigma:.1f} ms, faixa {M - 2 * sigma:.0f} a {M + 2 * sigma:.0f} ms")
    ax.set_ylabel("RR (ms)")
    ax.legend(loc="lower right", fontsize=8, ncol=4)
    ax.grid(True, alpha=0.3)
axs[1].set_xlabel("Tempo (s)")
plt.tight_layout()
plt.savefig("rr_selecao.png", dpi=150)

# ===================== (g) Passo 1: reamostragem do tacograma a 4 Hz =====================
# Decisões de projeto:
#  - O RR tem 1 amostra por batimento (espaçamento irregular no tempo); a FFT exige
#    espaçamento constante. Solução padrão em variabilidade da FC: passar uma curva
#    suave (spline cúbica) pelos pontos (t, RR) e lê-la numa grade uniforme de 4 Hz.
#  - 4 Hz: bem acima do dobro da maior frequência de interesse (HF vai até 0,4 Hz).
#  - Sinais: RR original e RR selecionado no item (f) (regra M ± 2σ de 5 min).
#    Os buracos da seleção são preenchidos pela própria spline.
#  - Mesma grade de tempo para os dois: só o trecho onde ambos têm dados (sem extrapolar).
#  - Três sinais:
#      original    : todos os 292 RR;
#      selecionado : RR dentro de M ± 2σ (item f) -> o que o enunciado pede;
#      NN          : só os 2 intervalos da extrassístole removidos (envolve_ext, do item c).
#    A regra do (f) é cega: remove também a turbulência (fisiológica). O NN usa o que
#    já sabemos (o ectópico achado pela correlação no item b) e mantém a turbulência.
#    É a série "normal-a-normal" usada na prática em variabilidade da FC.

fs_rr = 4.0                                                   # Hz
sel_f = selecao["original"]["dentro"]
series_rr = {"original": (t_RR, RR_ms),
             "selecionado": (t_RR[sel_f], RR_ms[sel_f]),
             "NN": (t_RR[~envolve_ext], RR_ms[~envolve_ext])}

t_ini_g = max(tt[0] for tt, _ in series_rr.values())         # começa onde TODOS têm dados
t_fim_g = min(tt[-1] for tt, _ in series_rr.values())        # termina onde TODOS têm dados
t_unif = np.arange(t_ini_g, t_fim_g, 1 / fs_rr)              # grade uniforme a cada 0,25 s

# CubicSpline(t, x) cria a curva; chamar a curva com t_unif lê os valores na grade.
# equivale a: para cada instante da grade, achar os 2 batimentos vizinhos e
# avaliar o polinômio de 3º grau daquele trecho (que passa pelos pontos e tem
# derivadas contínuas nas emendas).
rr_unif = {nome: CubicSpline(tt, xx)(t_unif) for nome, (tt, xx) in series_rr.items()}

print(f"\nReamostragem a {fs_rr:.0f} Hz: {t_ini_g:.2f} a {t_fim_g:.2f} s -> {len(t_unif)} amostras")
for nome, (tt, xx) in series_rr.items():
    print(f"   {nome:<12}: {len(xx)} batimentos -> {len(t_unif)} amostras uniformes")

# ---------------- Figura: tacograma reamostrado ----------------
fig, axs = plt.subplots(2, 1, figsize=(13, 7.5))
axs[0].plot(t_unif, rr_unif["original"], color="tab:gray", linewidth=0.8, label="original reamostrado (4 Hz)")
axs[0].plot(t_unif, rr_unif["selecionado"], color="tab:blue", linewidth=0.8, label="selecionado (f) reamostrado")
axs[0].plot(t_unif, rr_unif["NN"], "--", color="tab:green", linewidth=0.8, label="NN reamostrado")
axs[0].plot(t_RR[~sel_f], RR_ms[~sel_f], "o", color="tab:red", markersize=5, label="RR removidos no (f)")
axs[0].set_title("Tacograma reamostrado a 4 Hz (spline cúbica)")
axs[0].set_xlabel("Tempo (s)")
axs[0].set_ylabel("RR (ms)")
axs[0].legend(loc="lower right", fontsize=8, ncol=4)

zu = (t_unif >= 28) & (t_unif <= 50)
zb = (t_RR >= 28) & (t_RR <= 50)
axs[1].plot(t_unif[zu], rr_unif["original"][zu], ".-", color="tab:gray", markersize=2, linewidth=0.8,
            label="original reamostrado")
axs[1].plot(t_unif[zu], rr_unif["selecionado"][zu], ".-", color="tab:blue", markersize=2, linewidth=0.8,
            label="selecionado (f) reamostrado")
axs[1].plot(t_unif[zu], rr_unif["NN"][zu], ".-", color="tab:green", markersize=2, linewidth=0.8,
            label="NN (só ectópicos removidos) reamostrado")
axs[1].plot(t_RR[zb & sel_f], RR_ms[zb & sel_f], "o", color="black", markersize=5, label="RR (batimentos)")
axs[1].plot(t_RR[zb & ~sel_f], RR_ms[zb & ~sel_f], "o", color="tab:red", markersize=6, label="RR removidos")
axs[1].set_title("Zoom 28–50 s: cada ponto pequeno é uma amostra da grade de 0,25 s")
axs[1].set_xlabel("Tempo (s)")
axs[1].set_ylabel("RR (ms)")
axs[1].legend(loc="lower right", fontsize=8, ncol=2)
for ax in axs:
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("rr_reamostrado.png", dpi=150)

# ===================== (g) Passo 2: periodograma (FFT dos 5 minutos) =====================
# Decisões de projeto:
#  - Tira a média antes (o nível ~1020 ms viraria um pico enorme em f = 0 e esconderia o resto).
#  - Sem janela (retangular) e sem média de pedaços: é o espectro "cru". Welch vem depois.
#  - Unidade: densidade espectral de potência (PSD) em ms²/Hz, normalizada para que a
#    área sob a curva seja a variância do sinal (teorema de Parseval):
#        soma(PSD) · Δf  =  variância
#  - Faixas clássicas da variabilidade da FC: VLF < 0,04 Hz | LF 0,04–0,15 | HF 0,15–0,40.
faixas = {"VLF": (0.0, 0.04), "LF": (0.04, 0.15), "HF": (0.15, 0.40)}
cores_faixa = {"VLF": "tab:gray", "LF": "tab:orange", "HF": "tab:purple"}
cores_rr = {"original": "tab:gray", "selecionado": "tab:blue", "NN": "tab:green"}

def periodograma(x, fs):
    x = x - np.mean(x)
    N = len(x)
    # np.fft.rfft faz o mesmo que a nossa dft_amplitude (correlação com cos e sen em
    # cada frequência k·fs/N, de 0 até Nyquist), só que muito mais rápido e devolvendo
    # o número complexo C - jD em vez de só sqrt(C² + D²).
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(N, 1 / fs)          # k·fs/N, k = 0 .. N/2
    psd = np.abs(X) ** 2 / (fs * N)         # potência por Hz
    psd[1:-1] = 2 * psd[1:-1]               # espectro de um lado só: soma as freq. negativas
    return f, psd

espectro_per = {nome: periodograma(x, fs_rr) for nome, x in rr_unif.items()}
df_per = espectro_per["original"][0][1]     # resolução Δf = fs/N = 1/duração
print(f"\nPeriodograma: N = {len(t_unif)}, Δf = {df_per:.4f} Hz (= 1 / {1 / df_per:.0f} s)")
for nome, (f, psd) in espectro_per.items():
    print(f"   {nome:<12}: área do espectro = {np.sum(psd) * df_per:7.1f} ms² | "
          f"variância do sinal = {np.var(rr_unif[nome]):7.1f} ms²")

# ---------------- Figura: periodogramas ----------------
fig, axs = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
for ax, escala in zip(axs, ["linear", "log"]):
    for nome_f, (f1, f2) in faixas.items():
        ax.axvspan(f1, f2, color=cores_faixa[nome_f], alpha=0.08)
        ax.text((f1 + f2) / 2, 1.0, nome_f, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9, color=cores_faixa[nome_f])
    for nome, (f, psd) in espectro_per.items():
        ax.plot(f, psd, color=cores_rr[nome], linewidth=0.9, label=nome,
                linestyle="--" if nome == "NN" else "-")
    ax.set_yscale(escala)
    ax.set_ylabel("PSD (ms²/Hz)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
axs[0].set_title("Periodograma do RR reamostrado (escala linear)")
axs[1].set_title("Mesmo periodograma em escala log (mostra a sujeira espalhada em alta frequência)")
axs[1].set_xlabel("Frequência (Hz)")
axs[1].set_xlim(0, 0.6)
axs[1].set_ylim(1e-1, None)
plt.tight_layout()
plt.savefig("rr_periodograma.png", dpi=150)

# ===================== (g) Passo 3: Welch (periodograma promediado) =====================
# Por que o periodograma é serrilhado (não tem nada a ver com a reamostragem a 4 Hz):
#  - O RR tem uma parte aleatória. Cada barra do periodograma é |X(f)|² de UMA realização,
#    como medir uma vez só: o desvio padrão de cada barra é do tamanho do próprio valor.
#  - Com mais dados (N maior) as barras ficam mais finas, mas cada uma continua sendo
#    uma estimativa sozinha -> o serrilhado não diminui.
#  - Welch: corta em K pedaços, calcula o periodograma de cada um e faz a MÉDIA.
#    Como na promediação dos batimentos (item b): ruído da estimativa cai ~ 1/sqrt(K).
#  - Custo: cada pedaço é mais curto -> resolução pior (Δf = 1 / duração do pedaço).
#
# Decisões de projeto:
#  - Pedaços de 512 amostras = 128 s (Δf = 1/128 ≈ 0,008 Hz), sobreposição de 50% -> 3 pedaços.
#    Motivo: o LF começa em 0,04 Hz (ciclos de 25 s). Pedaços curtos (32 ou 64 s) têm
#    poucos ciclos de LF e o pico grande do VLF "vaza" para as primeiras barras do LF.
#    ~2 min é o mínimo prático citado para LF; a regra mais rígida (janela ~10x o período
#    da menor frequência = 250 s) nenhum pedaço satisfaz: só o registro inteiro.
#    O efeito do tamanho do pedaço é mostrado no passo 3b (só para o NN).
#  - Janela de Hann em cada pedaço (as bordas do pedaço vão a zero suavemente; corte
#    seco espalharia potência para frequências vizinhas - vazamento espectral).
#  - VLF (< 0,04 Hz) não é confiável em 5 min: não entra nas comparações.
#  - Quantos pedaços? Não há número oficial. Cada barra segue uma qui-quadrado com 2K graus
#    de liberdade; intervalo de confiança de 95% para o valor verdadeiro de cada barra:
#        K = 1  (periodograma) : 0,27x a 39x  o valor estimado
#        K = 3  (128 s, aqui)  : 0,42x a 4,9x
#        K = 8  (64 s)         : 0,55x a 2,3x
#        K = 17 (32 s)         : 0,65x a 1,7x
#    (scipy.stats.chi2: 2K / chi2.ppf(0,975, 2K)  e  2K / chi2.ppf(0,025, 2K))
#    Ganho grande de 1 para 3, bom até ~8 (padrão do pwelch do MATLAB), depois cai com sqrt(K).
#    Em variabilidade da FC o TAMANHO do pedaço é imposto pelo LF; K é o que sobra
#    (5 min / pedaços de 128 s -> só 3). Esse dilema é o argumento para o AR (passo 4).
n_seg = 512
n_sobre = n_seg // 2
n_seg_demo = 256         # só para a demonstração com ruído branco (8 pedaços, efeito mais visível)

# ---- Demonstração com ruído branco (espectro verdadeiro é PLANO e conhecido) ----
# Ruído branco de variância 1 amostrado a 4 Hz: PSD de um lado = 2·σ²/fs = 0,5 /Hz em tudo.
gerador = np.random.default_rng(0)
ruido_teste = gerador.normal(0, 1, len(t_unif))
f_rt, p_rt = periodograma(ruido_teste, fs_rr)
f_wt, w_rt = signal.welch(ruido_teste, fs_rr, window="hann", nperseg=n_seg_demo, noverlap=n_seg_demo // 2)
n_pedacos_demo = (len(t_unif) - n_seg_demo) // (n_seg_demo // 2) + 1
print(f"\nRuído branco (PSD verdadeira = 0,5 em todas as frequências):")
print(f"   periodograma: média = {np.mean(p_rt[1:-1]):.2f} | desvio entre barras = {np.std(p_rt[1:-1]):.2f}")
print(f"   Welch       : média = {np.mean(w_rt[1:-1]):.2f} | desvio entre barras = {np.std(w_rt[1:-1]):.2f}")

# ---- Welch nas três séries de RR ----
# signal.welch faz: para cada pedaço -> tira a média, multiplica pela janela de Hann,
# periodograma; depois média dos periodogramas. Equivale ao laço:
#   for ini in range(0, N - n_seg + 1, n_seg - n_sobre):
#       pedaco = x[ini:ini + n_seg]; ... soma += periodograma(janela * (pedaco - média))
#   psd = soma / número de pedaços   (com correção da energia da janela)
espectro_welch = {nome: signal.welch(x, fs_rr, window="hann", nperseg=n_seg, noverlap=n_sobre)
                  for nome, x in rr_unif.items()}
n_pedacos = (len(t_unif) - n_seg) // (n_seg - n_sobre) + 1
df_w = espectro_welch["original"][0][1]
print(f"\nWelch: pedaços de {n_seg} amostras ({n_seg / fs_rr:.0f} s), 50% sobreposição, "
      f"{n_pedacos} pedaços, Δf = {df_w:.4f} Hz")

def potencias_faixa(f, psd):
    # área sob a PSD em cada faixa (retângulos de largura Δf) = variância naquela faixa
    df = f[1] - f[0]
    p = {nome_f: np.sum(psd[(f >= f1) & (f < f2)]) * df for nome_f, (f1, f2) in faixas.items()}
    p["total"] = np.sum(psd) * df
    p["LF/HF"] = p["LF"] / p["HF"]
    return p

pot_welch = {nome: potencias_faixa(f, psd) for nome, (f, psd) in espectro_welch.items()}
print(f"   {'série':<12}{'LF (ms²)':>10}{'HF (ms²)':>10}{'LF/HF':>8}{'total (ms²)':>13}")
for nome, p in pot_welch.items():
    print(f"   {nome:<12}{p['LF']:>10.1f}{p['HF']:>10.1f}{p['LF/HF']:>8.2f}{p['total']:>13.1f}")

# ---------------- Figura 1: por que promediar (ruído branco) ----------------
fig, ax = plt.subplots(figsize=(13, 4))
ax.plot(f_rt, p_rt, color="tab:gray", linewidth=0.6, label="periodograma (1 estimativa por barra)")
ax.plot(f_wt, w_rt, "o-", color="tab:blue", markersize=3, linewidth=1.2,
        label=f"Welch ({n_pedacos_demo} pedaços de {n_seg_demo / fs_rr:.0f} s promediados)")
ax.axhline(0.5, color="tab:red", linestyle="--", label="espectro verdadeiro (0,5)")
ax.set_title("Ruído branco: o espectro verdadeiro é plano, mas o periodograma é serrilhado")
ax.set_xlabel("Frequência (Hz)")
ax.set_ylabel("PSD (1/Hz)")
ax.legend(loc="upper right", fontsize=8)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("welch_ruido_branco.png", dpi=150)

# ---------------- Figura 2: Welch das três séries de RR ----------------
fig, axs = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
for ax, escala in zip(axs, ["linear", "log"]):
    for nome_f, (f1, f2) in faixas.items():
        ax.axvspan(f1, f2, color=cores_faixa[nome_f], alpha=0.08)
        ax.text((f1 + f2) / 2, 1.0, nome_f, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9, color=cores_faixa[nome_f])
    f, psd = espectro_per["NN"]
    ax.plot(f, psd, color="tab:green", linewidth=0.5, alpha=0.3, label="periodograma NN (fundo)")
    for nome, (f, psd) in espectro_welch.items():
        ax.plot(f, psd, color=cores_rr[nome], linewidth=1.5, label=f"Welch {nome}",
                linestyle="--" if nome == "NN" else "-")
    ax.set_yscale(escala)
    ax.set_ylabel("PSD (ms²/Hz)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
axs[0].set_title(f"Welch: pedaços de {n_seg / fs_rr:.0f} s, Hann, 50% sobreposição (escala linear)")
axs[1].set_title("Mesmo espectro em escala log")
axs[1].set_xlabel("Frequência (Hz)")
axs[1].set_xlim(0, 0.6)
axs[1].set_ylim(1e-1, None)
plt.tight_layout()
plt.savefig("rr_welch.png", dpi=150)

# ===================== (g) Passo 3b: efeito do tamanho do pedaço (só NN) =====================
# Pedaços de 32, 64 e 128 s (Welch, Hann, 50%) e o periodograma do registro inteiro (297 s).
# Mostra o dilema do Welch: pedaço curto -> muitas médias (curva lisa), mas LF ruim;
# pedaço longo -> LF melhor, mas poucas médias (volta o serrilhado).
tamanhos_s = [32, 64, 128]
cores_tam = {32: "tab:red", 64: "tab:orange", 128: "tab:blue"}
estudo_nn = {}
for dur in tamanhos_s:
    ns = int(dur * fs_rr)
    f, psd = signal.welch(rr_unif["NN"], fs_rr, window="hann", nperseg=ns, noverlap=ns // 2)
    estudo_nn[f"Welch {dur} s"] = (f, psd, (len(t_unif) - ns) // (ns // 2) + 1)
f, psd = espectro_per["NN"]
estudo_nn["periodograma 297 s"] = (f, psd, 1)

print("\nNN: efeito do tamanho do pedaço")
print(f"   {'método':<20}{'pedaços':>8}{'Δf (Hz)':>9}{'ciclos de 25 s':>16}{'LF':>8}{'HF':>8}{'LF/HF':>7}")
for nome, (f, psd, K) in estudo_nn.items():
    p = potencias_faixa(f, psd)
    dur_ped = 1 / f[1]
    print(f"   {nome:<20}{K:>8}{f[1]:>9.4f}{dur_ped / 25:>16.1f}{p['LF']:>8.1f}{p['HF']:>8.1f}{p['LF/HF']:>7.2f}")

fig, ax = plt.subplots(figsize=(13, 5))
for nome_f, (f1, f2) in faixas.items():
    ax.axvspan(f1, f2, color=cores_faixa[nome_f], alpha=0.08)
    ax.text((f1 + f2) / 2, 1.0, nome_f, transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=9, color=cores_faixa[nome_f])
f, psd, _ = estudo_nn["periodograma 297 s"]
ax.plot(f, psd, color="tab:gray", linewidth=0.5, alpha=0.6, label="periodograma 297 s (1 estimativa)")
for dur in tamanhos_s:
    f, psd, K = estudo_nn[f"Welch {dur} s"]
    ax.plot(f, psd, "o-", color=cores_tam[dur], markersize=3, linewidth=1.3,
            label=f"Welch {dur} s ({K} pedaços, Δf = {f[1]:.3f} Hz)")
ax.set_yscale("log")
ax.set_xlim(0, 0.5)
ax.set_ylim(1e1, 1e5)
ax.set_title("NN: espectro de Welch com pedaços de 32, 64 e 128 s")
ax.set_xlabel("Frequência (Hz)")
ax.set_ylabel("PSD (ms²/Hz)")
ax.legend(loc="upper right", fontsize=8)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("rr_welch_tamanhos_nn.png", dpi=150)

# ===================== (g) Passo 4: espectro AR (autorregressivo) =====================
# Ideia: em vez de medir cada barra do espectro, supor um MODELO para o sinal:
#     x[n] = a1·x[n-1] + a2·x[n-2] + ... + ap·x[n-p] + e[n]       (e[n] = ruído branco, var σ²)
# Cada amostra é prevista pelas p anteriores; o que sobra (e[n]) é imprevisível.
# Isso é um filtro IIR só com polos, H(z) = 1 / (1 - a1·z^-1 - ... - ap·z^-p),
# excitado por ruído branco (mesma família do notch do exercício 4). Logo o espectro é:
#     PSD(f) = σ² · |H(f)|²     (×2/fs para espectro de um lado em ms²/Hz)
# Cada par de polos perto do círculo unitário vira um pico (respiração, Mayer...).
#
# Decisões de projeto:
#  - Estimação dos coeficientes por Yule-Walker: usa a AUTOCORRELAÇÃO do sinal (exercício 1).
#    Multiplicando o modelo por x[n-k] e tirando a média, sai um sistema linear:
#        r[k] = a1·r[k-1] + a2·r[k-2] + ... + ap·r[k-p]      k = 1 .. p
#    A matriz desse sistema é de Toeplitz (diagonais constantes: r[0], r[1], ...),
#    resolvida por scipy.linalg.solve_toeplitz.  σ² = r[0] - soma(ak·r[k]).
#  - Usa os 5 minutos INTEIROS de uma vez (bom para LF) e a curva sai lisa porque o
#    espectro inteiro depende de só p coeficientes (não há barras independentes).
#  - Ordem p: critério de Akaike (AIC = N·ln(σ²) + 2p): σ² cai com p (ajusta melhor),
#    o termo 2p penaliza parâmetros demais. Testamos p = 8 a 64; o mínimo fica em 20–24.
#    Usamos p = 24 para as três séries (o efeito da ordem é mostrado para o NN).
#    Ressalva: a 4 Hz as amostras vizinhas da spline são muito parecidas, o que pede
#    ordem alta para "enxergar" 10 s de memória (24 amostras = 6 s).
from scipy.linalg import solve_toeplitz

def ar_yule_walker(x, p):
    x = x - np.mean(x)
    N = len(x)
    # autocorrelação (estimador com divisão por N), equivale a:
    #   for k in range(p+1): r[k] = soma(x[n]·x[n+k]) / N
    r = np.array([np.sum(x[:N - k] * x[k:]) / N for k in range(p + 1)])
    a = solve_toeplitz(r[:p], r[1:p + 1])        # coeficientes a1..ap
    sigma2 = r[0] - np.dot(a, r[1:p + 1])        # variância do erro de previsão
    return a, sigma2

def psd_ar(a, sigma2, fs, f):
    # freqz calcula H(f) = B/A com B = [1] e A = [1, -a1, ..., -ap] (como no exercício 4)
    _, H = signal.freqz([1], np.r_[1, -a], worN=f, fs=fs)
    return 2 * sigma2 / fs * np.abs(H) ** 2

ordem_ar = 24
f_ar = np.linspace(0, fs_rr / 2, 2001)          # grade fina: o AR é uma fórmula contínua em f

# ---- escolha da ordem (AIC) ----
ordens = [8, 12, 16, 20, 24, 32, 48, 64]
print("\nAR (Yule-Walker): escolha da ordem pelo AIC")
print(f"   {'p':>4}" + "".join(f"{nome:>14}" for nome in rr_unif))
aic = {nome: [] for nome in rr_unif}
for p in ordens:
    linha = f"   {p:>4}"
    for nome, x in rr_unif.items():
        _, s2 = ar_yule_walker(x, p)
        aic[nome].append(len(x) * np.log(s2) + 2 * p)
        linha += f"{aic[nome][-1]:>14.1f}"
    print(linha)
for nome in rr_unif:
    print(f"   menor AIC {nome}: p = {ordens[int(np.argmin(aic[nome]))]}")

# ---- espectro AR das três séries ----
espectro_ar = {}
for nome, x in rr_unif.items():
    a, s2 = ar_yule_walker(x, ordem_ar)
    espectro_ar[nome] = (f_ar, psd_ar(a, s2, fs_rr, f_ar))
pot_ar = {nome: potencias_faixa(f, psd) for nome, (f, psd) in espectro_ar.items()}

print(f"\nComparação Welch (128 s) x AR (p = {ordem_ar}):")
print(f"   {'série':<12}{'LF Welch':>10}{'LF AR':>8}{'HF Welch':>10}{'HF AR':>8}{'LF/HF W':>9}{'LF/HF AR':>10}")
for nome in rr_unif:
    w, r = pot_welch[nome], pot_ar[nome]
    print(f"   {nome:<12}{w['LF']:>10.1f}{r['LF']:>8.1f}{w['HF']:>10.1f}{r['HF']:>8.1f}"
          f"{w['LF/HF']:>9.2f}{r['LF/HF']:>10.2f}")
    print(f"   {'':<12}área AR = {r['total']:.1f} ms² | variância = {np.var(rr_unif[nome]):.1f} ms²")

# ---------------- Figura 1: AR das três séries (Welch ao fundo) ----------------
fig, axs = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
for ax, escala in zip(axs, ["linear", "log"]):
    for nome_f, (f1, f2) in faixas.items():
        ax.axvspan(f1, f2, color=cores_faixa[nome_f], alpha=0.08)
        ax.text((f1 + f2) / 2, 1.0, nome_f, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9, color=cores_faixa[nome_f])
    for nome in rr_unif:
        f, psd = espectro_welch[nome]
        ax.plot(f, psd, color=cores_rr[nome], linewidth=0.6, alpha=0.4)
        f, psd = espectro_ar[nome]
        ax.plot(f, psd, color=cores_rr[nome], linewidth=1.8, label=f"AR {nome}",
                linestyle="--" if nome == "NN" else "-")
    ax.set_yscale(escala)
    ax.set_ylabel("PSD (ms²/Hz)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
axs[0].set_title(f"Espectro AR (Yule-Walker, p = {ordem_ar}); linhas finas = Welch 128 s")
axs[1].set_title("Mesmo espectro em escala log")
axs[1].set_xlabel("Frequência (Hz)")
axs[1].set_xlim(0, 0.6)
axs[1].set_ylim(1e0, None)
plt.tight_layout()
plt.savefig("rr_ar.png", dpi=150)

# ---------------- Figura 2: efeito da ordem (NN) e AIC ----------------
fig, axs = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw={"width_ratios": [3, 1]})
for nome_f, (f1, f2) in faixas.items():
    axs[0].axvspan(f1, f2, color=cores_faixa[nome_f], alpha=0.08)
f, psd = espectro_per["NN"]
axs[0].plot(f, psd, color="tab:gray", linewidth=0.5, alpha=0.5, label="periodograma NN")
for p, cor in zip([8, 16, 24, 64], ["tab:red", "tab:orange", "tab:green", "tab:purple"]):
    a, s2 = ar_yule_walker(rr_unif["NN"], p)
    axs[0].plot(f_ar, psd_ar(a, s2, fs_rr, f_ar), color=cor, linewidth=1.4, label=f"AR p = {p}")
axs[0].set_yscale("log")
axs[0].set_xlim(0, 0.5)
axs[0].set_ylim(1e1, 1e5)
axs[0].set_title("NN: efeito da ordem do modelo AR")
axs[0].set_xlabel("Frequência (Hz)")
axs[0].set_ylabel("PSD (ms²/Hz)")
axs[0].legend(loc="upper right", fontsize=8)
for nome in rr_unif:
    axs[1].plot(ordens, aic[nome] - np.min(aic[nome]), "o-", color=cores_rr[nome], markersize=4, label=nome)
axs[1].set_title("AIC (relativo ao mínimo)")
axs[1].set_xlabel("ordem p")
axs[1].legend(fontsize=8)
for ax in axs:
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("rr_ar_ordem.png", dpi=150)

plt.show()
