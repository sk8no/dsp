import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import signal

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

plt.show()
