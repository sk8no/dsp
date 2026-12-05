import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from fractions import Fraction
from scipy import signal
from scipy.optimize import brentq
from scipy.integrate import trapezoid

#from google.colab import files
from pathlib import Path


plt.rcParams["figure.figsize"] = (12, 5)
plt.rcParams["axes.grid"] = True




def ganho_notch(r, frequencia, fs, w0):
    """Módulo da resposta do notch, normalizado para ganho unitário em DC."""
    c = np.cos(w0)
    K = (1 - 2*r*c + r**2) / (2 - 2*c)
    w = 2*np.pi*np.asarray(frequencia)/fs
    z1 = np.exp(-1j*w)
    numerador = 1 - 2*c*z1 + z1**2
    denominador = 1 - 2*r*c*z1 + r**2*z1**2
    return np.abs(K*numerador/denominador)




def potencia_na_faixa(f, pxx, f_min, f_max):
    """Integra a densidade espectral de potência entre duas frequências."""
    mascara = (f >= f_min) & (f <= f_max)
    if np.count_nonzero(mascara) < 2:
        raise ValueError("Há poucos pontos espectrais na faixa solicitada.")
    return trapezoid(pxx[mascara], f[mascara])




def espectro_welch(x, fs):
    """Calcula a densidade espectral de potência pelo método de Welch."""
    nperseg = min(8192, len(x))
    return signal.welch(x, fs=fs, nperseg=nperseg,
                        noverlap=nperseg//2, detrend="constant")


# Parâmetros do sinal e do filtro
fs_desejada = 1200       # Frequência de amostragem do filtro (Hz)
duracao = 15.0           # Trecho do ECG utilizado (s)
f0 = 60.0                # Frequência central do notch (Hz)
delta_f = 5.0            # Semilargura da faixa de rejeição (Hz)
f1 = f0 - delta_f        # Limite inferior nominal (Hz)
f2 = f0 + delta_f        # Limite superior nominal (Hz)


print(f"Frequência central: {f0:.1f} Hz")
print(f"Faixa de 3 dB desejada: {f1:.1f} a {f2:.1f} Hz")
print(f"Frequência de amostragem do projeto: {fs_desejada:.1f} Hz")


#nome_arquivo = '/content/sample_data/ECGtest03'
#dados = np.loadtxt(nome_arquivo)
pasta = Path(__file__).parent              # pasta onde está o dsp4.py
dados = np.loadtxt(pasta / "ECGtest03.txt")


if dados.ndim != 2 or dados.shape[1] < 2:
    raise ValueError("O arquivo precisa conter pelo menos duas colunas: tempo e ECG.")


tempo_original = dados[:, 0].astype(float)
ecg_original = dados[:, 1].astype(float)


# Estima a frequência de amostragem a partir da coluna de tempo.
dt = np.median(np.diff(tempo_original))
fs_original = 1.0 / dt


duracao_total = tempo_original[-1] - tempo_original[0]
#print(f"Arquivo: {nome_arquivo}")
print(f"Número total de amostras: {len(ecg_original)}")
print(f"Frequência de amostragem estimada: {fs_original:.3f} Hz")
print(f"Duração total do arquivo: {duracao_total:.3f} s")


mascara_15s = tempo_original < (tempo_original[0] + duracao)
tempo_15s = tempo_original[mascara_15s] - tempo_original[0]
ecg_15s = ecg_original[mascara_15s]


print(f"Amostras selecionadas: {len(ecg_15s)}")
print(f"Duração efetiva do trecho: {len(ecg_15s)/fs_original:.3f} s")


plt.figure()
plt.plot(tempo_15s, ecg_15s, linewidth=0.8)
plt.title("Sinal ECG original — primeiros 15 segundos")
plt.xlabel("Tempo (s)")
plt.ylabel("Amplitude")
plt.tight_layout()
plt.show()




razao = Fraction(fs_desejada / fs_original).limit_denominator(1000)
up, down = razao.numerator, razao.denominator


# Reamostragem polifásica com filtro anti-aliasing.
ecg = signal.resample_poly(ecg_15s, up, down, padtype="line") # padtype para corrigir os valores de borda
fs = fs_desejada
tempo = np.arange(len(ecg)) / fs


print(f"Fator de interpolação (up): {up}")
print(f"Fator de decimação (down): {down}")
print(f"Frequência após reamostragem: {fs:.1f} Hz")
print(f"Número de amostras após reamostragem: {len(ecg)}")
print(f"Duração após reamostragem: {len(ecg)/fs:.3f} s")


plt.figure()
plt.plot(tempo, ecg, linewidth=0.8)
plt.xlim(0, 2)
plt.title("ECG reamostrado para 1200 Hz — primeiros 2 segundos")
plt.xlabel("Tempo (s)")
plt.ylabel("Amplitude")
plt.tight_layout()
plt.show()


# FFT unilateral para visualizar as componentes de frequência do ECG.
N = len(ecg)
fft_ecg = np.fft.rfft(ecg - np.mean(ecg))
frequencias_fft = np.fft.rfftfreq(N, d=1/fs)
amplitudes_fft = 2*np.abs(fft_ecg)/N
amplitudes_fft[0] /= 2
if N % 2 == 0:
    amplitudes_fft[-1] /= 2


plt.figure()
plt.plot(frequencias_fft, amplitudes_fft, linewidth=0.8)
plt.axvline(f0, color="red", linestyle="--", label="60 Hz")
plt.xlim(0, 150)
plt.title("Espectro de amplitude do ECG antes do filtro")
plt.xlabel("Frequência (Hz)")
plt.ylabel("Amplitude")
plt.legend()
plt.tight_layout()
plt.show()


# Frequência angular digital e cosseno correspondente.
w0 = 2*np.pi*f0/fs
c = np.cos(w0)
alvo_3db = 1/np.sqrt(2)


# Raio calculado separadamente para cada limite de -3 dB.
r55 = brentq(lambda raio: ganho_notch(raio, f1, fs, w0) - alvo_3db,
             0.8, 0.999999)
r65 = brentq(lambda raio: ganho_notch(raio, f2, fs, w0) - alvo_3db,
             0.8, 0.999999)
r = (r55 + r65)/2


# Ganho de normalização e coeficientes do filtro.
K = (1 - 2*r*c + r**2)/(2 - 2*c)
b = K*np.array([1, -2*c, 1], dtype=float)
a = np.array([1, -2*r*c, r**2], dtype=float)


# Posições de zeros e polos no plano Z.
zeros = np.exp(1j*np.array([w0, -w0]))
polos = r*zeros


print(f"omega0 = {w0:.10f} rad/amostra")
print(f"r calculado em 55 Hz = {r55:.10f}")
print(f"r calculado em 65 Hz = {r65:.10f}")
print(f"raio médio dos polos = {r:.10f}")
print(f"K = {K:.10f}")
print("\nZeros:")
for z in zeros:
    print(f"  {z.real:+.10f} {z.imag:+.10f}j")
print("Polos:")
for p in polos:
    print(f"  {p.real:+.10f} {p.imag:+.10f}j")
print("\nCoeficientes do numerador b:", b)
print("Coeficientes do denominador a:", a)
print("Estabilidade (|p| < 1):", np.all(np.abs(polos) < 1))




print("FUNÇÃO DE TRANSFERÊNCIA H(z):\n")
print(f"H(z) = ({b[0]:.10f} {b[1]:+.10f} z^-1 {b[2]:+.10f} z^-2)")
print(f"       / (1 {a[1]:+.10f} z^-1 {a[2]:+.10f} z^-2)\n")


print("EQUAÇÃO DE DIFERENÇAS:")
print(f"y[n] = ({b[0]:.10f})x[n]")
print(f"     + ({b[1]:.10f})x[n-1]")
print(f"     + ({b[2]:.10f})x[n-2]")
print(f"     + ({-a[1]:.10f})y[n-1]")
print(f"     + ({-a[2]:.10f})y[n-2]")


theta = np.linspace(0, 2*np.pi, 500)


plt.figure(figsize=(7, 7))
plt.plot(np.cos(theta), np.sin(theta), "k--", label="Círculo unitário")
plt.axhline(0, color="gray", linewidth=0.8)
plt.axvline(0, color="gray", linewidth=0.8)
plt.scatter(zeros.real, zeros.imag, marker="o", s=120,
            facecolors="none", edgecolors="blue", label="Zeros")
plt.scatter(polos.real, polos.imag, marker="x", s=120,
            color="red", label="Polos")
plt.title("Posicionamento de polos e zeros no plano Z")
plt.xlabel("Parte real")
plt.ylabel("Parte imaginária")
plt.axis("equal")
plt.legend()
plt.tight_layout()
plt.show()


frequencias, H = signal.freqz(b, a, worN=32768, fs=fs)
ganho_db = 20*np.log10(np.maximum(np.abs(H), 1e-12))


plt.figure(figsize=(12, 5))
plt.plot(frequencias, ganho_db)
plt.axvline(f1, color="red", linestyle="--", label="55 Hz")
plt.axvline(f0, color="green", linestyle="--", label="60 Hz")
plt.axvline(f2, color="red", linestyle="--", label="65 Hz")
plt.axhline(20*np.log10(1/np.sqrt(2)), color="black", linestyle=":", label="−3,01 dB")
plt.xlim(0, 150)
plt.ylim(-100, 5)
plt.title("Resposta em frequência do filtro notch")
plt.xlabel("Frequência (Hz)")
plt.ylabel("Magnitude (dB)")
plt.legend()
plt.tight_layout()
plt.show()


print("Ganho nas frequências especificadas:")
for f in [f1, f0, f2]:
    g = ganho_notch(r, f, fs, w0)
    g_db = 20*np.log10(max(float(g), 1e-15))
    print(f"{f:.1f} Hz: {g_db:.4f} dB")


# Resposta ao impulso: entrada igual a delta[n].
N_impulso = 120
impulso = np.zeros(N_impulso)
impulso[0] = 1.0
h = signal.lfilter(b, a, impulso)


plt.figure()
plt.stem(np.arange(N_impulso), h)
plt.title("Resposta ao impulso do filtro notch")
plt.xlabel("Amostra n")
plt.ylabel("h[n]")
plt.tight_layout()
plt.show()


# lfilter implementa a equação de diferenças do filtro IIR.


zi = signal.lfilter_zi(b, a) * ecg[0]
ecg_filtrado, estado_final = signal.lfilter(b, a, ecg, zi=zi)


print(f"Amostras filtradas: {len(ecg_filtrado)}")
print(f"Duração do sinal filtrado: {len(ecg_filtrado)/fs:.3f} s")




# Comparação temporal dos primeiros 2 segundos.
fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)


ax[0].plot(tempo, ecg, linewidth=0.8)
ax[0].set_title("a) ECG reamostrado — antes da filtragem")
ax[0].set_ylabel("Amplitude")
ax[0].set_xlim(0, 2)


ax[1].plot(tempo, ecg_filtrado, color="tab:green", linewidth=0.8)
ax[1].set_title("b) ECG após o filtro notch de 60 Hz")
ax[1].set_xlabel("Tempo (s)")
ax[1].set_ylabel("Amplitude")
ax[1].set_xlim(0, 2)


plt.tight_layout()
plt.show()


# Sobreposição para comparação visual.
plt.figure(figsize=(13, 5))
plt.plot(tempo, ecg, alpha=0.65, linewidth=0.8, label="ECG antes")
plt.plot(tempo, ecg_filtrado, linewidth=0.9, label="ECG depois")
plt.xlim(0, 2)
plt.title("Comparação do ECG antes e depois do filtro")
plt.xlabel("Tempo (s)")
plt.ylabel("Amplitude")
plt.legend()
plt.tight_layout()
plt.show()
