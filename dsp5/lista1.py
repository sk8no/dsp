"""Lista 1 (exercícios 1 a 4) em passos, no mesmo molde do ``analise.py``.

Os scripts originais (dsp1.py a dsp4.py) ficam como foram entregues (histórico). Aqui as
mesmas contas viram passos com parâmetros, para a interface: Parâmetros, Executar, uma aba
por figura. As funções vêm do ``dsp_utils.py`` (raiz do repositório), que usa NumPy e SciPy;
as versões "na unha" ficam como histórico nos scripts originais e na documentação.

Diferenças para o ``analise.py``:
- Não há arquivo de registro nem sessão (os parâmetros não são guardados).
- Os exercícios são independentes: cada passo depende só dos anteriores DO MESMO exercício
  (``necessarios``), e mudar um parâmetro só refaz os passos seguintes daquele exercício.
"""

import sys
from dataclasses import dataclass, field
from fractions import Fraction
from math import gcd
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

RAIZ = Path(__file__).resolve().parent.parent          # pasta DSP (dsp_utils.py; entradas em DSP/dados)
sys.path.insert(0, str(RAIZ))

import dsp_utils as du  # noqa: E402

import json  # noqa: E402
from dataclasses import asdict  # noqa: E402

from analise import (ler_parametros_json, montar_parametros_json, salvar_passo,  # noqa: E402
                     texto_tabela)

# (chave, rótulo no menu, exercício)
PASSOS = [
    ("e1_sinais", "1.1 Sinais e estatística", 1),
    ("e1_quantizacao", "1.2 Quantização", 1),
    ("e1_correlacao", "1.3 Correlação", 1),
    ("e1_autocorrelacao", "1.4 Detecção da senoide", 1),
    ("e2_convolucao", "2.1 Convolução", 2),
    ("e3_sinal", "3.1 Sinal S", 3),
    ("e3_espectro", "3.2 Espectro de S", 3),
    ("e3_projeto", "3.3 Projeto do FIR", 3),
    ("e3_filtragem", "3.4 Filtragem", 3),
    ("e4_ecg", "4.1 ECG e reamostragem", 4),
    ("e4_projeto", "4.2 Projeto do notch", 4),
    ("e4_filtragem", "4.3 Filtragem do ECG", 4),
    ("e4_extras", "4.4 Notches extras", 4),
]
CHAVES = [c for c, _, _ in PASSOS]
EXERCICIO = {c: e for c, _, e in PASSOS}
# Títulos dos grupos no menu (não clicáveis)
GRUPOS = {1: "1 Autocorrelação", 2: "2 Convolução", 3: "3 Filtro FIR", 4: "4 Notch IIR"}

METODOS = {
    "e1_sinais": [
        "x1: senoide; x2: ruído uniforme (semente fixa: o mesmo ruído a cada execução); x = x1 + x2",
        "Média, variância e desvio padrão (divisão por N)",
        "Valores teóricos: potência da senoide A²/2; da uniforme Vpp²/12",
    ],
    "e1_quantizacao": [
        "Satura em ±A, arredonda para o nível mais próximo e converte de volta para tensão",
        "Erro máximo esperado: metade do passo (Δ/2)",
    ],
    "e1_correlacao": [
        "Correlação: soma dos produtos amostra a amostra",
        "Covariância: correlação depois de tirar as médias, dividida por N",
        "Coeficiente de correlação: covariância dividida pelos dois desvios (de −1 a +1); conferido com np.corrcoef",
        "Atraso: desloca k amostras para a direita, com zeros no começo",
    ],
    "e1_autocorrelacao": [
        "Autocorrelação (np.correlate) dividida por N − k (estimador sem viés): R[0] é a potência média",
        "Detecção: média móvel na autocorrelação, 1º lóbulo positivo depois de k = 0 = um período",
        "Amplitude: A = raiz(2 · altura do pico); ruído: R[0] − potência da senoide",
    ],
    "e2_convolucao": [
        "Convolução (np.convolve): y[n] = soma de h[k]·x[n−k], só com as amostras de x que existem",
        "Saída com N + M − 1 amostras",
    ],
    "e3_sinal": [
        "Soma de três senoides amostrada; a curva 'contínua' é a mesma soma a 1 MHz, só para desenhar",
        "Período da soma: 1 / MDC das três frequências",
    ],
    "e3_espectro": [
        "DFT de um trecho do sinal (frequências k·fs/N) e FFT do sinal inteiro, para comparar a resolução",
        "DFT passo a passo: produtos e somas acumuladas numa única frequência",
    ],
    "e3_projeto": [
        "Método da janela (módulo E, slide 72): passa-baixas ideal truncado × janela de Hamming",
        "N = 3,3 / (transição / fs), ímpar; corte no meio da banda de transição",
        "Resposta em frequência (scipy.signal.freqz); verificação do ripple e da atenuação",
    ],
    "e3_filtragem": [
        "Filtragem por convolução; transitório de N − 1 amostras no começo da saída",
        "Espectros de S e da saída (DFT de um trecho, depois do transitório) sobrepostos à resposta do filtro",
    ],
    "e4_ecg": [
        "Arquivo de texto com duas colunas: tempo (s) e ECG; fs pelo passo do tempo",
        "Reamostragem polifásica (scipy.signal.resample_poly) para uma fs múltipla da rede; "
        "a média sai antes e volta depois",
    ],
    "e4_projeto": [
        "Colocação de polos e zeros: zeros no círculo unitário no ângulo da rede; polos no mesmo "
        "ângulo com raio r = 1 − π·largura/fs",
        "Polinômios pela convolução dos fatores (1 − raiz·z⁻¹); ganho 1 em 0 Hz",
        "Resposta em frequência |B(f)| / |A(f)|",
    ],
    "e4_filtragem": [
        "Equação de diferenças (scipy.signal.lfilter), com a média tirada antes e devolvida depois",
    ],
    "e4_extras": [
        "Notches do mesmo projeto em outras frequências, aplicados em cascata depois do principal",
    ],
}


@dataclass
class Parametros:
    """Escolhas do usuário na Lista 1. O comentário diz o passo em que cada uma é usada."""

    f1: float = 17.0                  # e1_sinais: frequência da senoide (Hz)
    vpp_senoide: float = 1.0          # e1_sinais
    vpp_ruido: float = 5.0            # e1_sinais
    fs1: float = 1000.0               # e1_sinais: amostragem (Hz)
    periodos: int = 40                # e1_sinais: duração, em períodos da senoide
    semente: int = 42                 # e1_sinais: semente do ruído
    n_bits: int = 6                   # e1_quantizacao
    atraso: int = 15                  # e1_correlacao: atraso de exemplo (amostras)
    janela_media_movel: int = 5       # e1_autocorrelacao: pontos da média móvel
    atrasos_teste: int = 200          # e1_autocorrelacao: atrasos na detecção (amostras)
    periodos_teste: list = field(default_factory=lambda: [4, 40, 400])   # e1_autocorrelacao
    decaimento: float = 0.5           # e2_convolucao: x(t) = exp(−decaimento·t)
    duracao_x: int = 32               # e2_convolucao: 0 ≤ t ≤ duracao_x (T = 1)
    h: list = field(default_factory=lambda: [0, 1.5, 0.75, 0.375, 0.1875, 0.09375, 0.046875, 0.0234375])
    f_s1: float = 750.0               # e3_sinal
    f_s2: float = 2500.0              # e3_sinal
    f_s3: float = 3250.0              # e3_sinal
    fs3: float = 8000.0               # e3_sinal
    duracao3: float = 6.0             # e3_sinal (s)
    n_dft: int = 800                  # e3_espectro: amostras do trecho da DFT
    f_passo: list = field(default_factory=lambda: [750, 760, 800])   # e3_espectro: DFT passo a passo
    freq_corte: float = 1500.0        # e3_projeto (Hz)
    transicao: float = 500.0          # e3_projeto: largura da transição (Hz)
    atenuacao_db: float = 50.0        # e3_projeto: atenuação mínima pedida (dB)
    arquivo_ecg: str = "dados/ECGtest03.txt"   # e4_ecg: relativo à pasta DSP
    duracao4: float = 15.0            # e4_ecg: trecho usado (s)
    fs_novo4: float = 1200.0          # e4_ecg: nova amostragem (Hz)
    f_notch: float = 60.0             # e4_projeto (Hz)
    largura_3db: float = 5.0          # e4_projeto: largura de 3 dB (Hz)
    notches_extras: list = field(default_factory=lambda: [180, 120, 200])   # e4_extras (Hz)


PASSO_DO_PARAMETRO = {
    "f1": "e1_sinais", "vpp_senoide": "e1_sinais", "vpp_ruido": "e1_sinais", "fs1": "e1_sinais",
    "periodos": "e1_sinais", "semente": "e1_sinais", "n_bits": "e1_quantizacao", "atraso": "e1_correlacao",
    "janela_media_movel": "e1_autocorrelacao", "atrasos_teste": "e1_autocorrelacao",
    "periodos_teste": "e1_autocorrelacao", "decaimento": "e2_convolucao", "duracao_x": "e2_convolucao",
    "h": "e2_convolucao", "f_s1": "e3_sinal", "f_s2": "e3_sinal", "f_s3": "e3_sinal", "fs3": "e3_sinal",
    "duracao3": "e3_sinal", "n_dft": "e3_espectro", "f_passo": "e3_espectro", "freq_corte": "e3_projeto",
    "transicao": "e3_projeto", "atenuacao_db": "e3_projeto", "arquivo_ecg": "e4_ecg", "duracao4": "e4_ecg",
    "fs_novo4": "e4_ecg", "f_notch": "e4_projeto", "largura_3db": "e4_projeto", "notches_extras": "e4_extras",
}

ROTULOS = {
    "f1": "Frequência da senoide (Hz)", "vpp_senoide": "Senoide: pico a pico (V)",
    "vpp_ruido": "Ruído: pico a pico (V)", "fs1": "Amostragem (Hz)", "periodos": "Duração (períodos da senoide)",
    "semente": "Semente do ruído", "n_bits": "Número de bits", "atraso": "Atraso de exemplo (amostras)",
    "janela_media_movel": "Média móvel na autocorrelação (pontos)", "atrasos_teste": "Atrasos na detecção (amostras)",
    "periodos_teste": "Durações testadas (períodos; separe com ';')", "decaimento": "x(t) = exp(−a·t): a",
    "duracao_x": "Duração de x (0 ≤ t ≤ ..., T = 1)", "h": "Coeficientes de h (separe com ';')",
    "f_s1": "f1 (Hz)", "f_s2": "f2 (Hz)", "f_s3": "f3 (Hz)", "fs3": "Amostragem (Hz)", "duracao3": "Duração (s)",
    "n_dft": "Amostras do trecho da DFT", "f_passo": "DFT passo a passo: frequências (Hz; ';')",
    "freq_corte": "Fim da banda de passagem (Hz)", "transicao": "Largura da transição (Hz)",
    "atenuacao_db": "Atenuação mínima (dB)", "arquivo_ecg": "Arquivo do ECG (na pasta DSP)",
    "duracao4": "Trecho usado (s)", "fs_novo4": "Nova amostragem (Hz)", "f_notch": "Frequência do notch (Hz)",
    "largura_3db": "Largura de 3 dB (Hz)", "notches_extras": "Notches extras (Hz; ';')",
}


def vetor(v, fmt=".4g"):
    """Vetor numa linha só, separado por vírgulas (o registro quebra a linha na tela)."""
    return ", ".join(f"{x:{fmt}}" for x in v)


def dB(a):
    return 20 * np.log10(np.asarray(a) + 1e-12)


class Lista1:
    """Resultados, figuras e registro de cada passo da Lista 1 (mesmos nomes do ``Analise``)."""

    def __init__(self, parametros=None):
        self.p = parametros or Parametros()
        self.descricao = ""
        self.r = {}
        self.figuras = {k: [] for k in CHAVES}
        self.tabelas = {k: [] for k in CHAVES}
        self.quadros = {k: [] for k in CHAVES}
        self.registro = {k: [] for k in CHAVES}
        self.avisos = {k: [] for k in CHAVES}
        self.acoes = {k: [] for k in CHAVES}
        self.feitos = []
        self.eco = True

    # ------------------------------------------------------------------ controle dos passos
    @staticmethod
    def necessarios(passo):
        """Os passos do mesmo exercício até ``passo`` (inclusive), em ordem."""
        e = EXERCICIO[passo]
        return [c for c in CHAVES[:CHAVES.index(passo) + 1] if EXERCICIO[c] == e]

    def rodar(self, passo):
        faltando = [c for c in self.necessarios(passo)[:-1] if c not in self.feitos]
        if faltando:
            raise RuntimeError(f"antes de '{passo}', rode: {', '.join(faltando)}")
        self.invalidar_a_partir(passo)
        getattr(self, f"_passo_{passo}")()
        self.feitos.append(passo)

    def rodar_tudo(self):
        for c in CHAVES:
            if c not in self.feitos:
                self.rodar(c)

    def invalidar_a_partir(self, passo):
        """Descarta o passo e os seguintes do mesmo exercício."""
        e = EXERCICIO[passo]
        for c in CHAVES[CHAVES.index(passo):]:
            if EXERCICIO[c] != e:
                continue
            for _, fig in self.figuras[c]:
                plt.close(fig)
            self.figuras[c], self.tabelas[c], self.registro[c] = [], [], []
            self.avisos[c], self.acoes[c], self.quadros[c] = [], [], []
            if c in self.feitos:
                self.feitos.remove(c)

    def alterar(self, **novos):
        for nome, valor in novos.items():
            setattr(self.p, nome, valor)
        for passo in sorted({PASSO_DO_PARAMETRO[n] for n in novos}, key=CHAVES.index):
            self.invalidar_a_partir(passo)

    def estado(self, passo):
        if passo not in self.feitos:
            return "nao_rodado"
        if self.acoes[passo]:
            return "acao"
        return "aviso" if self.avisos[passo] else "feito"

    # ------------------------------------------------------------------ gravação (só sob comando)
    def dados_parametros(self, somente_rodados=False):
        return montar_parametros_json(self.p, CHAVES, PASSO_DO_PARAMETRO, self.feitos, somente_rodados,
                                      {"programa": "Lista 1"})

    def salvar_parametros(self, caminho, somente_rodados=False):
        caminho = Path(caminho)
        caminho.parent.mkdir(parents=True, exist_ok=True)
        caminho.write_text(json.dumps(self.dados_parametros(somente_rodados), ensure_ascii=False, indent=2),
                           encoding="utf-8")
        return caminho

    def carregar_parametros(self, caminho):
        """Aplica um arquivo de parâmetros; refaz só os passos afetados. Devolve o que mudou."""
        valores, _ = ler_parametros_json(caminho, Parametros, PASSO_DO_PARAMETRO, "Lista 1")
        mudou = {n: v for n, v in valores.items() if getattr(self.p, n) != v}
        if mudou:
            self.alterar(**mudou)
        return list(mudou)

    def restaurar_padrao(self, passo=None):
        """Volta os parâmetros ao padrão (de um passo, ou todos). Devolve o que mudou."""
        mudou = {n: v for n, v in asdict(Parametros()).items()
                 if (passo is None or PASSO_DO_PARAMETRO[n] == passo) and getattr(self.p, n) != v}
        if mudou:
            self.alterar(**mudou)
        return list(mudou)

    @staticmethod
    def pasta_do_passo(passo):
        """Subpasta nos resultados: 1.1_sinais, 3.3_projeto, 4.4_extras."""
        rotulo = dict((c, r) for c, r, _ in PASSOS)[passo]
        return f"{rotulo.split()[0]}_{passo.split('_', 1)[1]}"

    def arquivos_a_salvar(self, passo):
        # o texto do registro também vai, porque na Lista 1 boa parte do resultado são tabelas e números
        return salvar_passo(self, passo, self.pasta_do_passo(passo), None) + (
            [f"{self.pasta_do_passo(passo)}/resultado.txt"] if passo in self.feitos else [])

    def salvar(self, pasta):
        """Grava as figuras dos passos feitos (uma subpasta por passo) e o parametros.json."""
        pasta = Path(pasta)
        for c in CHAVES:
            if c in self.feitos:
                sub = self.pasta_do_passo(c)
                salvar_passo(self, c, sub, pasta)
                (pasta / sub).mkdir(parents=True, exist_ok=True)
                (pasta / sub / "resultado.txt").write_text("\n".join(self.registro[c]) + "\n", encoding="utf-8")
        self.salvar_parametros(pasta / "parametros.json", somente_rodados=True)

    def _log(self, passo, texto=""):
        self.registro[passo].append(texto)
        if self.eco:
            print(texto)

    def _fig(self, passo, nome, fig):
        self.figuras[passo].append((nome, fig))

    # ================================================================== exercício 1
    def _gerar_x(self, n_periodos):
        """x = x1 + x2 com a duração pedida (sempre com a mesma semente)."""
        p = self.p
        t = np.arange(0, n_periodos / p.f1, 1 / p.fs1)
        x1 = p.vpp_senoide / 2 * np.sin(2 * np.pi * p.f1 * t)
        x2 = np.random.default_rng(seed=p.semente).uniform(-p.vpp_ruido / 2, p.vpp_ruido / 2, size=t.size)
        return t, x1, x2

    def _passo_e1_sinais(self):
        p, P = self.p, "e1_sinais"
        t, x1, x2 = self._gerar_x(p.periodos)
        x = x1 + x2
        A1, A2 = p.vpp_senoide / 2, p.vpp_ruido / 2
        self.r.update(t1=t, x1=x1, x2=x2, x=x, A1=A1, A2=A2)
        self._log(P, f"{len(t)} amostras | {p.periodos} períodos de {p.f1:g} Hz = {len(t) / p.fs1:.3f} s")
        self._log(P, f"x2 -> mín: {x2.min():.3f} V | máx: {x2.max():.3f} V | Vpp medido: {x2.max() - x2.min():.3f} V")
        linhas = []
        for nome, s in [("x1", x1), ("x2", x2), ("x", x)]:
            linhas.append({"Sinal": nome, "Média (V)": du.media(s), "Variância (V²)": du.variancia(s),
                           "Desvio padrão (V)": du.desvio_padrao(s)})
        self._log(P, "\nEstatística (divisão por N):")
        self._log(P, texto_tabela(pd.DataFrame(linhas), 4))
        P_s, P_r = A1 ** 2 / 2, p.vpp_ruido ** 2 / 12
        self._log(P, f"\nValores teóricos: potência da senoide A²/2 = {P_s:.4f} V² | do ruído Vpp²/12 = "
                     f"{P_r:.4f} V² | SNR = {10 * np.log10(P_s / P_r):.1f} dB")
        fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        lim = A1 + A2
        for ax, s, cor, titulo in zip(axs, [x1, x2, x], ["tab:blue", "tab:orange", "tab:green"],
                                      [f"x1: senoide {p.vpp_senoide:g} Vpp, {p.f1:g} Hz",
                                       f"x2: ruído uniforme {p.vpp_ruido:g} Vpp", "x = x1 + x2"]):
            ax.plot(t * 1000, s, color=cor, linewidth=0.8)
            ax.set_title(titulo)
            ax.set_ylabel("Amplitude (V)")
            ax.set_ylim(-lim, lim)
            ax.grid(True, alpha=0.3)
        axs[1].axhline(A2, color="gray", linestyle="--", linewidth=0.8)
        axs[1].axhline(-A2, color="gray", linestyle="--", linewidth=0.8)
        axs[-1].set_xlabel("Tempo (ms)")
        fig.tight_layout()
        self._fig(P, "sinais_x1_x2.png", fig)

    def _passo_e1_quantizacao(self):
        p, r, P = self.p, self.r, "e1_quantizacao"
        x1, t, A1 = r["x1"], r["t1"], r["A1"]
        x1q, delta = du.quantizar(x1, p.n_bits, -A1, A1)
        erro = x1 - x1q
        self._log(P, f"Quantização de x1 com {p.n_bits} bits: {2 ** p.n_bits} níveis, passo Δ = {delta:.4f} V")
        self._log(P, f"Erro máximo: {np.max(np.abs(erro)):.4f} V (teórico: Δ/2 = {delta / 2:.4f} V) | "
                     f"RMS do erro: {np.sqrt(np.mean(erro ** 2)):.4f} V (teórico para erro uniforme: "
                     f"Δ/√12 = {delta / np.sqrt(12):.4f} V)")
        n = min(len(t), int(round(2 / p.f1 * p.fs1)))          # 2 períodos
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        ax1.plot(t[:n] * 1000, x1[:n], label="x1 original")
        ax1.step(t[:n] * 1000, x1q[:n], where="mid", label=f"x1 quantizado ({p.n_bits} bits)")
        ax1.set_title("Quantização de x1 (2 períodos)")
        ax1.set_ylabel("Amplitude (V)")
        ax1.legend(loc="upper right", fontsize=8)
        ax2.plot(t[:n] * 1000, erro[:n], color="tab:red")
        ax2.axhline(delta / 2, color="gray", linestyle="--", linewidth=0.8, label="±Δ/2")
        ax2.axhline(-delta / 2, color="gray", linestyle="--", linewidth=0.8)
        ax2.set_title("Erro de quantização")
        ax2.set_xlabel("Tempo (ms)")
        ax2.set_ylabel("Erro (V)")
        ax2.legend(loc="upper right", fontsize=8)
        for ax in (ax1, ax2):
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        self._fig(P, "x1_quantizado.png", fig)

    def _passo_e1_correlacao(self):
        p, r, P = self.p, self.r, "e1_correlacao"
        x1, x2, x, t = r["x1"], r["x2"], r["x"], r["t1"]
        linhas = []
        for nome, b in [("x1", x1), ("x2", x2), ("x", x), ("−x1", -x1), ("10·x1", 10 * x1)]:
            linhas.append({"x1 com": nome, "Correlação": du.correlacao(x1, b), "Covariância (V²)": du.covariancia(x1, b),
                           "Coef. correlação": du.coef_correlacao(x1, b)})
        self._log(P, texto_tabela(pd.DataFrame(linhas), 4))
        self._log(P, f"\nVariância de x1 = {du.variancia(x1):.4f} V² (= covariância de x1 com x1)")
        x1_at = du.atrasar(x1, p.atraso)
        self._log(P, f"Coef. de correlação de x1 com x1 atrasado {p.atraso} amostras: {du.coef_correlacao(x1, x1_at):.4f}")
        fig, ax = plt.subplots(figsize=(10, 4))
        n = min(len(t), int(round(3 / p.f1 * p.fs1)))
        ax.plot(t[:n] * 1000, x1[:n], label="x1")
        ax.plot(t[:n] * 1000, x1_at[:n], label=f"x1 atrasado {p.atraso} amostras")
        ax.set_title("Atraso de um sinal")
        ax.set_xlabel("Tempo (ms)")
        ax.set_ylabel("Amplitude (V)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")
        fig.tight_layout()
        self._fig(P, "x1_atrasado.png", fig)

    def _passo_e1_autocorrelacao(self):
        p, r, P = self.p, self.r, "e1_autocorrelacao"
        fs = p.fs1
        K = len(r["x"]) // 2                         # atrasos de 0 até metade do sinal
        lags = np.arange(K) / fs * 1000
        R = {n: du.autocorrelacao(r[n], K) for n in ("x1", "x2", "x")}
        self._log(P, f"Autocorrelação com {K} atrasos (0 a {lags[-1]:.0f} ms)")
        self._log(P, f"R_x1[0] = {R['x1'][0]:.4f} V² | R_x2[0] = {R['x2'][0]:.4f} V² | R_x[0] = {R['x'][0]:.4f} V²")
        A1 = r["A1"]
        P_s = A1 ** 2 / 2
        P_r = p.vpp_ruido ** 2 / 12
        self._log(P, f"\nValores verdadeiros: f = {p.f1:g} Hz | A = {A1:g} V | P_sinal = {P_s:.3f} V² | "
                     f"P_ruido = {P_r:.3f} V² | SNR = {10 * np.log10(P_s / P_r):.1f} dB")
        lags_c = np.arange(p.atrasos_teste) / fs * 1000
        R_teo = P_s * np.cos(2 * np.pi * p.f1 * lags_c / 1000)
        linhas, testes = [], {}
        for n_per in p.periodos_teste:
            _, x1_, x2_ = self._gerar_x(n_per)
            R_ = du.autocorrelacao(x1_ + x2_, p.atrasos_teste)
            a = du.analisar_autocorrelacao(R_, fs, p.janela_media_movel)
            testes[n_per] = (R_, a, len(x1_))
            linhas.append({"Períodos": n_per, "N": len(x1_), "Período (ms)": a["k_pico"] / fs * 1000,
                           "f (Hz)": a["freq"], "A (V)": a["amplitude"], "P_sinal (V²)": a["P_sinal"],
                           "P_ruido (V²)": a["P_ruido"], "SNR (dB)": a["snr_db"]})
        self._log(P, "\nDetecção da senoide pela autocorrelação:")
        self._log(P, texto_tabela(pd.DataFrame(linhas), 3))
        # figura 1: autocorrelação dos três sinais
        fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        for ax, n, cor in zip(axs, ("x1", "x2", "x"), ["tab:blue", "tab:orange", "tab:green"]):
            ax.plot(lags, R[n], color=cor)
            ax.axhline(0, color="gray", linewidth=0.8)
            ax.set_title(f"Autocorrelação de {n}")
            ax.set_ylabel("R(k) (V²)")
            ax.grid(True, alpha=0.3)
        axs[-1].set_xlabel("Atraso (ms)")
        fig.tight_layout()
        self._fig(P, "autocorrelacao.png", fig)
        # figura 2: as durações testadas contra a senoide pura
        fig, axs = plt.subplots(len(testes), 1, figsize=(10, 2.7 * len(testes)), sharex=True, sharey=True,
                                squeeze=False)
        for ax, (n_per, (R_, _, N)) in zip(axs[:, 0], testes.items()):
            ax.plot(lags_c, R_, color="tab:green", label="autocorrelação de x")
            ax.plot(lags_c, R_teo, color="tab:blue", linestyle="--", label="senoide pura (teórico)")
            ax.axhline(0, color="gray", linewidth=0.8)
            ax.set_title(f"{n_per} períodos (N = {N} amostras)")
            ax.set_ylabel("R(k) (V²)")
            ax.set_ylim(-4 * P_s, 4 * P_s)              # corta o pico de k = 0
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right", fontsize=8)
        axs[-1, 0].set_xlabel("Atraso (ms)")
        fig.tight_layout()
        self._fig(P, "autocorrelacao_duracoes.png", fig)
        # figura 3: a detecção passo a passo na maior duração
        n_per = max(testes)
        R_, a, _ = testes[n_per]
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(lags_c, R_, color="tab:green", alpha=0.4, label="R(k) de x")
        ax.plot(lags_c, a["S"], color="tab:green", label=f"R(k) suavizado (média móvel {p.janela_media_movel})")
        ax.axvspan(a["k_ini"] / fs * 1000, a["k_fim"] / fs * 1000, color="gold", alpha=0.3, label="1º lóbulo positivo")
        ax.axvline(a["k_pico"] / fs * 1000, color="red", linestyle="--",
                   label=f"período = {a['k_pico'] / fs * 1000:.0f} ms → f = {a['freq']:.2f} Hz")
        ax.axhline(a["P_sinal"], color="purple", linestyle=":",
                   label=f"P_sinal = {a['P_sinal']:.3f} V² → A = {a['amplitude']:.3f} V")
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set_ylim(-2.4 * P_s, 3.2 * P_s)
        ax.set_title(f"Detecção da senoide pela autocorrelação ({n_per} períodos)")
        ax.set_xlabel("Atraso (ms)")
        ax.set_ylabel("R(k) (V²)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        self._fig(P, "deteccao.png", fig)

    # ================================================================== exercício 2
    def _passo_e2_convolucao(self):
        p, P = self.p, "e2_convolucao"
        t = np.arange(0, p.duracao_x + 1)            # T = 1
        x = np.exp(-p.decaimento * t)
        h = np.asarray(p.h, dtype=float)
        y = du.convolucao(x, h)
        ty = np.arange(len(y))
        self._log(P, f"x: {len(x)} amostras | h: {len(h)} amostras | y: {len(y)} amostras (N + M − 1)")
        self._log(P, f"\nx ({len(x)} amostras):")
        self._log(P, vetor(x, ".3e"))
        self._log(P, f"\ny ({len(y)} amostras):")
        self._log(P, vetor(y, ".3e"))
        fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        for ax, (tt, v, titulo) in zip(axs, [(t, x, f"Entrada x(t) = exp(−{p.decaimento:g}·t)"),
                                             (np.arange(len(h)), h, "Resposta ao impulso h(t)"),
                                             (ty, y, "Saída y(t) = x(t) * h(t)")]):
            ax.stem(tt, v)
            ax.set_title(titulo)
            ax.grid(True, alpha=0.3)
        axs[-1].set_xlabel("t (amostras)")
        fig.tight_layout()
        self._fig(P, "x_h_y.png", fig)

    # ================================================================== exercício 3
    def _passo_e3_sinal(self):
        p, P = self.p, "e3_sinal"
        fs = p.fs3
        freqs = [p.f_s1, p.f_s2, p.f_s3]
        t = np.arange(0, p.duracao3, 1 / fs)
        S = sum(np.sin(2 * np.pi * f * t) for f in freqs)
        # período da soma: 1 / MDC das frequências (inteiras); se não forem inteiras, 4 ms
        T_S = 1 / gcd(*[int(round(f)) for f in freqs]) if all(float(f).is_integer() for f in freqs) else 0.004
        T_S = min(T_S, 0.010)
        self.r.update(t3=t, S=S, freqs3=freqs, T_S=T_S)
        self._log(P, f"S: {len(S)} amostras | duração: {len(S) / fs:g} s | fs = {fs:g} Hz")
        self._log(P, f"Nyquist: {fs / 2:g} Hz -> maior frequência do sinal: {max(freqs):g} Hz"
                  + ("" if max(freqs) < fs / 2 else "  (ACIMA de Nyquist: vai aparecer rebatida)"))
        self._log(P, "Períodos de cada senoide na duração: " +
                  " | ".join(f"{f:g} Hz: {f * p.duracao3:g}" for f in freqs))
        self._log(P, f"Período da soma: {T_S * 1000:g} ms")
        if max(freqs) >= fs / 2:
            self.avisos[P].append("uma das frequências está acima de Nyquist")
        fs_cont = 1_000_000
        t_cont = np.arange(0, T_S, 1 / fs_cont)
        n_jan = int(round(T_S * fs))
        fig, axs = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
        curvas = [(np.sin(2 * np.pi * f * t_cont), np.sin(2 * np.pi * f * t[:n_jan]), f"s{k + 1}: {f:g} Hz")
                  for k, f in enumerate(freqs)]
        curvas.append((sum(c[0] for c in curvas), S[:n_jan], "S = s1 + s2 + s3"))
        for ax, (cont, amostras, nome) in zip(axs, curvas):
            ax.plot(t_cont * 1000, cont, color="tab:blue", label="contínuo (1 MHz)")
            ax.plot(t[:n_jan] * 1000, amostras, "o", color="tab:red", markersize=4, label=f"amostras ({fs:g} Hz)")
            ax.set_title(nome)
            ax.set_ylabel("Amplitude")
            ax.grid(True, alpha=0.3)
        axs[0].legend(loc="upper right", fontsize=8)
        axs[-1].set_xlabel("Tempo (ms)")
        fig.tight_layout()
        self._fig(P, "senoides_continuas.png", fig)
        n10 = int(0.010 * fs)
        t_c10 = np.arange(0, 0.010, 1 / fs_cont)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(t_c10 * 1000, sum(np.sin(2 * np.pi * f * t_c10) for f in freqs), color="tab:red", linewidth=1,
                label="S contínuo")
        ax.plot(t[:n10] * 1000, S[:n10], marker="o", markersize=3, label=f"S amostrado ({fs:g} Hz), pontos ligados por retas")
        ax.axvspan(T_S * 1000, 2 * T_S * 1000, color="gold", alpha=0.2, label=f"1 período de S ({T_S * 1000:g} ms)")
        ax.set_title("Sinal S (primeiros 10 ms)")
        ax.set_xlabel("Tempo (ms)")
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        self._fig(P, "sinal_S.png", fig)

    def _passo_e3_espectro(self):
        p, r, P = self.p, self.r, "e3_espectro"
        fs, S = p.fs3, r["S"]
        freqs_fft = np.fft.rfftfreq(len(S), 1 / fs)
        amp_fft = np.abs(np.fft.rfft(S)) / (len(S) / 2)
        n = min(p.n_dft, len(S))
        f_trecho, a_trecho = du.dft_amplitude(S[:n], fs)
        self._log(P, f"FFT do sinal inteiro: {len(S)} amostras | resolução {fs / len(S):.3f} Hz")
        self._log(P, f"DFT de um trecho: {n} amostras | resolução {fs / n:g} Hz")
        picos = [(f, a) for f, a in zip(freqs_fft, amp_fft) if a > 0.1]
        self._log(P, "\nPicos da FFT (amplitude > 0,1):")
        self._log(P, texto_tabela(pd.DataFrame({"Frequência (Hz)": [f for f, _ in picos],
                                                "Amplitude": [a for _, a in picos]}), 3))
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        ax1.stem(f_trecho, a_trecho, markerfmt=" ")
        ax1.set_title(f"Espectro de S: DFT de um trecho ({n} amostras, resolução {fs / n:g} Hz)")
        ax2.plot(freqs_fft, amp_fft)
        ax2.set_title(f"Espectro de S: FFT do sinal inteiro ({len(S)} amostras, resolução {fs / len(S):.3f} Hz)")
        ax2.set_xlabel("Frequência (Hz)")
        for ax in (ax1, ax2):
            ax.set_ylabel("Amplitude")
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        self._fig(P, "espectro_S.png", fig)
        for f in p.f_passo:
            self._fig(P, f"dft_{f:g}Hz.png", self._grafico_dft(S[:n], fs, f, 64))
            amp = du.dft_passo_a_passo(S[:n], fs, f)[-1]
            self._log(P, f"DFT passo a passo em {f:g} Hz: amplitude = {amp:.3f}")

    @staticmethod
    def _grafico_dft(x, fs, f, n_zoom):
        ref_cos, ref_sin, prod_cos, prod_sin, C_acum, D_acum, amp = du.dft_passo_a_passo(x, fs, f)
        n = np.arange(len(x))
        nz = n[:n_zoom]
        fig, axs = plt.subplots(3, 1, figsize=(10, 9))
        axs[0].plot(nz, x[:n_zoom], "o-", markersize=3, label="S")
        axs[0].plot(nz, ref_sin[:n_zoom], "o-", markersize=3, color="tab:red", label=f"sen de teste ({f:g} Hz)")
        axs[0].set_title(f"1) Sinal S e senoide de teste de {f:g} Hz (primeiras {n_zoom} amostras)")
        axs[1].plot(nz, prod_sin[:n_zoom], "o-", markersize=3, color="tab:purple", label="S · sen")
        axs[1].axhline(np.mean(prod_sin), color="black", linestyle="--",
                       label=f"média de S·sen em todas as amostras = {np.mean(prod_sin):.3f}")
        axs[1].set_title(f"2) Produto S · sen({f:g} Hz) amostra a amostra")
        axs[2].plot(n, C_acum, label="C (soma acumulada de S·cos)")
        axs[2].plot(n, D_acum, label="D (soma acumulada de S·sen)")
        axs[2].set_title(f"3) Somas acumuladas ao longo das {len(x)} amostras -> amplitude = {amp:.3f}")
        axs[2].set_xlabel("n (amostra)")
        for ax in axs:
            ax.axhline(0, color="gray", linewidth=0.8)
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        return fig

    def _passo_e3_projeto(self):
        p, P = self.p, "e3_projeto"
        fs = p.fs3
        fir = du.projetar_fir_janela(p.freq_corte, p.transicao, fs)
        h, N = fir["h"], fir["N"]
        self.r["h_fir"] = h
        self._log(P, f"Filtro FIR: fs = {fs:g} Hz | banda de passagem até {p.freq_corte:g} Hz | transição de "
                     f"{p.transicao:g} Hz")
        self._log(P, f"Janela de Hamming: N = ⌈3,3 / {p.transicao / fs:.4f}⌉ = {N} coeficientes | corte (meio da "
                     f"transição) = {fir['fc'] * fs:g} Hz ({fir['fc']:.4f} normalizado)")
        self._log(P, f"\nCoeficientes h ({N}, simétricos):")
        self._log(P, vetor(h, ".5f"))
        f_teste = np.arange(0, fs / 2 + 1, 1)
        g = du.resposta_frequencia(h, fs, f_teste)
        passagem = f_teste <= p.freq_corte
        rejeicao = f_teste >= p.freq_corte + p.transicao
        g_min, g_max = g[passagem].min(), g[passagem].max()
        aten = dB(g[rejeicao].max())
        ok = aten < -p.atenuacao_db
        self._log(P, f"\nRipple na banda de passagem: ganho entre {g_min:.4f} e {g_max:.4f} "
                     f"({dB(g_min):+.3f} a {dB(g_max):+.3f} dB)")
        self._log(P, f"Banda de rejeição (a partir de {p.freq_corte + p.transicao:g} Hz): pior caso {aten:.1f} dB "
                     f"(pedido: < −{p.atenuacao_db:g} dB) -> {'OK' if ok else 'NÃO atende'}")
        if not ok:
            self.avisos[P].append(f"a atenuação ({aten:.1f} dB) não atende −{p.atenuacao_db:g} dB: a janela de "
                                  "Hamming garante cerca de −53 dB")
        n_eixo = np.arange(N) - (N - 1) // 2
        fig, axs = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
        axs[0].stem(n_eixo, fir["hD"], markerfmt=".")
        axs[0].set_title(f"hD(n): passa-baixas ideal truncado em N = {N} (= janela retangular), corte em "
                         f"{fir['fc'] * fs:g} Hz")
        axs[1].stem(n_eixo, fir["w"], linefmt="tab:orange", markerfmt=".")
        axs[1].set_title(f"w(n): janela de Hamming (N = {N})")
        axs[2].stem(n_eixo, h, linefmt="tab:green", markerfmt=".")
        axs[2].set_title("h(n) = hD(n) · w(n)")
        axs[2].set_xlabel("n (posição em relação ao centro do filtro)")
        for ax in axs:
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        self._fig(P, "metodo_janela.png", fig)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        ax1.plot(f_teste, g, color="tab:purple")
        ax1.set_ylabel("Ganho")
        ax1.set_title("Resposta em frequência do FIR |H(f)|")
        ax2.plot(f_teste, dB(g), color="tab:purple")
        ax2.axhline(-p.atenuacao_db, color="tab:red", linestyle="--", linewidth=0.8, label=f"−{p.atenuacao_db:g} dB")
        ax2.set_ylim(-100, 5)
        ax2.set_ylabel("Ganho (dB)")
        ax2.set_xlabel("Frequência (Hz)")
        for ax in (ax1, ax2):
            ax.axvspan(0, p.freq_corte, color="tab:green", alpha=0.08, label="banda de passagem")
            ax.axvspan(p.freq_corte, p.freq_corte + p.transicao, color="gold", alpha=0.2, label="transição")
            ax.grid(True, alpha=0.3)
        ax2.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        self._fig(P, "resposta_fir.png", fig)

    def _passo_e3_filtragem(self):
        p, r, P = self.p, self.r, "e3_filtragem"
        fs, S, h, freqs, T_S = p.fs3, r["S"], r["h_fir"], r["freqs3"], r["T_S"]
        y = du.convolucao(S, h)
        t, ty, th = r["t3"], np.arange(len(y)) / fs, np.arange(len(h)) / fs
        self._log(P, f"S: {len(S)} amostras | h: {len(h)} | y: {len(y)} amostras")
        nS = int(0.015 * fs)
        fig, axs = plt.subplots(3, 1, figsize=(10, 9), sharex=True, sharey=True)
        axs[0].plot(t[:nS] * 1000, S[:nS], "o-", markersize=3)
        axs[0].set_title("a) Sinal original S")
        axs[1].stem(th * 1000, h)
        axs[1].set_title(f"b) Filtro FIR h (resposta ao impulso, {len(h)} coeficientes)")
        axs[2].plot(ty[:nS] * 1000, y[:nS], "o-", markersize=3, color="tab:green")
        axs[2].set_title("c) Saída y = S * h")
        axs[2].set_xlabel("Tempo (ms)")
        fim_trans = (len(h) - 1) / fs * 1000
        Tms = T_S * 1000
        axs[0].axvspan(0, Tms, color="gold", alpha=0.2, label=f"1º período ({Tms:g} ms)")
        axs[2].axvspan(0, fim_trans, color="tab:red", alpha=0.2, label=f"transitório ({len(h) - 1} amostras)")
        axs[2].axvspan(fim_trans, fim_trans + Tms, color="gold", alpha=0.2, label="1º período depois dele")
        for ax in axs:
            ax.set_ylabel("Amplitude")
            ax.grid(True, alpha=0.3)
        axs[0].legend(loc="upper right", fontsize=8)
        axs[2].legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        self._fig(P, "filtragem_tempo.png", fig)
        n = min(p.n_dft, len(S) - len(h))
        ini = len(h) - 1                              # pula o transitório
        fS, aS = du.dft_amplitude(S[:n], fs)
        fy, ay = du.dft_amplitude(y[ini:ini + n], fs)
        linhas = []
        for f in freqs:
            k = int(round(f * n / fs))
            linhas.append({"Frequência (Hz)": f, "Amplitude em S": aS[k], "Amplitude em y": ay[k],
                           "Ganho previsto |H(f)|": du.resposta_frequencia(h, fs, [f])[0]})
        self._log(P, f"\nAmplitudes ({n} amostras, depois do transitório) e ganho previsto pelo filtro:")
        self._log(P, texto_tabela(pd.DataFrame(linhas), 4))
        fH = np.arange(0, fs / 2 + 1, 10)
        H = du.resposta_frequencia(h, fs, fH)
        fig, axs = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
        axs[0].stem(fS, aS, markerfmt=" ", basefmt=" ")
        axs[0].set_title(f"a) Espectro de S ({n} amostras)")
        axs[1].stem(fy, ay, markerfmt=" ", basefmt=" ", linefmt="tab:green")
        axs[1].set_title(f"b) Espectro de y ({n} amostras, depois do transitório)")
        axs[2].plot(fS, aS, color="tab:blue", alpha=0.35, label="S")
        axs[2].plot(fy, ay, color="tab:green", alpha=0.8, label="y")
        axs[2].plot(fH, H, color="tab:purple", label="|H(f)| do filtro")
        axs[2].set_title("c) Superposição: espectros de S e de y, e a resposta do filtro")
        axs[2].set_xlabel("Frequência (Hz)")
        axs[2].legend(loc="upper right", fontsize=8)
        for ax in axs:
            ax.set_ylabel("Amplitude / ganho")
            ax.set_ylim(0, 1.15)
            ax.grid(True, alpha=0.3)
        for f in freqs:
            axs[2].axvline(f, color="tab:red", linestyle="--", linewidth=0.8)
        fig.tight_layout()
        self._fig(P, "espectros_S_y_H.png", fig)

    # ================================================================== exercício 4
    def _passo_e4_ecg(self):
        p, P = self.p, "e4_ecg"
        caminho = Path(p.arquivo_ecg)
        caminho = caminho if caminho.is_absolute() else RAIZ / caminho
        dados = np.loadtxt(caminho)
        t, ecg = dados[:, 0], dados[:, 1]
        fs = 1 / (t[1] - t[0])
        self._log(P, f"Arquivo: {caminho.name} | {len(ecg)} amostras | fs = {fs:.0f} Hz | duração = {len(ecg) / fs:.2f} s")
        n = int(round(p.duracao4 * fs))
        t, ecg = t[:n], ecg[:n]
        self._log(P, f"Trecho usado: {len(ecg)} amostras ({len(ecg) / fs:.2f} s) | mín = {ecg.min():.2f} | "
                     f"máx = {ecg.max():.2f} | média = {ecg.mean():.2f}")
        razao = Fraction(int(round(p.fs_novo4)), int(round(fs)))
        media = np.mean(ecg)
        ecg_novo = signal.resample_poly(ecg - media, razao.numerator, razao.denominator, padtype="line") + media
        fs_novo = fs * razao.numerator / razao.denominator
        t_novo = np.arange(len(ecg_novo)) / fs_novo
        self._log(P, f"Reamostrado: × {razao.numerator} / {razao.denominator} -> {len(ecg_novo)} amostras a "
                     f"{fs_novo:.0f} Hz")
        self.r.update(t4=t, ecg=ecg, fs4=fs, ecg_novo=ecg_novo, t_novo=t_novo, fs_novo=fs_novo, media4=media)
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(t, ecg, linewidth=0.6)
        ax.set_title(f"{caminho.stem}: {p.duracao4:g} s iniciais")
        ax.set_xlabel("Tempo (s)")
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        self._fig(P, "ecg_original.png", fig)
        jo = (t >= 0.8) & (t <= 1.0)
        jn = (t_novo >= 0.8) & (t_novo <= 1.0)
        base = np.floor(min(ecg[jo].min(), ecg_novo[jn].min()))
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True, sharey=True)
        ax1.stem(t[jo], ecg[jo], bottom=base, basefmt=" ")
        ax1.set_title(f"Original ({fs:.0f} Hz): {jo.sum()} amostras em 0,2 s")
        ax2.stem(t_novo[jn], ecg_novo[jn], bottom=base, basefmt=" ", linefmt="tab:orange")
        ax2.set_title(f"Reamostrado ({fs_novo:.0f} Hz): {jn.sum()} amostras em 0,2 s")
        ax2.set_xlabel("Tempo (s)")
        for ax in (ax1, ax2):
            ax.set_ylabel("Amplitude")
            ax.set_ylim(bottom=base)
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        self._fig(P, "ecg_reamostrado_janela.png", fig)
        fo, Ao = du.espectro(ecg, fs)
        fn, An = du.espectro(ecg_novo, fs_novo)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        ax1.plot(fn, dB(An), color="tab:orange", linewidth=0.8, label=f"reamostrado ({fs_novo:.0f} Hz)")
        ax1.plot(fo, dB(Ao), color="tab:blue", linewidth=0.8, alpha=0.7, label=f"original ({fs:.0f} Hz)")
        ax1.axvline(fs / 2, color="tab:red", linestyle="--", linewidth=1, label=f"Nyquist original ({fs / 2:.0f} Hz)")
        ax1.axvline(fs_novo / 2, color="gray", linestyle="--", linewidth=1, label=f"Nyquist novo ({fs_novo / 2:.0f} Hz)")
        ax1.set_title("Espectro do ECG antes e depois da reamostragem (dB)")
        ax1.set_ylabel("Amplitude (dB)")
        ax1.set_ylim(-140, 10)
        ax1.legend(loc="upper right", fontsize=8)
        ax2.plot(fo[fo <= 100], Ao[fo <= 100], color="tab:blue", linewidth=1.5, label="original")
        ax2.plot(fn[fn <= 100], An[fn <= 100], color="tab:orange", linewidth=0.8, linestyle="--", label="reamostrado")
        ax2.set_title("Zoom de 0 a 100 Hz (escala linear): os dois espectros devem coincidir")
        ax2.set_ylabel("Amplitude")
        ax2.legend(loc="upper right", fontsize=8)
        for ax in (ax1, ax2):
            ax.set_xlabel("Frequência (Hz)")
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        self._fig(P, "ecg_espectro_reamostragem.png", fig)

    def _passo_e4_projeto(self):
        p, r, P = self.p, self.r, "e4_projeto"
        fs = r["fs_novo"]
        theta = 2 * np.pi * p.f_notch / fs
        raio = 1 - np.pi * p.largura_3db / fs
        zero1 = np.cos(theta) + 1j * np.sin(theta)
        polo1 = raio * zero1
        b, a = du.projetar_notch(p.f_notch, p.largura_3db, fs)
        num = du.expandir([zero1, np.conj(zero1)])
        self.r.update(b4=b, a4=a)
        self._log(P, f"Notch: {p.f_notch:g} Hz | largura de 3 dB = {p.largura_3db:g} Hz | fs = {fs:.0f} Hz")
        self._log(P, f"Ângulo θ = 2π·{p.f_notch:g}/{fs:.0f} = {theta:.4f} rad ({np.degrees(theta):.1f}°) | "
                     f"raio dos polos r = 1 − π·{p.largura_3db:g}/{fs:.0f} = {raio:.4f}")
        self._log(P, f"Zeros: {zero1:.4f} e {np.conj(zero1):.4f}")
        self._log(P, f"Polos: {polo1:.4f} e {np.conj(polo1):.4f}")
        self._log(P, f"Numerador (sem K): {np.round(num, 8)} | fórmula [1, −2cos θ, 1]")
        self._log(P, f"Denominador: {np.round(a, 8)} | fórmula [1, −2r·cos θ, r²]")
        self._log(P, f"K = soma(a) / soma(num) = {b[0]:.6f} (ganho 1 em 0 Hz)")

        def termo(c, txt, primeiro=False):
            return f"{c:.6f}{txt}" if primeiro else f" {'-' if c < 0 else '+'} {abs(c):.6f}{txt}"
        num_txt = "".join(termo(c, "" if k == 0 else f"·z^-{k}", k == 0) for k, c in enumerate(b))
        den_txt = "".join(termo(c, "" if k == 0 else f"·z^-{k}", k == 0) for k, c in enumerate(a))
        self._log(P, "\nFunção de transferência:")
        self._log(P, f"H(z) = ({num_txt}) / ({den_txt})")
        eq = "".join(termo(c, "·x[n]" if k == 0 else f"·x[n-{k}]", k == 0) for k, c in enumerate(b))
        eq += "".join(termo(-c, f"·y[n-{k}]") for k, c in enumerate(a) if k > 0)
        self._log(P, f"\nEquação de diferenças:\ny[n] = {eq}")
        f_H = np.arange(0, fs / 2 + 0.1, 0.1)
        H = du.resposta_frequencia(b, fs, f_H) / du.resposta_frequencia(a, fs, f_H)
        abaixo = f_H[H < 1 / np.sqrt(2)]
        perto = lambda f: H[np.argmin(np.abs(f_H - f))]
        self._log(P, "\nMedidas da resposta em frequência:")
        self._log(P, f"Ganho em {p.f_notch:g} Hz: {perto(p.f_notch):.2e}; largura de 3 dB medida: "
                     f"{abaixo.max() - abaixo.min():.1f} Hz ({abaixo.min():.1f} a {abaixo.max():.1f} Hz)")
        self._log(P, f"Ganho em 0 Hz: {H[0]:.4f}; em {2 * p.f_notch:g} Hz: {perto(2 * p.f_notch):.4f}; em "
                     f"{3 * p.f_notch:g} Hz: {perto(3 * p.f_notch):.4f}")
        # polos e zeros
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
        ang = np.linspace(0, 2 * np.pi, 1000)
        for ax, titulo in [(ax1, "Plano Z completo"), (ax2, f"Zoom perto de {p.f_notch:g} Hz")]:
            ax.plot(np.cos(ang), np.sin(ang), color="gray", linewidth=1, label="círculo unitário")
            ax.axhline(0, color="gray", linewidth=0.5)
            ax.axvline(0, color="gray", linewidth=0.5)
            ax.plot([zero1.real] * 2, [zero1.imag, -zero1.imag], "o", markersize=10, markerfacecolor="none",
                    markeredgewidth=2, color="tab:blue", label="zeros")
            ax.plot([polo1.real] * 2, [polo1.imag, -polo1.imag], "x", markersize=10, markeredgewidth=2,
                    color="tab:red", label="polos")
            ax.set_aspect("equal")
            ax.grid(True, alpha=0.3)
            ax.set_xlabel("Parte real")
            ax.set_ylabel("Parte imaginária")
            ax.set_title(titulo)
        ax1.set_xlim(-1.3, 1.3)
        ax1.set_ylim(-1.3, 1.3)
        for f, txt in [(0, "0 Hz"), (fs / 4, f"{fs / 4:.0f} Hz"), (fs / 2, f"{fs / 2:.0f} Hz (Nyquist)")]:
            aa = 2 * np.pi * f / fs
            ax1.annotate(txt, (np.cos(aa), np.sin(aa)), textcoords="offset points", xytext=(5, 5), fontsize=8)
        ax1.plot([0, zero1.real], [0, zero1.imag], "--", color="tab:blue", linewidth=0.8)
        ax1.legend(loc="lower left", fontsize=8)
        ax2.set_xlim(zero1.real - 0.08, zero1.real + 0.05)
        ax2.set_ylim(zero1.imag - 0.08, zero1.imag + 0.05)
        ax2.annotate("zero (raio 1)", (zero1.real, zero1.imag), textcoords="offset points", xytext=(8, 4),
                     fontsize=8, color="tab:blue")
        ax2.annotate(f"polo (raio {raio:.3f})", (polo1.real, polo1.imag), textcoords="offset points",
                     xytext=(8, -12), fontsize=8, color="tab:red")
        fig.tight_layout()
        self._fig(P, "polos_zeros.png", fig)
        # resposta em frequência
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8))
        ax1.plot(f_H, dB(H))
        ax1.set_title("Resposta em frequência do notch (dB)")
        ax1.set_ylabel("Ganho (dB)")
        ax1.set_ylim(-60, 5)
        z = (f_H >= p.f_notch - 30) & (f_H <= p.f_notch + 30)
        ax2.plot(f_H[z], H[z])
        ax2.axhline(1 / np.sqrt(2), color="tab:red", linestyle="--", linewidth=0.8, label="−3 dB (0,707)")
        ax2.axvspan(p.f_notch - p.largura_3db / 2, p.f_notch + p.largura_3db / 2, color="gold", alpha=0.25,
                    label=f"especificação: {p.f_notch - p.largura_3db / 2:g} a {p.f_notch + p.largura_3db / 2:g} Hz")
        ax2.set_title(f"Zoom de {p.f_notch - 30:g} a {p.f_notch + 30:g} Hz (escala linear)")
        ax2.set_ylabel("Ganho")
        ax2.legend(loc="lower left", fontsize=8)
        for ax in (ax1, ax2):
            ax.set_xlabel("Frequência (Hz)")
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        self._fig(P, "resposta_notch.png", fig)

    def _passo_e4_filtragem(self):
        p, r, P = self.p, self.r, "e4_filtragem"
        ecg_novo, t_novo, fs_novo, media = r["ecg_novo"], r["t_novo"], r["fs_novo"], r["media4"]
        filtrado = du.filtro_iir(r["b4"], r["a4"], ecg_novo - media) + media
        r["ecg_filtrado"] = filtrado
        fo, Ao = du.espectro(r["ecg"], r["fs4"])
        ff, Af = du.espectro(filtrado, fs_novo)
        fn, An = du.espectro(ecg_novo, fs_novo)
        s = lambda f_, A_, f: dB(A_[(f_ > f - 1) & (f_ < f + 1)].max())
        self._log(P, f"Pico em {p.f_notch:g} Hz: antes {s(fn, An, p.f_notch):.1f} dB -> depois {s(ff, Af, p.f_notch):.1f} dB")
        fig, axs = plt.subplots(3, 1, figsize=(12, 10))
        axs[0].plot(t_novo, ecg_novo, linewidth=0.5, label="original (reamostrado)")
        axs[0].plot(t_novo, filtrado, linewidth=0.5, label=f"filtrado (notch {p.f_notch:g} Hz)")
        axs[0].set_title(f"ECG: {p.duracao4:g} s")
        j = t_novo <= 3
        axs[1].plot(t_novo[j], ecg_novo[j], linewidth=0.8, label="original")
        axs[1].plot(t_novo[j], filtrado[j], linewidth=1.2, label="filtrado")
        axs[1].set_title("Primeiros 3 s")
        j2 = (t_novo >= 0.8) & (t_novo <= 1.0)
        axs[2].plot(t_novo[j2], ecg_novo[j2], "o-", markersize=2, linewidth=0.8, label="original")
        axs[2].plot(t_novo[j2], filtrado[j2], "o-", markersize=2, linewidth=1.2, label="filtrado")
        axs[2].set_title("Zoom de 0,8 a 1,0 s")
        axs[2].set_xlabel("Tempo (s)")
        for ax in axs:
            ax.set_ylabel("Amplitude")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        self._fig(P, "ecg_filtrado_tempo.png", fig)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        ax1.plot(fo, dB(Ao), color="tab:blue", linewidth=0.7, label=f"original ({r['fs4']:.0f} Hz)")
        ax1.plot(ff, dB(Af), color="tab:orange", linewidth=0.7, alpha=0.8,
                 label=f"reamostrado ({fs_novo:.0f} Hz) + notch")
        ax1.set_title("Espectro do ECG: original × final (dB)")
        ax1.set_ylim(-120, 10)
        zo = (fo >= p.f_notch - 20) & (fo <= p.f_notch + 20)
        zf = (ff >= p.f_notch - 20) & (ff <= p.f_notch + 20)
        ax2.plot(fo[zo], dB(Ao[zo]), color="tab:blue", linewidth=1, label="original")
        ax2.plot(ff[zf], dB(Af[zf]), color="tab:orange", linewidth=1, label="final")
        ax2.axvspan(p.f_notch - p.largura_3db, p.f_notch + p.largura_3db, color="gold", alpha=0.25,
                    label=f"{p.f_notch:g} ± {p.largura_3db:g} Hz")
        ax2.set_title(f"Zoom de {p.f_notch - 20:g} a {p.f_notch + 20:g} Hz")
        for ax in (ax1, ax2):
            ax.set_xlabel("Frequência (Hz)")
            ax.set_ylabel("Amplitude (dB)")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        self._fig(P, "ecg_espectro_final.png", fig)

    def _passo_e4_extras(self):
        p, r, P = self.p, self.r, "e4_extras"
        fs, media, t = r["fs_novo"], r["media4"], r["t_novo"]
        so_principal = r["ecg_filtrado"]
        cascata = so_principal.copy()
        for f0 in p.notches_extras:
            b_n, a_n = du.projetar_notch(f0, p.largura_3db, fs)
            cascata = du.filtro_iir(b_n, a_n, cascata - media) + media
        rotulo = f"notch {p.f_notch:g} + " + " + ".join(f"{f:g}" for f in p.notches_extras) + " Hz"
        fn, An = du.espectro(r["ecg_novo"], fs)
        f1_, A1_ = du.espectro(so_principal, fs)
        f2_, A2_ = du.espectro(cascata, fs)
        s = lambda f_, A_, f: dB(A_[(f_ > f - 1) & (f_ < f + 1)].max())
        linhas = [{"Frequência (Hz)": f, "Original (dB)": s(fn, An, f), f"Só {p.f_notch:g} Hz (dB)": s(f1_, A1_, f),
                   "Com os extras (dB)": s(f2_, A2_, f)}
                  for f in sorted({p.f_notch, *p.notches_extras})]
        self._log(P, f"Cascata: {rotulo} (todos com largura de {p.largura_3db:g} Hz)")
        self._log(P, texto_tabela(pd.DataFrame(linhas), 1))
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        j = (t >= 0.8) & (t <= 1.0)
        ax1.plot(t[j], r["ecg_novo"][j], linewidth=0.6, color="tab:gray", label="original")
        ax1.plot(t[j], so_principal[j], linewidth=1, label=f"notch {p.f_notch:g} Hz")
        ax1.plot(t[j], cascata[j], linewidth=1.5, color="tab:green", label=rotulo)
        ax1.set_title("ECG de 0,8 a 1,0 s")
        ax1.set_xlabel("Tempo (s)")
        ax1.set_ylabel("Amplitude")
        ax1.legend(loc="upper right", fontsize=8)
        ax2.plot(f1_, dB(A1_), linewidth=0.7, label=f"notch {p.f_notch:g} Hz")
        ax2.plot(f2_, dB(A2_), linewidth=0.7, color="tab:green", alpha=0.8, label=rotulo)
        ax2.set_xlim(0, fs / 2)
        ax2.set_ylim(-120, 0)
        ax2.set_title("Espectro (dB)")
        ax2.set_xlabel("Frequência (Hz)")
        ax2.set_ylabel("Amplitude (dB)")
        ax2.legend(loc="upper right", fontsize=8)
        for ax in (ax1, ax2):
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        self._fig(P, "ecg_notches_extras.png", fig)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7))
        ax1.plot(t, cascata, linewidth=0.7, color="tab:green")
        ax1.set_title(f"ECG corrigido ({rotulo}): {p.duracao4:g} s")
        j3 = t <= 3
        ax2.plot(t[j3], cascata[j3], linewidth=1, color="tab:green")
        ax2.set_title("Primeiros 3 s")
        ax2.set_xlabel("Tempo (s)")
        for ax in (ax1, ax2):
            ax.set_ylabel("Amplitude")
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        self._fig(P, "ecg_corrigido.png", fig)
