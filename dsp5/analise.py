"""Análise do ECG em passos, na mesma ordem do menu lateral da interface.

Organização:
- ``Parametros``: tudo o que o usuário pode escolher (na interface, os campos da direita).
- ``Analise``: guarda os resultados de cada passo, as figuras, as tabelas e o registro
  (o que antes saía só no terminal). Cada passo usa apenas resultados dos anteriores.
- Mudar um parâmetro invalida o passo em que ele é usado pela primeira vez e todos os
  seguintes: a interface nunca mostra um resultado de uma configuração antiga.
- Sessão: um arquivo .json ao lado do arquivo de dados guarda a descrição, os parâmetros
  e as decisões manuais de rejeição. Abrir o mesmo registro de novo devolve tudo como
  estava (a análise fica reproduzível).

O main.py roda todos os passos de uma vez; a interface roda um passo por vez.
"""

import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
import pandas as pd

# O dsp_utils.py fica na raiz do repositório (compartilhado com os outros exercícios).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from item_a import utils as utils_a  # noqa: E402  (imports depois do ajuste do caminho)
from item_b import utils as utils_b  # noqa: E402
from item_c import utils as utils_c  # noqa: E402
from item_d import utils as utils_d  # noqa: E402
from item_e import utils as utils_e  # noqa: E402
from item_f import utils as utils_f  # noqa: E402
from item_g import utils as utils_g  # noqa: E402

# (chave, rótulo no menu): a ordem é a ordem de processamento
PASSOS = [
    ("carregar", "1  Carregar arquivo"),
    ("inspecao", "2  Inspeção"),
    ("rede", "3  Filtro da rede"),
    ("interpolacao", "4  Interpolação"),
    ("deteccao", "5  Detecção"),
    ("batimentos", "6  Batimentos e RR"),
    ("rejeicao", "7  Rejeição"),
    ("promediacao", "8  Promediação"),
    ("qrs_qt", "9  QRS e QT"),
    ("vfc_tempo", "10 Variabilidade: tempo"),
    ("vfc_frequencia", "11 Variabilidade: frequência"),
    ("resultados", "12 Resultados"),
]
CHAVES = [chave for chave, _ in PASSOS]


# Métodos fixos de cada passo (sem opção para o usuário), mostrados na aba Parâmetros.
# Mantenha em dia com o código quando um método mudar.
METODOS = {
    "carregar": [
        "ECG de 3 canais: arquivo de texto do professor, 1 linha de cabeçalho; colunas tempo, "
        "referência (ignorada), X, Y, Z",
        "Cinta Polar H10 e PPG: ainda não implementados (falta um arquivo de exemplo)",
        "fs pelo primeiro passo da coluna de tempo (1000 Hz); eixo de tempo montado pelo índice",
    ],
    "inspecao": [
        "Saturação: trechos de ≥ 10 ms no valor máximo ou mínimo do canal",
        "Trecho parado: ≥ 20 ms com o mesmo valor; salto brusco: bloco de 2 s cujo maior passo entre "
        "amostras passa de 2× a mediana dos blocos",
        "Linha de base: Butterworth passa-baixas de 0,5 Hz, ida e volta (só para ver; o sinal não muda)",
        "Espectro: FFT do registro inteiro; rede: pico a ±0,5 Hz comparado com 1 a 5 Hz ao lado",
        "Índices de qualidade em janelas de 10 s: kSQI (curtose), pSQI (5–15/5–40 Hz), "
        "basSQI (< 0,5 Hz), bSQI (dois detectores de QRS, tolerância de 150 ms)",
    ],
    "rede": [
        "Cancelador adaptativo LMS (Widrow, Módulo G) com referência gerada: cosseno e seno da rede",
        "Frequência exata: pico do espectro a ±0,5 Hz da nominal",
        "Não aprende de −100 a +150 ms em torno de cada QRS (só subtrai): não deforma o QRS",
        "Aprende só com a parte rápida do sinal (sinal − média móvel de 1 período da rede)",
        "Só a frequência fundamental (os harmônicos ficam: são pequenos e a média os cancela)",
    ],
    "interpolacao": [
        "Interpolação polifásica: scipy.signal.resample_poly (zeros + passa-baixas FIR com janela de "
        "Kaiser, padrão do SciPy)",
        "Nível médio tirado antes e devolvido depois (o DC não gera imagens)",
    ],
    "deteccao": [
        "Feita no sinal de 1000 Hz (já sem a rede)",
        "Sinal de detecção: soma dos quadrados das derivadas (diferença central) de todos os canais",
        "Suavização: média móvel de 40 ms (junta os picos do QRS num \"morro\" só)",
        "Limiar: 30% da mediana dos máximos de blocos de 2 s; marca no topo de cada região acima dele",
        "Período refratário de 250 ms",
    ],
    "batimentos": [
        "Enquadramento e alinhamento (feitos aqui, usados na promediação): correlação no trecho do QRS "
        "(−50 a +70 ms), deslocamento de até ±10 ms",
        "Prematuro: RR anterior menor que (1 − fração) × a mediana de até 5 RR de cada lado",
        "Tipo: forma diferente (correlação < limiar) + prematuro = ventricular; forma normal + prematuro = "
        "supraventricular; forma diferente sem ser prematuro = artefato (fica na série NN)",
        "Usa as marcas da detecção (1 ms): basta para comparar diferenças de 20%",
        "Instantes precisos para o RR: marca alinhada (0,25 ms) em todo batimento cuja forma passou",
    ],
    "rejeicao": [
        "Quatro critérios: correlação do QRS com o modelo, RMS da diferença para a mediana (sem a reta "
        "de cada batimento, nos canais escolhidos), máscara de saturação e prematuridade",
        "Ordem de gravidade: quanto cada batimento passa do limite (máscara e prematuro vão para o topo)",
        "Decisões manuais (aba de revisão) têm a palavra final; ficam na sessão",
    ],
    "promediacao": [
        "Promediado: média dos batimentos aceitos, alinhados a 4000 Hz",
        "Ruído residual: média alternada (+/−) e segmento isoelétrico (−250 a −170 ms)",
        "Vetor magnitude (só com X, Y e Z): passa-altas Butterworth de 4ª ordem, ida e volta, "
        "cortes de 25, 40 e 80 Hz",
    ],
    "qrs_qt": [
        "Início e fim do QRS: energia das derivadas no promediado (suavização de 5 ms), limiar de 1% do máximo",
        "Fim da T: método da tangente (descida mais rápida da T suavizada com média móvel de 20 ms; "
        "a tangente cruza a linha de base do segmento PR, −40 a −10 ms antes do início do QRS)",
        "QT global: o maior entre os canais",
        "QTc: Bazett, Fridericia, Framingham e Hodges",
        "QT por batimento: o mesmo método em cada batimento aceito, com o RR anterior",
    ],
    "vfc_tempo": [
        "RR com as marcas alinhadas (0,25 ms)",
        "Filtro MA-3: média móvel causal de 3 RR, com o atraso de 1 batimento corrigido",
        "Estatísticas no registro inteiro e por minuto",
        "Seleção: RR dentro de M ± 2σ",
    ],
    "vfc_frequencia": [
        "Reamostragem: spline cúbica nos instantes reais dos RR (sem deslocar fase onde há buracos)",
        "Séries: original, selecionada (M ± 2σ) e NN (sem os intervalos das extrassístoles)",
        "Periodograma: FFT do registro inteiro, sem janela",
        "Welch: janela de Hann, 50% de sobreposição, média removida em cada pedaço",
        "AR: Yule-Walker; AIC calculado para as ordens 8 a 64",
        "Faixas: VLF 0–0,04 Hz, LF 0,04–0,15 Hz, HF 0,15–0,40 Hz",
    ],
    "resultados": [
        "Figuras em PNG, quadros de verificação em PNG e CSV, tabelas em CSV, numa subpasta por passo",
        "parametros.json: os parâmetros dos passos que rodaram, a descrição e as decisões manuais",
        "Cada gravação vai para uma pasta nova (registro + data e hora)",
        "Sessão do registro (<arquivo>.sessao.json, ao lado dos dados): descrição, parâmetros e decisões, "
        "gravada ao fechar ou trocar de arquivo e recuperada ao abrir o mesmo arquivo",
    ],
}


# Tipos de registro que o programa conhece: (nome na tela, canais possíveis, já implementado?)
TIPOS_REGISTRO = {
    "ecg_3_canais": ("ECG de 3 canais X, Y, Z (arquivo do professor)", ["X", "Y", "Z"], True),
    "ecg_polar": ("ECG da cinta Polar H10 (1 canal)", ["ECG"], False),     # falta um arquivo de exemplo
    "ppg": ("PPG (fotopletismografia)", ["PPG"], False),                   # outra análise: pulso, não QRS
}


@dataclass
class Parametros:
    """Escolhas do usuário. Cada campo diz em que passo é usado pela primeira vez."""

    tipo_registro: str = "ecg_3_canais"   # carregar: ecg_3_canais, ecg_polar ou ppg (ver TIPOS_REGISTRO)
    canais: list = field(default_factory=lambda: ["X", "Y", "Z"])   # carregar
    mascara_folga: float = 0.050          # inspecao: folga em volta da saturação (s)
    rede_frequencia: object = "auto"      # rede: "auto", 50, 60 ou None (sem filtro)
    rede_limiar_db: float = 3.0           # rede: pico mínimo para filtrar no "auto" (dB)
    lms_tau: float = 1.0                  # rede: constante de tempo do LMS (s)
    fator_interpolacao: int = 4           # interpolacao: L
    janela_vista: tuple = (180.0, 190.0)  # interpolacao: trecho das figuras no tempo (s)
    limiar_rho: float = 0.98              # batimentos: correlação mínima (forma do QRS)
    fracao_prematuro: float = 0.20        # batimentos: quanto antes chega uma extrassístole
    janela_antes: float = 0.250           # batimentos: janela antes da marca (s)
    janela_depois: float = 0.450          # batimentos: janela depois da marca (s)
    fator_rms: float = 2.5                # rejeicao: limite do RMS (x a mediana)
    fs_rr: float = 4.0                    # vfc_tempo: reamostragem do RR (Hz)
    duracao_pedaco_welch: float = 128     # vfc_frequencia: pedaço do Welch (s)
    ordem_ar: int = 24                    # vfc_frequencia: ordem do modelo AR


# Primeiro passo em que cada parâmetro é usado (mudar o parâmetro refaz dali em diante)
PASSO_DO_PARAMETRO = {
    "tipo_registro": "carregar", "canais": "carregar", "mascara_folga": "inspecao", "rede_frequencia": "rede",
    "rede_limiar_db": "rede", "lms_tau": "rede", "fator_interpolacao": "interpolacao",
    "janela_vista": "interpolacao", "limiar_rho": "batimentos", "fracao_prematuro": "batimentos",
    "janela_antes": "batimentos", "janela_depois": "batimentos", "fator_rms": "rejeicao",
    "fs_rr": "vfc_tempo",
    "duracao_pedaco_welch": "vfc_frequencia", "ordem_ar": "vfc_frequencia",
}


def texto_tabela(df, casas):
    """Tabela em texto com colunas separadas por " | ", alinhadas.

    Fica legível no terminal (main.py) e a interface reconhece o " | " e desenha uma tabela.
    """
    def fmt(v):
        return f"{v:.{casas}f}" if isinstance(v, (float, np.floating)) else str(v)
    linhas = [list(map(str, df.columns))] + [[fmt(v) for v in linha] for linha in df.itertuples(index=False)]
    larguras = [max(len(lin[j]) for lin in linhas) for j in range(len(df.columns))]
    return "\n".join(" | ".join(c.rjust(w) for c, w in zip(lin, larguras)) for lin in linhas)


RAIZ = Path(__file__).resolve().parent.parent       # pasta DSP
PASTA_RESULTADOS = RAIZ / "resultados"               # fora do Git (.gitignore)
PASTA_PARAMETROS = RAIZ / "parametros"               # configurações guardadas pelo usuário (versionadas)


def caminho_sessao(arquivo_dados):
    """Sessão do registro, ao lado dos dados: ECG_XYZ.txt -> ECG_XYZ.sessao.json (fora do Git)."""
    arquivo_dados = Path(arquivo_dados)
    return arquivo_dados.with_name(arquivo_dados.stem + ".sessao.json")


def carimbo():
    """Data e hora para nomes de pasta e arquivo: 2026-12-20_2130."""
    return datetime.now().strftime("%Y-%m-%d_%H%M")


def pasta_resultados_padrao(nome, base=None):
    """Uma pasta nova a cada gravação: <base>/<nome>_<data-hora> (base: DSP/resultados).

    Se já existir (duas gravações no mesmo minuto), acrescenta _2, _3...
    """
    pasta = Path(base or PASTA_RESULTADOS) / f"{nome}_{carimbo()}"
    k = 2
    while pasta.exists():
        pasta = pasta.with_name(f"{nome}_{carimbo()}_{k}")
        k += 1
    return pasta


def pasta_do_passo(chave, chaves):
    """Subpasta de um passo nos resultados: 02_inspecao (número do passo + chave)."""
    return f"{chaves.index(chave) + 1:02d}_{chave}"


def ler_parametros_json(caminho, classe, passo_do_parametro, programa):
    """Lê um arquivo de parâmetros e devolve (valores, dados do arquivo).

    Aceita o formato novo (parâmetros agrupados por passo) e o antigo (.sessao.json,
    lista única). Ignora parâmetros que não existem mais; listas viram tupla quando o
    padrão é tupla.
    """
    dados = json.loads(Path(caminho).read_text(encoding="utf-8"))
    if dados.get("programa", programa) != programa:      # arquivos antigos não têm "programa"
        raise ValueError(f"o arquivo é da {dados['programa']}, não da {programa}")
    brutos = dados.get("parametros", {})
    if brutos and all(isinstance(v, dict) for v in brutos.values()):   # formato novo: {passo: {nome: valor}}
        brutos = {nome: valor for grupo in brutos.values() for nome, valor in grupo.items()}
    padrao = asdict(classe())
    valores = {}
    for nome, valor in brutos.items():
        if nome in padrao and nome in passo_do_parametro:
            valores[nome] = tuple(valor) if isinstance(padrao[nome], tuple) else valor
    return valores, dados


def montar_parametros_json(p, chaves, passo_do_parametro, feitos, somente_rodados, extras):
    """Dicionário gravado nos arquivos de parâmetros: agrupado por passo, com os passos rodados."""
    grupos = {}
    for nome, valor in asdict(p).items():
        passo = passo_do_parametro.get(nome)
        if passo is None or (somente_rodados and passo not in feitos):
            continue
        grupos.setdefault(passo, {})[nome] = list(valor) if isinstance(valor, tuple) else valor
    return {**extras, "salvo_em": datetime.now().isoformat(timespec="seconds"),
            "passos_rodados": [c for c in chaves if c in feitos],
            "parametros": {c: grupos[c] for c in chaves if c in grupos}}


def salvar_passo(analise, passo, sub, pasta):
    """Grava (ou só lista, com ``pasta=None``) as figuras, quadros e tabelas de um passo.

    Os nomes internos podem trazer uma pasta antiga (``item_a/ecg_qualidade.png``); na
    gravação vale só o nome do arquivo, dentro da subpasta ``sub`` do passo.
    Devolve os caminhos relativos à pasta de saída. Serve às duas listas (Analise e Lista1).
    """
    nomes = []
    for nome, fig in analise.figuras[passo]:
        rel = f"{sub}/{Path(nome).name}"
        nomes.append(rel)
        if pasta is not None:
            (pasta / sub).mkdir(parents=True, exist_ok=True)
            # Na interface, a figura pode estar presa à tela de uma aba que já foi apagada
            # (o usuário mudou de passo); uma tela Agg nova evita "C++ object already deleted".
            # Quando a figura for mostrada de novo, a aba cria outra tela para ela.
            FigureCanvasAgg(fig)
            fig.savefig(pasta / rel, dpi=150)
    for nome, quadro in analise.quadros[passo]:
        rel = f"{sub}/{Path(nome).name}"
        nomes += [f"{rel}.png", f"{rel}.csv"]
        if pasta is not None:
            (pasta / sub).mkdir(parents=True, exist_ok=True)
            plt.close(utils_a.plotar_quadro(quadro, pasta / f"{rel}.png"))
            pd.DataFrame(quadro["linhas"], columns=quadro["colunas"]).to_csv(pasta / f"{rel}.csv", index=False)
    for nome, df in analise.tabelas[passo]:
        rel = f"{sub}/{Path(nome).name}"
        nomes.append(rel)
        if pasta is not None:
            (pasta / sub).mkdir(parents=True, exist_ok=True)
            df.to_csv(pasta / rel, index=False)
    return nomes


class Analise:
    """Resultados, figuras, tabelas e registro de cada passo de um registro de ECG.

    Uso: ``a = Analise(arquivo); a.rodar_tudo(); a.salvar(pasta)``. Na interface:
    ``a.rodar("rede")``, ``a.alterar(lms_tau=2.0)``, ``a.decidir_batimento(68.8, True)``.
    """

    def __init__(self, arquivo, parametros=None, descricao="", decisoes_manuais=None):
        self.arquivo = Path(arquivo)
        self.p = parametros or Parametros()
        self.descricao = descricao
        self.decisoes_manuais = dict(decisoes_manuais or {})   # {tempo_s: True/False}
        self.r = {}                                            # resultados (variáveis)
        self.figuras = {k: [] for k in CHAVES}                 # passo -> [(arquivo, fig)]
        self.tabelas = {k: [] for k in CHAVES}                 # passo -> [(arquivo, DataFrame)]
        self.quadros = {k: [] for k in CHAVES}                 # passo -> [(arquivo sem extensão, quadro)]
        self.registro = {k: [] for k in CHAVES}                # passo -> linhas de texto
        # Dois tipos de alerta (ícones diferentes no menu):
        self.avisos = {k: [] for k in CHAVES}                  # achados nos dados ("i" azul): só informam
        self.acoes = {k: [] for k in CHAVES}                   # algo para o usuário fazer ("!" laranja)
        self.feitos = []                                       # passos já rodados, em ordem
        self.passos_da_sessao = []                             # o que tinha rodado na sessão anterior
        self.eco = True                                        # imprimir o registro no terminal

    # ------------------------------------------------------------------ sessão e parâmetros
    # Três arquivos, com papéis diferentes (todos no mesmo formato, agrupado por passo):
    # - sessão do registro (<arquivo>.sessao.json): o estado de trabalho daquele arquivo,
    #   gravado sozinho (ao fechar ou trocar de arquivo) e recuperado ao abrir o mesmo arquivo;
    # - "Salvar parâmetros": uma configuração para reusar (ex.: a de um aparelho), gravada e
    #   carregada só quando o usuário pede;
    # - parametros.json nos resultados: só os passos que rodaram, o registro fiel do que
    #   gerou aqueles resultados.
    @classmethod
    def abrir(cls, arquivo):
        """Abre um registro; se houver sessão dele, recupera descrição, parâmetros e decisões."""
        analise = cls(arquivo)
        if caminho_sessao(arquivo).exists():
            analise.carregar_parametros(caminho_sessao(arquivo))
            dados = json.loads(caminho_sessao(arquivo).read_text(encoding="utf-8"))
            analise.passos_da_sessao = [c for c in dados.get("passos_rodados", []) if c in CHAVES]
        return analise

    def salvar_sessao(self):
        return self.salvar_parametros(caminho_sessao(self.arquivo))

    def dados_parametros(self, somente_rodados=False):
        extras = {"programa": "Lista 2 – ECG", "arquivo": self.arquivo.name, "descricao": self.descricao,
                  "decisoes_manuais": [{"tempo_s": round(t, 3), "decisao": "aceitar" if a else "rejeitar"}
                                       for t, a in sorted(self.decisoes_manuais.items())]}
        return montar_parametros_json(self.p, CHAVES, PASSO_DO_PARAMETRO, self.feitos, somente_rodados, extras)

    def salvar_parametros(self, caminho, somente_rodados=False):
        caminho = Path(caminho)
        caminho.parent.mkdir(parents=True, exist_ok=True)
        caminho.write_text(json.dumps(self.dados_parametros(somente_rodados), ensure_ascii=False, indent=2),
                           encoding="utf-8")
        return caminho

    def carregar_parametros(self, caminho):
        """Aplica um arquivo de parâmetros: refaz só a partir do primeiro passo que mudou.

        Devolve a lista dos parâmetros que mudaram (e "decisões manuais", se for o caso).
        """
        valores, dados = ler_parametros_json(caminho, Parametros, PASSO_DO_PARAMETRO, "Lista 2 – ECG")
        mudou = {n: v for n, v in valores.items() if getattr(self.p, n) != v}
        if mudou:
            self.alterar(**mudou)
        nomes = list(mudou)
        if "descricao" in dados:
            self.descricao = dados["descricao"]
        if "decisoes_manuais" in dados:
            decisoes = {round(float(d["tempo_s"]), 3): d["decisao"] == "aceitar" for d in dados["decisoes_manuais"]}
            if decisoes != self.decisoes_manuais:
                self.decisoes_manuais = decisoes
                self.invalidar_a_partir("rejeicao")
                nomes.append("decisões manuais")
        return nomes

    def restaurar_padrao(self, passo=None):
        """Volta os parâmetros ao padrão (de um passo, ou todos); refaz a partir do que mudou."""
        padrao = asdict(Parametros())
        mudou = {n: v for n, v in padrao.items() if n in PASSO_DO_PARAMETRO
                 and (passo is None or PASSO_DO_PARAMETRO[n] == passo) and getattr(self.p, n) != v}
        if mudou:
            self.alterar(**mudou)
        return list(mudou)

    # ------------------------------------------------------------------ controle dos passos
    def rodar(self, passo):
        """Roda um passo (os anteriores precisam estar feitos). Refaz se já tiver rodado."""
        k = CHAVES.index(passo)
        faltando = [c for c in CHAVES[:k] if c not in self.feitos]
        if faltando:
            raise RuntimeError(f"antes de '{passo}', rode: {', '.join(faltando)}")
        self.invalidar_a_partir(passo)
        getattr(self, f"_passo_{passo}")()
        self.feitos.append(passo)

    def rodar_tudo(self, ate="resultados"):
        """Roda todos os passos que faltam, até ``ate`` (inclusive)."""
        for passo in CHAVES[:CHAVES.index(ate) + 1]:
            if passo not in self.feitos:
                self.rodar(passo)

    def invalidar_a_partir(self, passo):
        """Descarta o passo e os seguintes (figuras fechadas, registro e tabelas limpos)."""
        for c in CHAVES[CHAVES.index(passo):]:
            for _, fig in self.figuras[c]:
                plt.close(fig)
            self.figuras[c], self.tabelas[c], self.registro[c] = [], [], []
            self.avisos[c], self.acoes[c] = [], []
            self.quadros[c] = []
            if c in self.feitos:
                self.feitos.remove(c)

    def alterar(self, **novos):
        """Muda parâmetros e invalida a partir do primeiro passo afetado."""
        primeiro = min(CHAVES.index(PASSO_DO_PARAMETRO[nome]) for nome in novos)
        for nome, valor in novos.items():
            setattr(self.p, nome, valor)
        self.invalidar_a_partir(CHAVES[primeiro])

    def decidir_varios(self, tempos_s, aceitar):
        """A mesma decisão para vários batimentos (ex.: rejeitar todos os pendentes)."""
        for t in tempos_s:
            self.decidir_batimento(t, aceitar)

    def decidir_batimento(self, tempo_s, aceitar):
        """Decisão manual sobre um batimento (None apaga a decisão); refaz da rejeição em diante.

        A decisão fica guardada pelo instante do batimento (procurado com tolerância de 100 ms).
        """
        tempo_s = round(float(tempo_s), 3)
        for t in [t for t in self.decisoes_manuais if abs(t - tempo_s) <= 0.100]:
            del self.decisoes_manuais[t]                        # uma decisão por batimento
        if aceitar is not None:
            self.decisoes_manuais[tempo_s] = bool(aceitar)
        self.invalidar_a_partir("rejeicao")

    def estado(self, passo):
        """Para os ícones do menu: 'nao_rodado', 'acao' (algo a fazer), 'aviso' (achado) ou 'feito'."""
        if passo not in self.feitos:
            return "nao_rodado"
        if self.acoes[passo]:
            return "acao"
        return "aviso" if self.avisos[passo] else "feito"

    def arquivos_a_salvar(self, passo):
        """Nomes (relativos à pasta de saída) de tudo o que ``salvar`` grava para um passo."""
        return salvar_passo(self, passo, pasta_do_passo(passo, CHAVES), None)

    def salvar(self, pasta):
        """Grava os passos feitos numa subpasta por passo (02_inspecao/...) e o parametros.json.

        Só é chamado quando o usuário pede (botão Salvar resultados ou main.py --salvar).
        """
        pasta = Path(pasta)
        for c in self.feitos:
            salvar_passo(self, c, pasta_do_passo(c, CHAVES), pasta)
        self.salvar_parametros(pasta / "parametros.json", somente_rodados=True)

    # ------------------------------------------------------------------ auxiliares
    def _log(self, passo, texto="", detalhe=False):
        """Linha do registro. ``detalhe``: vai só para o terminal (a interface mostra de outro jeito)."""
        if not detalhe:
            self.registro[passo].append(texto)
        if self.eco:
            print(texto)

    def _fig(self, passo, nome, fig):
        self.figuras[passo].append((nome, fig))

    def _tab(self, passo, nome, df):
        self.tabelas[passo].append((nome, df))

    # ------------------------------------------------------------------ 1 carregar
    def _passo_carregar(self):
        r, p = self.r, self.p
        nome_tipo, _, pronto = TIPOS_REGISTRO[p.tipo_registro]
        if not pronto:
            raise NotImplementedError(f"a leitura de \"{nome_tipo}\" ainda não foi feita")
        t, canais, fs, t_arquivo = utils_a.carregar_ecg(self.arquivo)
        faltam = [c for c in p.canais if c not in canais]
        if faltam:
            raise ValueError(f"canais {faltam} não existem no arquivo (há: {list(canais)})")
        r.update(t=t, fs=fs, t_arquivo=t_arquivo,
                 canais_brutos={nome: canais[nome] for nome in p.canais})   # só os escolhidos
        # O vetor magnitude só tem sentido com as 3 derivações ortogonais (é o tamanho do
        # vetor elétrico do coração no espaço); com outra escolha, essa etapa é pulada.
        r["tem_xyz"] = set(p.canais) == {"X", "Y", "Z"}
        self._log("carregar", f"Arquivo: {self.arquivo.name} ({nome_tipo}) | canais: {', '.join(p.canais)}")
        self._log("carregar", f"{len(t)} amostras | fs = {fs:.0f} Hz | duração = {len(t) / fs:.1f} s "
                              f"({len(t) / fs / 60:.1f} min)")

    # ------------------------------------------------------------------ 2 inspeção
    def _passo_inspecao(self):
        r, p = self.r, self.p
        t, fs, canais = r["t"], r["fs"], r["canais_brutos"]
        # Antes de processar: olhar os dados carregados e o espectro, para decidir se é preciso filtrar
        qualidade = utils_a.verificar_qualidade(r["t_arquivo"], canais, fs)
        sqi = utils_a.calcular_indices_qualidade(canais, fs)
        # Máscara: amostras saturadas + uma folga (o sinal não é alterado; usada na rejeição)
        mascara = utils_a.criar_mascara(qualidade, len(t), fs, p.mascara_folga)
        r.update(qualidade=qualidade, sqi=sqi, mascara=mascara)
        self._log("inspecao", "Máscara (não confiável): " +
                  " | ".join(f"{n} {m.sum() / fs:.2f} s" for n, m in mascara.items()))
        for nome, q in qualidade["canais"].items():
            if q["n_saturadas"]:
                self.avisos["inspecao"].append(f"{nome}: {q['n_saturadas']} amostras saturadas")
        self._fig("inspecao", "item_a/ecg_qualidade.png",
                  utils_a.plotar_qualidade(t, canais, qualidade, sqi, fs, None, mascara))
        self._fig("inspecao", "item_a/ecg_espectro.png", utils_a.plotar_espectro(canais, fs, qualidade, None))
        self.quadros["inspecao"] += [("item_a/verificacoes_tempo", utils_a.quadro_tempo(qualidade, sqi, fs)),
                                     ("item_a/verificacoes_frequencia", utils_a.quadro_frequencia(qualidade))]

    # ------------------------------------------------------------------ 3 filtro da rede
    def _passo_rede(self):
        # Por que não um notch: o QRS também tem energia em 50 Hz. O notch tira essa parte
        # do QRS e deixa uma oscilação de 50 Hz de ~±1 s presa a cada batimento, que a
        # promediação não remove. O LMS com referência gerada (cosseno e seno da rede), sem
        # aprender durante o QRS, remove a rede sem deformar o batimento.
        r, p = self.r, self.p
        t, fs, brutos = r["t"], r["fs"], r["canais_brutos"]
        f_rede, motivo = utils_a.escolher_frequencia_rede(r["qualidade"], brutos, fs,
                                                          p.rede_frequencia, p.rede_limiar_db)
        r["f_rede"] = f_rede
        self._log("rede", f"Filtro da rede: {motivo}")
        if f_rede is None:
            r["canais"] = brutos
            return
        # O LMS precisa saber onde estão os QRS: detecção no sinal bruto (a média móvel de
        # 40 ms da detecção já atenua a rede, então as marcas não dependem do filtro).
        _, _, s_det_bruto, _ = utils_b.calcular_sinal_deteccao(brutos, fs)
        marcas_brutas, _ = utils_b.detectar_batimentos(s_det_bruto, fs)
        congelar = utils_a.mascara_qrs(marcas_brutas, len(t), fs)
        canais, amp_rede = utils_a.filtrar_rede_lms(brutos, f_rede, fs, p.lms_tau, congelar)
        r["canais"] = canais          # daqui em diante, o sinal sem a rede (é ele que as figuras mostram)
        self._log("rede", f"   LMS: tau = {p.lms_tau} s (mu = 1/{p.lms_tau * fs:.0f}) | sem aprender em "
                          f"{congelar.mean() * 100:.0f}% das amostras (QRS) | amplitude da rede antes -> depois: " +
                  " / ".join(f"{n} {utils_a._amplitude_rede(brutos[n], fs, f_rede):.3f} -> "
                             f"{utils_a._amplitude_rede(canais[n], fs, f_rede):.3f}" for n in canais))
        self._fig("rede", "item_a/rede_lms.png",
                  utils_a.plotar_lms(t, brutos, canais, amp_rede, congelar, f_rede, fs, None))
        # As mesmas verificações em frequência, agora no sinal sem a rede
        qualidade_limpo = utils_a.verificar_qualidade(r["t_arquivo"], canais, fs)
        self._fig("rede", "item_a/ecg_espectro_sem_rede.png",
                  utils_a.plotar_espectro(canais, fs, qualidade_limpo, None,
                                          titulo="Espectro de amplitude depois do filtro da rede (LMS)"))
        self.quadros["rede"].append(("item_a/verificacoes_frequencia_sem_rede",
                                     utils_a.quadro_frequencia(qualidade_limpo,
                                                               "Verificações em frequência, depois do filtro da rede")))
        self._log("rede", "   rede depois do filtro: " + " / ".join(
            f"{n} {q['rede_db'][round(f_rede / 10) * 10]:.1f}" for n, q in qualidade_limpo["canais"].items())
            + " dB acima da vizinhança")

    # ------------------------------------------------------------------ 4 interpolação
    def _passo_interpolacao(self):
        r, p = self.r, self.p
        L = p.fator_interpolacao
        fs_novo = r["fs"] * L
        canais_4k = utils_a.interpolar_polifasica(r["canais"], L)
        t_4k = np.arange(len(next(iter(canais_4k.values())))) / fs_novo
        r.update(L=L, fs_novo=fs_novo, canais_4k=canais_4k, t_4k=t_4k)
        self._log("interpolacao", f"Interpolado: {len(t_4k)} amostras | fs = {fs_novo:.0f} Hz")
        ini, fim = p.janela_vista
        self._fig("interpolacao", "item_a/ecg_xyz_3m00_3m10.png",
                  utils_a.plotar_janela(r["t"], r["canais"], r["fs"], t_4k, canais_4k, fs_novo, ini, fim,
                                        None, tam_orig=2, tam_novo=1))
        meio = ini + 0.45                     # zoom de 100 ms
        self._fig("interpolacao", "item_a/ecg_xyz_zoom.png",
                  utils_a.plotar_janela(r["t"], r["canais"], r["fs"], t_4k, canais_4k, fs_novo, meio,
                                        meio + 0.10, None, tam_orig=5, tam_novo=3))

    # ------------------------------------------------------------------ 5 detecção
    def _passo_deteccao(self):
        r, p = self.r, self.p
        t, fs, canais = r["t"], r["fs"], r["canais"]
        # Detecção no sinal original (1000 Hz): basta para achar os batimentos
        derivadas, s_bruto, s_det, n_media = utils_b.calcular_sinal_deteccao(canais, fs)
        picos, limiar = utils_b.detectar_batimentos(s_det, fs)
        RR = np.diff(picos) / fs
        r["picos"] = picos
        self._log("deteccao", f"\nBatimentos detectados: {len(picos)}")
        self._log("deteccao", f"Frequência cardíaca média: {60 / np.mean(RR):.1f} bpm | "
                              f"RR de {RR.min() * 1000:.0f} a {RR.max() * 1000:.0f} ms")
        ini, fim = p.janela_vista
        self._fig("deteccao", "item_b/deteccao_etapas.png",
                  utils_b.plotar_deteccao_etapas(t, canais, derivadas, s_bruto, s_det, n_media, limiar, picos,
                                                 ini, fim, None))

    # ------------------------------------------------------------------ 6 batimentos e RR
    def _passo_batimentos(self):
        # Enquadramento e alinhamento (precisam da forma do QRS, que a classificação usa) e a
        # classificação de cada batimento (normal, ventricular, supraventricular, artefato).
        # A classificação usa as marcas da detecção (1 ms): o critério de prematuridade compara
        # diferenças de 20% (~200 ms), e 1 ms basta (testado: a mesma classificação que com as
        # marcas alinhadas). Os instantes precisos (0,25 ms) saem do alinhamento.
        r, p = self.r, self.p
        P = "batimentos"
        fs, fs_novo, L, t_4k = r["fs"], r["fs_novo"], r["L"], r["t_4k"]
        n_antes = int(p.janela_antes * fs_novo)
        n_depois = int(p.janela_depois * fs_novo)
        n_janela = n_antes + n_depois
        t_quadro = (np.arange(n_janela) - n_antes) / fs_novo * 1000   # eixo do recorte (ms), zero na marca
        ini, fim = p.janela_vista
        # ---- enquadramento ----
        marcas_4k, quadros, n_descartados = utils_b.enquadrar(r["canais_4k"], r["picos"] * L, n_antes, n_depois)
        self._log(P, f"Enquadramento: janela de -{p.janela_antes * 1000:.0f} a +{p.janela_depois * 1000:.0f} ms "
                     f"({n_janela} amostras a {fs_novo:.0f} Hz)")
        self._log(P, f"Batimentos enquadrados: {len(marcas_4k)} | descartados nas bordas: {n_descartados}")
        self._log(P, f"Matriz de cada canal: {len(marcas_4k)} batimentos x {n_janela} amostras")
        self._fig(P, "item_b/enquadramento_janelas.png",
                  utils_b.plotar_enquadramento(r["t"], r["canais"], t_4k, marcas_4k, p.janela_antes,
                                               p.janela_depois, ini, fim, None))
        # ---- alinhamento ----
        qrs_ini = int(-0.050 * fs_novo)           # -200 amostras a 4000 Hz
        qrs_fim = int(0.070 * fs_novo)            # +280 amostras
        desloc_max = int(0.010 * fs_novo)         # 10 ms
        al = utils_b.alinhar(r["canais_4k"], quadros, marcas_4k, n_antes, n_depois, qrs_ini, qrs_fim, desloc_max)
        desloc, rho = al["desloc_melhor"], al["rho_melhor"]
        self._log(P, f"\nAlinhamento: deslocamentos de {desloc.min() / fs_novo * 1000:+.2f} a "
                     f"{desloc.max() / fs_novo * 1000:+.2f} ms | mediana {np.median(desloc) / fs_novo * 1000:+.2f} ms")
        self._log(P, f"Correlação com o modelo: mediana {np.median(rho):.4f} | mínima {rho.min():.4f}")
        self._fig(P, "item_b/alinhamento_antes_depois.png",
                  utils_b.plotar_alinhamento(quadros, al["quadros_alinhados"], t_quadro, None))
        self._fig(P, "item_b/alinhamento_zoom_qrs.png",
                  utils_b.plotar_alinhamento(quadros, al["quadros_alinhados"], t_quadro, None, zoom=(-60, 80)))
        self._fig(P, "item_b/alinhamento_exemplo.png",
                  utils_b.plotar_alinhamento_exemplo(r["canais_4k"], marcas_4k, t_4k, al, qrs_ini, qrs_fim,
                                                     desloc_max, fs_novo, None))
        # ---- classificação ----
        marcas_det_4k = r["picos"] * L
        t_det = r["picos"] / fs
        ectopicos, envolve_ext, tipo_bat = utils_c.identificar_ectopicos(
            t_det, rho, p.limiar_rho, marcas_4k, marcas_det_4k, p.fracao_prematuro)
        self._log(P, f"\nBatimentos ectópicos (prematuros): {np.sum(ectopicos)}")
        for k in np.where(tipo_bat != "normal")[0]:
            self._log(P, f"   {t_det[k]:6.1f} s: {tipo_bat[k]}"
                      + (" (sai da série NN)" if ectopicos[k] else " (fica na série NN)"))
            self.avisos[P].append(f"{t_det[k]:.1f} s: {tipo_bat[k]}")
        RR_det, t_RR_det = utils_c.calcular_intervalos_rr(t_det)
        self._fig(P, "item_c/RR_tempo.png", utils_c.plotar_rr(t_RR_det, RR_det, envolve_ext, None, t_det, tipo_bat))
        # ---- instantes precisos ----
        # Marca alinhada (0,25 ms) em todo batimento cuja FORMA passou (correlação): o alinhamento
        # só depende da forma do QRS. Um batimento rejeitado por ruído ou máscara continua com a
        # marca alinhada; só os de forma diferente (extrassístole) ficam com a marca da detecção.
        t_bat, marcas_det_4k = utils_c.calcular_instantes(r["picos"], fs, L, marcas_4k, al["marcas_alinhadas"],
                                                          rho >= p.limiar_rho, fs_novo)
        RR_ms, t_RR = utils_c.calcular_intervalos_rr(t_bat)
        r.update(n_antes=n_antes, n_depois=n_depois, t_quadro=t_quadro, marcas_4k=marcas_4k, quadros=quadros,
                 alinhamento=al, rho=rho, quadros_alinhados=al["quadros_alinhados"], marcas_det_4k=marcas_det_4k,
                 ectopicos=ectopicos, envolve_ext=envolve_ext, tipo_bat=tipo_bat, t_bat=t_bat, RR_ms=RR_ms, t_RR=t_RR,
                 t_bat_enq=t_4k[marcas_4k], t_bat_alin=t_4k[al["marcas_alinhadas"]])

    # ------------------------------------------------------------------ 7 rejeição
    def _passo_rejeicao(self):
        # Rápido (menos de 1 s): só aplica os critérios aos batimentos já alinhados. Por isso a
        # revisão manual na interface roda este passo de novo a cada decisão.
        r, p = self.r, self.p
        P = "rejeicao"
        rho, t_bat_enq, t_bat_alin = r["rho"], r["t_bat_enq"], r["t_bat_alin"]
        prematuros = utils_c.por_enquadrado(r["ectopicos"], r["marcas_4k"], r["marcas_det_4k"])
        mascarados, ms_mascarados = utils_b.batimentos_mascarados(r["mascara"], t_bat_alin, p.janela_antes,
                                                                  p.janela_depois, r["fs"])
        # Decisões manuais (da sessão): têm a palavra final sobre os critérios automáticos
        rejeicao = utils_b.rejeitar(r["quadros_alinhados"], rho, p.limiar_rho, p.fator_rms, mascarados,
                                    t_bat_alin, self.decisoes_manuais, prematuros=prematuros)
        aceitos, rms_dif = rejeicao["aceitos"], rejeicao["rms_dif"]
        n_aceitos = int(np.sum(aceitos))
        n_rejeitados = len(aceitos) - n_aceitos
        self._log(P, f"\nRejeição: correlação >= {p.limiar_rho}, RMS da diferença sem a reta <= "
                     f"{rejeicao['limiar_rms']:.3f} ({p.fator_rms} x {np.median(rms_dif):.3f}), nenhuma amostra "
                     f"mascarada na janela e não prematuro | decisões manuais: {len(rejeicao['manuais'])}")
        self._log(P, f"Batimentos aceitos: {n_aceitos} | rejeitados: {n_rejeitados}")
        n_pend = len(rejeicao["pendentes"])
        if n_pend:
            # Não bloqueia: enquanto não houver decisão, vale a sugestão automática (rejeitar)
            self._log(P, f"Sugeridos para rejeição sem revisão: {n_pend} (vale a sugestão automática)")
            self.acoes[P].append(f"{n_pend} batimento(s) sugerido(s) para rejeição aguardando revisão; "
                                   "até lá vale a sugestão automática")
        # A lista detalhada vai só para o terminal: na interface ela está na aba de revisão
        self._log(P, "   (rejeitados do pior para o menos grave; depois, os aceitos perto do limite)", detalhe=True)
        for i in rejeicao["ordem"]:
            self._log(P, f"   rejeitado: {t_bat_enq[i]:6.1f} s | correlação = {rho[i]:.4f} | RMS = {rms_dif[i]:.3f}"
                         f" | máscara = {ms_mascarados[i]:.0f} ms | motivos: {rejeicao['motivos'][i]}", detalhe=True)
        for i in rejeicao["perto"]:
            self._log(P, f"   aceito perto do limite: {t_bat_enq[i]:6.1f} s | correlação = {rho[i]:.4f}"
                         f" | RMS = {rms_dif[i]:.3f}", detalhe=True)
        self._fig(P, "item_b/rejeicao_criterios.png",
                  utils_b.plotar_criterios(rejeicao, rho, p.limiar_rho, ms_mascarados, t_bat_alin, None))
        # Figura completa (critérios + tabela + pior batimento): só para os arquivos salvos
        self._fig(P, "item_b/rejeicao.png",
                  utils_b.plotar_rejeicao(r["quadros_alinhados"], rejeicao, rho, p.limiar_rho, ms_mascarados,
                                          t_bat_alin, r["t_quadro"], r["mascara"], r["fs"], None))
        r.update(rejeicao=rejeicao, aceitos=aceitos, n_aceitos=n_aceitos, ms_mascarados=ms_mascarados)

    # ------------------------------------------------------------------ 8 promediação
    def _passo_promediacao(self):
        r = self.r
        P = "promediacao"
        fs_novo, L, t_quadro = r["fs_novo"], r["L"], r["t_quadro"]
        quadros_alinhados, aceitos, n_aceitos = r["quadros_alinhados"], r["aceitos"], r["n_aceitos"]
        mediana_alinhada = r["rejeicao"]["mediana_alinhada"]
        n_rejeitados = len(aceitos) - n_aceitos
        promediado = utils_b.promediar(quadros_alinhados, aceitos)
        vm_sem_filtro = utils_b.calcular_vetor_magnitude(promediado) if r["tem_xyz"] else None
        self._log(P, f"\nPromediação: {n_aceitos} batimentos incluídos | {n_rejeitados} rejeitados")
        for nome in promediado:
            dif = np.max(np.abs(promediado[nome] - mediana_alinhada[nome]))
            self._log(P, f"   canal {nome}: maior diferença entre média e mediana = {dif:.3f}")
        self._fig(P, "item_b/marca_x_picos.png",
                  utils_b.plotar_marca_x_picos(promediado, vm_sem_filtro, t_quadro, fs_novo, L, None))
        self._fig(P, "item_b/promediado.png",
                  utils_b.plotar_promediado(quadros_alinhados, mediana_alinhada, promediado, aceitos, t_quadro, None))
        self._tab(P, "item_b/promediado.csv", pd.DataFrame({"Tempo_ms": t_quadro, **promediado}))
        # ---- ruído residual ----
        ruido = utils_b.estimar_ruido(quadros_alinhados, aceitos, promediado, t_quadro)
        self._log(P, f"\nRuído residual (N = {n_aceitos} batimentos):")
        self._log(P, "canal | 1 batimento | teoria (/raiz N) | média +/- | segmento isoelétrico")
        for nome, q in ruido.items():
            self._log(P, f"  {nome}   |   {q['um_batimento']:.4f}    |      {q['teoria']:.5f}     |  "
                         f"{q['valor']:.5f} |      {q['isoeletrico']:.5f}")
        self._fig(P, "item_b/ruido_residual.png", utils_b.plotar_ruido(promediado, ruido, t_quadro, None))
        # ---- passa-altas e vetor magnitude ----
        # (o corte de 80 Hz coincide com a borda de ~80 Hz do aparelho: resultado só informativo)
        cortes = [25, 40, 80]
        if r["tem_xyz"]:
            _, vm, ruido_vm = utils_b.calcular_vetores_magnitude(promediado, ruido, cortes, fs_novo)
            self._log(P, "\nVetor magnitude (filtro passa-altas Butterworth de 4ª ordem, nos dois sentidos):")
            for fc in cortes:
                self._log(P, f"   {fc:2d} Hz: pico do VM = {vm[fc].max():.3f} | ruído residual no VM = "
                             f"{ruido_vm[fc]:.5f}")
            self._fig(P, "item_b/vetor_magnitude.png",
                      utils_b.plotar_vetor_magnitude(vm_sem_filtro, vm, ruido_vm, t_quadro, None))
        else:
            self._log(P, f"\nVetor magnitude: pulado (precisa dos canais X, Y e Z; "
                         f"escolhidos: {', '.join(promediado)})")
        r["promediado"] = promediado

    # ------------------------------------------------------------------ 8 QRS e QT
    def _passo_qrs_qt(self):
        r = self.r
        P = "qrs_qt"
        promediado, t_quadro, fs_novo, L = r["promediado"], r["t_quadro"], r["fs_novo"], r["L"]
        n_antes, RR_ms, envolve_ext = r["n_antes"], r["RR_ms"], r["envolve_ext"]
        # ---- início do QRS no promediado ----
        k_ini, e_prom, limiar_ini = utils_d.inicio_qrs(promediado, n_antes, fs_novo, L)
        t_ini_qrs = t_quadro[k_ini]
        self._log(P, f"\nInício do QRS no promediado: {t_ini_qrs:.2f} ms em relação à marca")
        self._fig(P, "item_d/qt_inicio_qrs.png",
                  utils_d.plotar_inicio_qrs(promediado, e_prom, limiar_ini, k_ini, t_quadro, None))
        # ---- fim da T pela tangente no promediado ----
        seg_pr = (t_quadro >= t_ini_qrs - 40) & (t_quadro <= t_ini_qrs - 10)   # segmento PR (linha de base)
        pontos_t = {nome: utils_d.fim_onda_t(promediado[nome], t_quadro, seg_pr, fs_novo) for nome in promediado}
        fim_t_prom = {nome: q["t_fim"] for nome, q in pontos_t.items()}
        self._log(P, "\nFim da onda T no promediado (método da tangente):")
        for nome, q in pontos_t.items():
            self._log(P, f"   canal {nome}: pico da T em {t_quadro[q['k_pico']]:.1f} ms | fim da T em "
                         f"{q['t_fim']:.1f} ms | QT = {q['t_fim'] - t_ini_qrs:.1f} ms")
        qt_prom = max(fim_t_prom.values()) - t_ini_qrs
        self._log(P, f"   QT global (maior entre os canais) = {qt_prom:.1f} ms")
        self._fig(P, "item_d/qt_tangente_promediado.png",
                  utils_d.plotar_tangente(promediado, pontos_t, t_quadro, seg_pr, t_ini_qrs, None))
        # ---- QRS, QT e QTc do promediado ----
        t_fim_qrs = t_quadro[utils_d.fim_qrs(promediado, n_antes, fs_novo, L)]
        qrs_prom = t_fim_qrs - t_ini_qrs
        RR_medio = np.mean(RR_ms[~envolve_ext])   # RR dos batimentos normais (ms)
        RR_s = RR_medio / 1000
        self._log(P, f"\nBatimento promediado ({r['n_aceitos']} batimentos):")
        self._log(P, f"   início do QRS = {t_ini_qrs:.2f} ms | fim do QRS = {t_fim_qrs:.2f} ms | "
                     f"duração do QRS = {qrs_prom:.1f} ms")
        self._log(P, f"   RR médio = {RR_medio:.1f} ms ({60 / RR_s:.1f} bpm)")
        self._log(P, "   QT e QTc (ms):")
        self._log(P, "   canal  |   QT   | Bazett | Fridericia | Framingham | Hodges")
        linhas_qt = []
        for nome in list(promediado) + ["global"]:
            qt = (fim_t_prom[nome] - t_ini_qrs) if nome != "global" else qt_prom
            c = utils_d.calcular_qtc(qt, RR_s)
            linhas_qt.append({"Canal": nome, "QT_ms": qt, **{f"QTc_{k}_ms": v for k, v in c.items()}})
            self._log(P, f"   {nome:6s} | {qt:6.1f} | {c['Bazett']:6.1f} | {c['Fridericia']:10.1f} | "
                         f"{c['Framingham']:10.1f} | {c['Hodges']:6.1f}")
        self._tab(P, "item_d/qt_promediado.csv", pd.DataFrame(linhas_qt))
        self._fig(P, "item_d/qt_promediado_resumo.png",
                  utils_d.plotar_resumo_promediado(promediado, fim_t_prom, t_quadro, t_ini_qrs, t_fim_qrs, qt_prom,
                                                   utils_d.calcular_qtc(qt_prom, RR_s)["Bazett"], None))
        # ---- QT e QTc de cada batimento ----
        medidas = utils_d.medir_qt_batimentos(r["quadros_alinhados"], r["aceitos"], r["marcas_4k"],
                                              r["marcas_det_4k"], r["t_bat"], RR_ms, envolve_ext, t_quadro,
                                              seg_pr, fs_novo, t_ini_qrs)
        qt_global, rr_ant = medidas["qt_global"], medidas["rr_ant"]
        ok = ~np.isnan(rr_ant)
        qtc_bat = utils_d.calcular_qtc(qt_global[ok], rr_ant[ok] / 1000)
        self._log(P, f"\nQT de cada batimento ({len(qt_global)} batimentos; {np.sum(ok)} com RR anterior válido):")
        for nome, qt in medidas["qt_bat"].items():
            self._log(P, f"   canal {nome}: QT = {np.mean(qt):.1f} ± {np.std(qt):.1f} ms "
                         f"(de {qt.min():.1f} a {qt.max():.1f})")
        self._log(P, f"   global : QT = {np.mean(qt_global):.1f} ± {np.std(qt_global):.1f} ms")
        self._log(P, "\n   correção   |  QTc médio ± desvio  | inclinação QTc x RR (ms por 100 ms de RR)")
        self._log(P, f"   (sem)      | {np.mean(qt_global[ok]):6.1f} ± {np.std(qt_global[ok]):4.1f} ms     | "
                     f"{utils_d.calcular_inclinacao(rr_ant[ok], qt_global[ok]):+.2f}")
        for nome_f, serie in qtc_bat.items():
            self._log(P, f"   {nome_f:10s} | {np.mean(serie):6.1f} ± {np.std(serie):4.1f} ms     | "
                         f"{utils_d.calcular_inclinacao(rr_ant[ok], serie):+.2f}")
        self._tab(P, "item_d/qt_por_batimento.csv",
                  pd.DataFrame({"Tempo_s": medidas["t_qt"], **{f"QT_{n}_ms": q for n, q in medidas["qt_bat"].items()},
                                "QT_global_ms": qt_global, "RR_anterior_ms": rr_ant}))
        self._fig(P, "item_d/qt_batimentos_tempo.png", utils_d.plotar_qt_tempo(medidas, None))
        self._fig(P, "item_d/qtc_x_rr.png",
                  utils_d.plotar_qtc_x_rr(rr_ant[ok], [("QT sem correção", qt_global[ok])] +
                                          [(f"QTc {n}", s) for n, s in qtc_bat.items()], None))

    # ------------------------------------------------------------------ 9 variabilidade no tempo
    def _passo_vfc_tempo(self):
        r = self.r
        P = "vfc_tempo"
        RR_ms, t_RR, envolve_ext, t_bat = r["RR_ms"], r["t_RR"], r["envolve_ext"], r["t_bat"]
        # ---- intervalos RR (marcas alinhadas, 0,25 ms) ----
        self._log(P, f"\nIntervalos RR: {len(RR_ms)} intervalos de {len(t_bat)} batimentos")
        self._log(P, f"   média = {np.mean(RR_ms):.1f} ms | desvio padrão = {np.std(RR_ms):.1f} ms | "
                     f"mín = {RR_ms.min():.1f} ms | máx = {RR_ms.max():.1f} ms")
        normais = RR_ms[~envolve_ext]
        self._log(P, f"   sem os 2 intervalos da extrassístole: média = {np.mean(normais):.1f} ms | "
                     f"desvio padrão = {np.std(normais):.1f} ms | mín = {normais.min():.1f} | "
                     f"máx = {normais.max():.1f} ms")
        self._tab(P, "item_c/intervalos_rr.csv",
                  pd.DataFrame({"Tempo_s": t_RR, "RR_ms": RR_ms, "EnvolveEctopico": envolve_ext}))
        # ---- item e: estatísticas do RR original e filtrado (MA-3) ----
        rr_filtrado, t_rr_filtrado, t_rr_filtrado_sem_corr = utils_e.filtrar_media_movel(RR_ms, t_RR, 3)
        estatisticas_rr = utils_e.calcular_estatisticas_por_janela(
            {"original": (t_RR, RR_ms), "filtrado": (t_rr_filtrado, rr_filtrado)})
        self._tab(P, "item_e/estatisticas_rr.csv", estatisticas_rr)
        self._log(P, f"\nFiltro MA-3: {len(RR_ms)} RR originais -> {len(rr_filtrado)} filtrados "
                     f"(2 transitórios descartados), atraso = 1 batimento")
        self._log(P, texto_tabela(estatisticas_rr, 1))
        self._fig(P, "item_e/rr_filtrado.png",
                  utils_e.plotar_rr_filtrado(t_RR, RR_ms, rr_filtrado, t_rr_filtrado, t_rr_filtrado_sem_corr,
                                             3, None))
        # ---- item f: seleção na faixa M ± 2σ ----
        series_f = {"original": (t_RR, RR_ms), "filtrado": (t_rr_filtrado, rr_filtrado)}
        resumo_selecao, mascaras_selecao = utils_f.resumir_selecao(series_f, 2)
        self._tab(P, "item_f/resumo_selecao_rr.csv", resumo_selecao)
        self._log(P, "\nSeleção M ± 2σ:")
        self._log(P, texto_tabela(resumo_selecao, 1))
        self._fig(P, "item_f/rr_selecao.png",
                  utils_f.plotar_selecao(series_f, mascaras_selecao, resumo_selecao, 2, None))
        r["mascaras_selecao"] = mascaras_selecao

    # ------------------------------------------------------------------ 10 variabilidade em frequência
    def _passo_vfc_frequencia(self):
        r, p = self.r, self.p
        P = "vfc_frequencia"
        RR_ms, t_RR, envolve_ext = r["RR_ms"], r["t_RR"], r["envolve_ext"]
        fs_rr, duracao_pedaco_welch, ordem_ar = p.fs_rr, p.duracao_pedaco_welch, p.ordem_ar
        ordens_testadas = [8, 12, 16, 20, 24, 32, 48, 64]
        sel = r["mascaras_selecao"]["original"]
        series_g = {"original": (t_RR, RR_ms),
                    "selecionado": (t_RR[sel], RR_ms[sel]),
                    "NN": (t_RR[~envolve_ext], RR_ms[~envolve_ext])}   # só as extrassístoles removidas
        t_unif, rr_unif = utils_g.reamostrar_series(series_g, fs_rr)
        self._log(P, f"\nReamostragem a {fs_rr:.0f} Hz: {t_unif[0]:.2f} a {t_unif[-1]:.2f} s -> {len(t_unif)} amostras")
        self._fig(P, "item_g/rr_reamostrado.png",
                  utils_g.plotar_reamostragem(t_unif, rr_unif, series_g, (t_RR[~sel], RR_ms[~sel]), None))

        espectro_per = {n: utils_g.calcular_periodograma(x, fs_rr) for n, x in rr_unif.items()}
        espectro_welch = {}
        for n, x in rr_unif.items():
            f, psd, _ = utils_g.calcular_welch(x, fs_rr, duracao_pedaco_welch)
            espectro_welch[n] = (f, psd)
        f_ar = np.linspace(0, fs_rr / 2, 2001)
        espectro_ar = {}
        for n, x in rr_unif.items():
            a, s2 = utils_g.estimar_ar_yule_walker(x, ordem_ar)
            espectro_ar[n] = (f_ar, utils_g.calcular_psd_ar(a, s2, fs_rr, f_ar))

        linhas = []
        for metodo, espectros in [("Periodograma", espectro_per), (f"Welch {duracao_pedaco_welch} s", espectro_welch),
                                  (f"AR p={ordem_ar}", espectro_ar)]:
            for n, (f, psd) in espectros.items():
                linhas.append({"Metodo": metodo, "Serie": n, **utils_g.calcular_potencias_faixas(f, psd),
                               "VarianciaSinal_ms2": np.var(rr_unif[n])})
        potencias = pd.DataFrame(linhas)
        self._tab(P, "item_g/potencias_espectrais.csv", potencias)
        self._log(P, "\nPotências por faixa (ms²):")
        self._log(P, texto_tabela(potencias[["Metodo", "Serie", "LF", "HF", "LF/HF", "Total", "VarianciaSinal_ms2"]], 2))

        welch_tamanhos = {d: utils_g.calcular_welch(rr_unif["NN"], fs_rr, d) for d in (32, 64, 128)}
        tabela_tamanhos = pd.DataFrame(
            [{"Metodo": f"Welch {d} s", "Pedacos": K, "Resolucao_Hz": f[1], **utils_g.calcular_potencias_faixas(f, psd)}
             for d, (f, psd, K) in welch_tamanhos.items()] +
            [{"Metodo": "Periodograma", "Pedacos": 1, "Resolucao_Hz": espectro_per["NN"][0][1],
              **utils_g.calcular_potencias_faixas(*espectro_per["NN"])}])
        self._tab(P, "item_g/welch_tamanho_pedaco_nn.csv", tabela_tamanhos)
        self._log(P, "\nNN: efeito do tamanho do pedaço do Welch")
        self._log(P, texto_tabela(tabela_tamanhos[["Metodo", "Pedacos", "Resolucao_Hz", "LF", "HF", "LF/HF"]], 4))

        aic = {n: utils_g.calcular_aic(x, ordens_testadas) for n, x in rr_unif.items()}
        for n, valores in aic.items():
            self._log(P, f"   menor AIC {n}: p = {ordens_testadas[int(np.argmin(valores))]}")

        self._fig(P, "item_g/rr_periodograma.png",
                  utils_g.plotar_espectros(espectro_per, "Periodograma do RR reamostrado (escala linear)", None))
        self._fig(P, "item_g/welch_ruido_branco.png",
                  utils_g.plotar_demonstracao_ruido_branco(len(t_unif), fs_rr, 64, None))
        self._fig(P, "item_g/rr_welch.png",
                  utils_g.plotar_espectros(espectro_welch,
                                           f"Welch: pedaços de {duracao_pedaco_welch} s, Hann, 50% de sobreposição",
                                           None, espectros_fundo={"NN": espectro_per["NN"]}))
        self._fig(P, "item_g/rr_welch_tamanhos_nn.png",
                  utils_g.plotar_tamanhos_pedaco(espectro_per["NN"], welch_tamanhos, None))
        self._fig(P, "item_g/rr_ar.png",
                  utils_g.plotar_espectros(espectro_ar, f"Espectro AR (Yule-Walker, p = {ordem_ar}); linhas finas: Welch",
                                           None, espectros_fundo=espectro_welch))
        self._fig(P, "item_g/rr_ar_ordem.png",
                  utils_g.plotar_ordem_ar(rr_unif["NN"], fs_rr, [8, 16, ordem_ar, 64], espectro_per["NN"],
                                          ordens_testadas, aic, None))

    # ------------------------------------------------------------------ 11 resultados
    def _passo_resultados(self):
        # Resumo para a tela final (a gravação dos arquivos é feita por ``salvar``)
        n_fig = sum(len(v) for v in self.figuras.values())
        n_tab = sum(len(v) for v in self.tabelas.values())
        n_quadros = sum(len(v) for v in self.quadros.values())
        self._log("resultados", f"\nResultados: {n_fig} figuras, {n_quadros} quadros de verificação e {n_tab} tabelas"
                                + (f" | descrição: {self.descricao}" if self.descricao else ""))
