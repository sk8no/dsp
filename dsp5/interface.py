"""Interface gráfica: Lista 1 (exercícios 1 a 4) e Lista 2 (ECG) (PySide6 + figuras do matplotlib).

Duas listas de passos, escolhidas no topo da barra lateral: a Lista 1 (``lista1.py``) e a
Lista 2 (``analise.py``). Cada uma é descrita por um ``Lista`` (passos, métodos, parâmetros);
os dois objetos de análise têm os mesmos nomes, então o resto da interface é o mesmo.

Layout:
- cabeçalho: na Lista 2, o arquivo de trabalho; na Lista 1, o nome da lista; depois que o
    passo roda, os parâmetros dele;
- barra lateral: seletor Lista 1 | Lista 2; na Lista 2, os 12 passos de ``analise.py``
    (na Lista 1, os 13 passos agrupados por exercício), com ✓ verde (rodou) ou ○ (não rodou) à
    esquerda e, depois do nome, o selo "i" azul (aviso: achado nos dados) ou "!" laranja
    (ação: algo para o usuário fazer); no fim, depois de uma linha fina, a Ajuda;
- abas do passo:
    "Parâmetros" (sempre a primeira): à esquerda os campos, o botão Executar, os alertas e
        os métodos fixos do passo; à direita o resultado (registro formatado e os quadros
        de verificação). No passo 1 ficam a escolha do arquivo, a prévia e "Rodar tudo";
        no 7, também a aba de revisão dos batimentos; no 12, o que vai ser salvo,
        "Salvar resultados" e a aba Relatório (o RELATORIO.md, exemplo com o registro do
        professor e os parâmetros padrão);
    uma aba por figura: a rodinha do mouse amplia a figura inteira; embaixo, a barra do
        matplotlib com "Abrir em janela" (cópia congelada, para comparar parâmetros);
- Ajuda: uma aba por documento (.md) do projeto: como usar, implementação, biblioteca e
    exercícios 1 a 4.

Toda a análise está em ``analise.py``; aqui só se mostra e se chama. Rodar:
    python interface.py              (sugere o DSP/dados/ECG_XYZ.txt; só carrega ao executar)
    python interface.py arquivo.txt
Precisa de: pip install pyside6
"""

import html
import pickle
import re
import sys
from dataclasses import asdict, fields
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")   # as figuras vão para dentro das abas; o pyplot não abre janelas

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PySide6.QtCore import QEvent, QRect, QSize, Qt, QTimer, QUrl  # noqa: E402
from PySide6.QtGui import (QAction, QColor, QDesktopServices, QFont, QIcon, QImage, QPainter,  # noqa: E402
                           QPixmap, QTextImageFormat)
from PySide6.QtWidgets import (  # noqa: E402
    QAbstractItemView, QButtonGroup, QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow,
    QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QTableWidget, QTableWidgetItem,
    QStyle, QStyledItemDelegate, QStyleOptionViewItem, QTabWidget, QTextBrowser, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)

from analise import (CHAVES, METODOS, PASSO_DO_PARAMETRO, PASSOS, PASTA_PARAMETROS, PASTA_RESULTADOS,  # noqa: E402
                     TIPOS_REGISTRO, Analise, Parametros, carimbo, pasta_resultados_padrao)
import lista1  # noqa: E402

AZUL, ESCURO, CINZA = "#1d4ed8", "#1f2933", "#52606d"
ESTILO_PRINCIPAL = (f"QPushButton{{background:{AZUL};color:white;border:0;border-radius:6px;"
                    "padding:0 16px;font-size:14px;font-weight:600}")
ESTILO_SECUNDARIO = "QPushButton{background:white;border:1px solid #c3cad4;border-radius:6px;padding:0 14px}"

# Nome de cada parâmetro na tela
ROTULOS = {
    "tipo_registro": "Tipo de registro", "canais": "Canais", "mascara_folga": "Folga da máscara (s)",
    "rede_frequencia": "Frequência da rede", "rede_limiar_db": "Pico mínimo no modo automático (dB)",
    "lms_tau": "Constante de tempo do LMS, τ (s)", "fator_interpolacao": "Fator de interpolação L",
    "janela_vista": "Trecho mostrado (s): início, fim", "limiar_rho": "Correlação mínima (forma do QRS)",
    "fracao_prematuro": "Prematuro se o RR for menor em (fração)", "janela_antes": "Janela antes da marca (s)",
    "janela_depois": "Janela depois da marca (s)", "fator_rms": "Limite do RMS (× a mediana)",
    "fs_rr": "Reamostragem do RR (Hz)",
    "duracao_pedaco_welch": "Pedaço do Welch (s)", "ordem_ar": "Ordem do modelo AR",
}
# Figuras que só vão para os arquivos salvos (na tela, a aba de revisão faz o papel delas)
OCULTAS_NA_TELA = {"item_b/rejeicao.png"}
OPCOES_REDE = [("Automática", "auto"), ("50 Hz", 50), ("60 Hz", 60), ("Sem filtro", None)]

# Item "Ajuda" no fim do menu: não é um passo da análise (não está em PASSOS), só mostra os documentos.
AJUDA = "ajuda"
PASTA = Path(__file__).resolve().parent
DOCUMENTOS = [                               # (título da aba, arquivo)
    ("Como usar", PASTA / "README.md"),
    ("Implementação", PASTA / "IMPLEMENTACAO.md"),
    ("Biblioteca", PASTA.parent / "BIBLIOTECA.md"),
    ("Exercícios 1 a 4", PASTA.parent / "FUNCOES_EX1_A_4.md"),
]
# O relatório fica no passo 12 (Resultados), e não na Ajuda: é o exemplo do que a análise produz
RELATORIO = PASTA / "RELATORIO.md"
AVISO_RELATORIO = ("Relatório de exemplo: feito com o registro do professor (ECG_XYZ.txt) e os parâmetros "
                   "padrão. Os números e as figuras são os dessa análise; não mudam com o registro, os "
                   "parâmetros ou as decisões da análise aberta.")
SEPARADOR = Qt.UserRole + 2                  # item do menu que só desenha uma linha fina
GRUPO = Qt.UserRole + 3                      # título de grupo no menu (Lista 1: um por exercício)
LARGURA_IMAGEM = 1000                        # px: figuras maiores (salvas a 150 dpi) são reduzidas


def rotulo_passo(chave):
    return dict(PASSOS)[chave].split(maxsplit=1)[1]


class Lista:
    """O que a interface precisa saber de uma lista de passos (Lista 1 ou Lista 2).

    A Lista 2 é o ECG (``analise.py``); a Lista 1 são os exercícios 1 a 4 (``lista1.py``).
    Os dois objetos de análise têm os mesmos nomes (rodar, alterar, feitos, figuras,
    registro...), então o resto da interface trata os dois do mesmo jeito.
    """

    def __init__(self, nome, passos, metodos, passo_do_parametro, rotulos, parametros, necessarios, grupos=None):
        self.nome = nome
        self.passos = passos                      # [(chave, rótulo no menu)]
        self.chaves = [c for c, _ in passos]
        self.metodos = metodos
        self.passo_do_parametro = passo_do_parametro
        self.rotulos = rotulos
        self.parametros = parametros              # a dataclass dos parâmetros
        self.necessarios = necessarios            # passo -> passos que precisam rodar antes (inclusive ele)
        self.grupos = grupos or {}                # chave -> título de grupo mostrado antes dela no menu

    def rotulo(self, chave):
        """Rótulo sem o número ("3.3 Projeto do FIR" -> "Projeto do FIR")."""
        texto = dict(self.passos).get(chave, chave.capitalize())
        partes = texto.split(maxsplit=1)
        return partes[1] if len(partes) == 2 and partes[0][0].isdigit() else texto


LISTAS = {
    "lista2": Lista("ECG-3c", PASSOS, METODOS, PASSO_DO_PARAMETRO, ROTULOS, Parametros,
                    lambda passo: CHAVES[:CHAVES.index(passo) + 1]),
    "lista1": Lista("Lista 1", [(c, r) for c, r, _ in lista1.PASSOS], lista1.METODOS, lista1.PASSO_DO_PARAMETRO,
                    lista1.ROTULOS, lista1.Parametros, lista1.Lista1.necessarios,
                    {next(c for c, _, e in lista1.PASSOS if e == ex): titulo   # 1º passo de cada exercício
                     for ex, titulo in lista1.GRUPOS.items()}),
}
NOMES_LISTAS = {"lista1": "Lista 1 – exercícios 1 a 4", "lista2": "ECG-3c – ECG de 3 canais (exercício 5)"}


def texto_valor(valor):
    if isinstance(valor, (list, tuple)):
        return ", ".join(texto_valor(v) for v in valor)
    if isinstance(valor, float):
        return f"{valor:g}".replace(".", ",")
    return "sem filtro" if valor is None else str(valor)


# Menu: à esquerda, ✓ verde (rodou) ou ○ (não rodou); depois do nome do passo, um selo:
# "i" azul (achado nos dados, só informa) ou "!" laranja (algo para o usuário fazer).
ICONES = {"feito": ("#3ebd93", "✓", ESCURO)}
SELOS = {"aviso": ("#3b82f6", "i", "white"), "acao": ("#f59e0b", "!", ESCURO)}
PAPEL_SELO = Qt.UserRole + 1


class DelegadoMenu(QStyledItemDelegate):
    """Desenha o item do menu e, logo depois do texto, o selo de aviso ou de ação."""

    def paint(self, pintor, opcao, indice):
        if indice.data(GRUPO):                           # título do exercício (não clicável)
            pintor.save()
            f = QFont(opcao.font)
            f.setBold(True)
            f.setPointSize(max(f.pointSize() - 1, 8))
            pintor.setFont(f)
            pintor.setPen(QColor("#9aa5b1"))
            pintor.drawText(opcao.rect.adjusted(10, 0, 0, 0), Qt.AlignLeft | Qt.AlignVCenter, indice.data(GRUPO))
            pintor.restore()
            return
        if indice.data(SEPARADOR):                       # linha fina entre os passos e a Ajuda
            pintor.save()
            pintor.setPen(QColor("#3e4c59"))
            y = opcao.rect.center().y()
            pintor.drawLine(opcao.rect.left() + 8, y, opcao.rect.right() - 8, y)
            pintor.restore()
            return
        super().paint(pintor, opcao, indice)
        selo = indice.data(PAPEL_SELO)
        if selo not in SELOS:
            return
        opt = QStyleOptionViewItem(opcao)
        self.initStyleOption(opt, indice)
        caixa_texto = opt.widget.style().subElementRect(QStyle.SE_ItemViewItemText, opt, opt.widget)
        x = caixa_texto.left() + opt.fontMetrics.horizontalAdvance(opt.text) + 8
        y = caixa_texto.center().y() - 8
        fundo, simbolo, cor = SELOS[selo]
        pintor.save()
        pintor.setRenderHint(QPainter.Antialiasing)
        pintor.setPen(Qt.NoPen)
        pintor.setBrush(QColor(fundo))
        pintor.drawEllipse(x, y, 16, 16)
        pintor.setPen(QColor(cor))
        f = QFont(opt.font)
        f.setBold(True)
        f.setPointSize(8)
        pintor.setFont(f)
        pintor.drawText(QRect(x, y, 16, 16), Qt.AlignCenter, simbolo)
        pintor.restore()


def icone_estado(estado):
    """Bolinha à esquerda do menu: ✓ verde (rodou, com ou sem selo) ou ○ vazada (não rodado)."""
    if estado in SELOS:
        estado = "feito"
    pix = QPixmap(22, 22)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    if estado not in ICONES:
        p.setPen(QColor("#9aa5b1"))
        p.drawEllipse(3, 3, 15, 15)
    else:
        fundo, simbolo, cor = ICONES[estado]
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(fundo))
        p.drawEllipse(2, 2, 18, 18)
        p.setPen(QColor(cor))
        f = QFont()
        f.setBold(True)
        f.setPointSize(9)
        p.setFont(f)
        p.drawText(QRect(2, 2, 18, 18), Qt.AlignCenter, simbolo)
    p.end()
    return QIcon(pix)


def ler_previa(caminho, n=12):
    """Primeiras linhas do arquivo, separadas em colunas (só para mostrar; não carrega o registro).

    Separador: ';', tabulação, ',' ou espaços, o que aparecer na primeira linha de dados.
    Devolve (cabeçalho ou None, linhas, total de linhas do arquivo).
    """
    with open(caminho, encoding="utf-8", errors="replace") as f:
        primeiras = [f.readline().rstrip("\n") for _ in range(n + 1)]
        total = len(primeiras) + sum(1 for _ in f)
    primeiras = [lin for lin in primeiras if lin.strip()]
    if not primeiras:
        return None, [], 0
    amostra = primeiras[1] if len(primeiras) > 1 else primeiras[0]
    sep = next((s_ for s_ in (";", "\t", ",") if s_ in amostra), None)   # None: espaços

    def partes(lin):
        return [c.strip() for c in lin.split(sep)] if sep else lin.split()

    def eh_numero(c):
        try:
            float(c.replace(",", "."))
            return True
        except ValueError:
            return False
    cab = partes(primeiras[0])
    if all(eh_numero(c) for c in cab):
        return None, [partes(lin) for lin in primeiras[:n]], total
    return cab, [partes(lin) for lin in primeiras[1:n + 1]], total


_DECIMAL = re.compile(r"\d[.,]\d")


def registro_html(linhas):
    """Transforma o registro (texto do terminal) em HTML legível.

    Blocos separados por linha em branco; em cada bloco:
    - a primeira linha vira título (negrito);
    - linhas seguidas com o mesmo número de "|" viram tabela (a primeira é o cabeçalho
      se não tiver número decimal, ex.: "canal | QT | Bazett");
    - linhas seguidas alinhadas por espaços (tabelas do pandas) ficam em fonte de largura fixa;
    - o resto vira parágrafo, recuado se a linha começava com espaços.
    """
    blocos, atual = [], []
    for linha in "\n".join(linhas).split("\n"):
        if linha.strip():
            atual.append(linha)
        elif atual:
            blocos.append(atual)
            atual = []
    if atual:
        blocos.append(atual)

    def eh_pandas(lin):
        return "|" not in lin and len(re.findall(r"\S\s{2,}\S", lin.strip())) >= 2

    partes = []
    for bloco in blocos:
        # a primeira linha é título, a não ser que já seja o cabeçalho de uma tabela com "|"
        comeca_tabela = bloco[0].count("|") >= 2 and len(bloco) > 1 and bloco[1].count("|") == bloco[0].count("|")
        i = 0 if comeca_tabela else 1
        if not comeca_tabela:
            partes.append(f"<p class='tit'>{html.escape(bloco[0].strip())}</p>")
        while i < len(bloco):
            lin = bloco[i]
            n_barras = lin.count("|")
            if n_barras >= 2:                                  # tabela com "|"
                j = i
                while j < len(bloco) and bloco[j].count("|") == n_barras:
                    j += 1
                linhas_t = [[c.strip() for c in b.split("|")] for b in bloco[i:j]]
                cab = not _DECIMAL.search(bloco[i])
                corpo = "".join(
                    "<tr>" + "".join(f"<{'th' if cab and k == 0 else 'td'}>{html.escape(c)}"
                                     f"</{'th' if cab and k == 0 else 'td'}>" for c in cel) + "</tr>"
                    for k, cel in enumerate(linhas_t))
                partes.append(f"<table cellspacing='0'>{corpo}</table>")
                i = j
            elif eh_pandas(lin):                               # tabela alinhada por espaços
                j = i
                while j < len(bloco) and (eh_pandas(bloco[j]) or bloco[j].startswith(" ")) and "|" not in bloco[j]:
                    j += 1
                partes.append("<pre>" + html.escape("\n".join(bloco[i:j])) + "</pre>")
                i = j
            else:
                recuo = " class='rec'" if lin.startswith(" ") else ""
                partes.append(f"<p{recuo}>{html.escape(lin.strip())}</p>")
                i += 1
    estilo = (f"<style>body{{font-family:'Segoe UI',Inter,sans-serif;font-size:13px;color:{ESCURO}}}"
              "p{margin:2px 0} p.tit{font-weight:600;font-size:14px;margin-top:12px}"
              "p.rec{margin-left:16px;color:#323f4b}"
              "table{margin:4px 0 4px 16px;border-collapse:collapse}"
              "th,td{border:1px solid #d5dae1;padding:3px 10px;text-align:center}"
              "th{background:#eef1f5;font-weight:600}"
              "pre{font-family:Consolas,'Courier New',monospace;font-size:12px;margin:4px 0 4px 16px}</style>")
    return estilo + "".join(partes)


def quadro_html(q):
    """Um quadro de verificações (item A) como tabela HTML, com as células de problema em vermelho."""
    cab = "".join(f"<th>{html.escape(c)}</th>" for c in q["colunas"])
    corpo = ""
    for linha, destaque in zip(q["linhas"], q["destaque"]):
        celulas = "".join(
            f"<td style='{'background:#f4b6b6;' if d else ''}{'text-align:left' if j == 0 else ''}'>"
            f"{html.escape(v)}</td>" for j, (v, d) in enumerate(zip(linha, destaque)))
        corpo += f"<tr>{celulas}</tr>"
    nota = html.escape(q["nota"])
    return (f"<p class='tit'>{html.escape(q['titulo'])}</p><table cellspacing='0'><tr>{cab}</tr>{corpo}</table>"
            f"<pre style='color:{CINZA}'>{nota}</pre>")


def caixa_registro(linhas, quadros=()):
    """Resultado do passo: registro formatado (sem cara de terminal) e os quadros de verificação."""
    reg = QTextBrowser()
    reg.setHtml(registro_html(linhas) + "".join(quadro_html(q) for _, q in quadros))
    reg.setStyleSheet("QTextBrowser{background:white;border:1px solid #d5dae1;border-radius:6px;padding:8px}")
    return reg


def legenda(texto):
    rot = QLabel(texto.upper())
    rot.setStyleSheet(f"color:{CINZA};font-size:11px;letter-spacing:1px")
    return rot


class FiguraAjustada(QScrollArea):
    """Mostra uma figura do matplotlib inteira, escalada para caber; a rodinha amplia.

    O normal do matplotlib numa janela é mudar o TAMANHO da figura (em polegadas) junto com
    a janela, o que embola títulos e tabelas pensados para o tamanho original. Aqui o tamanho
    em polegadas fica fixo e muda a resolução (dpi): a figura encolhe ou cresce por inteiro,
    como uma imagem, mantendo a proporção.
    Rodinha do mouse: amplia ou reduz a figura inteira em volta do cursor (de 1× = cabe na
    tela até 8×); ampliada, as barras de rolagem andam por ela. As ferramentas do matplotlib
    (zoom num retângulo, arrastar os eixos) continuam funcionando.
    """

    def __init__(self, fig):
        super().__init__()
        self.fig = fig
        self.polegadas = fig.get_size_inches().copy()
        self.zoom = 1.0
        self.setFrameShape(QFrame.NoFrame)
        self.setAlignment(Qt.AlignCenter)
        self.folha = QWidget()
        self.canvas = FigureCanvasQTAgg(fig)
        self.canvas.setParent(self.folha)
        self.canvas.installEventFilter(self)            # a rodinha fica com a interface, não com o matplotlib
        self.canvas.setToolTip("Rodinha do mouse: ampliar ou reduzir a figura")
        self.setWidget(self.folha)

    def _aplicar(self):
        vw, vh = self.viewport().width(), self.viewport().height()
        larg, alt = self.polegadas
        escala = min(vw / larg, vh / alt) * self.zoom   # pixels por polegada
        rw, rh = int(larg * escala), int(alt * escala)
        if rw < 10 or rh < 10:
            return
        razao = self.canvas.device_pixel_ratio
        if hasattr(self.fig, "_original_dpi"):          # o matplotlib refaz o dpi a partir deste valor
            self.fig._original_dpi = escala
        self.fig.set_dpi(escala * razao)
        self.folha.resize(rw, rh)
        self.canvas.setGeometry(0, 0, rw, rh)
        self.canvas.draw_idle()

    def resizeEvent(self, evento):
        super().resizeEvent(evento)
        self._aplicar()

    def eventFilter(self, obj, evento):
        if obj is self.canvas and evento.type() == QEvent.Wheel:
            passos = evento.angleDelta().y() / 120
            novo = min(max(self.zoom * 1.2 ** passos, 1.0), 8.0)
            if novo != self.zoom:
                p = evento.position()                        # ponto sob o cursor, na figura
                fx, fy = p.x() / max(self.folha.width(), 1), p.y() / max(self.folha.height(), 1)
                no_vp = self.canvas.mapTo(self.viewport(), p.toPoint())   # onde o cursor está na tela
                self.zoom = novo
                self._aplicar()
                # mantém o mesmo ponto da figura debaixo do cursor
                self.horizontalScrollBar().setValue(int(fx * self.folha.width() - no_vp.x()))
                self.verticalScrollBar().setValue(int(fy * self.folha.height() - no_vp.y()))
            return True
        return super().eventFilter(obj, evento)


class PainelFigura(QWidget):
    """Uma figura com a barra do matplotlib embaixo; no começo da barra, Abrir em janela."""

    def __init__(self, fig, janela=None, titulo=""):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.figura = FiguraAjustada(fig)
        lay.addWidget(self.figura, 1)
        # A barra do matplotlib se conecta aos eventos do mouse, e essas conexões ficam guardadas
        # na FIGURA (não no canvas). Como a mesma figura é mostrada de novo cada vez que a aba é
        # remontada, as conexões da barra anterior (já apagada) precisam sair; senão, cada
        # movimento do mouse tenta escrever na barra velha ("QLabel already deleted").
        for cid in getattr(fig, "_conexoes_barra", []):
            fig.canvas.mpl_disconnect(cid)
        barra = NavigationToolbar2QT(self.figura.canvas, self)
        fig._conexoes_barra = [barra._id_press, barra._id_release, barra._id_drag]
        if janela is not None:                    # só na janela principal (não nas cópias)
            primeira = barra.actions()[0] if barra.actions() else None
            destacar = QAction("⧉ Abrir em janela", barra)
            destacar.setToolTip("Abre uma cópia congelada desta figura numa janela separada")
            destacar.triggered.connect(lambda: janela.abrir_em_janela(fig, titulo))
            barra.insertAction(primeira, destacar)
            barra.insertSeparator(primeira)
        lay.addWidget(barra)


def _tabela_batimentos(linhas_titulos):
    """Tabela só de leitura, uma linha por batimento, seleção por linha."""
    t = QTableWidget(0, len(linhas_titulos))
    t.setHorizontalHeaderLabels(linhas_titulos)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.setSelectionBehavior(QAbstractItemView.SelectRows)
    t.setSelectionMode(QAbstractItemView.SingleSelection)
    cab = t.horizontalHeader()
    for col in range(len(linhas_titulos)):
        cab.setSectionResizeMode(col, QHeaderView.ResizeToContents)
    cab.setStretchLastSection(True)
    return t


class AbaRevisao(QWidget):
    """Revisão dos batimentos (passo 7).

    À esquerda, duas tabelas:
    - "Sugeridos para rejeição": os que os critérios automáticos rejeitam, do pior para o
      menos grave. Motivo: o principal (todos aparecem à direita). Situação: "pendente"
      até o usuário decidir. Embaixo, "Automático: rejeitar todos os pendentes".
    - "Aceitos perto do limite" (ou todos os aceitos, com a caixa marcada): aceitos pelos
      critérios, para conferir; não precisam de decisão.
    À direita, o batimento sobre a mediana, todos os motivos e Aceitar / Rejeitar / Voltar a
    pendente. Cada decisão vale na hora: o passo 7 roda de novo (menos de 1 s) e os passos
    seguintes ficam pendentes. Enquanto houver pendentes, vale a sugestão automática.
    """

    def __init__(self, janela, selecionado=None, mostrar_todos=False):
        super().__init__()
        self.janela = janela
        r = janela.analise.r
        self.r, self.rej = r, r["rejeicao"]
        self.mostrar_todos = mostrar_todos
        rej = self.rej
        self.manuais = set(int(i) for i in rej["manuais"])
        self.sugeridos = [int(i) for i in rej["sugeridos"]]
        if mostrar_todos:
            self.outros = [i for i in range(len(rej["aceitos"])) if i not in self.sugeridos]
        else:
            self.outros = [int(i) for i in rej["perto"]]
        self.atual = None

        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(16)
        esquerda = QVBoxLayout()
        esquerda.addWidget(legenda(f"Sugeridos para rejeição ({len(rej['pendentes'])} pendentes)"))
        self.tab_sug = _tabela_batimentos(["Tempo (s)", "Corr.", "RMS", "Másc. (ms)", "Motivo", "Situação"])
        self._preencher(self.tab_sug, self.sugeridos, sugerido=True)
        esquerda.addWidget(self.tab_sug, 3)
        automatico = QPushButton("Automático: rejeitar todos os pendentes")
        automatico.setMinimumHeight(34)
        automatico.setStyleSheet(ESTILO_SECUNDARIO)
        automatico.setEnabled(len(rej["pendentes"]) > 0)
        automatico.clicked.connect(self._rejeitar_pendentes)
        esquerda.addWidget(automatico)
        esquerda.addWidget(legenda("Todos os aceitos pelos critérios" if mostrar_todos else
                                   "Aceitos perto do limite (para conferir)"))
        self.tab_outros = _tabela_batimentos(["Tempo (s)", "Corr.", "RMS", "Másc. (ms)", "Situação"])
        self._preencher(self.tab_outros, self.outros, sugerido=False)
        esquerda.addWidget(self.tab_outros, 2)
        todos = QCheckBox("Mostrar todos os aceitos")
        todos.setChecked(mostrar_todos)
        todos.toggled.connect(self._alternar_todos)
        esquerda.addWidget(todos)
        lay.addLayout(esquerda, 2)

        direita = QVBoxLayout()
        self.titulo = QLabel("")
        self.titulo.setStyleSheet("font-size:15px;font-weight:600")
        self.detalhe = QLabel("")
        self.detalhe.setWordWrap(True)
        self.detalhe.setStyleSheet(f"color:{CINZA};font-size:13px")
        direita.addWidget(self.titulo)
        direita.addWidget(self.detalhe)
        self.fig = Figure(figsize=(9, 3.2), dpi=100, layout="tight")   # figura própria (não passa pelo pyplot)
        self.canvas = FigureCanvasQTAgg(self.fig)
        direita.addWidget(self.canvas, 1)
        botoes = QHBoxLayout()
        for texto, valor, estilo in [("Aceitar", True, ESTILO_PRINCIPAL), ("Rejeitar", False, ESTILO_PRINCIPAL),
                                     ("Voltar a pendente", None, ESTILO_SECUNDARIO)]:
            b = QPushButton(texto)
            b.setMinimumHeight(38)
            b.setStyleSheet(estilo)
            b.clicked.connect(lambda _=False, v=valor: self._decidir(v))
            botoes.addWidget(b)
        botoes.addStretch(1)
        for texto, passo in [("◀ anterior", -1), ("próximo ▶", 1)]:
            b = QPushButton(texto)
            b.setMinimumHeight(38)
            b.setStyleSheet(ESTILO_SECUNDARIO)
            b.clicked.connect(lambda _=False, d=passo: self._andar(d))
            botoes.addWidget(b)
        direita.addLayout(botoes)
        lay.addLayout(direita, 3)

        self.tab_sug.currentCellChanged.connect(lambda lin, *_: self._escolher(self.tab_sug, lin))
        self.tab_outros.currentCellChanged.connect(lambda lin, *_: self._escolher(self.tab_outros, lin))
        # volta ao batimento que estava selecionado (ou o primeiro sugerido)
        for tabela, lista in [(self.tab_sug, self.sugeridos), (self.tab_outros, self.outros)]:
            if selecionado in lista:
                tabela.setCurrentCell(lista.index(selecionado), 0)
                break
        else:
            if self.sugeridos:
                self.tab_sug.setCurrentCell(0, 0)
            elif self.outros:
                self.tab_outros.setCurrentCell(0, 0)

    def _situacao(self, i):
        if i in self.manuais:
            return "aceito" if self.rej["aceitos"][i] else "rejeitado"
        return "pendente" if i in self.sugeridos else "aceito (critérios)"

    def _preencher(self, tabela, lista, sugerido):
        r, rej = self.r, self.rej
        tabela.setRowCount(len(lista))
        for lin, i in enumerate(lista):
            valores = [f"{r['t_bat_enq'][i]:.1f}", f"{r['rho'][i]:.3f}", f"{rej['rms_dif'][i]:.3f}",
                       f"{r['ms_mascarados'][i]:.0f}"]
            if sugerido:
                valores.append(rej["motivos_auto"][i].split(", ")[0])     # só o principal (todos à direita)
            valores.append(self._situacao(i))
            for col, v in enumerate(valores):
                item = QTableWidgetItem(v)
                if sugerido and i not in self.manuais:
                    item.setBackground(QColor("#fff4e5"))                # pendente
                elif not rej["aceitos"][i]:
                    item.setBackground(QColor("#fbe3e3"))                # rejeitado
                if i in self.manuais:
                    f = item.font()
                    f.setBold(True)
                    item.setFont(f)
                tabela.setItem(lin, col, item)

    def _escolher(self, tabela, lin):
        lista = self.sugeridos if tabela is self.tab_sug else self.outros
        if not 0 <= lin < len(lista):
            return
        outra = self.tab_outros if tabela is self.tab_sug else self.tab_sug
        outra.blockSignals(True)
        outra.clearSelection()
        outra.setCurrentCell(-1, -1)
        outra.blockSignals(False)
        self.tabela_atual = tabela
        self.atual = lista[lin]
        self._desenhar(self.atual)

    def _andar(self, d):
        tabela = getattr(self, "tabela_atual", self.tab_sug)
        if tabela.rowCount():
            tabela.setCurrentCell(min(max(tabela.currentRow() + d, 0), tabela.rowCount() - 1), 0)

    def _alternar_todos(self, sim):
        self.janela.estado_revisao = (self.atual, sim)
        self.janela.editores = {}
        self.janela.escolher_passo("rejeicao")

    def _decidir(self, valor):
        if self.atual is not None:
            self.janela.decidir([self.r["t_bat_alin"][self.atual]], valor, self.atual, self.mostrar_todos)

    def _rejeitar_pendentes(self):
        pend = [int(i) for i in self.rej["pendentes"]]
        if pend:
            self.janela.decidir([self.r["t_bat_alin"][i] for i in pend], False, self.atual, self.mostrar_todos)

    def _desenhar(self, i):
        r, rej = self.r, self.rej
        t_quadro = r["t_quadro"]
        aceito = bool(rej["aceitos"][i])
        sugestao = "rejeitar" if i in self.sugeridos else "aceitar"
        self.titulo.setText(f"Batimento de {r['t_bat_enq'][i]:.1f} s – situação: {self._situacao(i)}")
        self.detalhe.setText(f"Sugestão automática: {sugestao}"
                             + (f" (motivos: {rej['motivos_auto'][i]})" if rej["motivos_auto"][i] else "")
                             + f" | correlação {r['rho'][i]:.3f} | RMS {rej['rms_dif'][i]:.3f} "
                             f"(limite {rej['limiar_rms']:.3f}) | máscara {r['ms_mascarados'][i]:.0f} ms")
        self.fig.clear()
        nomes = list(r["quadros_alinhados"])
        mascara = r["mascara"]
        n_mascara = len(next(iter(mascara.values())))
        idx = np.clip(np.round((r["t_bat_alin"][i] + t_quadro / 1000) * r["fs"]).astype(int), 0, n_mascara - 1)
        for k, nome in enumerate(nomes):
            ax = self.fig.add_subplot(1, len(nomes), k + 1)
            ax.plot(t_quadro, rej["mediana_alinhada"][nome], color="black", linewidth=1.4, label="mediana")
            ax.plot(t_quadro, r["quadros_alinhados"][nome][i], color="tab:blue" if aceito else "tab:red",
                    linewidth=0.8, label="este batimento")
            if mascara[nome][idx].any():
                ax.fill_between(t_quadro, 0, 1, where=mascara[nome][idx], color="tab:gray", alpha=0.3,
                                transform=ax.get_xaxis_transform(), label="mascarado")
            ax.set_title(f"Canal {nome}", fontsize=10)
            ax.set_xlabel("ms em relação à marca", fontsize=8)
            ax.tick_params(labelsize=8)
            ax.grid(True, alpha=0.3)
            if k == 0:
                ax.legend(fontsize=7, loc="upper right")
        self.canvas.draw_idle()


def icone_ajuda(texto="?"):
    """Símbolo numa bolinha cinza, para itens do menu que não rodam (Ajuda, Resultados da Lista 1)."""
    pix = QPixmap(22, 22)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#7b8794"))
    p.drawEllipse(2, 2, 18, 18)
    p.setPen(QColor("white"))
    f = QFont()
    f.setBold(True)
    f.setPointSize(9)
    p.setFont(f)
    p.drawText(QRect(2, 2, 18, 18), Qt.AlignCenter, texto)
    p.end()
    return QIcon(pix)


class VisorDocumento(QTextBrowser):
    """Um documento .md numa aba da Ajuda.

    O Qt lê o Markdown direto (setSource com arquivo .md): títulos, listas, tabelas e as
    figuras, que são procuradas a partir da pasta do documento. Links: para outro documento
    da Ajuda, troca de aba; http(s), abre no navegador; os demais (ex.: requirements.txt),
    abre no programa padrão do sistema.
    """

    def __init__(self, arquivo, ao_pedir_documento):
        super().__init__()
        self.ao_pedir_documento = ao_pedir_documento
        self.setOpenLinks(False)                         # os links são tratados em _link
        self.anchorClicked.connect(self._link)
        self.setStyleSheet("QTextBrowser{border:0;padding:12px 24px;background:white;font-size:13px}")
        if not arquivo.exists():
            self.setMarkdown(f"# {arquivo.name}\n\nArquivo não encontrado: `{arquivo}`")
            return
        self.setSource(QUrl.fromLocalFile(str(arquivo)))
        self._limitar_imagens(arquivo.parent)

    def _limitar_imagens(self, pasta):
        """Reduz as figuras mais largas que LARGURA_IMAGEM (o Markdown não tem largura)."""
        doc = self.document()
        bloco = doc.begin()
        while bloco.isValid():
            it = bloco.begin()
            while not it.atEnd():
                frag = it.fragment()
                fmt = frag.charFormat()
                if fmt.isImageFormat():
                    img_fmt = fmt.toImageFormat()
                    largura = QImage(str(pasta / img_fmt.name())).width()
                    if largura > LARGURA_IMAGEM:
                        novo = QTextImageFormat(img_fmt)
                        novo.setWidth(LARGURA_IMAGEM)    # a altura acompanha
                        cursor = self.textCursor()
                        cursor.setPosition(frag.position())
                        cursor.setPosition(frag.position() + frag.length(), cursor.MoveMode.KeepAnchor)
                        cursor.setCharFormat(novo)
                it += 1
            bloco = bloco.next()

    def _link(self, url):
        if url.scheme() in ("http", "https"):
            QDesktopServices.openUrl(url)
            return
        if not url.isLocalFile() and not url.path():      # só uma âncora (#seção)
            self.scrollToAnchor(url.fragment())
            return
        alvo = Path(self.source().toLocalFile()).parent / url.path() if not url.isLocalFile() \
            else Path(url.toLocalFile())
        alvo = alvo.resolve()
        if not self.ao_pedir_documento(alvo):            # não é um documento da Ajuda
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(alvo)))


class Janela(QMainWindow):
    def __init__(self, arquivo=None):
        super().__init__()
        self.setWindowTitle("Processamento de Sinais")
        self.ecg = None                           # Lista 2: a análise do registro de ECG (Analise)
        self.l1 = lista1.Lista1()                 # Lista 1: exercícios 1 a 4 (sem arquivo de registro)
        self.l1.eco = False
        self.lista_atual = "lista2"
        self.passo_por_lista = {"lista1": lista1.CHAVES[0], "lista2": "carregar"}   # volta onde estava
        self.passo = "carregar"
        self.editores = {}
        self.janelas_soltas = []                  # cópias abertas em janela separada
        self.estado_revisao = (None, False)       # (batimento selecionado, mostrar todos) na revisão
        # Onde ficam os resultados de cada lista; cada gravação cria ali uma subpasta nova
        # <registro>_<data-hora>. Padrão: DSP/resultados.
        self.pastas_saida = {"lista1": PASTA_RESULTADOS, "lista2": PASTA_RESULTADOS}

        central = QWidget()
        self.setCentralWidget(central)
        raiz = QVBoxLayout(central)
        raiz.setContentsMargins(0, 0, 0, 0)
        raiz.setSpacing(0)
        self.cabecalho = self._montar_cabecalho()
        raiz.addWidget(self.cabecalho)

        corpo = QHBoxLayout()
        corpo.setSpacing(0)
        raiz.addLayout(corpo, 1)
        barra = QWidget()                         # barra lateral: seletor de lista + menu de passos
        barra.setFixedWidth(240)
        barra.setStyleSheet(f"background:{ESCURO}")
        lay_barra = QVBoxLayout(barra)
        lay_barra.setContentsMargins(8, 10, 8, 0)
        lay_barra.setSpacing(4)
        seletor = QHBoxLayout()
        seletor.setSpacing(4)
        self.botoes_lista = QButtonGroup(self)
        for chave_l in ("lista1", "lista2"):
            b = QPushButton(LISTAS[chave_l].nome)
            b.setCheckable(True)
            b.setChecked(chave_l == self.lista_atual)
            b.setMinimumHeight(28)
            b.setToolTip(NOMES_LISTAS[chave_l])
            b.setStyleSheet("QPushButton{background:#323f4b;color:#cbd2d9;border:0;border-radius:6px;font-weight:600}"
                            f"QPushButton:checked{{background:{AZUL};color:white}}")
            b.clicked.connect(lambda _, c=chave_l: self.trocar_lista(c))
            self.botoes_lista.addButton(b)
            seletor.addWidget(b)
        lay_barra.addLayout(seletor)
        self.menu = QListWidget()
        self.menu.setIconSize(QSize(22, 22))
        self.menu.setItemDelegate(DelegadoMenu(self.menu))
        self.menu.setStyleSheet(
            f"QListWidget{{background:{ESCURO};color:#e4e7eb;border:0;padding:4px 0px;font-size:13px}}"
            "QListWidget::item{padding:1px 6px;border-radius:6px}"
            f"QListWidget::item:selected{{background:{AZUL};color:white}}"
            "QListWidget::item:hover:!selected{background:#323f4b}")
        self.menu.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.menu.setTextElideMode(Qt.ElideRight)         # rótulo comprido termina em "…"
        self.menu.currentRowChanged.connect(self._item_menu)
        self._montar_menu()
        lay_barra.addWidget(self.menu, 1)
        corpo.addWidget(barra)
        self.abas = QTabWidget()
        self.abas.setDocumentMode(True)
        self.aba_por_passo = {}                   # última aba aberta em cada passo (volta nela)
        self.montando_abas = False
        self.abas.currentChanged.connect(self._lembrar_aba)
        corpo.addWidget(self.abas, 1)

        self.statusBar().showMessage("Pronto")
        # Arquivo padrão já escolhido, mas NÃO carregado: o usuário pode trocar antes de executar
        arquivo = arquivo or (PASTA.parent / "dados" / "ECG_XYZ.txt")   # arquivos de entrada: DSP/dados
        if Path(arquivo).exists():
            self.abrir(arquivo)
        self.menu.setCurrentRow(0)
        self.escolher_passo("carregar")

    # ------------------------------------------------------------------ listas
    @property
    def L(self):
        """Descritor da lista mostrada (passos, métodos, parâmetros)."""
        return LISTAS[self.lista_atual]

    @property
    def pasta_saida(self):
        """Pasta-base dos resultados da lista atual (dentro dela, uma subpasta nova a cada gravação)."""
        return self.pastas_saida[self.lista_atual]

    @pasta_saida.setter
    def pasta_saida(self, valor):
        self.pastas_saida[self.lista_atual] = valor

    @property
    def analise(self):
        """O objeto de análise da lista mostrada: Analise (Lista 2) ou Lista1."""
        return self.ecg if self.lista_atual == "lista2" else self.l1

    @analise.setter
    def analise(self, valor):                     # só a Lista 2 troca de objeto (outro arquivo)
        self.ecg = valor

    def _montar_menu(self):
        """Itens do menu da lista atual: títulos de grupo, passos, linha fina e Ajuda."""
        self.menu.blockSignals(True)
        self.menu.clear()
        for chave, rotulo in self.L.passos:
            if chave in self.L.grupos:
                titulo = QListWidgetItem("")
                titulo.setFlags(Qt.NoItemFlags)
                titulo.setData(GRUPO, self.L.grupos[chave])
                titulo.setSizeHint(QSize(10, 20))
                self.menu.addItem(titulo)
            item = QListWidgetItem(rotulo)
            item.setData(Qt.UserRole, chave)
            self.menu.addItem(item)
        if self.lista_atual == "lista1":                  # Lista 1: Resultados (salvar) não é um passo que roda
            res = QListWidgetItem("Resultados")
            res.setData(Qt.UserRole, "resultados")
            res.setIcon(icone_ajuda("⇩"))
            self.menu.addItem(res)
        linha = QListWidgetItem("")                       # separa a Ajuda dos passos (sem número)
        linha.setFlags(Qt.NoItemFlags)
        linha.setData(SEPARADOR, True)
        linha.setSizeHint(QSize(10, 9))
        self.menu.addItem(linha)
        ajuda = QListWidgetItem("Ajuda")
        ajuda.setData(Qt.UserRole, AJUDA)
        ajuda.setIcon(icone_ajuda())
        self.menu.addItem(ajuda)
        self.menu.blockSignals(False)
        self._atualizar_menu()

    def _linha_do_passo(self, chave):
        for i in range(self.menu.count()):
            if self.menu.item(i).data(Qt.UserRole) == chave:
                return i
        return -1

    def selecionar(self, chave, lista=None):
        """Mostra um passo (trocando de lista, se for preciso), como um clique no menu."""
        if lista and lista != self.lista_atual:
            self.trocar_lista(lista, mostrar=False)
        linha = self._linha_do_passo(chave)
        if self.menu.currentRow() != linha:
            self.menu.setCurrentRow(linha)               # chama escolher_passo
        else:
            self.escolher_passo(chave)

    def trocar_lista(self, lista, mostrar=True):
        if lista == self.lista_atual:
            return
        if self.editores and self._aplicar_parametros():   # não perde o que foi editado
            self._atualizar_menu()
        self.editores = {}
        self.lista_atual = lista
        for b in self.botoes_lista.buttons():
            b.setChecked(b.text() == self.L.nome)
        self._montar_menu()
        if mostrar:
            self.selecionar(self.passo_por_lista[lista])

    # ------------------------------------------------------------------ cabeçalho
    def _montar_cabecalho(self):
        cab = QFrame()
        cab.setStyleSheet("QFrame{background:white;border-bottom:1px solid #d5dae1}")
        lay = QHBoxLayout(cab)
        lay.setContentsMargins(16, 8, 16, 8)
        titulo = QLabel("Processamento de Sinais")
        titulo.setStyleSheet("font-weight:700;font-size:15px;border:0")
        lay.addWidget(titulo)
        caixa = QFrame()
        caixa.setStyleSheet("QFrame{background:#f1f4f8;border:0;border-radius:6px}")
        lay_caixa = QHBoxLayout(caixa)
        lay_caixa.setContentsMargins(12, 6, 12, 6)
        self.rotulo_arquivo = QLabel("(nenhum arquivo)")
        self.rotulo_arquivo.setStyleSheet("font-weight:600;font-size:14px")
        self.rotulo_info = QLabel("")            # parâmetros do passo mostrado, depois que ele roda
        self.rotulo_info.setStyleSheet(f"color:{CINZA};font-size:12px")
        for w in (self.rotulo_arquivo, self.rotulo_info):
            lay_caixa.addWidget(w)
        lay_caixa.addStretch(1)
        lay.addWidget(caixa, 1)
        return cab

    def _atualizar_cabecalho(self):
        a = self.analise
        if self.lista_atual == "lista1":
            self.rotulo_arquivo.setText(NOMES_LISTAS["lista1"])
            self.rotulo_arquivo.setToolTip("")
            self.rotulo_info.setText("  ·  ".join(self._parametros_texto(self.passo))
                                     if self.passo in a.feitos else "")
            self.setWindowTitle("Processamento de Sinais – Lista 1")
            return
        if a is None:
            return
        self.rotulo_arquivo.setText(a.arquivo.name + ("" if "carregar" in a.feitos else "  (não carregado)"))
        self.rotulo_arquivo.setToolTip(str(a.arquivo.resolve()))
        info = ""
        if self.passo in a.feitos:
            if self.passo == "carregar":
                info = f"{a.r['fs']:.0f} Hz · {len(a.r['t']) / a.r['fs']:.0f} s · "
            info += "  ·  ".join(self._parametros_texto(self.passo))
        self.rotulo_info.setText(info)
        self.setWindowTitle(f"Processamento de Sinais – ECG-3c – {a.arquivo.name}")

    # ------------------------------------------------------------------ janelas soltas
    def _parametros_texto(self, passo):
        """'Nome = valor' de cada parâmetro do passo (cabeçalho e título das janelas soltas)."""
        L = self.L
        return [f"{L.rotulos.get(n, n)} = {texto_valor(getattr(self.analise.p, n))}"
                for n in (c.name for c in fields(L.parametros)) if L.passo_do_parametro.get(n) == passo]

    def abrir_em_janela(self, fig, titulo):
        """Cópia congelada da figura numa janela própria: rodar o passo de novo não a muda."""
        copia = pickle.loads(pickle.dumps(fig))
        params = self._parametros_texto(self.passo)
        solta = QWidget()
        solta.setAttribute(Qt.WA_DeleteOnClose)
        solta.setWindowTitle(" – ".join([self.L.rotulo(self.passo), titulo] + (["; ".join(params)] if params else [])))
        lay = QVBoxLayout(solta)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(PainelFigura(copia))
        solta.resize(1100, 700)
        solta.show()
        self.janelas_soltas.append(solta)
        solta.destroyed.connect(lambda *_: self.janelas_soltas.remove(solta) if solta in self.janelas_soltas else None)

    # ------------------------------------------------------------------ arquivo
    def escolher_arquivo(self):
        caminho, _ = QFileDialog.getOpenFileName(self, "Abrir registro de ECG", "", "Texto (*.txt *.csv);;Todos (*)")
        if caminho:
            self.abrir(caminho)

    def abrir(self, caminho):
        """Escolhe o arquivo de trabalho (com a sessão dele, se houver), sem carregar ainda.

        O registro só é lido quando o usuário clica em Executar no passo 1 (ou Rodar tudo).
        """
        anterior = self.ecg
        if anterior is not None:
            if "carregar" in anterior.feitos:       # só grava a sessão de um arquivo que foi carregado
                anterior.salvar_sessao()
            anterior.invalidar_a_partir("carregar")
        self.ecg = Analise.abrir(caminho)           # recupera a sessão do arquivo, se houver
        self.ecg.eco = False                        # o registro vai para a tela, não para o terminal
        self.editores = {}
        self._atualizar_menu()
        self.passo = "carregar"
        if self.menu.currentRow() != 0:
            self.menu.setCurrentRow(0)
        else:
            self.escolher_passo("carregar", aba_parametros=True)

    def salvar(self):
        """Salvar resultados: na pasta escolhida ou numa pasta nova (registro + data e hora)."""
        if self.analise is None:
            return
        if self.editores and self._aplicar_parametros():
            self._atualizar_menu()
        destino = pasta_resultados_padrao(self._nome_resultados(), self.pasta_saida)
        self._ocupado(True, "Salvando figuras, quadros, tabelas e parâmetros…")
        try:
            self.analise.salvar(destino)
        finally:
            self._ocupado(False)
        self.statusBar().showMessage(f"Resultados salvos em {destino}", 8000)
        QMessageBox.information(self, "Resultados salvos", f"Salvos em:\n{destino}")
        self.escolher_passo(self.passo)               # atualiza a pasta mostrada

    def _nome_resultados(self):
        return self.ecg.arquivo.stem if self.lista_atual == "lista2" else "lista1"

    # ------------------------------------------------------------------ parâmetros (só sob comando)
    def salvar_parametros(self):
        """Guarda a configuração atual (todos os parâmetros da lista) num arquivo escolhido."""
        if self.analise is None:
            return
        if self.editores and self._aplicar_parametros():
            self._atualizar_menu()
        PASTA_PARAMETROS.mkdir(parents=True, exist_ok=True)
        sugerido = PASTA_PARAMETROS / f"{self._nome_resultados()}_{carimbo()}.json"
        caminho, _ = QFileDialog.getSaveFileName(self, "Salvar parâmetros", str(sugerido), "Parâmetros (*.json)")
        if not caminho:
            return
        self.analise.salvar_parametros(caminho)
        self.statusBar().showMessage(f"Parâmetros salvos em {caminho}", 8000)

    def carregar_parametros(self):
        """Aplica uma configuração guardada; refaz só a partir do primeiro passo que mudou."""
        if self.analise is None:
            return
        caminho, _ = QFileDialog.getOpenFileName(self, "Carregar parâmetros", str(PASTA_PARAMETROS),
                                                 "Parâmetros (*.json);;Todos (*)")
        if not caminho:
            return
        try:
            mudou = self.analise.carregar_parametros(caminho)
        except (ValueError, KeyError, TypeError) as erro:
            QMessageBox.warning(self, "Arquivo de parâmetros", f"Não foi possível ler:\n{erro}")
            return
        self._depois_de_mudar_parametros(
            f"{len(mudou)} parâmetro(s) mudaram: {', '.join(mudou)}" if mudou else "Nenhum parâmetro mudou.")

    def _fora_do_padrao(self, passo=None):
        """Parâmetros (do passo, ou todos) com valor diferente do padrão."""
        L, a = self.L, self.analise
        return [n for n, v in asdict(L.parametros()).items() if n in L.passo_do_parametro
                and (passo is None or L.passo_do_parametro[n] == passo) and getattr(a.p, n) != v]

    def valores_padrao(self, passo=None):
        """Volta ao padrão os parâmetros de um passo (ou todos, com confirmação). Não roda nada:
        os passos afetados perdem o ✓ e são refeitos no próximo Executar."""
        if self.analise is None:
            return
        if passo is None:
            diferentes = self._fora_do_padrao()
            if not diferentes:
                self.statusBar().showMessage("Todos os parâmetros já estão no padrão.", 6000)
                return
            nomes = ", ".join(self.L.rotulos.get(n, n) for n in diferentes)
            if QMessageBox.question(self, "Restaurar padrões dos parâmetros",
                                    f"Voltar ao padrão {len(diferentes)} parâmetro(s)?\n\n{nomes}\n\n"
                                    "Os passos afetados vão precisar ser executados de novo.") != QMessageBox.Yes:
                return
        self.editores = {}                            # o que estava digitado e não executado é descartado
        mudou = self.analise.restaurar_padrao(passo)
        self._depois_de_mudar_parametros(
            f"Valores padrão: {', '.join(self.L.rotulos.get(n, n) for n in mudou)}" if mudou
            else "Os parâmetros já estavam no padrão.")

    def _depois_de_mudar_parametros(self, mensagem):
        """Refaz a tela do passo atual com os valores novos (os passos afetados perdem o ✓)."""
        self.editores = {}
        self._atualizar_menu()
        self.escolher_passo(self.passo, aba_parametros=True)
        self.statusBar().showMessage(mensagem, 10000)

    def closeEvent(self, evento):
        if self.ecg is not None and "carregar" in self.ecg.feitos:
            if self.editores and self.lista_atual == "lista2":
                self._aplicar_parametros()          # o que estava digitado também vai para a sessão
            self.ecg.salvar_sessao()                # volta sozinha ao abrir o mesmo arquivo
        for solta in list(self.janelas_soltas):
            solta.close()
        super().closeEvent(evento)

    # ------------------------------------------------------------------ rodar
    def _ocupado(self, sim, mensagem=""):
        if sim:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            self.statusBar().showMessage(mensagem)
            QApplication.processEvents()
        else:
            QApplication.restoreOverrideCursor()
            self.statusBar().showMessage("Pronto")

    def rodar_ate(self, passo, refazer=False):
        """Aplica os parâmetros editados e roda os passos que faltam até ``passo``."""
        if self.analise is None or not self._aplicar_parametros():
            return
        if refazer and passo in self.analise.feitos:
            self.analise.invalidar_a_partir(passo)
        try:
            rotulos = dict(self.L.passos)
            for chave in self.L.necessarios(passo):
                if chave in self.analise.feitos:
                    continue
                self._ocupado(True, f"Rodando: {rotulos[chave].strip()}…")
                try:
                    self.analise.rodar(chave)
                finally:
                    self._ocupado(False)
                self._atualizar_menu()
                QApplication.processEvents()
        except Exception as erro:          # mostra o erro e para ali
            QMessageBox.warning(self, "Erro ao rodar", f"{type(erro).__name__}: {erro}")
        self._atualizar_menu()
        self.editores = {}                 # já aplicados; a tela é remontada abaixo
        if passo == "carregar" and self.lista_atual == "lista2" and "carregar" in self.ecg.feitos:
            self._oferecer_sessao()
        self.escolher_passo(self.passo, aba_parametros=True)   # fica na aba com o registro do que rodou

    def _oferecer_sessao(self):
        """Depois de carregar um arquivo com sessão: rodar de novo até onde tinha rodado (uma vez)."""
        anteriores, self.ecg.passos_da_sessao = self.ecg.passos_da_sessao, []
        ultimo = next((c for c in reversed(CHAVES) if c in anteriores), None)
        if ultimo is None or ultimo == "carregar":
            return
        resposta = QMessageBox.question(
            self, "Sessão anterior",
            f"Na última vez, este arquivo foi analisado até '{rotulo_passo(ultimo)}', com os parâmetros "
            "que já estão nos campos.\n\nRodar de novo até lá?", QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
        if resposta == QMessageBox.Yes:
            self.rodar_ate(ultimo)

    def decidir(self, tempos_s, aceitar, selecionado, mostrar_todos):
        """Decisão manual na revisão: grava, refaz só a rejeição (rápido) e volta para a revisão."""
        self.analise.decidir_varios(tempos_s, aceitar)       # os passos seguintes ficam pendentes
        self._ocupado(True, "Aplicando a decisão…")
        try:
            self.analise.rodar("rejeicao")
        finally:
            self._ocupado(False)
        self._atualizar_menu()
        self.estado_revisao = (selecionado, mostrar_todos)
        self.editores = {}
        self.escolher_passo("rejeicao")                       # abre na aba de revisão

    # ------------------------------------------------------------------ parâmetros
    def _aplicar_parametros(self):
        """Lê os campos do passo mostrado; o que mudou vai para ``analise.alterar``."""
        if self.analise is None or not self.editores:
            return True
        novos = {}
        for nome, (tipo, editor) in self.editores.items():
            atual = getattr(self.analise.p, nome)
            try:
                if tipo == "canais":
                    valor = [c for c, caixa in editor.items() if caixa.isChecked()]
                    if not valor:
                        raise ValueError("escolha pelo menos um canal")
                elif tipo in ("rede", "tipo"):
                    valor = editor.currentData()
                elif tipo == "tupla":
                    valor = tuple(float(v.replace(",", ".")) for v in editor.text().split(";" if ";" in editor.text()
                                                                                       else None) if v)
                    if len(valor) != 2:
                        raise ValueError("use dois números separados por ';' (ex.: 180; 190)")
                elif tipo == "int":
                    valor = int(editor.text())
                elif tipo == "texto":
                    valor = editor.text().strip()
                elif tipo == "lista":
                    valor = [float(v.replace(",", ".")) for v in editor.text().split(";") if v.strip()]
                    valor = [int(v) if v.is_integer() and all(isinstance(x, int) for x in atual) else v
                             for v in valor]
                    if not valor:
                        raise ValueError("escreva pelo menos um número (separe com ';')")
                else:
                    valor = float(editor.text().replace(",", "."))
            except ValueError as erro:
                QMessageBox.warning(self, "Parâmetro inválido", f"{self.L.rotulos.get(nome, nome)}: {erro}")
                return False
            if valor != atual:
                novos[nome] = valor
        if novos:
            self.analise.alterar(**novos)
        return True

    def _formulario(self):
        """Campos dos parâmetros do passo atual (genéricos, pelo tipo de cada um)."""
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.WrapAllRows)
        self.editores = {}
        p = self.analise.p
        L = self.L
        for campo in fields(L.parametros):
            nome = campo.name
            if L.passo_do_parametro.get(nome) != self.passo:
                continue
            valor = getattr(p, nome)
            if nome == "tipo_registro":
                combo = QComboBox()
                for chave_t, (texto, _, pronto) in TIPOS_REGISTRO.items():
                    combo.addItem(texto if pronto else f"{texto} – em breve", chave_t)
                    if not pronto:                  # aparece, mas ainda não dá para escolher
                        combo.model().item(combo.count() - 1).setEnabled(False)
                combo.setCurrentIndex(list(TIPOS_REGISTRO).index(valor))
                combo.currentIndexChanged.connect(lambda _: self._mudar_tipo(combo.currentData()))
                self.editores[nome] = ("tipo", combo)
                form.addRow(ROTULOS[nome], combo)
            elif nome == "canais":
                linha = QWidget()
                lay = QHBoxLayout(linha)
                lay.setContentsMargins(0, 0, 0, 0)
                caixas = {}
                for c in TIPOS_REGISTRO[p.tipo_registro][1]:
                    caixas[c] = QCheckBox(c)
                    caixas[c].setChecked(c in valor)
                    lay.addWidget(caixas[c])
                lay.addStretch(1)
                self.editores[nome] = ("canais", caixas)
                form.addRow(ROTULOS[nome], linha)
            elif nome == "rede_frequencia":
                combo = QComboBox()
                for texto, v in OPCOES_REDE:
                    combo.addItem(texto, v)
                valores = [v for _, v in OPCOES_REDE]
                combo.setCurrentIndex(valores.index(valor) if valor in valores else 0)
                self.editores[nome] = ("rede", combo)
                form.addRow(ROTULOS[nome], combo)
            else:
                tipo = ("tupla" if isinstance(valor, tuple) else "lista" if isinstance(valor, list) else
                        "texto" if isinstance(valor, str) else "int" if isinstance(valor, int) else "float")
                texto = ("; ".join(texto_valor(v) for v in valor) if tipo in ("tupla", "lista") else
                         valor if tipo == "texto" else texto_valor(valor))
                editor = QLineEdit(texto)
                editor.setMaximumWidth(400 if tipo in ("lista", "texto") else 260)
                self.editores[nome] = (tipo, editor)
                form.addRow(L.rotulos.get(nome, nome), editor)
        if self.passo == "carregar":
            # Descrição livre da amostra: não muda nenhum cálculo, vai para os parâmetros e os resultados
            descricao = QPlainTextEdit(self.analise.descricao)
            descricao.setFixedHeight(110)
            descricao.textChanged.connect(lambda: self._mudar_descricao(descricao.toPlainText()))
            form.addRow("Descrição da amostra", descricao)
        return form

    def _mudar_descricao(self, texto):
        self.analise.descricao = texto

    def _mudar_tipo(self, tipo):
        """Outro tipo de registro: os canais passam a ser os daquele tipo."""
        if tipo != self.analise.p.tipo_registro:
            self.analise.alterar(tipo_registro=tipo, canais=list(TIPOS_REGISTRO[tipo][1]))
            self.editores = {}
            self._atualizar_menu()
            self.escolher_passo("carregar", aba_parametros=True)

    # ------------------------------------------------------------------ abas do passo
    def _item_menu(self, linha):
        chave = self.menu.item(linha).data(Qt.UserRole) if linha >= 0 else None
        if chave:                                         # o espaço em branco não tem chave
            self.escolher_passo(chave)

    def _montar_ajuda(self):
        """Uma aba por documento (ver DOCUMENTOS). Funciona sem arquivo carregado."""
        for titulo, arquivo in DOCUMENTOS:
            self.abas.addTab(VisorDocumento(arquivo, self._mostrar_documento), titulo)

    def _aba_relatorio(self):
        """Aba "Relatório" do passo 12: o RELATORIO.md, com o aviso de que é o exemplo padrão."""
        tela = QWidget()
        lay = QVBoxLayout(tela)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        aviso = QLabel("ⓘ  " + AVISO_RELATORIO)
        aviso.setWordWrap(True)
        aviso.setStyleSheet("background:#e8f0fe;color:#1e3a8a;border-bottom:1px solid #c7d7fb;"
                            "padding:8px 24px;font-size:13px")
        lay.addWidget(aviso)
        lay.addWidget(VisorDocumento(RELATORIO, self._mostrar_documento), 1)
        return tela

    def _ir_para_relatorio(self):
        self.selecionar("resultados", "lista2")
        titulos = [self.abas.tabText(k) for k in range(self.abas.count())]
        if "Relatório" in titulos:
            self.abas.setCurrentIndex(titulos.index("Relatório"))

    def _mostrar_documento(self, alvo):
        """Link para outro documento: troca de aba (o relatório fica no passo 12).

        Devolve False se não for um documento do programa.
        """
        if alvo == RELATORIO.resolve():
            QTimer.singleShot(0, self._ir_para_relatorio)   # depois do clique: as abas vão ser refeitas
            return True
        for k, (_, arquivo) in enumerate(DOCUMENTOS):
            if arquivo.resolve() == alvo:
                if self.passo != AJUDA:                      # link vindo do relatório (passo 12)
                    self.aba_por_passo[AJUDA] = DOCUMENTOS[k][0]
                    QTimer.singleShot(0, lambda: self.selecionar(AJUDA))
                else:
                    self.abas.setCurrentIndex(k)
                return True
        return False

    def _lembrar_aba(self, indice):
        if not self.montando_abas and indice >= 0:
            self.aba_por_passo[self.passo] = self.abas.tabText(indice)

    def escolher_passo(self, chave, aba_parametros=False):
        if self.editores and self._aplicar_parametros():    # não perde o que foi editado no passo anterior
            self._atualizar_menu()
        self.editores = {}       # os campos antigos vão ser apagados junto com as abas
        self.passo = chave
        self.passo_por_lista[self.lista_atual] = chave
        self.montando_abas = True
        while self.abas.count():                          # apaga as abas antigas (e seus canvas)
            w = self.abas.widget(0)
            self.abas.removeTab(0)
            w.deleteLater()
        a = self.analise
        if chave == AJUDA:
            self._atualizar_cabecalho()
            self.rotulo_info.setText("")                 # a Ajuda não tem parâmetros
            self._montar_ajuda()
            lembrada = self.aba_por_passo.get(AJUDA)
            titulos = [t for t, _ in DOCUMENTOS]
            self.abas.setCurrentIndex(titulos.index(lembrada) if lembrada in titulos else 0)
            self.montando_abas = False
            return
        if a is None:                                   # sem arquivo: só dá para escolher um
            tela = QWidget()
            lay = QVBoxLayout(tela)
            lay.addStretch(1)
            escolher = QPushButton("Escolher arquivo de registro…")
            escolher.setMinimumHeight(42)
            escolher.setStyleSheet(ESTILO_PRINCIPAL)
            escolher.clicked.connect(self.escolher_arquivo)
            lay.addWidget(escolher, 0, Qt.AlignCenter)
            lay.addStretch(1)
            self.abas.addTab(tela, "Parâmetros")
            if chave == "resultados" and self.lista_atual == "lista2":
                self.abas.addTab(self._aba_relatorio(), "Relatório")
            self.montando_abas = False
            return
        feito = chave in a.feitos
        self._atualizar_cabecalho()
        if chave == "resultados":
            self.abas.addTab(self._aba_resultados(feito), "Parâmetros")
        else:
            self.abas.addTab(self._aba_parametros(feito), "Parâmetros")
        if feito and chave == "rejeicao":
            self.abas.addTab(AbaRevisao(self, *self.estado_revisao), "revisão dos batimentos")
        primeira_figura = 1 if feito and chave == "rejeicao" else self.abas.count()
        if feito:
            for nome, fig in a.figuras[chave]:
                if nome in OCULTAS_NA_TELA:
                    continue
                titulo = Path(nome).stem.replace("_", " ")
                self.abas.addTab(PainelFigura(fig, self, titulo), titulo)
        if chave == "resultados" and self.lista_atual == "lista2":
            self.abas.addTab(self._aba_relatorio(), "Relatório")
        titulos = [self.abas.tabText(k) for k in range(self.abas.count())]
        lembrada = self.aba_por_passo.get(chave)
        if aba_parametros or not feito:
            indice = 0                                    # depois de executar: o resultado
        elif lembrada in titulos:
            indice = titulos.index(lembrada)              # a aba que estava aberta neste passo
        else:
            indice = primeira_figura if primeira_figura < len(titulos) else 0
        self.abas.setCurrentIndex(indice)
        self.montando_abas = False
        self._lembrar_aba(indice)

    def _aba_parametros(self, feito):
        a = self.analise
        aba = QWidget()
        lay = QHBoxLayout(aba)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(24)
        # coluna da esquerda: rola em telas baixas
        rolagem = QScrollArea()
        rolagem.setWidgetResizable(True)
        rolagem.setFrameShape(QFrame.NoFrame)
        rolagem.setMinimumWidth(360)
        rolagem.setMaximumWidth(460)
        coluna = QWidget()
        rolagem.setWidget(coluna)
        c = QVBoxLayout(coluna)
        c.setSpacing(10)
        titulo = QLabel(self.L.rotulo(self.passo))
        titulo.setStyleSheet("font-size:18px;font-weight:600")
        c.addWidget(titulo)
        if self.passo == "carregar":
            # arquivo de trabalho: já vem o padrão, mas só é lido no Executar
            c.addWidget(legenda("Arquivo"))
            linha_arq = QHBoxLayout()
            campo = QLineEdit(str(a.arquivo))
            campo.setReadOnly(True)
            campo.setToolTip(str(a.arquivo))
            trocar = QPushButton("Escolher…")
            trocar.setMinimumHeight(30)
            trocar.setStyleSheet(ESTILO_SECUNDARIO)
            trocar.clicked.connect(self.escolher_arquivo)
            linha_arq.addWidget(campo, 1)
            linha_arq.addWidget(trocar)
            c.addLayout(linha_arq)
        c.addWidget(legenda("Parâmetros"))
        form = self._formulario()
        if not self.editores and self.passo != "carregar":
            form.addRow(QLabel("Este passo não tem parâmetros."))
        c.addLayout(form)
        rodar = QPushButton("Executar")
        rodar.setToolTip("Roda este passo (e os anteriores que faltarem) com os parâmetros acima")
        rodar.setMinimumHeight(42)
        rodar.setStyleSheet(ESTILO_PRINCIPAL)
        rodar.clicked.connect(lambda: self.rodar_ate(self.passo, refazer=True))
        padrao = QPushButton("Valores padrão")
        padrao.setMinimumHeight(42)
        padrao.setStyleSheet(ESTILO_SECUNDARIO)
        padrao.setToolTip("Volta os parâmetros deste passo ao padrão (não roda: depois clique em Executar)")
        padrao.setEnabled(bool(self._fora_do_padrao(self.passo)))
        padrao.clicked.connect(lambda: self.valores_padrao(self.passo))
        if self.passo == "carregar":
            rodar.setText("Carregar arquivo")
            rodar.setToolTip("Lê o arquivo escolhido, com o tipo e os canais acima")
            linha_bot = QHBoxLayout()
            linha_bot.addWidget(rodar, 2)
            tudo = QPushButton("Rodar tudo")
            tudo.setMinimumHeight(42)
            tudo.setStyleSheet(ESTILO_SECUNDARIO)
            tudo.setToolTip("Carrega e roda todos os passos, até os resultados")
            tudo.clicked.connect(lambda: self.rodar_ate("resultados"))
            linha_bot.addWidget(tudo, 1)
            c.addLayout(linha_bot)
            # Parâmetros: carregar uma configuração guardada (Salvar parâmetros fica no passo 12)
            # ou voltar todos ao padrão
            c.addWidget(legenda("Parâmetros"))
            linha_par = QHBoxLayout()
            for texto, dica, acao in [
                    ("Carregar parâmetros…", "Aplica uma configuração guardada com 'Salvar parâmetros…' "
                                             "(passo 12), ex.: a de um aparelho", self.carregar_parametros),
                    ("Restaurar padrões dos parâmetros", "Volta todos os parâmetros da Lista 2 ao padrão "
                                                         "(pede confirmação)", self.valores_padrao)]:
                b = QPushButton(texto)
                b.setMinimumHeight(32)
                b.setStyleSheet(ESTILO_SECUNDARIO)
                b.setToolTip(dica)
                b.clicked.connect(lambda _=False, f=acao: f())   # sem o "checked" do Qt
                linha_par.addWidget(b)
            c.addLayout(linha_par)
        elif self.editores:
            linha_bot = QHBoxLayout()
            linha_bot.addWidget(rodar, 3)
            linha_bot.addWidget(padrao, 1)
            c.addLayout(linha_bot)
        else:
            c.addWidget(rodar)
        if self.L.metodos.get(self.passo):
            c.addWidget(legenda("Métodos usados (fixos)"))
            metodos = QLabel("".join(f"<p style='margin:0 0 6px 0'>• {html.escape(m)}</p>"
                                     for m in self.L.metodos[self.passo]))
            metodos.setWordWrap(True)
            metodos.setStyleSheet(f"color:{ESCURO};font-size:12px")
            c.addWidget(metodos)
        if feito:
            # algo a fazer (laranja) e achados nos dados (azul)
            for textos, estilo in [(a.acoes[self.passo], "background:#fff4e5;color:#7c3d00"),
                                   (a.avisos[self.passo], "background:#e8f0fe;color:#1e3a8a")]:
                if textos:
                    caixa = QLabel("\n".join(textos))
                    caixa.setWordWrap(True)
                    caixa.setStyleSheet(estilo + ";border-radius:6px;padding:8px")
                    c.addWidget(caixa)
        c.addStretch(1)
        lay.addWidget(rolagem)
        # coluna da direita: o registro do passo (o que ele calculou)
        direita = QVBoxLayout()
        direita.addWidget(legenda("Resultado do passo"))
        if feito:
            direita.addWidget(caixa_registro(a.registro[self.passo], a.quadros[self.passo]),
                              1 if self.passo != "carregar" else 0)
            if self.passo == "carregar":
                direita.itemAt(direita.count() - 1).widget().setMaximumHeight(120)
        else:
            aviso = QLabel("Este passo ainda não foi executado." if self.passo != "carregar" else
                           "Arquivo ainda não carregado: confira a prévia e clique em Executar.")
            aviso.setStyleSheet(f"color:{CINZA};font-size:13px")
            direita.addWidget(aviso)
        if self.passo == "carregar":
            direita.addWidget(self._previa(a.arquivo), 1)
        elif not feito:
            direita.addStretch(1)
        lay.addLayout(direita, 1)
        return aba

    def _previa(self, caminho):
        """Tabela com as primeiras linhas do arquivo (para conferir antes de carregar)."""
        caixa = QWidget()
        lay = QVBoxLayout(caixa)
        lay.setContentsMargins(0, 8, 0, 0)
        try:
            cab, linhas, total = ler_previa(caminho)
        except OSError as erro:
            lay.addWidget(QLabel(f"Não foi possível ler o arquivo: {erro}"))
            return caixa
        lay.addWidget(legenda(f"Prévia do arquivo: primeiras {len(linhas)} linhas de {total}"))
        n_col = max([len(cab or [])] + [len(lin) for lin in linhas])
        tabela = QTableWidget(len(linhas), n_col)
        tabela.setHorizontalHeaderLabels(cab if cab and len(cab) == n_col else [f"coluna {k + 1}" for k in range(n_col)])
        tabela.setEditTriggers(QAbstractItemView.NoEditTriggers)
        for i, lin in enumerate(linhas):
            for j, v in enumerate(lin):
                tabela.setItem(i, j, QTableWidgetItem(v))
        tabela.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        lay.addWidget(tabela, 1)
        return caixa

    def _aba_resultados(self, feito):
        """Passo 12: onde salvar, o que vai ser salvo (por passo) e os parâmetros."""
        a = self.analise
        aba = QWidget()
        lay = QHBoxLayout(aba)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(24)
        esquerda = QVBoxLayout()
        titulo = QLabel("Resultados")
        titulo.setStyleSheet("font-size:18px;font-weight:600")
        esquerda.addWidget(titulo)
        esquerda.addWidget(legenda("Pasta de saída"))
        linha_pasta = QHBoxLayout()
        def texto_pasta():
            return str(self.pasta_saida / f"{self._nome_resultados()}_<data-hora>")
        campo_pasta = QLineEdit(texto_pasta())
        campo_pasta.setReadOnly(True)
        campo_pasta.setToolTip("Cada gravação cria uma subpasta nova, com o registro e a data e hora")
        trocar = QPushButton("Escolher…")
        trocar.setStyleSheet(ESTILO_SECUNDARIO)
        trocar.setMinimumHeight(30)

        def escolher_pasta():
            if self.pasta_saida == PASTA_RESULTADOS:
                PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
            pasta = QFileDialog.getExistingDirectory(self, "Onde criar as pastas de resultados", str(self.pasta_saida))
            if pasta:
                self.pasta_saida = Path(pasta)
                campo_pasta.setText(texto_pasta())
        trocar.setToolTip("Escolhe onde criar as pastas de resultados (padrão: DSP/resultados)")
        trocar.clicked.connect(escolher_pasta)
        linha_pasta.addWidget(campo_pasta, 1)
        linha_pasta.addWidget(trocar)
        esquerda.addLayout(linha_pasta)
        esquerda.addWidget(legenda("O que será salvo"))
        arvore = QTreeWidget()
        arvore.setHeaderLabels(["Passo / arquivo", "Situação"])
        arvore.header().setSectionResizeMode(0, QHeaderView.Stretch)
        L = self.L
        for chave, rotulo in L.passos:
            if chave == "resultados":                   # Lista 2: o passo 12 não grava nada próprio
                continue
            no = QTreeWidgetItem([rotulo.strip(), "✓ rodado" if chave in a.feitos else "não rodado (não salva)"])
            if chave not in a.feitos:
                no.setForeground(1, QColor(CINZA))
            for nome in a.arquivos_a_salvar(chave):
                QTreeWidgetItem(no, [nome, ""])
            arvore.addTopLevelItem(no)
        arvore.addTopLevelItem(QTreeWidgetItem(["parametros.json",
                                                "parâmetros dos passos rodados, descrição e decisões"]))
        arvore.expandAll()
        esquerda.addWidget(arvore, 1)
        salvar = QPushButton("Salvar resultados")
        salvar.setMinimumHeight(42)
        salvar.setStyleSheet(ESTILO_PRINCIPAL)
        salvar.clicked.connect(self.salvar)
        esquerda.addWidget(salvar)
        lay.addLayout(esquerda, 3)

        direita = QVBoxLayout()
        direita.addWidget(legenda("Parâmetros (cinza: passo não rodado, não vai para os resultados)"))
        nomes = [c.name for c in fields(L.parametros)]
        tabela = QTableWidget(len(nomes), 3)
        tabela.setHorizontalHeaderLabels(["Parâmetro", "Valor", "Passo"])
        tabela.verticalHeader().setVisible(False)
        tabela.setEditTriggers(QAbstractItemView.NoEditTriggers)
        for i, nome in enumerate(nomes):
            valor = texto_valor(getattr(a.p, nome))
            for j, texto in enumerate([L.rotulos.get(nome, nome), valor if len(valor) <= 24 else valor[:22] + "…",
                                       dict(L.passos)[L.passo_do_parametro[nome]].strip()]):
                item = QTableWidgetItem(texto)
                item.setToolTip(valor if j == 1 else texto)
                if L.passo_do_parametro[nome] not in a.feitos:
                    item.setForeground(QColor(CINZA))
                tabela.setItem(i, j, item)
        tabela.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        tabela.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        tabela.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        direita.addWidget(tabela, 1)
        # Salvar parâmetros: guarda a configuração atual (todos os parâmetros) para usar depois,
        # por exemplo a melhor de um aparelho. Na Lista 1, que não tem passo 1, ficam aqui também
        # Carregar parâmetros e Restaurar padrões.
        botoes = [("Salvar parâmetros…", "Guarda todos os parâmetros (e, na Lista 2, a descrição e as decisões "
                                         "manuais) num arquivo novo, na pasta parametros/", self.salvar_parametros)]
        if self.lista_atual == "lista1":
            botoes = [("Carregar parâmetros…", "Aplica uma configuração guardada", self.carregar_parametros)] + botoes + [
                ("Restaurar padrões", "Volta todos os parâmetros da Lista 1 ao padrão (pede confirmação)",
                 self.valores_padrao)]
        direita.addWidget(legenda("Configuração (parâmetros)"))
        linha_par = QHBoxLayout()
        for texto, dica, acao in botoes:
            b = QPushButton(texto)
            b.setMinimumHeight(32)
            b.setStyleSheet(ESTILO_SECUNDARIO)
            b.setToolTip(dica)
            b.clicked.connect(lambda _=False, f=acao: f())   # sem o "checked" do Qt
            linha_par.addWidget(b)
        direita.addLayout(linha_par)
        if self.lista_atual == "lista1":
            lay.addLayout(direita, 2)
            return aba
        direita.addWidget(legenda("Descrição"))
        desc = QLabel(a.descricao or "(sem descrição: escreva no passo 1)")
        desc.setWordWrap(True)
        direita.addWidget(desc)
        direita.addWidget(legenda("Decisões manuais de rejeição"))
        decisoes = "\n".join(f"{t:.1f} s: {'aceitar' if v else 'rejeitar'}"
                             for t, v in sorted(a.decisoes_manuais.items())) or "nenhuma"
        direita.addWidget(QLabel(decisoes))
        lay.addLayout(direita, 2)
        return aba

    def _atualizar_menu(self):
        for i in range(self.menu.count()):
            item = self.menu.item(i)
            chave = item.data(Qt.UserRole)
            if chave not in self.L.chaves:              # títulos, linha fina e Ajuda
                continue
            estado = self.analise.estado(chave) if self.analise else "nao_rodado"
            item.setIcon(icone_estado(estado))
            item.setData(PAPEL_SELO, estado if estado in SELOS else None)


def main():
    app = QApplication(sys.argv)
    janela = Janela(sys.argv[1] if len(sys.argv) > 1 else None)
    janela.showMaximized()          # ocupa a tela que houver; as abas se ajustam
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
