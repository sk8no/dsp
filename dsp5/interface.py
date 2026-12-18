"""Interface gráfica da análise de ECG (PySide6 + figuras do matplotlib).

Layout:
- cabeçalho: arquivo de trabalho (nome, fs, duração, canais) e a descrição;
- barra lateral: os 11 passos de ``analise.py``, com ✓ feito, ! com alerta, ○ pendente;
- abas do passo:
    "Parâmetros" (sempre a primeira): à esquerda os campos, o botão Executar, os alertas e
        os métodos fixos do passo; à direita o resultado (registro formatado e os quadros
        de verificação). No passo 1 ficam "Abrir registro…" e "Rodar tudo"; no 11, o que
        vai ser salvo e "Salvar resultados";
    uma aba por figura: a rodinha do mouse amplia a figura inteira; embaixo, a barra do
        matplotlib com "Abrir em janela" (cópia congelada, para comparar parâmetros).
O cabeçalho mostra o nome do arquivo e, depois que o passo roda, os parâmetros dele.

Toda a análise está em ``analise.py``; aqui só se mostra e se chama. Rodar:
    python interface.py              (abre o ECG_XYZ.txt desta pasta, se existir)
    python interface.py arquivo.txt
Precisa de: pip install pyside6
"""

import html
import pickle
import re
import sys
from dataclasses import fields
from pathlib import Path

import matplotlib

matplotlib.use("Agg")   # as figuras vão para dentro das abas; o pyplot não abre janelas

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT  # noqa: E402
from PySide6.QtCore import QEvent, QRect, QSize, Qt  # noqa: E402
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QPainter, QPixmap  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow,
    QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QTableWidget, QTableWidgetItem,
    QTabWidget, QTextBrowser, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from analise import CHAVES, METODOS, PASSO_DO_PARAMETRO, PASSOS, Analise, Parametros  # noqa: E402

AZUL, ESCURO, CINZA = "#1d4ed8", "#1f2933", "#52606d"
ESTILO_PRINCIPAL = (f"QPushButton{{background:{AZUL};color:white;border:0;border-radius:6px;"
                    "padding:0 16px;font-size:14px;font-weight:600}")
ESTILO_SECUNDARIO = "QPushButton{background:white;border:1px solid #c3cad4;border-radius:6px;padding:0 14px}"

# Nome de cada parâmetro na tela
ROTULOS = {
    "canais": "Canais", "mascara_folga": "Folga da máscara (s)",
    "rede_frequencia": "Frequência da rede", "rede_limiar_db": "Pico mínimo no modo automático (dB)",
    "lms_tau": "Constante de tempo do LMS, τ (s)", "fator_interpolacao": "Fator de interpolação L",
    "janela_vista": "Trecho mostrado (s): início, fim", "limiar_rho": "Correlação mínima (forma do QRS)",
    "fracao_prematuro": "Prematuro se o RR for menor em (fração)", "janela_antes": "Janela antes da marca (s)",
    "janela_depois": "Janela depois da marca (s)", "fator_rms": "Limite do RMS (× a mediana)",
    "rejeitado_mostrado": "Linha da tabela de rejeição mostrada", "fs_rr": "Reamostragem do RR (Hz)",
    "duracao_pedaco_welch": "Pedaço do Welch (s)", "ordem_ar": "Ordem do modelo AR",
}
OPCOES_REDE = [("Automática", "auto"), ("50 Hz", 50), ("60 Hz", 60), ("Sem filtro", None)]
CANAIS_POSSIVEIS = ["X", "Y", "Z"]


def rotulo_passo(chave):
    return dict(PASSOS)[chave].split(maxsplit=1)[1]


def texto_valor(valor):
    if isinstance(valor, (list, tuple)):
        return ", ".join(texto_valor(v) for v in valor)
    if isinstance(valor, float):
        return f"{valor:g}".replace(".", ",")
    return "sem filtro" if valor is None else str(valor)


def icone_estado(estado):
    """Bolinha do menu: ✓ verde (feito), ! laranja (alerta), ○ vazada (pendente)."""
    pix = QPixmap(22, 22)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    if estado == "pendente":
        p.setPen(QColor("#9aa5b1"))
        p.drawEllipse(3, 3, 15, 15)
    else:
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#3ebd93" if estado == "feito" else "#f59e0b"))
        p.drawEllipse(2, 2, 18, 18)
        p.setPen(QColor(ESCURO))
        f = QFont()
        f.setBold(True)
        f.setPointSize(9)
        p.setFont(f)
        p.drawText(QRect(2, 2, 18, 18), Qt.AlignCenter, "✓" if estado == "feito" else "!")
    p.end()
    return QIcon(pix)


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
        barra = NavigationToolbar2QT(self.figura.canvas, self)
        if janela is not None:                    # só na janela principal (não nas cópias)
            primeira = barra.actions()[0] if barra.actions() else None
            destacar = QAction("⧉ Abrir em janela", barra)
            destacar.setToolTip("Abre uma cópia congelada desta figura numa janela separada")
            destacar.triggered.connect(lambda: janela.abrir_em_janela(fig, titulo))
            barra.insertAction(primeira, destacar)
            barra.insertSeparator(primeira)
        lay.addWidget(barra)


class Janela(QMainWindow):
    def __init__(self, arquivo=None):
        super().__init__()
        self.setWindowTitle("Análise de ECG")
        self.analise = None
        self.passo = "carregar"
        self.editores = {}
        self.janelas_soltas = []                  # cópias abertas em janela separada
        self.pasta_saida = Path(__file__).parent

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
        self.menu = QListWidget()
        self.menu.setFixedWidth(240)
        self.menu.setIconSize(QSize(22, 22))
        self.menu.setStyleSheet(
            f"QListWidget{{background:{ESCURO};color:#e4e7eb;border:0;padding:10px 6px;font-size:13px}}"
            "QListWidget::item{padding:8px 6px;border-radius:6px}"
            f"QListWidget::item:selected{{background:{AZUL};color:white}}"
            "QListWidget::item:hover:!selected{background:#323f4b}")
        for chave, rotulo in PASSOS:
            item = QListWidgetItem(rotulo)
            item.setData(Qt.UserRole, chave)
            self.menu.addItem(item)
        self.menu.currentRowChanged.connect(lambda i: self.escolher_passo(CHAVES[i]))
        corpo.addWidget(self.menu)
        self.abas = QTabWidget()
        self.abas.setDocumentMode(True)
        corpo.addWidget(self.abas, 1)

        self.statusBar().showMessage("Pronto")
        arquivo = arquivo or (Path(__file__).parent / "ECG_XYZ.txt")
        if Path(arquivo).exists():
            self.abrir(arquivo)
        self.menu.setCurrentRow(0)

    # ------------------------------------------------------------------ cabeçalho
    def _montar_cabecalho(self):
        cab = QFrame()
        cab.setStyleSheet("QFrame{background:white;border-bottom:1px solid #d5dae1}")
        lay = QHBoxLayout(cab)
        lay.setContentsMargins(16, 8, 16, 8)
        titulo = QLabel("Análise de ECG")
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
        if a is None:
            return
        self.rotulo_arquivo.setText(a.arquivo.name)
        self.rotulo_arquivo.setToolTip(str(a.arquivo.resolve()))
        info = ""
        if self.passo in a.feitos:
            if self.passo == "carregar":
                info = f"{a.r['fs']:.0f} Hz · {len(a.r['t']) / a.r['fs']:.0f} s · "
            info += "  ·  ".join(self._parametros_texto(self.passo))
        self.rotulo_info.setText(info)
        self.setWindowTitle(f"Análise de ECG – {a.arquivo.name}")

    # ------------------------------------------------------------------ janelas soltas
    def _parametros_texto(self, passo):
        """'Nome = valor' de cada parâmetro do passo (cabeçalho e título das janelas soltas)."""
        return [f"{ROTULOS[n]} = {texto_valor(getattr(self.analise.p, n))}"
                for n in (c.name for c in fields(Parametros)) if PASSO_DO_PARAMETRO.get(n) == passo]

    def abrir_em_janela(self, fig, titulo):
        """Cópia congelada da figura numa janela própria: rodar o passo de novo não a muda."""
        copia = pickle.loads(pickle.dumps(fig))
        params = self._parametros_texto(self.passo)
        solta = QWidget()
        solta.setAttribute(Qt.WA_DeleteOnClose)
        solta.setWindowTitle(" – ".join([rotulo_passo(self.passo), titulo] + (["; ".join(params)] if params else [])))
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
        if self.analise is not None:
            self.analise.salvar_sessao()
            self.analise.invalidar_a_partir("carregar")
        self.analise = Analise.abrir(caminho)       # recupera a sessão, se houver
        self.analise.eco = False                    # o registro vai para a tela, não para o terminal
        self.pasta_saida = self.analise.arquivo.parent
        self.editores = {}
        self.rodar_ate("carregar")

    def salvar(self):
        if self.analise is None:
            return
        self._ocupado(True, "Salvando figuras, quadros e tabelas…")
        try:
            self.analise.salvar(self.pasta_saida)
        finally:
            self._ocupado(False)
        self.statusBar().showMessage(f"Resultados salvos em {self.pasta_saida} (e a sessão)", 8000)
        QMessageBox.information(self, "Resultados salvos", f"Salvos em:\n{self.pasta_saida}")

    def closeEvent(self, evento):
        if self.analise is not None:
            self.analise.salvar_sessao()            # descrição, parâmetros e decisões voltam na próxima vez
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
            for chave, rotulo in PASSOS[:CHAVES.index(passo) + 1]:
                if chave in self.analise.feitos:
                    continue
                self._ocupado(True, f"Rodando: {rotulo.strip()}…")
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
        self.escolher_passo(self.passo, aba_parametros=True)   # fica na aba com o registro do que rodou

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
                elif tipo == "rede":
                    valor = editor.currentData()
                elif tipo == "tupla":
                    valor = tuple(float(v.replace(",", ".")) for v in editor.text().split(";" if ";" in editor.text()
                                                                                       else None) if v)
                    if len(valor) != 2:
                        raise ValueError("use dois números separados por ';' (ex.: 180; 190)")
                elif tipo == "int":
                    valor = int(editor.text())
                else:
                    valor = float(editor.text().replace(",", "."))
            except ValueError as erro:
                QMessageBox.warning(self, "Parâmetro inválido", f"{ROTULOS.get(nome, nome)}: {erro}")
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
        for campo in fields(Parametros):
            nome = campo.name
            if PASSO_DO_PARAMETRO.get(nome) != self.passo:
                continue
            valor = getattr(p, nome)
            if nome == "canais":
                linha = QWidget()
                lay = QHBoxLayout(linha)
                lay.setContentsMargins(0, 0, 0, 0)
                caixas = {}
                for c in CANAIS_POSSIVEIS:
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
                tipo = "tupla" if isinstance(valor, tuple) else "int" if isinstance(valor, int) else "float"
                texto = "; ".join(texto_valor(v) for v in valor) if tipo == "tupla" else texto_valor(valor)
                editor = QLineEdit(texto)
                editor.setMaximumWidth(260)
                self.editores[nome] = (tipo, editor)
                form.addRow(ROTULOS.get(nome, nome), editor)
        if self.passo == "carregar":
            # Descrição livre da amostra: não muda nenhum cálculo, vai para a sessão e os resultados
            descricao = QPlainTextEdit(self.analise.descricao)
            descricao.setFixedHeight(110)
            descricao.textChanged.connect(lambda: self._mudar_descricao(descricao.toPlainText()))
            form.addRow("Descrição da amostra", descricao)
        return form

    def _mudar_descricao(self, texto):
        self.analise.descricao = texto

    # ------------------------------------------------------------------ abas do passo
    def escolher_passo(self, chave, aba_parametros=False):
        if self.editores and self._aplicar_parametros():    # não perde o que foi editado no passo anterior
            self._atualizar_menu()
        self.editores = {}       # os campos antigos vão ser apagados junto com as abas
        self.passo = chave
        while self.abas.count():                          # apaga as abas antigas (e seus canvas)
            w = self.abas.widget(0)
            self.abas.removeTab(0)
            w.deleteLater()
        a = self.analise
        if a is None:
            return
        feito = chave in a.feitos
        self._atualizar_cabecalho()
        if chave == "resultados":
            self.abas.addTab(self._aba_resultados(feito), "Parâmetros")
        else:
            self.abas.addTab(self._aba_parametros(feito), "Parâmetros")
        primeira_figura = self.abas.count()
        if feito:
            for nome, fig in a.figuras[chave]:
                titulo = Path(nome).stem.replace("_", " ")
                self.abas.addTab(PainelFigura(fig, self, titulo), titulo)
        mostrar_figura = feito and a.figuras[chave] and not aba_parametros
        self.abas.setCurrentIndex(primeira_figura if mostrar_figura else 0)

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
        titulo = QLabel(rotulo_passo(self.passo))
        titulo.setStyleSheet("font-size:18px;font-weight:600")
        c.addWidget(titulo)
        if self.passo == "carregar":
            botoes = QHBoxLayout()
            for texto, acao in [("Abrir registro…", self.escolher_arquivo),
                                ("Rodar tudo", lambda: self.rodar_ate("resultados"))]:
                b = QPushButton(texto)
                b.setMinimumHeight(34)
                b.setStyleSheet(ESTILO_SECUNDARIO)
                b.clicked.connect(acao)
                botoes.addWidget(b)
            c.addLayout(botoes)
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
        c.addWidget(rodar)
        if METODOS.get(self.passo):
            c.addWidget(legenda("Métodos usados (fixos)"))
            metodos = QLabel("".join(f"<p style='margin:0 0 6px 0'>• {html.escape(m)}</p>"
                                     for m in METODOS[self.passo]))
            metodos.setWordWrap(True)
            metodos.setStyleSheet(f"color:{ESCURO};font-size:12px")
            c.addWidget(metodos)
        if feito and a.alertas[self.passo]:
            alerta = QLabel("\n".join(a.alertas[self.passo]))
            alerta.setWordWrap(True)
            alerta.setStyleSheet("background:#fff4e5;color:#7c3d00;border-radius:6px;padding:8px")
            c.addWidget(alerta)
        c.addStretch(1)
        lay.addWidget(rolagem)
        # coluna da direita: o registro do passo (o que ele calculou)
        direita = QVBoxLayout()
        direita.addWidget(legenda("Resultado do passo"))
        if feito:
            direita.addWidget(caixa_registro(a.registro[self.passo], a.quadros[self.passo]), 1)
        else:
            aviso = QLabel("Este passo ainda não foi executado.")
            aviso.setStyleSheet(f"color:{CINZA};font-size:13px")
            direita.addWidget(aviso)
            direita.addStretch(1)
        lay.addLayout(direita, 1)
        return aba

    def _aba_resultados(self, feito):
        """Passo 11: onde salvar, o que vai ser salvo (por passo) e os parâmetros da sessão."""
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
        campo_pasta = QLineEdit(str(self.pasta_saida))
        campo_pasta.setReadOnly(True)
        trocar = QPushButton("Escolher…")
        trocar.setStyleSheet(ESTILO_SECUNDARIO)
        trocar.setMinimumHeight(30)

        def escolher_pasta():
            pasta = QFileDialog.getExistingDirectory(self, "Pasta de saída", str(self.pasta_saida))
            if pasta:
                self.pasta_saida = Path(pasta)
                campo_pasta.setText(pasta)
        trocar.clicked.connect(escolher_pasta)
        linha_pasta.addWidget(campo_pasta, 1)
        linha_pasta.addWidget(trocar)
        esquerda.addLayout(linha_pasta)
        esquerda.addWidget(legenda("O que será salvo"))
        arvore = QTreeWidget()
        arvore.setHeaderLabels(["Passo / arquivo", "Situação"])
        arvore.header().setSectionResizeMode(0, QHeaderView.Stretch)
        for chave, rotulo in PASSOS:
            no = QTreeWidgetItem([rotulo.strip(), "✓ rodado" if chave in a.feitos else "não rodado (não salva)"])
            if chave not in a.feitos:
                no.setForeground(1, QColor(CINZA))
            for nome in a.arquivos_a_salvar(chave):
                QTreeWidgetItem(no, [nome, ""])
            arvore.addTopLevelItem(no)
        sessao = QTreeWidgetItem([f"{a.arquivo.stem}.sessao.json (ao lado dos dados)",
                                  "descrição, parâmetros e decisões manuais"])
        arvore.addTopLevelItem(sessao)
        arvore.expandAll()
        esquerda.addWidget(arvore, 1)
        salvar = QPushButton("Salvar resultados")
        salvar.setMinimumHeight(42)
        salvar.setStyleSheet(ESTILO_PRINCIPAL)
        salvar.clicked.connect(self.salvar)
        esquerda.addWidget(salvar)
        lay.addLayout(esquerda, 3)

        direita = QVBoxLayout()
        direita.addWidget(legenda("Parâmetros salvos na sessão"))
        nomes = [c.name for c in fields(Parametros)]
        tabela = QTableWidget(len(nomes), 3)
        tabela.setHorizontalHeaderLabels(["Parâmetro", "Valor", "Passo"])
        tabela.verticalHeader().setVisible(False)
        tabela.setEditTriggers(QAbstractItemView.NoEditTriggers)
        for i, nome in enumerate(nomes):
            for j, texto in enumerate([ROTULOS.get(nome, nome), texto_valor(getattr(a.p, nome)),
                                       rotulo_passo(PASSO_DO_PARAMETRO[nome])]):
                tabela.setItem(i, j, QTableWidgetItem(texto))
        tabela.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        tabela.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        tabela.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        direita.addWidget(tabela, 1)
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
        for i, chave in enumerate(CHAVES):
            estado = self.analise.estado(chave) if self.analise else "pendente"
            self.menu.item(i).setIcon(icone_estado(estado))


def main():
    app = QApplication(sys.argv)
    janela = Janela(sys.argv[1] if len(sys.argv) > 1 else None)
    janela.showMaximized()          # ocupa a tela que houver; as abas se ajustam
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
