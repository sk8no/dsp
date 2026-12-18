"""Interface gráfica da análise de ECG (PySide6 + figuras do matplotlib).

Layout (o mesmo do protótipo):
- cabeçalho: arquivo de trabalho, fs, duração, canais, descrição; Abrir, Rodar tudo, Salvar;
- barra lateral: os 11 passos de ``analise.py``, com ✓ feito, ! com alerta, ○ pendente;
- centro: as figuras do passo, em abas, com a barra de zoom e arrastar do matplotlib;
- direita: os parâmetros do passo, o botão de rodar, os alertas e o registro do passo.

Toda a análise está em ``analise.py``; aqui só se mostra e se chama. Rodar:
    python interface.py              (abre o ECG_XYZ.txt desta pasta, se existir)
    python interface.py arquivo.txt
Precisa de: pip install pyside6
"""

import sys
from dataclasses import fields
from pathlib import Path

import matplotlib

matplotlib.use("Agg")   # as figuras vão para dentro das abas; o pyplot não abre janelas

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT  # noqa: E402
from PySide6.QtCore import QRect, QSize, Qt  # noqa: E402
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication, QCheckBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit, QPushButton,
    QComboBox, QScrollArea, QSplitter, QTabWidget, QVBoxLayout, QWidget,
)

from analise import CHAVES, PASSO_DO_PARAMETRO, PASSOS, Analise, Parametros  # noqa: E402

AZUL, ESCURO, CINZA = "#1d4ed8", "#1f2933", "#52606d"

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


class FiguraAjustada(QWidget):
    """Mostra uma figura do matplotlib inteira, escalada para caber, sem mudar o layout.

    O normal do matplotlib numa janela é mudar o TAMANHO da figura (em polegadas) junto com
    a janela, o que embola títulos e tabelas pensados para o tamanho original. Aqui o tamanho
    em polegadas fica fixo e muda a resolução (dpi): a figura encolhe ou cresce por inteiro,
    como uma imagem, mantendo a proporção. Zoom e arrastar continuam funcionando.
    """

    def __init__(self, fig):
        super().__init__()
        self.fig = fig
        self.polegadas = fig.get_size_inches().copy()
        self.canvas = FigureCanvasQTAgg(fig)
        self.canvas.setParent(self)

    def resizeEvent(self, evento):
        w, h = evento.size().width(), evento.size().height()
        larg, alt = self.polegadas
        escala = min(w / larg, h / alt)                 # pixels por polegada que cabem
        rw, rh = int(larg * escala), int(alt * escala)
        if rw < 10 or rh < 10:
            return
        razao = self.canvas.device_pixel_ratio
        if hasattr(self.fig, "_original_dpi"):          # o matplotlib refaz o dpi a partir deste valor
            self.fig._original_dpi = escala
        self.fig.set_dpi(escala * razao)
        self.canvas.setGeometry((w - rw) // 2, (h - rh) // 2, rw, rh)
        self.canvas.draw_idle()


class PainelFigura(QWidget):
    """Uma aba: barra de ferramentas do matplotlib + figura ajustada."""

    def __init__(self, fig):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.figura = FiguraAjustada(fig)
        lay.addWidget(NavigationToolbar2QT(self.figura.canvas, self))
        lay.addWidget(self.figura, 1)


class Janela(QMainWindow):
    def __init__(self, arquivo=None):
        super().__init__()
        self.setWindowTitle("Análise de ECG")
        self.analise = None
        self.passo = "carregar"
        self.editores = {}

        central = QWidget()
        self.setCentralWidget(central)
        raiz = QVBoxLayout(central)
        raiz.setContentsMargins(0, 0, 0, 0)
        raiz.setSpacing(0)
        raiz.addWidget(self._montar_cabecalho())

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

        divisor = QSplitter(Qt.Horizontal)       # o usuário pode arrastar a divisa centro | direita
        corpo.addWidget(divisor, 1)
        self.abas = QTabWidget()
        self.abas.setDocumentMode(True)
        divisor.addWidget(self.abas)
        divisor.addWidget(self._montar_painel_direito())
        divisor.setStretchFactor(0, 1)
        divisor.setSizes([1000, 340])

        self.statusBar().showMessage("Pronto")
        arquivo = arquivo or (Path(__file__).parent / "ECG_XYZ.txt")
        if Path(arquivo).exists():
            self.abrir(arquivo)
        self.menu.setCurrentRow(0)

    # ------------------------------------------------------------------ montagem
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
        lay_caixa.setContentsMargins(12, 4, 12, 4)
        self.rotulo_arquivo = QLabel("(nenhum arquivo)")
        self.rotulo_arquivo.setStyleSheet("font-weight:600;font-size:14px")
        self.rotulo_info = QLabel("")
        self.rotulo_info.setStyleSheet(f"color:{CINZA};font-size:12px")
        self.rotulo_descricao = QLabel("")
        self.rotulo_descricao.setStyleSheet(f"color:{CINZA};font-size:12px;font-style:italic")
        for w in (self.rotulo_arquivo, self.rotulo_info, self.rotulo_descricao):
            lay_caixa.addWidget(w)
        lay_caixa.addStretch(1)
        lay.addWidget(caixa, 1)
        for texto, acao, principal in [("Abrir registro…", self.escolher_arquivo, False),
                                       ("Rodar tudo", lambda: self.rodar_ate("resultados"), False),
                                       ("Salvar resultados", self.salvar, True)]:
            b = QPushButton(texto)
            b.setMinimumHeight(32)
            b.setStyleSheet(f"QPushButton{{background:{AZUL};color:white;border:0;border-radius:6px;"
                            "padding:0 14px;font-weight:600}" if principal else
                            "QPushButton{background:white;border:1px solid #c3cad4;border-radius:6px;padding:0 14px}")
            b.clicked.connect(acao)
            lay.addWidget(b)
        return cab

    def _montar_painel_direito(self):
        # Rolável: em telas baixas, o painel rola em vez de cortar
        rolagem = QScrollArea()
        rolagem.setWidgetResizable(True)
        rolagem.setMinimumWidth(300)
        painel = QWidget()
        rolagem.setWidget(painel)
        lay = QVBoxLayout(painel)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)
        legenda = QLabel("PARÂMETROS")
        legenda.setStyleSheet(f"color:{CINZA};font-size:11px;letter-spacing:1px")
        self.rotulo_passo = QLabel("")
        self.rotulo_passo.setStyleSheet("font-size:16px;font-weight:600")
        lay.addWidget(legenda)
        lay.addWidget(self.rotulo_passo)
        self.formulario = QFormLayout()
        self.formulario.setRowWrapPolicy(QFormLayout.WrapAllRows)
        lay.addLayout(self.formulario)
        self.alerta = QLabel("")
        self.alerta.setWordWrap(True)
        self.alerta.setStyleSheet("background:#fff4e5;color:#7c3d00;border-radius:6px;padding:8px")
        lay.addWidget(self.alerta)
        self.botao_rodar = QPushButton("Rodar até aqui")
        self.botao_rodar.setMinimumHeight(40)
        self.botao_rodar.setStyleSheet(f"QPushButton{{background:{AZUL};color:white;border:0;border-radius:6px;"
                                       "font-size:14px;font-weight:600}")
        self.botao_rodar.clicked.connect(lambda: self.rodar_ate(self.passo, refazer=True))
        lay.addWidget(self.botao_rodar)
        nota = QLabel("Mudar um parâmetro marca este passo e os seguintes como pendentes.")
        nota.setWordWrap(True)
        nota.setStyleSheet(f"color:{CINZA};font-size:11px")
        lay.addWidget(nota)
        legenda_reg = QLabel("REGISTRO DO PASSO")
        legenda_reg.setStyleSheet(f"color:{CINZA};font-size:11px;letter-spacing:1px;margin-top:6px")
        lay.addWidget(legenda_reg)
        self.registro = QPlainTextEdit()
        self.registro.setReadOnly(True)
        self.registro.setLineWrapMode(QPlainTextEdit.WidgetWidth)   # painel estreito: quebra as linhas
        self.registro.setMinimumHeight(160)
        self.registro.setStyleSheet(f"background:{ESCURO};color:#d9e2ec;border-radius:6px;"
                                    "font-family:Consolas,'Courier New',monospace;font-size:11px")
        lay.addWidget(self.registro, 1)
        return rolagem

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
        self.rodar_ate("carregar")

    def salvar(self):
        if self.analise is None:
            return
        pasta = self.analise.arquivo.parent
        self._ocupado(True, "Salvando figuras e tabelas…")
        try:
            self.analise.salvar(pasta)
        finally:
            self._ocupado(False)
        self.statusBar().showMessage(f"Resultados salvos em {pasta} (e a sessão)", 8000)

    def closeEvent(self, evento):
        if self.analise is not None:
            self.analise.salvar_sessao()            # descrição, parâmetros e decisões voltam na próxima vez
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
        if self.analise is None:
            return
        if not self._aplicar_parametros():
            return
        if refazer and passo in self.analise.feitos:
            self.analise.invalidar_a_partir(passo)
        alvo = CHAVES.index(passo)
        try:
            for chave, rotulo in PASSOS[:alvo + 1]:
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
        self._atualizar_cabecalho()
        self._atualizar_menu()
        self.escolher_passo(self.passo)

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
                    valor = tuple(float(v) for v in editor.text().replace(";", ",").split(","))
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

    def _montar_parametros(self):
        while self.formulario.rowCount():
            self.formulario.removeRow(0)
        self.editores = {}
        if self.analise is None:
            return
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
                self.formulario.addRow(ROTULOS[nome], linha)
            elif nome == "rede_frequencia":
                combo = QComboBox()
                for texto, v in OPCOES_REDE:
                    combo.addItem(texto, v)
                combo.setCurrentIndex([v for _, v in OPCOES_REDE].index(valor) if valor in [v for _, v in OPCOES_REDE] else 0)
                self.editores[nome] = ("rede", combo)
                self.formulario.addRow(ROTULOS[nome], combo)
            else:
                tipo = "tupla" if isinstance(valor, tuple) else "int" if isinstance(valor, int) else "float"
                texto = ", ".join(f"{v:g}" for v in valor) if tipo == "tupla" else f"{valor:g}"
                editor = QLineEdit(texto)
                self.editores[nome] = (tipo, editor)
                self.formulario.addRow(ROTULOS.get(nome, nome), editor)
        if self.passo == "carregar":
            # Descrição livre da amostra: não muda nenhum cálculo, vai para a sessão e os resultados
            descricao = QPlainTextEdit(self.analise.descricao)
            descricao.setFixedHeight(100)
            descricao.textChanged.connect(lambda: self._mudar_descricao(descricao.toPlainText()))
            self.formulario.addRow("Descrição da amostra", descricao)
        if not self.editores and self.passo != "carregar":
            self.formulario.addRow(QLabel("Este passo não tem parâmetros."))

    def _mudar_descricao(self, texto):
        self.analise.descricao = texto
        self._atualizar_cabecalho()

    # ------------------------------------------------------------------ mostrar
    def _atualizar_cabecalho(self):
        a = self.analise
        if a is None:
            return
        self.rotulo_arquivo.setText(a.arquivo.name)
        self.rotulo_arquivo.setToolTip(str(a.arquivo.resolve()))
        if "t" in a.r:
            dur = len(a.r["t"]) / a.r["fs"]
            self.rotulo_info.setText(f"{a.r['fs']:.0f} Hz · {dur:.0f} s · canais {' '.join(a.p.canais)}")
        primeira = a.descricao.strip().splitlines()[0] if a.descricao.strip() else ""
        self.rotulo_descricao.setText(f'"{primeira}"' if primeira else "")
        self.setWindowTitle(f"Análise de ECG – {a.arquivo.name}")

    def _atualizar_menu(self):
        for i, chave in enumerate(CHAVES):
            estado = self.analise.estado(chave) if self.analise else "pendente"
            self.menu.item(i).setIcon(icone_estado(estado))

    def escolher_passo(self, chave):
        if self.editores and self._aplicar_parametros():    # não perde o que foi editado no passo anterior
            self._atualizar_menu()
        self.passo = chave
        a = self.analise
        self.rotulo_passo.setText(dict(PASSOS)[chave].split(maxsplit=1)[1])
        self._montar_parametros()
        # abas: apaga as antigas (os canvas antigos saem junto) e monta as do passo
        while self.abas.count():
            w = self.abas.widget(0)
            self.abas.removeTab(0)
            w.deleteLater()
        feito = a is not None and chave in a.feitos
        if feito and a.figuras[chave]:
            for nome, fig in a.figuras[chave]:
                self.abas.addTab(PainelFigura(fig), Path(nome).stem.replace("_", " "))
        else:
            self.abas.addTab(self._tela_pendente(feito), "Resumo" if feito else "Pendente")
        self.botao_rodar.setText("Rodar de novo este passo" if feito else "Rodar até aqui")
        alertas = a.alertas[chave] if feito else []
        self.alerta.setText("\n".join(alertas))
        self.alerta.setVisible(bool(alertas))
        texto = "\n".join(a.registro[chave]).strip("\n") if feito else "(ainda não rodado)"
        self.registro.setPlainText(texto)

    def _tela_pendente(self, feito):
        tela = QWidget()
        lay = QVBoxLayout(tela)
        lay.addStretch(1)
        if feito:
            msg = QLabel("Este passo não tem figuras. Veja o registro à direita.")
        else:
            msg = QLabel("Este passo ainda não foi rodado.\nConfira os parâmetros à direita. "
                         "\"Rodar até aqui\" roda também os passos anteriores que faltarem.")
        msg.setAlignment(Qt.AlignCenter)
        msg.setStyleSheet(f"color:{CINZA};font-size:14px")
        lay.addWidget(msg)
        if not feito:
            botao = QPushButton("Rodar até aqui")
            botao.setMinimumHeight(42)
            botao.setFixedWidth(200)
            botao.setStyleSheet(f"QPushButton{{background:{AZUL};color:white;border:0;border-radius:6px;"
                                "font-size:14px;font-weight:600}")
            botao.clicked.connect(lambda: self.rodar_ate(self.passo))
            lay.addWidget(botao, 0, Qt.AlignCenter)
        lay.addStretch(1)
        return tela


def main():
    app = QApplication(sys.argv)
    janela = Janela(sys.argv[1] if len(sys.argv) > 1 else None)
    janela.showMaximized()          # ocupa a tela que houver; os painéis se ajustam
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
