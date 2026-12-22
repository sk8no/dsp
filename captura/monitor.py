"""Captura ao vivo: conectar um sensor, ver o sinal em tempo real e gravar o bruto.

    python captura/monitor.py                (a partir da pasta DSP)
    python captura/monitor.py --simulado     (já escolhe o sensor simulado)

Só capta, mostra e grava: não trata o sinal (o tratamento e as métricas ficam no DSP).

Fluxo dos dados:
    thread do Bluetooth --(blocos numa fila)--> relógio da janela (QTimer, a cada 30 ms)
        -> buffer da tela (só os últimos segundos, tamanho fixo)
        -> gravador (tudo, direto para o arquivo), quando gravando
A janela e o Bluetooth nunca mexem nos mesmos dados: só a fila passa de uma para a outra.

Gráfico com pyqtgraph (o mesmo do monitor_instrumentacao): uma curva criada uma vez e
atualizada com setData, em vez de apagar e redesenhar os eixos a cada quadro.
"""

import argparse
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))     # pasta DSP

import numpy as np  # noqa: E402
from PySide6.QtCore import QSettings, Qt, QTimer, Signal  # noqa: E402
from PySide6.QtGui import QFontDatabase, QKeySequence, QShortcut  # noqa: E402
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout, QInputDialog,  # noqa: E402
                               QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton, QSpinBox,
                               QVBoxLayout, QWidget)

import pyqtgraph as pg  # noqa: E402  (depois do PySide6: o pyqtgraph usa o Qt que já foi carregado)

from captura.gravador import Gravador  # noqa: E402
from captura.revisao import Revisao  # noqa: E402
from captura.sensores import SENSORES, BerryPPG, procurar  # noqa: E402
from captura.sensores.berry_ppg import ENDERECO_PADRAO  # noqa: E402

JANELA_MAX_S = 60          # o buffer da tela guarda no máximo isto (o resto só vai para o arquivo)
INTERVALO_MS = 30          # relógio da janela
CORES = {"gray": "#7b8794", "orange": "#e67e22", "lime": "#27ae60", "red": "#c0392b"}


class Monitor(QMainWindow):
    procura_terminou = Signal(object)          # resultado da procura de aparelhos (vem de outra thread)

    def __init__(self, sensor_inicial=None):
        super().__init__()
        self.setWindowTitle("Captura – monitor ao vivo")
        self.resize(1200, 650)
        self.sensor = None
        self.gravador = None
        self.t_inicio_gravacao = None
        self.n_tela = 0                                       # amostras recebidas desde que conectou
        self.buf_t = deque(maxlen=int(JANELA_MAX_S * 500))    # cabe até 500 Hz
        self.buf_v = deque(maxlen=int(JANELA_MAX_S * 500))
        self.buf_bat = deque(maxlen=int(JANELA_MAX_S * 500))  # 1 onde o aparelho detectou batimento
        self.ultimo = {}                                      # último valor de cada extra (painel)
        self.chegadas = deque()                               # (t_chegada, nº de amostras) dos últimos 5 s
        self.t_conectou = None
        self._montar(sensor_inicial)
        self.procura_terminou.connect(self._mostrar_procura)
        self.relogio = QTimer(self)
        self.relogio.timeout.connect(self._atualizar)
        self.relogio.start(INTERVALO_MS)

    # ------------------------------------------------------------------ tela
    def _montar(self, sensor_inicial):
        central = QWidget()
        lay = QVBoxLayout(central)

        # linha 1: sensor, endereço, conectar, status
        l1 = QHBoxLayout()
        self.combo = QComboBox()
        self.combo.addItems(SENSORES)
        if sensor_inicial:
            self.combo.setCurrentText(sensor_inicial)
        self.combo.currentTextChanged.connect(self._sensor_mudou)
        # lembra o último endereço usado (no registro do Windows / config do usuário, via QSettings)
        self.config = QSettings("DSP", "captura")
        self.endereco = QLineEdit(self.config.value("endereco_berry", ENDERECO_PADRAO))
        self.endereco.setPlaceholderText("endereço Bluetooth (MAC)")
        self.endereco.setMaximumWidth(190)
        self.botao_procurar = QPushButton("Procurar…")
        self.botao_procurar.setToolTip("Lista os aparelhos Bluetooth por perto (5 s)")
        self.botao_procurar.clicked.connect(self._procurar)
        self.botao_conectar = QPushButton("Conectar")
        self.botao_conectar.setMinimumWidth(120)
        self.botao_conectar.clicked.connect(self._conectar_ou_desconectar)
        self.status = QLabel("● Desconectado")
        for w in (QLabel("Sensor:"), self.combo, QLabel("Endereço:"), self.endereco, self.botao_procurar,
                  self.botao_conectar):
            l1.addWidget(w)
        l1.addWidget(self.status, 1)
        lay.addLayout(l1)

        # gráfico
        pg.setConfigOptions(antialias=True)
        self.grafico = pg.PlotWidget()
        self.grafico.setBackground("w")
        self.grafico.showGrid(x=True, y=True, alpha=0.3)
        self.grafico.setLabel("bottom", "tempo desde a conexão (s)")
        self.curva = self.grafico.plot(pen=pg.mkPen("#1f6feb", width=1.6))
        # marquinhas dos batimentos detectados pelo próprio aparelho
        self.pontos = pg.ScatterPlotItem(size=9, brush=pg.mkBrush("#c0392b"), pen=None)
        self.grafico.addItem(self.pontos)
        # painel ao lado: os extras numéricos (SpO2, pulso, sinal…) em números grandes
        meio = QHBoxLayout()
        meio.addWidget(self.grafico, 1)
        self.painel = QVBoxLayout()
        caixa = QWidget()
        caixa.setLayout(self.painel)
        caixa.setFixedWidth(150)
        meio.addWidget(caixa)
        self.rotulos_extras = {}
        lay.addLayout(meio, 1)

        # linha 2: janela, medidas
        l2 = QHBoxLayout()
        self.janela = QSpinBox()
        self.janela.setRange(2, JANELA_MAX_S)
        self.janela.setValue(10)
        self.janela.setSuffix(" s")
        # escala do eixo vertical: fixa na faixa do aparelho (o gráfico não pula com um movimento)
        # ou automática (para sensores sem faixa fixa, como a Polar em µV)
        self.escala_auto = QCheckBox("Escala automática")
        self.escala_auto.toggled.connect(self._aplicar_escala)
        self.info = QLabel("")
        # algarismos de mesma largura: 99 e 100 ocupam o mesmo espaço e o texto não "treme"
        self.info.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        l2.addWidget(QLabel("Janela na tela:"))
        l2.addWidget(self.janela)
        l2.addWidget(self.escala_auto)
        l2.addWidget(self.info, 1)
        lay.addLayout(l2)

        # linha 3: gravação
        l3 = QHBoxLayout()
        self.descricao = QLineEdit()
        self.descricao.setPlaceholderText("descrição (vai para o cabeçalho do arquivo): ex. repouso, sentado")
        self.duracao = QDoubleSpinBox()
        self.duracao.setRange(0, 600)
        self.duracao.setDecimals(1)
        self.duracao.setValue(0)                       # 0 = grava até clicar em Parar
        self.duracao.setSuffix(" min")
        self.duracao.setToolTip("Para sozinho depois desse tempo (0 = só quando clicar em Parar)")
        self.botao_gravar = QPushButton("● Gravar")
        self.botao_gravar.setMinimumWidth(170)
        self.botao_gravar.setEnabled(False)
        self.botao_gravar.clicked.connect(self._gravar_ou_parar)
        # marcas: um momento da gravação, com nota opcional (aparece na revisão e no arquivo)
        self.nota = QLineEdit()
        self.nota.setPlaceholderText("nota da marca (opcional)")
        self.nota.setMaximumWidth(220)
        self.nota.returnPressed.connect(self._marcar)
        self.botao_marcar = QPushButton("Marcar")
        self.botao_marcar.setToolTip("Marca o momento atual da gravação (Ctrl+M ou Enter na nota)")
        self.botao_marcar.setEnabled(False)
        self.botao_marcar.clicked.connect(self._marcar)
        QShortcut(QKeySequence("Ctrl+M"), self, activated=self._marcar)
        self.linhas_marcas = []
        l3.addWidget(QLabel("Descrição:"))
        l3.addWidget(self.descricao, 1)
        l3.addWidget(QLabel("Duração:"))
        l3.addWidget(self.duracao)
        l3.addWidget(self.botao_gravar)
        l3.addWidget(self.nota)
        l3.addWidget(self.botao_marcar)
        lay.addLayout(l3)
        self.setCentralWidget(central)
        self.statusBar().showMessage("Os arquivos vão para a pasta dados/capturas/ do DSP.")
        self._sensor_mudou(self.combo.currentText())

    def _sensor_mudou(self, nome):
        usa_endereco = SENSORES[nome] is BerryPPG
        self.endereco.setEnabled(usa_endereco)
        self.botao_procurar.setEnabled(usa_endereco)
        classe = SENSORES[nome]
        self.grafico.setLabel("left", f"{classe.canal.nome} ({classe.canal.unidade})")
        self.escala_auto.setChecked(classe.canal.faixa is None)   # padrão: fixa quando o aparelho tem faixa
        self._aplicar_escala()
        self._montar_painel(classe)

    def _montar_painel(self, classe):
        while self.painel.count():                                # limpa o painel do sensor anterior
            w = self.painel.takeAt(0).widget()
            if w:
                w.deleteLater()
        self.rotulos_extras = {}
        for c in classe.extras:
            if c.nome == "batimento":                             # este vira marquinha, não número
                continue
            nome = QLabel(f"{c.nome.upper()}  ({c.unidade})")
            nome.setStyleSheet("color:#7b8794;font-size:11px")
            valor = QLabel("--")
            valor.setStyleSheet("font-size:34px;font-weight:600;color:#1f2933")
            self.painel.addWidget(nome)
            self.painel.addWidget(valor)
            self.rotulos_extras[c.nome] = valor
        self.painel.addStretch(1)

    def _aplicar_escala(self):
        faixa = SENSORES[self.combo.currentText()].canal.faixa
        if self.escala_auto.isChecked() or faixa is None:
            self.grafico.enableAutoRange(axis="y")
        else:
            self.grafico.setYRange(*faixa, padding=0.02)          # setYRange desliga o ajuste automático

    # ------------------------------------------------------------------ conexão
    def _conectar_ou_desconectar(self):
        if self.sensor and self.sensor.ativo():
            if self.gravador:
                self._parar_gravacao()
            self.sensor.parar()
            return
        classe = SENSORES[self.combo.currentText()]
        if classe is BerryPPG:
            self.config.setValue("endereco_berry", self.endereco.text().strip())
            self.sensor = classe(endereco=self.endereco.text().strip())
        else:
            self.sensor = classe()
        self.n_tela = 0
        self.buf_t.clear()
        self.buf_v.clear()
        self.buf_bat.clear()
        self.ultimo = {}
        self.chegadas.clear()
        self.t_conectou = time.perf_counter()
        self.sensor.iniciar()

    def _procurar(self):
        self.botao_procurar.setEnabled(False)
        self.botao_procurar.setText("Procurando…")

        def tarefa():                              # o Bluetooth não pode travar a janela
            try:
                resultado = procurar(5.0)
            except Exception as e:
                resultado = e
            self.procura_terminou.emit(resultado)
        threading.Thread(target=tarefa, daemon=True).start()

    def _mostrar_procura(self, resultado):
        self.botao_procurar.setEnabled(True)
        self.botao_procurar.setText("Procurar…")
        if isinstance(resultado, Exception):
            QMessageBox.warning(self, "Procurar aparelhos", f"Não foi possível procurar:\n{resultado}")
            return
        if not resultado:
            QMessageBox.information(self, "Procurar aparelhos", "Nenhum aparelho encontrado.")
            return
        itens = [f"{nome}  –  {end}" for nome, end in resultado]
        escolha, ok = QInputDialog.getItem(self, "Aparelhos por perto", "Escolha o sensor:", itens, 0, False)
        if ok:
            self.endereco.setText(escolha.rsplit("–", 1)[1].strip())

    # ------------------------------------------------------------------ gravação
    def _gravar_ou_parar(self):
        if self.gravador:
            self._parar_gravacao()
        else:
            self.gravador = Gravador(self.sensor, self.descricao.text())
            self.t_inicio_gravacao = time.perf_counter()
            self.botao_gravar.setStyleSheet("background:#c0392b;color:white;font-weight:600")
            self.statusBar().showMessage(f"Gravando em {self.gravador.caminho}")

    def _marcar(self):
        if not self.gravador:
            return
        t = self.gravador.marcar(self.nota.text())
        texto = self.nota.text().strip()
        self.nota.clear()
        # linha vertical no gráfico ao vivo, no tempo da tela (desde a conexão)
        linha = pg.InfiniteLine(self.buf_t[-1] if self.buf_t else 0, angle=90,
                                pen=pg.mkPen("#e67e22", width=1.5, style=Qt.DashLine), label=texto or None,
                                labelOpts={"position": 0.92, "color": "#b9600f"})
        self.grafico.addItem(linha)
        self.linhas_marcas.append(linha)
        self.statusBar().showMessage(f"Marca em {t:.1f} s da gravação" + (f": {texto}" if texto else ""), 4000)

    def _parar_gravacao(self):
        g = self.gravador
        g.parar()
        self.gravador = None                      # o sinal continua na tela; só não grava mais
        self.botao_gravar.setText("● Gravar")
        self.botao_gravar.setStyleSheet("")
        self.botao_marcar.setEnabled(False)
        for linha in self.linhas_marcas:
            self.grafico.removeItem(linha)
        self.linhas_marcas.clear()
        if not g.t:
            g.descartar()
            self.statusBar().showMessage("Nada foi gravado (nenhuma amostra chegou).")
            return
        rev = Revisao(g, None if self.escala_auto.isChecked() else g.sensor.canal.faixa, self)
        self._revisao = rev                       # (para os testes conseguirem achar a janela)
        rev.exec()
        if rev.escolha == "descartar":
            g.descartar()
            self.statusBar().showMessage("Gravação descartada.")
            return
        caminho, n = g.salvar(*(rev.intervalo() if rev.escolha == "trecho" else (None, None)))
        r = g.resumo()
        texto = f"Gravado: {caminho.name} | {n} amostras"
        if "fs_estimada" in r:
            texto += f" | fs estimada {r['fs_estimada']} Hz (registro inteiro)"
        self.statusBar().showMessage(texto)

    # ------------------------------------------------------------------ relógio da janela
    def _atualizar(self):
        s = self.sensor
        if s is None:
            return
        while True:                                          # esvazia a fila
            try:
                bloco = s.fila.get_nowait()
            except queue.Empty:
                break
            ex = bloco.extras or {}
            bat = ex.get("batimento") or [0] * len(bloco.valores)
            for v, b in zip(bloco.valores, bat):
                self.buf_t.append(self.n_tela / s.fs_nominal)
                self.buf_v.append(v)
                self.buf_bat.append(b)
                self.n_tela += 1
            for nome, lista in ex.items():                   # o painel mostra o valor mais recente
                if lista:
                    self.ultimo[nome] = lista[-1]
            self.chegadas.append((bloco.t_chegada, len(bloco.valores)))
            if self.gravador:
                self.gravador.escrever(bloco)
        # status da conexão
        st = s.status
        self.status.setText(f"● {st.texto}" + (f"  –  {st.erro}" if st.erro and not st.conectado else ""))
        self.status.setStyleSheet(f"color:{CORES.get(st.cor, '#333')};font-weight:600")
        self.status.setToolTip(st.erro)
        ativo = s.ativo()
        self.botao_conectar.setText("Desconectar" if ativo else "Conectar")
        self.combo.setEnabled(not ativo)
        self.botao_gravar.setEnabled(ativo and st.conectado or bool(self.gravador))
        self.botao_marcar.setEnabled(bool(self.gravador))
        # medidas: amostras por segundo nos últimos 5 s (pela hora de chegada)
        agora = time.perf_counter()
        while self.chegadas and agora - self.chegadas[0][0] > 5:
            self.chegadas.popleft()
        conectado_ha = agora - self.t_conectou if self.t_conectou else 0
        taxa = sum(n for _, n in self.chegadas) / min(5.0, max(conectado_ha, 0.5)) if self.chegadas else 0
        self.info.setText(f"  {taxa:5.1f} amostras/s (nominal {s.fs_nominal:g})  |  {self.n_tela:8d} amostras  |  "
                          f"conectado há {conectado_ha:6.0f} s")
        # gravação: tempo e parada automática
        if self.gravador:
            dt = agora - self.t_inicio_gravacao
            alvo = self.duracao.value() * 60
            self.botao_gravar.setText(f"■ Parar  {dt:.0f} s" + (f" / {alvo:.0f} s" if alvo else ""))
            if alvo and dt >= alvo:
                self._parar_gravacao()
        # painel dos extras ("--" = inválido, ex.: sem dedo ou ainda calculando)
        for nome, rotulo in self.rotulos_extras.items():
            v = self.ultimo.get(nome)
            rotulo.setText("--" if v is None else f"{v:g}")
        # gráfico: só a janela pedida
        if self.buf_t:
            t = np.fromiter(self.buf_t, float, len(self.buf_t))
            v = np.fromiter(self.buf_v, float, len(self.buf_v))
            dentro = t >= t[-1] - self.janela.value()
            self.curva.setData(t[dentro], v[dentro])
            b = np.fromiter(self.buf_bat, float, len(self.buf_bat)) > 0
            self.pontos.setData(t[dentro & b], v[dentro & b])
            self.grafico.setXRange(max(0.0, t[-1] - self.janela.value()), max(t[-1], self.janela.value()),
                                   padding=0)

    def closeEvent(self, evento):
        if self.gravador:
            self._parar_gravacao()
        if self.sensor:
            self.sensor.parar()
        super().closeEvent(evento)


def main():
    args = argparse.ArgumentParser(description="Captura ao vivo de sensores (só capta, mostra e grava).")
    args.add_argument("--simulado", action="store_true", help="começa com o sensor simulado escolhido")
    opcoes = args.parse_args()
    app = QApplication(sys.argv)
    janela = Monitor("Simulado (PPG, sem aparelho)" if opcoes.simulado else None)
    janela.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
