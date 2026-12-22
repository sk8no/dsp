"""Janela de revisão: aparece ao parar a gravação.

Mostra o registro inteiro com as marcas e deixa escolher o trecho a salvar:
    início   digitando o tempo ou arrastando a borda esquerda da faixa no gráfico
    fim      "Fim em" (o momento final) ou "Duração de" (o tamanho do trecho);
             também dá para arrastar a borda direita ou a faixa inteira
Botões: Salvar trecho | Salvar tudo | Descartar. Fechar a janela pergunta se quer descartar.
"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QButtonGroup, QDialog, QDoubleSpinBox, QHBoxLayout, QLabel, QMessageBox,
                               QPushButton, QRadioButton, QVBoxLayout)

import numpy as np
import pyqtgraph as pg


def mmss(s):
    return f"{int(s // 60)}:{s % 60:04.1f}"


class Revisao(QDialog):
    def __init__(self, gravador, faixa=None, pai=None):
        super().__init__(pai)
        self.g = gravador
        self.escolha = None                      # "trecho", "tudo" ou "descartar"
        self.dur = gravador.duracao()
        self.setWindowTitle("Revisão da gravação – escolha o trecho a salvar")
        self.resize(1150, 560)
        lay = QVBoxLayout(self)

        r = gravador.resumo()
        info = f"Registro: {mmss(self.dur)} ({r['amostras']} amostras)"
        if "fs_estimada" in r:
            info += f"   |   fs estimada {r['fs_estimada']} Hz   |   maior intervalo entre blocos " \
                    f"{r['maior_intervalo_entre_blocos_s']} s"
        lay.addWidget(QLabel(info))

        # gráfico do registro inteiro (com redução de pontos na tela para registros longos)
        self.grafico = pg.PlotWidget()
        self.grafico.setBackground("w")
        self.grafico.showGrid(x=True, y=True, alpha=0.3)
        self.grafico.setLabel("bottom", "tempo do registro (s)")
        self.grafico.setLabel("left", f"{gravador.sensor.canal.nome} ({gravador.sensor.canal.unidade})")
        curva = self.grafico.plot(np.asarray(gravador.t), np.asarray(gravador.v, float),
                                  pen=pg.mkPen("#1f6feb", width=1.2))
        curva.setDownsampling(auto=True, method="peak")
        curva.setClipToView(True)
        if "batimento" in gravador.ex:            # batimentos detectados pelo aparelho
            b = np.asarray(gravador.ex["batimento"], float) > 0
            self.grafico.addItem(pg.ScatterPlotItem(np.asarray(gravador.t)[b], np.asarray(gravador.v, float)[b],
                                                    size=7, brush=pg.mkBrush("#c0392b"), pen=None))
        if faixa:
            self.grafico.setYRange(*faixa, padding=0.02)
        for t, texto in gravador.marcas:          # marcas: linhas verticais com o texto
            rotulo = f"{texto} ({mmss(t)})" if texto else mmss(t)
            self.grafico.addItem(pg.InfiniteLine(t, angle=90, pen=pg.mkPen("#e67e22", width=1.5, style=Qt.DashLine),
                                                 label=rotulo, labelOpts={"position": 0.92, "color": "#b9600f"}))
        self.faixa = pg.LinearRegionItem([0, self.dur], bounds=[0, self.dur],
                                         brush=pg.mkBrush(39, 174, 96, 40))
        self.faixa.sigRegionChanged.connect(self._faixa_mudou)
        self.grafico.addItem(self.faixa)
        lay.addWidget(self.grafico, 1)

        # início e fim digitados
        l = QHBoxLayout()
        self.inicio = self._spin()
        self.modo_fim = QRadioButton("Fim em")
        self.modo_dur = QRadioButton("Duração de")
        self.modo_fim.setChecked(True)
        grupo = QButtonGroup(self)
        grupo.addButton(self.modo_fim)
        grupo.addButton(self.modo_dur)
        self.valor_fim = self._spin()
        self.valor_fim.setValue(self.dur)
        self.trecho = QLabel("")
        for w in (QLabel("Início:"), self.inicio, QLabel("   "), self.modo_fim, self.modo_dur, self.valor_fim):
            l.addWidget(w)
        l.addWidget(self.trecho, 1)
        lay.addLayout(l)
        self.inicio.valueChanged.connect(self._digitado)
        self.valor_fim.valueChanged.connect(self._digitado)
        self.modo_fim.toggled.connect(self._modo_mudou)

        # botões
        b = QHBoxLayout()
        b.addStretch(1)
        for texto, escolha, padrao in (("Descartar", "descartar", False), ("Salvar tudo", "tudo", False),
                                       ("Salvar trecho", "trecho", True)):
            botao = QPushButton(texto)
            botao.setMinimumWidth(130)
            botao.setDefault(padrao)
            botao.clicked.connect(lambda _=False, e=escolha: self._escolher(e))
            b.addWidget(botao)
        lay.addLayout(b)
        self._atualizando = False
        self._faixa_mudou()

    def _spin(self):
        s = QDoubleSpinBox()
        s.setRange(0, self.dur)
        s.setDecimals(2)
        s.setSingleStep(1)
        s.setSuffix(" s")
        s.setMinimumWidth(110)
        return s

    def intervalo(self):
        return tuple(self.faixa.getRegion())

    # faixa e campos andam juntos; _atualizando evita que um fique chamando o outro
    def _faixa_mudou(self):
        if self._atualizando:
            return
        self._atualizando = True
        ini, fim = self.intervalo()
        self.inicio.setValue(ini)
        self.valor_fim.setValue(fim if self.modo_fim.isChecked() else fim - ini)
        self._atualizando = False
        self._mostrar_trecho()

    def _digitado(self):
        if self._atualizando:
            return
        ini = self.inicio.value()
        fim = self.valor_fim.value() if self.modo_fim.isChecked() else ini + self.valor_fim.value()
        fim = min(max(fim, ini), self.dur)
        self._atualizando = True
        self.faixa.setRegion([ini, fim])
        self._atualizando = False
        self._mostrar_trecho()

    def _modo_mudou(self):
        ini, fim = self.intervalo()
        self._atualizando = True
        self.valor_fim.setValue(fim if self.modo_fim.isChecked() else fim - ini)
        self._atualizando = False

    def _mostrar_trecho(self):
        ini, fim = self.intervalo()
        n = int(np.count_nonzero((np.asarray(self.g.t) >= ini - 1e-9) & (np.asarray(self.g.t) <= fim + 1e-9)))
        self.trecho.setText(f"   trecho: {mmss(ini)} a {mmss(fim)}  =  {mmss(fim - ini)} ({n} amostras)")

    def _escolher(self, escolha):
        if escolha == "descartar" and QMessageBox.question(
                self, "Descartar", "Apagar esta gravação? Não dá para desfazer.") != QMessageBox.Yes:
            return
        self.escolha = escolha
        self.accept()

    def reject(self):                            # fechar a janela / Esc
        self._escolher("descartar")
