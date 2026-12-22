"""Sensor simulado: uma onda de pulso artificial, para testar a tela e a gravação sem o
aparelho.

Imita o jeito do Bluetooth: as amostras chegam em blocos (5 a cada 50 ms, a 100 Hz),
com um pouco de atraso variável na chegada. O pulso tem frequência que varia devagar
(como a respiração faz com o coração) e um pouco de ruído.
"""

import asyncio
import math
import random
import time

from .base import Canal, Sensor


class Simulado(Sensor):
    nome = "Simulado (PPG)"
    fs_nominal = 100.0
    canal = Canal("ppg", "unidade simulada (0 a 100)", (0, 100))
    tem_relogio = False
    extras = [Canal("spo2", "%"), Canal("pulso", "bpm"),
              Canal("batimento", "1 = batimento detectado pelo aparelho"), Canal("sinal", "força 0 a 15")]

    def __init__(self, bpm=65.0, por_bloco=5):
        super().__init__()
        self.bpm = bpm
        self.por_bloco = por_bloco

    async def _rodar(self):
        self._mudar_status("Conectado (simulado)", "lime", True)
        n, fase = 0, 0.0
        inicio = time.perf_counter()
        while self._rodando:
            bloco, ex = [], {"spo2": [], "pulso": [], "batimento": [], "sinal": []}
            for _ in range(self.por_bloco):
                t = n / self.fs_nominal
                freq = self.bpm / 60 * (1 + 0.05 * math.sin(2 * math.pi * 0.25 * t))   # arritmia respiratória
                fase_antes = fase
                fase = (fase + freq / self.fs_nominal) % 1.0
                ex["batimento"].append(1 if fase_antes < 0.15 <= fase else 0)   # no pico, como o "bip"
                ex["pulso"].append(round(freq * 60) if n > 300 else None)     # inválido nos primeiros 3 s
                ex["spo2"].append(97 if n > 300 else None)
                ex["sinal"].append(8)
                # pulso: subida rápida, descida lenta com uma pequena onda dicrótica
                pulso = math.exp(-((fase - 0.15) / 0.07) ** 2) + 0.15 * math.exp(-((fase - 0.40) / 0.06) ** 2)
                bloco.append(round(20 + 60 * pulso + random.gauss(0, 1.5)))
                n += 1
            # relógio absoluto: o bloco n sai em n/fs (mais um atraso variável de entrega, como no
            # Bluetooth); assim a média fica em 100 Hz, sem acumular o atraso das pausas
            atraso = inicio + n / self.fs_nominal + random.uniform(0, 0.02) - time.perf_counter()
            await asyncio.sleep(max(atraso, 0))
            self._entregar(bloco, None, ex)
