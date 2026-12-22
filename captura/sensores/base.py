"""Interface comum dos sensores da captura.

Cada sensor (um "driver") é o único que conhece o seu aparelho: como conectar e como
decodificar os bytes. Para o resto do programa ele entrega sempre a mesma coisa, um
``Bloco`` por notificação recebida:

    valores     amostras decodificadas, na unidade do sensor (lista de números)
    t_chegada   instante em que o bloco chegou ao computador (s, relógio monotônico)
    t_sensor    instante de cada amostra segundo o RELÓGIO DO SENSOR (s), quando o
                aparelho manda (a Polar manda); None quando não manda (o Berry não manda)
    extras      valores que o aparelho manda junto com cada amostra, além do canal principal
                (o Berry: SpO2, pulso, batimento, força do sinal): {nome: [um valor por amostra]};
                None = valor inválido naquela amostra (ex.: sem dedo)

Cada sensor declara os seus extras em ``extras`` (lista de ``Canal``). Um extra chamado
"batimento" (1 na amostra em que o aparelho detectou um batimento) vira uma marquinha no
gráfico. A janela e o gravador tratam os extras sem saber de que aparelho vêm.

A comunicação roda numa thread própria, com o seu próprio laço asyncio (o Bleak é
assíncrono), para não travar a janela. Os blocos vão para uma fila (``queue.Queue``),
que a janela esvazia no seu próprio ritmo: as duas threads nunca mexem nos mesmos dados.
"""

import asyncio
import queue
import threading
import time
from dataclasses import dataclass, field


@dataclass
class Bloco:
    valores: list
    t_chegada: float
    t_sensor: list | None = None
    extras: dict | None = None


@dataclass
class Canal:
    nome: str          # ex.: "ppg", "ecg"
    unidade: str       # ex.: "unidade do sensor (0-100)", "µV"
    faixa: tuple | None = None   # (mín, máx) quando o aparelho tem faixa fixa: o gráfico usa eixo fixo


@dataclass
class Status:
    texto: str = "Desconectado"
    cor: str = "gray"            # gray, orange, lime, red (para a tela)
    conectado: bool = False
    erro: str = ""               # o erro real, quando houver


class Sensor:
    """Base dos sensores. As subclasses implementam ``_rodar`` (assíncrono)."""

    nome = "sensor"
    fs_nominal = None             # amostras/s anunciadas pelo fabricante
    canal = Canal("valor", "")
    tem_relogio = False           # True se o aparelho manda o instante de cada amostra
    extras = []                   # valores extras por amostra (lista de Canal)

    def __init__(self):
        self.fila = queue.Queue()     # blocos recebidos (thread do Bluetooth -> janela)
        self.status = Status()
        self._rodando = False
        self._thread = None

    # ------------------------------------------------------------------ uso pela janela
    def iniciar(self):
        """Conecta numa thread própria e começa a pôr blocos na fila."""
        if self._thread and self._thread.is_alive():
            return
        self._rodando = True
        self._thread = threading.Thread(target=self._thread_principal, daemon=True)
        self._thread.start()

    def parar(self):
        """Pede para desconectar; a thread termina sozinha em menos de 1 s."""
        self._rodando = False

    def ativo(self):
        return bool(self._thread and self._thread.is_alive())

    # ------------------------------------------------------------------ para as subclasses
    def _thread_principal(self):
        try:
            asyncio.run(self._rodar())
        except Exception as e:                       # nada morre calado: o erro vai para a tela
            self._mudar_status(f"Erro: {e}", "red", False, repr(e))
        finally:
            if self.status.cor != "red":
                self._mudar_status("Desconectado", "gray", False)

    async def _rodar(self):
        raise NotImplementedError

    def _entregar(self, valores, t_sensor=None, extras=None):
        if valores:
            self.fila.put(Bloco(list(valores), time.perf_counter(), t_sensor, extras))

    def _mudar_status(self, texto, cor, conectado, erro=""):
        self.status = Status(texto, cor, conectado, erro)
        print(f"[{self.nome}] {texto}" + (f" ({erro})" if erro else ""))
