"""Sensor de PPG "Berry" via Bluetooth LE (adaptado do sensor.py do monitor_ppg).

Protocolo BCI do fabricante (https://github.com/zh2x/BCI_Protocol): cada notificação traz
pacotes de 5 bytes, um por amostra. Em cada byte só 7 bits são dados; o 8º marca o início
do pacote (ligado só no 1º byte).

    byte 0   bits 0-3 força do sinal (0 a 15); bit 6 = batimento detectado (o "bip")
    byte 1   onda de pulso (pletismografia), 0 a 100       <- o canal principal
    byte 2   bit 6 = bit que vale 128 da frequência de pulso (7 bits só contam até 127)
    byte 3   frequência de pulso (bpm), bits 0-6;  pulso = byte3 + 128 se bit 6 do byte2
    byte 4   SpO2 (%)
Valores inválidos (sem dedo, ainda calculando): pulso 255, SpO2 127. O sensor.py original
só lia o byte 1.
O aparelho não manda o instante das amostras: a frequência nominal é 100 Hz, e o
gravador guarda também a hora de chegada de cada bloco, para conferir depois a
frequência real e achar pacotes perdidos.

Diferenças para o original:
- o valor é entregue como chega (antes era dividido por 50 e chamado de "tensão", mas
  não é tensão: é a escala do aparelho);
- endereço configurável (o padrão é o do original);
- o erro de conexão aparece na tela, e as tentativas não acabam: segue tentando até
  o usuário desconectar.
"""

import asyncio

from bleak import BleakClient, BleakScanner

from .base import Canal, Sensor

INVALIDO_PULSO, INVALIDO_SPO2 = 255, 127

ENDERECO_PADRAO = "00:A0:50:AE:AE:B8"                       # o do sensor.py original
UUID_NOTIFICACAO = "49535343-1e4d-4bd9-ba61-23c647249616"


class BerryPPG(Sensor):
    nome = "Berry PPG"
    fs_nominal = 100.0
    canal = Canal("ppg", "unidade do sensor (0 a 100)", (0, 100))
    tem_relogio = False
    extras = [Canal("spo2", "%"), Canal("pulso", "bpm"),
              Canal("batimento", "1 = batimento detectado pelo aparelho"), Canal("sinal", "força 0 a 15")]

    def __init__(self, endereco=ENDERECO_PADRAO):
        super().__init__()
        self.endereco = endereco

    async def _rodar(self):
        tentativa = 0
        while self._rodando:
            tentativa += 1
            self._mudar_status(f"Procurando {self.endereco}… (tentativa {tentativa})", "orange", False)
            try:
                async with BleakClient(self.endereco, timeout=8.0) as cliente:
                    self._mudar_status("Conectado", "lime", True)
                    await cliente.start_notify(UUID_NOTIFICACAO, self._notificacao)
                    while self._rodando and cliente.is_connected:
                        await asyncio.sleep(0.2)
                    if cliente.is_connected:
                        await cliente.stop_notify(UUID_NOTIFICACAO)
                    if self._rodando:                 # caiu sozinho: avisa e tenta de novo
                        self._mudar_status("Conexão perdida, reconectando…", "orange", False)
            except Exception as e:
                self._mudar_status("Falha na conexão; tentando de novo em 2 s", "red", False, str(e) or repr(e))
                await asyncio.sleep(2.0)

    def _notificacao(self, _remetente, dados: bytearray):
        # equivale a: for i in range(0, len(dados), 5): decodificar dados[i:i+5]
        pacotes = [dados[i:i + 5] for i in range(0, len(dados) - 4, 5)]
        self._entregar(*decodificar(pacotes))


def decodificar(pacotes):
    """Pacotes de 5 bytes -> (valores da onda, {extra: [um valor por amostra]})."""
    ppg, ex = [], {"spo2": [], "pulso": [], "batimento": [], "sinal": []}
    for p in pacotes:
        ppg.append(p[1] & 0x7F)
        pulso = (p[3] & 0x7F) | ((p[2] & 0x40) << 1)              # bit 6 do byte 2 vale 128
        ex["pulso"].append(None if pulso in (INVALIDO_PULSO, 0) else pulso)
        ex["spo2"].append(None if p[4] in (INVALIDO_SPO2, 0) else p[4] & 0x7F)
        ex["batimento"].append(1 if p[0] & 0x40 else 0)
        ex["sinal"].append(p[0] & 0x0F)
    return ppg, None, ex


async def _procurar(segundos):
    encontrados = await BleakScanner.discover(timeout=segundos)
    return sorted(((d.name or "(sem nome)", d.address) for d in encontrados), key=lambda x: x[0])


def procurar(segundos=5.0):
    """Lista os aparelhos Bluetooth LE por perto: [(nome, endereço)]."""
    return asyncio.run(_procurar(segundos))
