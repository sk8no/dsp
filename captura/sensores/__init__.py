"""Sensores da captura: cada um entrega blocos de amostras numa fila (ver base.py)."""

from .base import Bloco, Canal, Sensor, Status
from .berry_ppg import BerryPPG, procurar
from .simulado import Simulado

# nome mostrado na tela -> classe do sensor (a Polar H10 entra aqui na etapa 3)
SENSORES = {
    "Berry PPG (Bluetooth)": BerryPPG,
    "Simulado (PPG, sem aparelho)": Simulado,
}

__all__ = ["Bloco", "Canal", "Sensor", "Status", "BerryPPG", "Simulado", "SENSORES", "procurar"]
