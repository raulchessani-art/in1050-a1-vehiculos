import inspect
from pathlib import Path

import gradio as gr
import spaces
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.utils.hub import cached_file

# Fotografías de ejemplo ubicadas junto a app.py
CARPETA_EJEMPLOS = Path(__file__).resolve().parent / "ejemplos"

MODEL_ID = "Jordo23/vehicle-classifier"
CHECKPOINT_FILENAME = "vehicle_classifier.pth"
IMAGE_SIZE = 380
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

# Umbral mínimo para emitir alerta de discrepancia y evitar falsos positivos en fotos oscuras/borrosas
UMBRAL_TOP1_CONFIANZA = 0.15
UMBRAL_TOP3_SUMA = 0.25

# Padrón vehicular simulado (datos ficticios para demostración académica sin datos personales reales)
PADRON_SIMULADO = {
    "GTO-482-A": {
        "marca": "Honda",
        "modelo": "Civic",
        "anio": "2018",
        "propietario": "Ana Torres (Demo)",
        "estatus": "Placa vigente · Sin reporte de robo",
    },
    "CDX-915-B": {
        "marca": "Toyota",
        "modelo": "Corolla",
        "anio": "2016",
        "propietario": "Carlos Mendoza (Demo)",
        "estatus": "Placa vigente · Sin reporte de robo",
    },
    "JAL-307-C": {
        "marca": "Ford",
        "modelo": "Mustang",
        "anio": "2015",
        "propietario": "Lucía Herrera (Demo)",
        "estatus": "Placa vigente · Sin reporte de robo",
    },
    "NLE-774-D": {
        "marca": "Volkswagen",
        "modelo": "Jetta",
        "anio": "2017",
        "propietario": "Roberto Díaz (Demo)",
        "estatus": "Placa vigente · Sin reporte de robo",
    },
    "QRO-120-E": {
        "marca": "Mazda",
        "modelo": "Mazda3",
        "anio": "2016",
        "propietario": "Sofía Ramírez (Demo)",
        "estatus": "Placa vigente · Sin reporte de robo",
    },
    "PUE-618-F": {
        "marca": "Nissan",
        "modelo": "Sentra",
        "anio": "2015",
        "propietario": "Miguel Ángel López (Demo)",
        "estatus": "Placa vigente · Sin reporte de robo",
    },
}

OPCIONES_PLACA = [
    f"{placa} ({datos['marca']} {datos['modelo']} {datos['anio']})"
    for placa, datos in PADRON_SIMULADO.items()
] + ["Otra placa / ingreso manual"]


class SqueezeExcite(nn.Module):
    """Bloque Squeeze-and-Excitation compatible con los pesos de EfficientNet-B4."""

    def __init__(self, in_chs: int, rd_chs: int) -> None:
        super().__init__()
        self.conv_reduce = nn.Conv2d(in_chs, rd_chs, 1)
        self.conv_expand = nn.Conv2d(rd_chs, in_chs, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.mean((2, 3), keepdim=True)
        scale = F.silu(self.conv_reduce(scale))
        return x * torch.sigmoid(self.conv_expand(scale))


class DepthwiseSeparableConv(nn.Module):
    """Bloque convolucional separable en profundidad para el primer stage."""

    def __init__(self, in_chs: int, out_chs: int, k: int, s: int, se_chs: int) -> None:
        super().__init__()
        self.has_skip = s == 1 and in_chs == out_chs
        self.conv_dw = nn.Conv2d(in_chs, in_chs, k, s, k // 2, groups=in_chs, bias=False)
        self.bn1 = nn.BatchNorm2d(in_chs)
        self.se = SqueezeExcite(in_chs, se_chs)
        self.conv_pw = nn.Conv2d(in_chs, out_chs, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_chs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.bn1(self.conv_dw(x)))
        out = self.se(out)
        out = self.bn2(self.conv_pw(out))
        return out + x if self.has_skip else out


class InvertedResidual(nn.Module):
    """Bloque MBConv residual invertido compatible con el checkpoint de timm."""

    def __init__(
        self, in_chs: int, mid_chs: int, out_chs: int, k: int, s: int, se_chs: int
    ) -> None:
        super().__init__()
        self.has_skip = s == 1 and in_chs == out_chs
        self.conv_pw = nn.Conv2d(in_chs, mid_chs, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_chs)
        self.conv_dw = nn.Conv2d(mid_chs, mid_chs, k, s, k // 2, groups=mid_chs, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_chs)
        self.se = SqueezeExcite(mid_chs, se_chs)
        self.conv_pwl = nn.Conv2d(mid_chs, out_chs, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_chs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.bn1(self.conv_pw(x)))
        out = F.silu(self.bn2(self.conv_dw(out)))
        out = self.se(out)
        out = self.bn3(self.conv_pwl(out))
        return out + x if self.has_skip else out


class EfficientNetB4(nn.Module):
    """Implementación en PyTorch puro de EfficientNet-B4 para Jordo23/vehicle-classifier."""

    def __init__(self, num_classes: int = 8949) -> None:
        super().__init__()
        self.conv_stem = nn.Conv2d(3, 48, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(48)
        specs = [
            (24, 2, 3, 1, 1),
            (32, 4, 3, 2, 6),
            (56, 4, 5, 2, 6),
            (112, 6, 3, 2, 6),
            (160, 6, 5, 1, 6),
            (272, 8, 5, 2, 6),
            (448, 2, 3, 1, 6),
        ]
        stages = []
        in_chs = 48
        for out_chs, reps, k, s, exp in specs:
            stage = []
            for i in range(reps):
                stride = s if i == 0 else 1
                se_chs = in_chs // 4
                if exp == 1:
                    stage.append(DepthwiseSeparableConv(in_chs, out_chs, k, stride, se_chs))
                else:
                    stage.append(
                        InvertedResidual(in_chs, in_chs * exp, out_chs, k, stride, se_chs)
                    )
                in_chs = out_chs
            stages.append(nn.Sequential(*stage))
        self.blocks = nn.Sequential(*stages)
        self.conv_head = nn.Conv2d(448, 1792, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(1792)
        self.classifier = nn.Linear(1792, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.bn1(self.conv_stem(x)))
        x = self.blocks(x)
        x = F.silu(self.bn2(self.conv_head(x)))
        x = x.mean((2, 3))
        return self.classifier(x)


checkpoint_path = cached_file(MODEL_ID, CHECKPOINT_FILENAME)
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
class_mapping = checkpoint["class_mapping"]

model = EfficientNetB4(num_classes=checkpoint["num_classes"])
model.load_state_dict(checkpoint["model_state"], strict=True)
model.eval()


@spaces.GPU
def clasificar(imagen):
    """Clasifica una fotografía vehicular y devuelve las 3 etiquetas más probables."""
    if imagen is None:
        return {}

    DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(DISPOSITIVO)

    rgb = imagen.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), resample=2)
    tensor = (
        torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8)
        .reshape(IMAGE_SIZE, IMAGE_SIZE, 3)
        .permute(2, 0, 1)
        .float()
        / 255.0
    )
    mean = IMAGENET_MEAN.to(DISPOSITIVO)
    std = IMAGENET_STD.to(DISPOSITIVO)
    tensor = ((tensor.to(DISPOSITIVO) - mean) / std).unsqueeze(0)

    with torch.no_grad():
        logits = model(tensor)

    probs = torch.softmax(logits, dim=1)
    top3_probs, top3_indices = torch.topk(probs, 3)
    return {
        str(class_mapping[idx.item()]): round(prob.item(), 4)
        for prob, idx in zip(top3_probs[0], top3_indices[0])
    }


def _normalizar_texto(texto: str) -> str:
    return " ".join(texto.lower().replace("-", " ").split())


def _extraer_anio(texto: str) -> int | None:
    """Extrae el año-modelo de 4 dígitos de una etiqueta vehicular si existe."""
    for token in _normalizar_texto(texto).split():
        if token.isdigit() and len(token) == 4:
            return int(token)
    return None


def _coincide_en_top3(
    modelo_registrado: str, etiquetas_top3: list[str], tolerancia_anios: int = 1
) -> str | None:
    """Verifica si marca, modelo y año (±1 año por similitud de generación) coinciden en Top 3."""
    tokens_norm = _normalizar_texto(modelo_registrado).split()
    tokens_texto = [t for t in tokens_norm if not (t.isdigit() and len(t) == 4)]
    if not tokens_texto:
        return None

    anio_reg = _extraer_anio(modelo_registrado)
    marca = tokens_texto[0]
    submodelo = tokens_texto[1:]

    for etiqueta in etiquetas_top3:
        et_norm = _normalizar_texto(etiqueta)
        if not (marca in et_norm and (not submodelo or any(tok in et_norm for tok in submodelo))):
            continue
        if anio_reg is not None:
            anio_et = _extraer_anio(etiqueta)
            if anio_et is not None and abs(anio_reg - anio_et) > tolerancia_anios:
                continue
        return etiqueta
    return None


ARCOS_LPR = {
    "Arco Norte · Blvd. Aeropuerto": "Unidad T-14 (Patrulla Norte)",
    "Arco Centro · Blvd. López Mateos": "Unidad T-07 (Patrulla Centro)",
    "Arco Sur · Salida Silao": "Unidad T-22 (Patrulla Sur)",
}
OPCIONES_ARCO = list(ARCOS_LPR.keys())
COLUMNAS_BITACORA = [
    "#",
    "Zona / Arco LPR",
    "Placa",
    "Modelo en Padrón",
    "Top-1 IA",
    "Confianza",
    "Dictamen",
]


def _escapar_html(texto: str) -> str:
    return texto.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _extraer_registro_padron(placa_opcion: str, modelo_manual: str) -> tuple[str, str, str, str]:
    """Devuelve (placa_codigo, vehiculo_registrado, propietario, estatus)."""
    placa_codigo = (placa_opcion or "").split(" ")[0]
    if placa_codigo in PADRON_SIMULADO:
        reg = PADRON_SIMULADO[placa_codigo]
        return (
            placa_codigo,
            f"{reg['marca']} {reg['modelo']} {reg['anio']}",
            reg["propietario"],
            reg["estatus"],
        )
    modelo_limpio = (modelo_manual or "").strip() or "Sin especificar"
    return "MANUAL", modelo_limpio, "Consulta manual (Demo)", "Captura manual"


def renderizar_ficha_padron(placa_opcion: str, modelo_manual: str = "") -> str:
    """Construye la tarjeta visual HTML estilo matrícula + ficha del padrón simulado."""
    placa_codigo, vehiculo, propietario, estatus = _extraer_registro_padron(
        placa_opcion, modelo_manual
    )
    es_manual = placa_codigo == "MANUAL"
    badge_estatus = (
        '<span class="status-pill pill-neutral">Modo manual</span>'
        if es_manual
        else f'<span class="status-pill pill-ok">{_escapar_html(estatus)}</span>'
    )
    return f"""
    <div class="lpr-card">
        <div class="lpr-card-top">
            <div class="plate-badge">
                <span class="plate-country">MEX</span>
                <span class="plate-code">{_escapar_html(placa_codigo)}</span>
            </div>
            {badge_estatus}
        </div>
        <div class="lpr-grid">
            <div><span class="lpr-label">Modelo en padrón</span><strong>{_escapar_html(vehiculo)}</strong></div>
            <div><span class="lpr-label">Propietario (demo)</span><strong>{_escapar_html(propietario)}</strong></div>
        </div>
    </div>
    """


def al_cambiar_placa(placa_opcion: str, modelo_manual: str):
    """Actualiza la tarjeta LPR y muestra el campo manual solo cuando corresponde."""
    es_manual = not (placa_opcion or "").split(" ")[0] in PADRON_SIMULADO
    return gr.update(visible=es_manual), renderizar_ficha_padron(placa_opcion, modelo_manual)


ESTADO_INICIAL = """
<div class="verdict-card verdict-wait">
    <div class="verdict-header">
        <span class="verdict-badge badge-wait">EN ESPERA</span>
        <strong>Listo para verificación vehicular</strong>
    </div>
    <p>Sube o toma una fotografía del automóvil en el panel izquierdo y selecciona la placa detectada por el arco LPR para corroborar en segundos si el vehículo físico corresponde al padrón.</p>
</div>
"""


def verificar_placa_y_vehiculo(
    imagen,
    placa_opcion: str,
    modelo_manual: str = "",
    arco_lpr: str = OPCIONES_ARCO[0],
    umbral_pct: float = 15.0,
    historial: list | None = None,
):
    """Clasifica el vehículo (Top 3), lo corrobora contra la placa y actualiza la bitácora."""
    historial_actual = list(historial) if historial else []
    ficha_html = renderizar_ficha_padron(placa_opcion, modelo_manual)

    if imagen is None:
        return {}, ficha_html, ESTADO_INICIAL, historial_actual, historial_actual

    resultados = clasificar(imagen)
    if not resultados:
        return {}, ficha_html, ESTADO_INICIAL, historial_actual, historial_actual

    placa_codigo, vehiculo_registrado, _, _ = _extraer_registro_padron(
        placa_opcion, modelo_manual
    )
    if placa_codigo == "MANUAL" and vehiculo_registrado == "Sin especificar":
        aviso_html = """
        <div class="verdict-card verdict-warn">
            <div class="verdict-header">
                <span class="verdict-badge badge-warn">FALTA MODELO</span>
                <strong>Top 3 detectado sin referencia de placa</strong>
            </div>
            <p>Selecciona una placa del padrón simulado o escribe la marca y modelo declarados en el campo manual para ejecutar la corroboración anti-fraude.</p>
        </div>
        """
        return resultados, ficha_html, aviso_html, historial_actual, historial_actual

    etiquetas_top3 = list(resultados.keys())
    prob_top1 = next(iter(resultados.values()))
    suma_top3 = sum(resultados.values())
    umbral_top1 = float(umbral_pct) / 100.0
    umbral_suma = max(umbral_top1 + 0.10, UMBRAL_TOP3_SUMA)
    coincidencia = _coincide_en_top3(vehiculo_registrado, etiquetas_top3)

    zona_lpr = arco_lpr if arco_lpr in ARCOS_LPR else OPCIONES_ARCO[0]
    unidad_transito = ARCOS_LPR[zona_lpr]

    if prob_top1 < umbral_top1 and suma_top3 < umbral_suma:
        etiqueta_bitacora = "🟡 Revisión manual"
        dictamen_html = f"""
        <div class="verdict-card verdict-warn">
            <div class="verdict-header">
                <span class="verdict-badge badge-warn">REVISIÓN MANUAL</span>
                <strong>Fotografía no concluyente (baja confianza)</strong>
            </div>
            <p>La confianza del modelo (<strong>Top-1: {prob_top1 * 100:.1f}%</strong>) está por debajo del umbral configurado (<strong>{umbral_pct:.0f}%</strong>), posiblemente por poca luz, oclusión o ángulo extremo.</p>
            <div class="verdict-action"><strong>Protocolo:</strong> No se envía alerta automática para evitar falsos positivos; capturar otra toma o validar manualmente.</div>
        </div>
        """
    elif coincidencia is not None:
        etiqueta_bitacora = "🟢 Sin anomalía"
        dictamen_html = f"""
        <div class="verdict-card verdict-ok">
            <div class="verdict-header">
                <span class="verdict-badge badge-ok">SIN ANOMALÍA</span>
                <strong>Coincidencia visual con el padrón</strong>
            </div>
            <p>La identificación visual (<strong>{_escapar_html(coincidencia)}</strong>) coincide con el modelo registrado para la placa <strong>{_escapar_html(placa_codigo)}</strong> (<strong>{_escapar_html(vehiculo_registrado)}</strong>).</p>
            <div class="verdict-action"><strong>Estado en {_escapar_html(zona_lpr)}:</strong> Sin discrepancia visual detectada; no acredita la identidad del vehículo.</div>
        </div>
        """
    else:
        etiqueta_bitacora = "🚨 Alerta a tránsito"
        dictamen_html = f"""
        <div class="verdict-card verdict-alert">
            <div class="verdict-header">
                <span class="verdict-badge badge-alert">ALERTA SIMULADA A TRÁNSITO</span>
                <strong>Discrepancia detectada · Posible placa sobrepuesta</strong>
            </div>
            <p>El vehículo observado por la IA (<strong>{_escapar_html(etiquetas_top3[0])}</strong>) <strong>no coincide</strong> con el modelo registrado en la placa <strong>{_escapar_html(placa_codigo)}</strong> (<strong>{_escapar_html(vehiculo_registrado)}</strong>).</p>
            <div class="verdict-action"><strong>Señal preventiva simulada:</strong> Notificación simulada desde <strong>{_escapar_html(zona_lpr)}</strong> hacia <strong>{_escapar_html(unidad_transito)}</strong> para inspección física del <strong>NIV/VIN</strong> y tarjeta de circulación.</div>
        </div>
        """

    nuevo_registro = [
        len(historial_actual) + 1,
        zona_lpr,
        placa_codigo,
        vehiculo_registrado,
        etiquetas_top3[0],
        f"{prob_top1 * 100:.1f}%",
        etiqueta_bitacora,
    ]
    historial_nuevo = [nuevo_registro] + historial_actual
    return resultados, ficha_html, dictamen_html, historial_nuevo, historial_nuevo


def limpiar(placa_opcion: str, modelo_manual: str):
    """Restablece la imagen, las predicciones y el dictamen manteniendo la ficha LPR."""
    return None, {}, renderizar_ficha_padron(placa_opcion, modelo_manual), ESTADO_INICIAL


def limpiar_bitacora():
    """Vacía la bitácora de verificaciones de la sesión."""
    return [], []


CUSTOM_CSS = """
.gradio-container {
    max-width: 1140px !important;
    margin: 0 auto !important;
}
.hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0369a1 100%);
    color: #ffffff;
    padding: 22px 26px;
    border-radius: 16px;
    margin-bottom: 12px;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
}
.hero-banner h1 {
    margin: 0 0 6px 0;
    font-size: 1.85rem;
    font-weight: 700;
    color: #ffffff;
}
.hero-banner p {
    margin: 0 0 14px 0;
    font-size: 0.98rem;
    color: #e2e8f0;
    line-height: 1.45;
}
.hero-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.hero-badge {
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.28);
    color: #f8fafc;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.83rem;
    font-weight: 500;
}
.lpr-card {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 10px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
}
.lpr-card-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 10px;
    flex-wrap: wrap;
}
.plate-badge {
    display: inline-flex;
    align-items: center;
    border: 2px solid #1e293b;
    border-radius: 8px;
    overflow: hidden;
    background: #f8fafc;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
.plate-country {
    background: #1e3a8a;
    color: #ffffff;
    padding: 4px 7px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.05em;
}
.plate-code {
    padding: 4px 11px;
    font-size: 0.95rem;
    font-weight: 700;
    color: #0f172a;
    letter-spacing: 0.06em;
}
.status-pill {
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
}
.pill-ok { background: #dbeafe; color: #1e40af; }
.pill-neutral { background: #e2e8f0; color: #334155; }
.lpr-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    font-size: 0.9rem;
    color: #0f172a;
}
.lpr-label {
    display: block;
    font-size: 0.75rem;
    color: #64748b;
    margin-bottom: 2px;
}
.verdict-card {
    border-radius: 12px;
    padding: 16px 18px;
    border-left: 6px solid #64748b;
    background: #f8fafc;
    color: #0f172a;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.06);
}
.verdict-card p { margin: 8px 0; font-size: 0.94rem; line-height: 1.45; }
.verdict-header {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
    font-size: 1.02rem;
}
.verdict-badge {
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    color: #ffffff;
}
.verdict-action {
    margin-top: 8px;
    padding-top: 8px;
    border-top: 1px dashed rgba(15, 23, 42, 0.16);
    font-size: 0.9rem;
}
.verdict-wait { border-left-color: #64748b; background: #f8fafc; }
.badge-wait { background: #64748b; }
.verdict-ok { border-left-color: #10b981; background: #ecfdf5; }
.badge-ok { background: #059669; }
.verdict-warn { border-left-color: #d97706; background: #fffbeb; }
.badge-warn { background: #d97706; }
.verdict-alert { border-left-color: #dc2626; background: #fef2f2; }
.badge-alert { background: #dc2626; }
.footer-note {
    text-align: center;
    color: #64748b;
    font-size: 0.85rem;
    margin-top: 14px;
    padding-top: 10px;
    border-top: 1px solid #e2e8f0;
}
"""


THEME = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="slate",
    neutral_hue="slate",
)
_LAUNCH_PARAMS = inspect.signature(gr.Blocks.launch).parameters
_BLOCKS_KWARGS = {"title": "CHESSCAR · Verificación Vehicular Anti-Fraude"}
_LAUNCH_KWARGS = {}
if "theme" in _LAUNCH_PARAMS:
    _LAUNCH_KWARGS["theme"] = THEME
    _LAUNCH_KWARGS["css"] = CUSTOM_CSS
else:
    _BLOCKS_KWARGS["theme"] = THEME
    _BLOCKS_KWARGS["css"] = CUSTOM_CSS

with gr.Blocks(**_BLOCKS_KWARGS) as demo:
    estado_bitacora = gr.State([])

    gr.HTML(
        """
        <div class="hero-banner">
            <h1>CHESSCAR · Verificación Vehicular Anti-Fraude</h1>
            <p>Herramienta de apoyo para <strong>operadores de centros de monitoreo vial (C4/C5) y agentes de tránsito</strong>. A partir de una fotografía, identifica marca, modelo y año (Top 3) mediante visión computacional y los contrasta contra el padrón de la placa detectada por el arco LPR; si existe discrepancia, emite una alerta preventiva para inspección física ante posible placa sobrepuesta.</p>
            <div class="hero-badges">
                <span class="hero-badge">Top 3 IA</span>
                <span class="hero-badge">Cruce Placa vs. Vehículo</span>
                <span class="hero-badge">Alerta Preventiva a Tránsito</span>
                <span class="hero-badge">Padrón Simulado (Demo)</span>
            </div>
        </div>
        """
    )

    with gr.Row(equal_height=False):
        with gr.Column(scale=1):
            imagen_input = gr.Image(
                type="pil",
                label="1. Fotografía del vehículo (Arco LPR / Cámara)",
                sources=["upload", "webcam", "clipboard"],
                height=300,
            )

            placa_input = gr.Dropdown(
                choices=OPCIONES_PLACA,
                value=OPCIONES_PLACA[0],
                label="2. Placa detectada por lector LPR (Padrón simulado)",
            )
            modelo_manual_input = gr.Textbox(
                label="Modelo registrado manualmente",
                placeholder="Ej. Honda Civic 2018",
                visible=False,
            )

            with gr.Row():
                btn_verificar = gr.Button(
                    "🔍 Verificar vehículo y placa", variant="primary", scale=2
                )
                btn_limpiar = gr.Button("Limpiar vista", variant="secondary", scale=1)

            with gr.Accordion("⚙️ Configuración de monitoreo y sensibilidad", open=False):
                arco_input = gr.Dropdown(
                    choices=OPCIONES_ARCO,
                    value=OPCIONES_ARCO[0],
                    label="Punto de monitoreo (Arco LPR)",
                )
                umbral_slider = gr.Slider(
                    minimum=5,
                    maximum=60,
                    value=15,
                    step=5,
                    label="Umbral mínimo de confianza Top-1 para emitir alertas (%)",
                )

            with gr.Accordion("💡 Guía rápida de demostración", open=False):
                gr.Markdown(
                    "- **Caso normal (🟢):** Sube la foto de un coche y elige la placa que coincide con su marca/modelo.\n"
                    "- **Caso fraude / placa sobrepuesta (🚨):** Sube un vehículo distinto al indicado en la ficha de la placa para ver cómo se dispara la señal preventiva hacia tránsito.\n"
                    "- **Caso baja confianza (🟡):** Si la foto es oscura o borrosa, el sistema evita falsas alertas y solicita revisión manual."
                )

        with gr.Column(scale=1):
            ficha_padron_html = gr.HTML(
                renderizar_ficha_padron(OPCIONES_PLACA[0], ""),
                label="Registro LPR asociado a la placa",
            )
            salida_top3 = gr.Label(
                num_top_classes=3,
                label="3. Top 3 vehículos detectados por IA",
            )
            dictamen_html = gr.HTML(ESTADO_INICIAL)

    with gr.Accordion("📋 Bitácora de verificaciones de la sesión", open=True):
        tabla_bitacora = gr.Dataframe(
            headers=COLUMNAS_BITACORA,
            value=[],
            interactive=False,
            wrap=True,
        )
        btn_limpiar_bitacora = gr.Button("Limpiar bitácora", variant="secondary", size="sm")

    placa_input.change(
        fn=al_cambiar_placa,
        inputs=[placa_input, modelo_manual_input],
        outputs=[modelo_manual_input, ficha_padron_html],
    )
    modelo_manual_input.change(
        fn=renderizar_ficha_padron,
        inputs=[placa_input, modelo_manual_input],
        outputs=ficha_padron_html,
    )

    inputs_verificacion = [
        imagen_input,
        placa_input,
        modelo_manual_input,
        arco_input,
        umbral_slider,
        estado_bitacora,
    ]
    outputs_verificacion = [
        salida_top3,
        ficha_padron_html,
        dictamen_html,
        estado_bitacora,
        tabla_bitacora,
    ]

    btn_verificar.click(
        fn=verificar_placa_y_vehiculo,
        inputs=inputs_verificacion,
        outputs=outputs_verificacion,
    )
    imagen_input.upload(
        fn=verificar_placa_y_vehiculo,
        inputs=inputs_verificacion,
        outputs=outputs_verificacion,
    )
    btn_limpiar.click(
        fn=limpiar,
        inputs=[placa_input, modelo_manual_input],
        outputs=[imagen_input, salida_top3, ficha_padron_html, dictamen_html],
    )
    btn_limpiar_bitacora.click(
        fn=limpiar_bitacora,
        inputs=None,
        outputs=[estado_bitacora, tabla_bitacora],
    )

    ejemplos_verificacion = [
        [str(CARPETA_EJEMPLOS / nombre), placa]
        for nombre, placa in [
            ("ejemplo4.png", OPCIONES_PLACA[1]),
            ("ejemplo5.png", OPCIONES_PLACA[0]),
            ("ejemplo6.png", OPCIONES_PLACA[2]),
            ("ejemplo1.png", OPCIONES_PLACA[3]),
        ]
        if (CARPETA_EJEMPLOS / nombre).is_file()
    ]
    if ejemplos_verificacion:
        gr.Examples(
            examples=ejemplos_verificacion,
            inputs=[imagen_input, placa_input],
            outputs=outputs_verificacion,
            fn=verificar_placa_y_vehiculo,
            run_on_click=True,
            cache_examples=False,
            label="Ejemplos rápidos (haz clic para clasificar y verificar en un paso)",
        )

    gr.Markdown(
        "### Mitigación ética y uso responsable de la IA\n\n"
        "- El padrón vehicular es simulado y no contiene datos personales reales.\n"
        "- El modelo puede presentar errores y sesgos.\n"
        "- Las predicciones de baja confianza requieren revisión humana.\n"
        "- Una discrepancia no constituye evidencia definitiva de fraude.\n"
        "- Las alertas son simuladas y no generan sanciones reales.\n"
        "- Toda decisión requiere una verificación humana independiente."
    )

    gr.HTML(
        """
        <div class="footer-note">
            Modelo abierto <strong>Jordo23/vehicle-classifier</strong> · Padrón vehicular simulado (sin datos personales reales) · Señal preventiva sujeta a inspección física (NIV/VIN) · CHESSCAR (IN1050)
        </div>
        """
    )

if __name__ == "__main__":
    demo.launch(**_LAUNCH_KWARGS)
