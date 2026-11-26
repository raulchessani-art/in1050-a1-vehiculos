import gradio as gr
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.utils.hub import cached_file

MODEL_ID = "Jordo23/vehicle-classifier"
CHECKPOINT_FILENAME = "vehicle_classifier.pth"
IMAGE_SIZE = 380
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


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


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint_path = cached_file(MODEL_ID, CHECKPOINT_FILENAME)
checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
class_mapping = checkpoint["class_mapping"]

model = EfficientNetB4(num_classes=checkpoint["num_classes"])
model.load_state_dict(checkpoint["model_state"], strict=True)
model.to(device).eval()


def clasificar(imagen):
    """Clasifica una fotografía vehicular y devuelve las 3 etiquetas más probables."""
    if imagen is None:
        return {}

    rgb = imagen.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), resample=2)
    tensor = (
        torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8)
        .reshape(IMAGE_SIZE, IMAGE_SIZE, 3)
        .permute(2, 0, 1)
        .float()
        / 255.0
    )
    tensor = ((tensor - IMAGENET_MEAN) / IMAGENET_STD).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)

    probs = torch.softmax(logits, dim=1)
    top3_probs, top3_indices = torch.topk(probs, 3)
    return {
        str(class_mapping[idx.item()]): round(prob.item(), 4)
        for prob, idx in zip(top3_probs[0], top3_indices[0])
    }


ESTADO_INICIAL = """
### Esperando fotografía...
Sube una imagen del vehículo en el panel izquierdo para ver las **3 coincidencias más probables** y los enlaces directos para cotizar refacciones.
"""

CUSTOM_CSS = """
.gradio-container {
    max-width: 1080px !important;
    margin: 0 auto !important;
}
.hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0369a1 100%);
    color: #ffffff;
    padding: 24px 28px;
    border-radius: 16px;
    margin-bottom: 12px;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
}
.hero-banner h1 {
    margin: 0 0 6px 0;
    font-size: 1.9rem;
    font-weight: 700;
    color: #ffffff;
}
.hero-banner p {
    margin: 0 0 14px 0;
    font-size: 1rem;
    color: #e2e8f0;
    line-height: 1.45;
}
.hero-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.hero-badge {
    background: rgba(255, 255, 255, 0.15);
    border: 1px solid rgba(255, 255, 255, 0.28);
    color: #f8fafc;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 500;
}
.footer-note {
    text-align: center;
    color: #64748b;
    font-size: 0.85rem;
    margin-top: 12px;
    padding-top: 8px;
    border-top: 1px solid #e2e8f0;
}
"""


def analizar_para_interfaz(imagen):
    """Ejecuta clasificar(imagen) y genera el resumen con enlaces de cotización."""
    if imagen is None:
        return {}, ESTADO_INICIAL

    resultados = clasificar(imagen)
    if not resultados:
        return {}, ESTADO_INICIAL

    top1_prob = next(iter(resultados.values()))
    if top1_prob >= 0.50:
        estado_confianza = "🟢 **Confianza alta:** El modelo distingue el vehículo con claridad."
    elif top1_prob >= 0.25:
        estado_confianza = (
            "🟡 **Confianza moderada:** Revisa las 3 opciones sugeridas antes de confirmar."
        )
    else:
        estado_confianza = (
            "🔴 **Confianza baja:** Intenta subir otra fotografía más iluminada, sin "
            "obstáculos y en ángulo tres cuartos frontal o trasero."
        )

    lineas = [
        "### Opciones detectadas y cotización rápida",
        estado_confianza,
        "",
    ]
    for indice, (etiqueta, prob) in enumerate(resultados.items(), start=1):
        slug = etiqueta.lower().replace(" ", "-")
        enlace = f"https://listado.mercadolibre.com.mx/refacciones-{slug}"
        lineas.append(
            f"{indice}. **{etiqueta}** ({prob * 100:.1f}%) — "
            f"[Buscar refacciones en Mercado Libre]({enlace})"
        )

    lineas.append("")
    lineas.append(
        "> *Nota: Confirma siempre la compatibilidad física o el número de parte antes de "
        "realizar la compra o instalación.*"
    )
    return resultados, "\n".join(lineas)


def limpiar():
    """Restablece la entrada de imagen, las predicciones y el resumen."""
    return None, {}, ESTADO_INICIAL


with gr.Blocks(
    title="CHESSCAR · Identificador de Vehículos y Refacciones",
    theme=gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="emerald",
        neutral_hue="slate",
    ),
    css=CUSTOM_CSS,
) as demo:
    gr.HTML(
        """
        <div class="hero-banner">
            <h1>CHESSCAR · Identificador de Vehículos</h1>
            <p>Sube una fotografía del automóvil para identificar al instante su marca, modelo y año, agilizar cotizaciones en talleres o deshuesaderos y buscar refacciones compatibles.</p>
            <div class="hero-badges">
                <span class="hero-badge">8,949 modelos cubiertos</span>
                <span class="hero-badge">Top 3 instantáneo</span>
                <span class="hero-badge">Sin guardar tus fotos</span>
            </div>
        </div>
        """
    )

    with gr.Row(equal_height=False):
        with gr.Column(scale=1):
            imagen_input = gr.Image(
                type="pil",
                label="1. Sube o toma una fotografía del vehículo",
                sources=["upload", "webcam", "clipboard"],
                height=340,
            )
            with gr.Row():
                btn_identificar = gr.Button(
                    "🔍 Identificar vehículo", variant="primary", scale=2
                )
                btn_limpiar = gr.Button("Limpiar", variant="secondary", scale=1)

            with gr.Accordion("💡 Consejos para una mejor foto", open=False):
                gr.Markdown(
                    "- Toma el vehículo en **ángulo tres cuartos** (mostrando frente y costado) o de perfil completo.\n"
                    "- Asegúrate de contar con **buena iluminación** y evitar sombras fuertes sobre faros o parrilla.\n"
                    "- Evita acercamientos extremos a una sola pieza o tomas muy tapadas por otros autos."
                )

        with gr.Column(scale=1):
            salida_top3 = gr.Label(
                num_top_classes=3,
                label="2. Top 3 vehículos más probables",
            )
            resumen_md = gr.Markdown(ESTADO_INICIAL)

    btn_identificar.click(
        fn=analizar_para_interfaz,
        inputs=imagen_input,
        outputs=[salida_top3, resumen_md],
    )
    imagen_input.upload(
        fn=analizar_para_interfaz,
        inputs=imagen_input,
        outputs=[salida_top3, resumen_md],
    )
    btn_limpiar.click(
        fn=limpiar,
        inputs=None,
        outputs=[imagen_input, salida_top3, resumen_md],
    )

    gr.HTML(
        """
        <div class="footer-note">
            Modelo abierto <strong>Jordo23/vehicle-classifier</strong> · Las imágenes se procesan en memoria y no se almacenan · Proyecto CHESSCAR (IN1050)
        </div>
        """
    )

if __name__ == "__main__":
    demo.launch()
