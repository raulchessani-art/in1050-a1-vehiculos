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
    demo.launch()

