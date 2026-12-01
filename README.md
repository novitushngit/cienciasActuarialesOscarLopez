# 🛡️ Cotizador Actuarial de Riesgo Médico (K-Means + SVM)

Aplicación web interactiva desarrollada en **Streamlit** para la evaluación de riesgo de asegurados y cálculo de primas actuariales.

## Metodología
1. **Segmentación No Supervisada (`K-Means`):** Agrupación de la cartera histórica en tres niveles de riesgo (**Bajo**, **Medio**, **Alto**) según severidad (`charges`), edad, IMC y hábito de fumar (`Silhouette Score: 0.3419`).
2. **Clasificación Supervisada (`SVM`):** Predicción del perfil de riesgo de nuevos prospectos sin conocer su gasto futuro (`Accuracy: 95.90%`).
3. **Tarificación Actuarial:** Cálculo de **Prima Pura** mediante esperanza matemática ponderada por probabilidades y **Prima Comercial** con recargos administrativos y margen de utilidad configurables.