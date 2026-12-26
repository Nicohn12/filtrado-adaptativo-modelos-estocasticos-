# Procesamiento Estadístico de Señales — Trabajo Práctico Integrador

**Filtrado Adaptativo, Límites Teóricos de Información y Modelado Estocástico**

- **Autor:** Nicolás Henault (`nehanult@fi.uba.ar` · Padrón: 112104)
- **Institución:** Facultad de Ingeniería, Universidad de Buenos Aires (FIUBA) — Ingeniería Electrónica
- **Fecha:** Junio 2026
- **Informe completo:** [informe/Procesamiento_estadistico_de_senales.pdf](informe/Procesamiento_estadistico_de_senales.pdf)

---

## Resumen

Este repositorio reúne los scripts en Python, las figuras vectoriales y el informe final del Trabajo Práctico Integrador de *Procesamiento Estadístico de Señales*. El trabajo analiza la transmisión de información y la dinámica de sistemas estocásticos integrando tres perspectivas: **procesamiento digital de señales**, **teoría de la información** y **física estadística**.

Los cuatro ejes desarrollados son:

1. Recuperación de una señal telegráfica aleatoria mediante filtros adaptativos (**LMS**, **RLS** y esquemas híbridos **RLS-LMS**) sobre canales con y sin memoria.
2. Validación empírica de la **Desigualdad de Fano** y el **Error Óptimo de Bayes** en problemas de clasificación binaria y multiclase.
3. Modelado y simulación discreta del **proceso de Ornstein-Uhlenbeck** como ruido coloreado con reversión a la media frente al Movimiento Browniano.
4. Simulación MCMC (**algoritmo de Metrópolis**) del **modelo de Ising bidimensional** para identificar la transición de fase y la temperatura crítica de Onsager.

---

## Detalle de secciones y scripts

### 1. Filtros de Wiener Adaptativos (LMS, RLS e Híbrido)
- **Script:** [`src/01_filtros_adaptativos_lms_rls.py`](src/01_filtros_adaptativos_lms_rls.py)
- **Señal de prueba:** Señal telegráfica aleatoria regida por un proceso de Poisson (tasa λ = 3.0, duración T = 100 s, paso dt = 1 ms), cuya función de autocorrelación teórica es $R_X(\tau) = e^{-2\lambda|\tau|}$, confirmando presencia de memoria temporal.
- **Canales simulados:**
  - **Canal Binario Simétrico (BSC):** estacionario y sin memoria (errores independientes).
  - **Urna de Pólya Estacionario:** canal con memoria simétrica que agrupa errores en ráfagas.
  - **Urna de Pólya No Estacionario:** canal con refuerzo asimétrico que introduce deriva temporal en las estadísticas de error.
- **Filtros implementados:** Filtros FIR adaptativos de orden M = 5:
  - **LMS** con paso μ = 0.05.
  - **RLS** con factor de olvido $\lambda_{\text{RLS}} = 0.95$ e inicialización $P(0) = 2I$.
  - **Variantes híbridas RLS–LMS** (switch fijo, híbrido inverso LMS → RLS y switch dinámico por MSE en ventana).

#### Resultados — MSE en régimen permanente (Tabla 1 del informe)

| Canal de Comunicación | MSE (LMS) | MSE (RLS) |
| :--- | :---: | :---: |
| BSC (Estacionario Sin Memoria) | 0.0801 | 0.4294 |
| Pólya Estacionario (Con Memoria) | 0.0656 | 0.3416 |
| Pólya No Estacionario (Con Deriva) | 0.1319 | 0.718 |

**Hallazgos principales:** Frente a las discontinuidades abruptas de la señal telegráfica y la deriva estadística del canal no estacionario, el algoritmo **RLS** sufre inercia temporal y sobreimpulsos severos debido a la actualización recursiva de la matriz $P(n)$, resultando en un MSE entre 4 y 5 veces mayor que el del **LMS**. El LMS mantiene mayor estabilidad asintótica y menor costo computacional.

**Figuras incluidas en `figures/` (Figuras 1–4 del informe):**
- [`figures/grafico_comparativa_canales.pdf`](figures/grafico_comparativa_canales.pdf) — Señales transmitidas por cada canal.
- [`figures/grafico_zoom_Canal_BSC.pdf`](figures/grafico_zoom_Canal_BSC.pdf) — Seguimiento en régimen permanente (últimos 5 s) en canal BSC.
- [`figures/grafico_zoom_Canal_Polya_Estacionario.pdf`](figures/grafico_zoom_Canal_Polya_Estacionario.pdf) — Seguimiento en régimen permanente en canal Pólya estacionario.
- [`figures/grafico_zoom_Canal_Polya_No_Estacionario.pdf`](figures/grafico_zoom_Canal_Polya_No_Estacionario.pdf) — Seguimiento en régimen permanente en canal Pólya no estacionario.

> Nota: al ejecutar `src/01_filtros_adaptativos_lms_rls.py`, además de las 4 figuras anteriores, el script genera las vistas completas de cada canal (`grafico_completo_*.pdf`) y las curvas de aprendizaje MSE (`grafico_Curvas_MSE.pdf`).

---

### 2. Cota de Fano y Error de Bayes
- **Scripts:**
  - [`src/02_cota_fano_binaria.py`](src/02_cota_fano_binaria.py) — Caso dicotómico (|X| = 2)
  - [`src/03_cota_fano_multiclase.py`](src/03_cota_fano_multiclase.py) — Caso multiclase (|X| = 3)
- **Experimento:** A partir de matrices de probabilidad conjunta $P(X, Y)$ se calcula la entropía condicional $H(X \mid Y)$, se resuelve numéricamente la Desigualdad de Fano para obtener la cota inferior $P_{\text{Fano}}$, y se generan **20.000 muestras sintéticas** para evaluar cuatro clasificadores (*Regresión Logística*, *Naive Bayes*, *Árbol de Decisión* y *Red Neuronal MLP*), verificando la jerarquía:

$$P_{\text{Fano}} \le P_{\text{Bayes}} \le P_{\text{empírico}}$$

#### Resultados reportados en el informe

| Modelo / Límite Teórico | Caso Binario (\|X\| = 2) | Caso Multiclase (\|X\| = 3) |
| :--- | :---: | :---: |
| Regresión Logística | 50.36% | 42.10% |
| Naive Bayes | 50.36% | 27.50% |
| Árbol de Decisión | 15.34% | 27.42% |
| MLP (Red Neuronal) | 15.34% | 27.38% |
| **Error Óptimo de Bayes** | **15.00%** | **27.38%** |
| **Cota Teórica de Fano** | **15.00%** | **23.58%** |

- En el **caso binario** (|X| = 2), $H(X \mid Y) \approx 0.6098$ bits y la simetría de la entropía binaria hace coincidir exactamente la cota de Fano con el Error de Bayes (15.00%). Los modelos no lineales alcanzan 15.34%, mientras que los modelos lineales quedan en 50.36%.
- En el **caso multiclase** (|X| = 3), el MLP converge al Error Óptimo de Bayes (27.38%), evidenciando la naturaleza holgada de la cota de Fano (23.58%) frente a la verdadera frontera estocástica de Bayes.

---

### 3. Proceso de Ornstein-Uhlenbeck (OU)
- **Script:** [`src/04_proceso_ornstein_uhlenbeck.py`](src/04_proceso_ornstein_uhlenbeck.py)
- **Enfoque:** Se analiza el proceso de Ornstein-Uhlenbeck como ruido coloreado (análogo estocástico de un filtro RC pasa-bajos de primer orden) y se deduce su modelo discreto equivalente mediante un **proceso de Nacimiento y Muerte**.
- **Simulación:** Con semilla fija (`seed = 43`), T = 100 s, 20.000 pasos y σ = 1.0, se contrastan dos trayectorias:
  - **OU estacionario** (θ = 0.5, μ = 0): la fuerza de restitución confina la señal alrededor de la media y acota su varianza.
  - **Movimiento Browniano** (θ = 0, μ = 0): al anularse la disipación, la varianza crece linealmente con el tiempo y la trayectoria diverge.
- **Aplicaciones discutidas en el informe:** finanzas cuantitativas (arbitraje estadístico y modelo de tasas de interés de Vasicek), electrónica (ruido térmico de Johnson-Nyquist filtrado por el hardware) y robótica / IA (exploración suave en Aprendizaje por Refuerzo continuo).

---

### 4. Modelo de Ising 2D y Algoritmo de Metrópolis
- **Script:** [`src/05_modelo_ising_metropolis.py`](src/05_modelo_ising_metropolis.py)
- **Configuración:** Red cuadrada de 16 × 16 espines con condiciones periódicas de contorno (topología toroidal), acoplamiento ferromagnético J = 1.0, 1.000 pasos de Monte Carlo de termalización y 1.000 pasos de medición por temperatura en un barrido lineal de 35 puntos en T ∈ [1.5, 3.2].
- **Magnitudes medidas:**
  - Magnetización media absoluta: $\langle |M| \rangle$.
  - Susceptibilidad magnética: $\chi = \operatorname{Var}(|M|) / T$.
- **Resultados:** El barrido térmico identifica un pico de susceptibilidad de χ = 0.0268 en **$T_c = 2.350$**, consistente con la solución exacta de Onsager ($T_c = 2 / \ln(1 + \sqrt{2}) \approx 2.269$), con un error relativo aproximado de 3.5% atribuible a efectos de tamaño finito de la grilla 16 × 16.

---

## Estructura del repositorio

```text
procesamiento-estadistico-de-senales/
├── informe/
│   └── Procesamiento_estadistico_de_senales.pdf
├── src/
│   ├── 01_filtros_adaptativos_lms_rls.py
│   ├── 02_cota_fano_binaria.py
│   ├── 03_cota_fano_multiclase.py
│   ├── 04_proceso_ornstein_uhlenbeck.py
│   └── 05_modelo_ising_metropolis.py
├── figures/
│   ├── grafico_comparativa_canales.pdf
│   ├── grafico_zoom_Canal_BSC.pdf
│   ├── grafico_zoom_Canal_Polya_Estacionario.pdf
│   └── grafico_zoom_Canal_Polya_No_Estacionario.pdf
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Instalación y ejecución

1. Instalar las dependencias:

```bash
pip install -r requirements.txt
```

2. Ejecutar cualquiera de las simulaciones:

```bash
python src/01_filtros_adaptativos_lms_rls.py
python src/02_cota_fano_binaria.py
python src/03_cota_fano_multiclase.py
python src/04_proceso_ornstein_uhlenbeck.py
python src/05_modelo_ising_metropolis.py
```
