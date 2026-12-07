# sundai-ravs — ChancayPort-RoboGym (`ChancaySTS-v1`)

**Demo en vivo (Firebase Hosting):** https://sundai-ravs.web.app

Entorno 3D de **Physical AI y Reinforcement Learning** en **MuJoCo + Gymnasium** desarrollado para el **Physical AI RoboGYM Hack (NTT DATA)**. Replica la descarga automatizada de contenedores en el **Megapuerto de Chancay (Perú)** mediante una grúa pórtico **ZPMC Ship-to-Shore (STS)** operando hacia un camión eléctrico autónomo (**DCV/AGV**) bajo **4 regímenes de viento costero del Pacífico** y **5 tipos reales de contenido en el contenedor**.

---

## Problema de Physical AI y Arquitectura

El control de una grúa pórtico portuaria real constituye un sistema subactuado y no lineal:

1. **Péndulo esférico 2-DOF con longitud de cable variable**: Acoplamientos inerciales y fuerzas de Coriolis reales al variar el izaje `L(t)` durante el traslado.
2. **4 Regímenes de Viento Costero con Flujo 3D Visible**: Viento **Continuo**, **Turbulento** (Ornstein-Uhlenbeck + ráfagas), **Variable** (dirección rotativa e intensidad oscilante) y **Calma**, visualizados mediante líneas de flujo de aire 3D en MuJoCo y en Three.js.
3. **5 Perfiles Físicos de Contenido de Carga**:
   - **Estándar (18–24 t):** carga general sólida.
   - **Líquido / ISO-Tank (20–26 t):** oscilador acoplado 2D de oleaje interno (*slosh*) que genera empuje lateral si se acelera bruscamente.
   - **Vidrio / Frágil (12–17 t):** monitoreo de aceleración 3D (`< 1.6 m/s²`), aterrizaje suave e **Integridad de Carga (%)**.
   - **Espumoso / Ligero (7–10.5 t):** baja densidad, alta sensibilidad a ráfagas y límite moderado de aceleración.
   - **Vacío / Tare (4.2–5.5 t):** ~4× mayor deriva lateral bajo viento costero.
4. **Residual Physical AI RL (`ResidualPLCWrapper` + PPO)**: Capa neuronal PPO (26 sensores reales ZPMC, MLP `[256, 256]`) operando en modo residual sobre el PLC base de la grúa (`u = clip(u_PLC + pi_PPO(s), -1, 1)`), manteniendo el determinismo industrial y multiplicando la eficacia real de descarga.

---

## Resultados Experimentales Verificados (MuJoCo PPO — 320,000 pasos)

### Comparativa Global (25 episodios ciegos multi-carga y multi-viento)

| Controlador | Eficacia Real (Twist-Lock) | Integridad de Carga | Colisiones | Pico de Balanceo | Retorno Medio | Tiempo de Ciclo |
|---|---:|---:|---:|---:|---:|---:|
| Aleatorio (Sin entrenar) | 0.0% | 0.0% | 100.0% | 6.59° | -299.3 | 6.6 s |
| PID Clásico (PLC base) | 6.7% | 63.8% | 0.0% | 41.99° | -924.4 | 28.6 s |
| **Residual Physical AI PPO** | **88.0%** *(pico 98%)* | **96.1%** | **0.0%** | **11.84°** *(-72%)* | **+359.0** | **19.4 s** |

### Matriz de Desempeño por Tipo de Carga y Régimen de Viento (8 episodios c/u)

| Escenario | Eficacia Descarga | Integridad de Carga | Colisiones | Balanceo Máximo | Ciclo Promedio |
|---|---:|---:|---:|---:|---:|
| Estándar + Viento Continuo | **100.0%** | **99.5%** | 0.0% | 12.44° | 13.1 s |
| Vidrio Frágil + Viento Continuo | **100.0%** | **91.7%** | 0.0% | 10.51° | 17.4 s |
| Líquido ISO-Tank + Viento Variable | **100.0%** | **94.2%** | 0.0% | 11.41° | 17.9 s |
| Espumoso Ligero + Turbulento | **75.0%** | **94.9%** | 0.0% | 14.40° | 22.9 s |
| Vacío (4.8 t) + Ráfagas Fuertes | **100.0%** | **99.8%** | 0.0% | 13.87° | 17.4 s |

---

## Instalación para el Equipo con `uv`

Este repositorio incluye `pyproject.toml`, `.python-version` y `uv.lock` para reproducir el entorno en cualquier laptop (Windows, macOS o Linux):

```bash
git clone https://github.com/Ravs2013/sundai-ravs.git
cd sundai-ravs
uv sync
```

Verificación y ejecución:
```bash
uv run python scripts/static_audit.py
uv run python -m chancay_robogym.train --timesteps 320000 --out outputs
uv run python -m chancay_robogym.render_videos --out outputs
```

Presentación interactiva:
- **Online:** https://sundai-ravs.web.app
- **Local:** abrir `demo_chancay_3d.html` directamente en Chrome o Edge.

---

## Estructura del Proyecto

```text
sundai-ravs/
├── chancay_robogym/
│   ├── __init__.py                 # Registro Gymnasium "ChancaySTS-v1"
│   ├── assets/chancay_sts.xml      # Escena 3D MuJoCo (Grúa STS, Buque, AGV, 12 líneas de viento)
│   ├── env.py                      # Entorno RL + 4 regímenes de viento + 5 cargas + ResidualPLCWrapper
│   ├── render_utils.py             # HUD corporativo + cámara óptica + codificador H.264 web
│   ├── render_videos.py            # Renderizador HD multi-escenario (MuJoCo puro)
│   └── train.py                    # Entrenamiento PPO residual + mejor checkpoint + matriz de escenarios
├── notebooks/
│   └── ChancayPort_RoboGym_ColabPro.ipynb  # Notebook 100% autocontenido para Colab Pro
├── scripts/
│   ├── verify_env.py               # Tests físicos y renders multicámara
│   ├── static_audit.py             # Auditoría estática de XML, cámaras y sintaxis
│   ├── build_colab_notebook.py     # Generador del notebook autocontenido
│   └── deploy_firebase.py          # Despliegue automatizado a Firebase Hosting
├── outputs/                        # Modelo PPO, métricas JSON, dashboard PNG y 6 videos HD web
├── demo_chancay_3d.html            # Gemelo Digital 3D interactivo y visor de resultados
├── pyproject.toml                  # Configuración Python para uv
├── uv.lock                         # Lockfile reproducible de dependencias
└── .python-version                 # Python 3.11
```
