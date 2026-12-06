# sundai-ravs — ChancayPort-RoboGym (`ChancaySTS-v1`)

Entorno 3D de **Physical AI y Reinforcement Learning** en **MuJoCo + Gymnasium** desarrollado para el **Physical AI RoboGYM Hack (NTT DATA)**. Replica la descarga automatizada de contenedores en el **Megapuerto de Chancay (Perú)** mediante una grúa pórtico **ZPMC Ship-to-Shore (STS)** operando hacia un camión eléctrico autónomo (**DCV/AGV**) bajo ráfagas turbulentas de viento costero del Pacífico.

---

## Problema de Physical AI

El control de una grúa pórtico portuaria real constituye un sistema subactuado y no lineal:

1. **Péndulo esférico 2-DOF con longitud de cable variable**: Al acelerar el carro (`trolley_y`) o el pórtico (`gantry_x`) mientras varía el cable de izaje (`hoist_z`), surgen acoplamientos inerciales y fuerzas de Coriolis reales.
2. **Turbulencia ambiental costera**: Ráfagas de viento modeladas mediante un proceso Ornstein-Uhlenbeck y ondas sinusoidales aplicadas directamente sobre la carga suspendida (`data.xfrc_applied`).
3. **Evasión de obstáculos y precisión de acoplamiento**: La política debe elevar el contenedor sobre el muro de contenedores de 7.2 m en el buque, amortiguar activamente el balanceo (*Active Anti-Sway*), compensar el viento y aterrizar suavemente sobre el AGV para activar el **Twist-Lock**.
4. **Domain Randomization**: Cada episodio aleatoriza la masa del contenedor (10–26 toneladas), la bahía objetivo del AGV, la dirección/intensidad del viento y el balanceo inicial.

---

## Resultados Experimentales (MuJoCo PPO — 400,000 pasos)

| Controlador | Éxito Twist-Lock | Colisiones | Pico de Balanceo | Retorno Medio | Tiempo de Ciclo |
|---|---:|---:|---:|---:|---:|
| Aleatorio (Sin entrenar) | 0.0% | 100.0% | 6.72° | -73.2 | 4.6 s |
| PID Clásico (Sin Anti-Sway) | 0.0% | 0.0% | 44.38° | -774.1 | 22.5 s |
| **Physical AI PPO (ChancaySTS-v1)** | **60.0%** *(pico 72.5%)* | **0.0%** | **11.04°** *(-75%)* | **+217.2** | **17.0 s** |

---

## Instalación para el Equipo con `uv`

Este repositorio incluye `pyproject.toml`, `.python-version` y `uv.lock` para reproducir el entorno exacto en cualquier laptop (Windows, macOS o Linux):

1. Instalar [uv](https://docs.astral.sh/uv/getting-started/installation/) (si aún no está instalado):
   ```bash
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

   # macOS / Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Clonar el repositorio y sincronizar todas las dependencias:
   ```bash
   git clone https://github.com/Ravs2013/sundai-ravs.git
   cd sundai-ravs
   uv sync
   ```

3. Verificar el entorno y ejecutar pruebas locales:
   ```bash
   uv run python scripts/static_audit.py
   uv run python scripts/verify_env.py
   ```

4. Entrenar localmente o generar videos:
   ```bash
   uv run python -m chancay_robogym.train --timesteps 400000 --out outputs
   uv run python -m chancay_robogym.render_videos --out outputs
   ```

5. Abrir la presentación interactiva 3D en el navegador:
   - Abrir `demo_chancay_3d.html` directamente en Chrome o Edge.
   - El botón **Resultados Entrenamiento MuJoCo** reproduce los videos HD optimizados y el dashboard de curvas RL desde `outputs/`.

---

## Ejecución en Google Colab Pro

1. Abrir `notebooks/ChancayPort_RoboGym_ColabPro.ipynb` en Google Colab (notebook 100% autocontenido).
2. Seleccionar **GPU T4**, **GPU L4** o **CPU** (el cuaderno configura automáticamente `MUJOCO_GL=egl` en GPU y `MUJOCO_GL=osmesa` en CPU, ejecutando entrenamiento y renderizado en subprocesos aislados).
3. Ejecutar todas las celdas (**Entorno de ejecución -> Ejecutar todo**).

---

## Estructura del Proyecto

```text
sundai-ravs/
├── chancay_robogym/
│   ├── __init__.py                 # Registro Gymnasium "ChancaySTS-v1"
│   ├── assets/chancay_sts.xml      # Escena 3D MuJoCo (Muelle Chancay, Buque, Grúa STS, AGV)
│   ├── env.py                      # Entorno RL + Física + Recompensa PBRS + PID base
│   ├── render_utils.py             # HUD de telemetría y composición split-screen
│   ├── render_videos.py            # Renderizador HD aislado (MuJoCo puro)
│   └── train.py                    # Entrenamiento PPO vectorizado y benchmark 3-way
├── notebooks/
│   └── ChancayPort_RoboGym_ColabPro.ipynb  # Notebook autocontenido para Colab Pro
├── scripts/
│   ├── verify_env.py               # Verificación física y renders multicámara
│   ├── static_audit.py             # Auditoría estática de XML, cámaras y sintaxis
│   └── build_colab_notebook.py     # Generador del notebook autocontenido
├── outputs/                        # Modelo PPO, métricas JSON, dashboard PNG y videos web HD
├── demo_chancay_3d.html            # Gemelo Digital 3D interactivo y visor de resultados
├── pyproject.toml                  # Configuración del proyecto Python para uv
├── uv.lock                         # Lockfile reproducible de dependencias
├── .python-version                 # Versión de Python fijada (3.11)
└── requirements.txt
```
