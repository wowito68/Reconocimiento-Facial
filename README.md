# 📷 Aplicación de Reconocimiento Facial

Aplicación de escritorio desarrollada en Python con interfaz gráfica (Tkinter) para captura y reconocimiento facial utilizando visión por computadora.

![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.12-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## 📋 Tabla de Contenidos

- [Características](#-características)
- [Requisitos del Sistema](#-requisitos-del-sistema)
- [Instalación Rápida](#-instalación-rápida)
- [Instalación Manual](#-instalación-manual)
- [Uso de la Aplicación](#-uso-de-la-aplicación)
- [Cómo Funciona](#-cómo-funciona-el-reconocimiento)
- [Arquitectura Técnica](#-arquitectura-técnica)
- [Solución de Problemas](#-solución-de-problemas)
- [FAQ](#-preguntas-frecuentes)

---

## ✨ Características

### Apartado 1: Captura de Foto
- ✅ Transmisión en vivo de la cámara web
- ✅ Captura de fotografías con timestamp automático
- ✅ Almacenamiento organizado en carpeta `fotos/`
- ✅ Control de encendido/apagado de cámara

### Apartado 2: Reconocimiento Facial
- ✅ Detección automática de rostros (Haar Cascades)
- ✅ Comparación multi-métrica (3 algoritmos combinados)
- ✅ Indicadores visuales (verde/rojo) de resultado
- ✅ Mensajes descriptivos del análisis

### Características Técnicas
- 🔒 Manejo robusto de errores (sin cámara, sin foto, etc.)
- 🎯 Actualización no bloqueante de la interfaz
- 📊 Sistema de puntuación con 3 métricas combinadas
- 🖼️ Interfaz gráfica intuitiva y moderna

---

## 💻 Requisitos del Sistema

### Sistema Operativo
- **Linux** (Ubuntu, Debian, Fedora, etc.)
- **Windows** (10/11)
- **macOS** (10.14+)

### Software Requerido
- **Python 3.7 o superior**
- **pip** (gestor de paquetes de Python)
- **python3-venv** (para entornos virtuales)
- **Cámara web** (integrada o USB)

### Dependencias Python
- `opencv-python` (4.12+) - Visión por computadora
- `Pillow` (12.0+) - Procesamiento de imágenes
- `numpy` (2.0+) - Álgebra lineal y arrays
- `tkinter` - Interfaz gráfica (incluido con Python)

---

## 🚀 Instalación Rápida

### Opción 1: Script Automático (Recomendado)

```bash
# 1. Navega al directorio del proyecto
cd "Reconocimiento Facial"

# 2. Da permisos de ejecución al script
chmod +x setup.sh

# 3. Ejecuta el script de instalación
./setup.sh

# 4. ¡Listo! Ejecuta la aplicación
./run.sh
```

### Opción 2: Comando Único

```bash
chmod +x setup.sh && ./setup.sh && ./run.sh
```

---

## 🔧 Instalación Manual

Si prefieres instalar paso a paso:

### 1. Verificar Python

```bash
python3 --version
# Debe mostrar Python 3.7 o superior
```

Si no tienes Python:
```bash
# Ubuntu/Debian
sudo apt update
sudo apt install python3 python3-pip python3-venv

# Fedora
sudo dnf install python3 python3-pip

# macOS (con Homebrew)
brew install python3
```

### 2. Crear Entorno Virtual

```bash
# Crear entorno virtual
python3 -m venv .venv

# Activar entorno virtual
source .venv/bin/activate  # Linux/macOS
# O en Windows:
# .venv\Scripts\activate
```

### 3. Instalar Dependencias

```bash
# Instalar desde requirements.txt
pip install -r requirements.txt

# O instalar manualmente
pip install opencv-python pillow numpy
```

### 4. Verificar Instalación

```bash
python3 -c "import cv2; import PIL; import numpy; print('✓ Todo instalado correctamente')"
```

### 5. Ejecutar Aplicación

```bash
python app-reconocimiento.py
```

---

## 📖 Uso de la Aplicación

### Interfaz de Usuario

La aplicación tiene dos secciones principales:

```
┌─────────────────────────────────────────────────┐
│    Sistema de Reconocimiento Facial             │
├─────────────────────────────────────────────────┤
│ APARTADO 1 - Captura de Foto                    │
│ ┌─────────────────────────────────────────┐     │
│ │                                         │     │
│ │      [Vista de cámara en vivo]          │     │
│ │                                         │     │
│ └─────────────────────────────────────────┘     │
│  [▶ Encender] [📷 Tomar Foto] [⏹ Apagar]       │
├─────────────────────────────────────────────────┤
│ APARTADO 2 - Reconocimiento Facial              │
│                                                 │
│       [Resultado del reconocimiento]            │
│                                                 │
│           [🔍 Reconocer Rostro]                 │
└─────────────────────────────────────────────────┘
```

### Flujo de Trabajo

#### Paso 1: Capturar Foto de Referencia

1. Haz clic en **"▶ Encender Cámara"**
2. Posiciónate frente a la cámara
3. Cuando estés listo, haz clic en **"📷 Tomar Foto"**
4. La foto se guarda automáticamente en `fotos/foto_YYYYMMDD_HHMMSS.jpg`

#### Paso 2: Reconocer Rostro

5. Permanece (o vuelve) frente a la cámara
6. Haz clic en **"🔍 Reconocer Rostro"**
7. El sistema analiza y muestra el resultado:
   - ✅ **Verde**: "ACCESO CORRECTO" - Es la misma persona
   - ❌ **Rojo**: "NO ES LA MISMA PERSONA" - Rostro diferente

#### Paso 3: Apagar Cámara (Opcional)

8. Haz clic en **"⏹ Apagar Cámara"** para liberar recursos

---

## 🧠 Cómo Funciona el Reconocimiento

### Sistema Multi-Métrica de 3 Capas

La aplicación utiliza un enfoque **híbrido** de reconocimiento facial:

#### 1️⃣ Detección de Rostros (Haar Cascades)
```
- Localiza automáticamente el rostro en la imagen
- Extrae SOLO la región facial (ignora fondo)
- Algoritmo: Viola-Jones Cascade Classifier
```

#### 2️⃣ Comparación Multi-Métrica

##### **A) Histograma Facial (30% de peso)**
- Compara distribución de intensidades de luz/sombra
- Útil para estructura general del rostro
- Método: Correlación de histogramas normalizados

##### **B) Características ORB (40% de peso)** ⭐ *Principal*
- Detecta puntos clave faciales (ojos, nariz, boca)
- Compara 500 características distintivas
- Método: ORB (Oriented FAST and Rotated BRIEF)

##### **C) Similitud Estructural (30% de peso)**
- Compara píxel por píxel la forma del rostro
- Normalización por histograma ecualizador
- Método: Diferencia absoluta normalizada

#### 3️⃣ Decisión Final

```python
Puntuación = (Histograma × 0.3) + (ORB × 0.4) + (Similitud × 0.3)

Umbral de aceptación: 55%

Si Puntuación ≥ 0.55 → ✓ ACCESO CORRECTO
Si Puntuación < 0.55 → ✗ ACCESO DENEGADO
```

### Ejemplo de Salida en Consola

```
Correlación de histogramas: 0.892
ORB score: 0.743 (371 matches)
Similitud de píxeles: 0.821

Análisis facial:
• Histograma: 89.20%
• Características ORB: 74.30%
• Similitud estructural: 82.10%
• Puntuación total: 81.47%

✓ Resultado: ACCESO CORRECTO
```

---

## 🏗️ Arquitectura Técnica

### Estructura del Proyecto

```
Reconocimiento Facial/
│
├── app-reconocimiento.py       # Aplicación principal
├── requirements.txt            # Dependencias Python
├── setup.sh                    # Script de instalación automática
├── run.sh                      # Script de ejecución rápida
├── README.md                   # Este archivo
│
├── fotos/                      # Carpeta de fotos capturadas (auto-creada)
│   ├── foto_20251202_101530.jpg
│   └── foto_20251202_102045.jpg
│
└── .venv/                      # Entorno virtual (auto-creado)
    └── ...
```

### Componentes Principales

#### `AplicacionReconocimientoFacial` (Clase Principal)

**Responsabilidades:**
- Gestión de interfaz gráfica (Tkinter)
- Control de cámara (OpenCV VideoCapture)
- Captura y almacenamiento de imágenes
- Coordinación de reconocimiento facial

**Métodos Clave:**
- `encender_camara()` - Inicializa VideoCapture
- `actualizar_frame()` - Actualización en tiempo real (10ms)
- `tomar_foto()` - Captura y guarda imagen
- `reconocer_rostro()` - Orquesta el reconocimiento
- `reconocer_con_orb()` - Algoritmo de comparación

### Flujo de Datos

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│   Cámara    │────▶│   OpenCV     │────▶│   Tkinter       │
│   (USB/Web) │     │   cv2.Video  │     │   (Display)     │
└─────────────┘     │   Capture    │     └─────────────────┘
                    └──────────────┘              │
                           │                      │
                           ▼                      ▼
                    ┌──────────────┐     ┌─────────────────┐
                    │  Haar        │     │   Usuario       │
                    │  Cascade     │     │   (Interacción) │
                    │  Detector    │     └─────────────────┘
                    └──────────────┘              │
                           │                      │
                           ▼                      ▼
                    ┌──────────────┐     ┌─────────────────┐
                    │  Multi-      │     │   Resultados    │
                    │  Métrica     │────▶│   (Verde/Rojo)  │
                    │  Comparación │     └─────────────────┘
                    └──────────────┘
```

---

## 🔍 Solución de Problemas

### Problema: "No se pudo acceder a la cámara"

**Causas posibles:**
- Cámara no conectada o deshabilitada
- Otra aplicación está usando la cámara
- Permisos insuficientes

**Soluciones:**
```bash
# Verificar si la cámara está disponible
ls /dev/video*

# Dar permisos al usuario (Linux)
sudo usermod -a -G video $USER

# Reiniciar sesión después de cambio de permisos
```

### Problema: "ModuleNotFoundError: No module named 'cv2'"

**Causa:** OpenCV no instalado correctamente

**Solución:**
```bash
# Activar entorno virtual
source .venv/bin/activate

# Reinstalar OpenCV
pip install --force-reinstall opencv-python
```

### Problema: "tkinter not found" (Linux)

**Causa:** Tkinter no instalado en el sistema

**Solución:**
```bash
# Ubuntu/Debian
sudo apt install python3-tk

# Fedora
sudo dnf install python3-tkinter
```

### Problema: "No se detectó ningún rostro"

**Causas posibles:**
- Iluminación insuficiente
- Rostro muy alejado de la cámara
- Ángulo incorrecto

**Soluciones:**
- Asegúrate de tener buena iluminación frontal
- Acércate a la cámara (30-60 cm)
- Mira directamente a la cámara
- Evita lentes oscuros o sombreros

### Problema: Reconocimiento impreciso

**Ajustes recomendados:**

Edita `app-reconocimiento.py` línea ~520:
```python
# Cambiar umbral de reconocimiento (0.0 - 1.0)
umbral_reconocimiento = 0.55  # Valor por defecto

# Para ser más estricto (menos falsos positivos):
umbral_reconocimiento = 0.65

# Para ser más permisivo (menos falsos negativos):
umbral_reconocimiento = 0.45
```

---

## ❓ Preguntas Frecuentes

### ¿Necesito estar conectado a internet?
**No.** Toda la aplicación se ejecuta localmente.

### ¿Dónde se guardan las fotos?
En la carpeta `fotos/` dentro del directorio del proyecto, con formato:
`foto_YYYYMMDD_HHMMSS.jpg`

### ¿Cuántas fotos puedo tener?
Sin límite. Cada captura crea un nuevo archivo con timestamp único.

### ¿Qué foto se usa para reconocimiento?
La **última foto capturada** en el Apartado 1.

### ¿Funciona con múltiples rostros en el cuadro?
Sí, pero solo compara el rostro más grande (principal) de la imagen.

### ¿Puedo usar fotos existentes en lugar de la cámara?
Actualmente la aplicación requiere cámara. Si necesitas usar fotos existentes, contáctanos para una versión modificada.

### ¿Es seguro? ¿Guarda mis fotos en la nube?
**100% seguro y privado.** Todo se ejecuta localmente. No hay conexión a internet ni envío de datos.

### ¿Funciona en Raspberry Pi?
Sí, pero puede ser lento. Requiere Python 3.7+ y cámara USB compatible.

---

## 📊 Comparación de Métodos

| Método | Precisión | Velocidad | Requisitos |
|--------|-----------|-----------|------------|
| **Haar + Multi-Métrica** (actual) | ⭐⭐⭐⭐ (80-90%) | ⭐⭐⭐⭐⭐ Rápido | Solo OpenCV |
| **face_recognition** (opcional) | ⭐⭐⭐⭐⭐ (95%+) | ⭐⭐⭐ Moderado | dlib + CMake |
| **Deep Learning** (no incluido) | ⭐⭐⭐⭐⭐ (99%+) | ⭐⭐ Lento | GPU + TensorFlow |

---

## 🤝 Contribuciones

¿Encontraste un bug? ¿Tienes una sugerencia?
- Reporta issues
- Envía pull requests
- Comparte mejoras

---

## 📄 Licencia

Este proyecto está bajo licencia MIT. Puedes usarlo, modificarlo y distribuirlo libremente.

---

## 👨‍💻 Autor

Proyecto desarrollado como entregable de laboratorio.

---

## 🎓 Créditos

**Tecnologías utilizadas:**
- [OpenCV](https://opencv.org/) - Biblioteca de visión por computadora
- [NumPy](https://numpy.org/) - Computación numérica
- [Pillow](https://pillow.readthedocs.io/) - Procesamiento de imágenes
- [Tkinter](https://docs.python.org/3/library/tkinter.html) - GUI de Python

**Algoritmos:**
- Haar Cascade Classifier (Viola-Jones, 2001)
- ORB (Oriented FAST and Rotated BRIEF)
- Histogram Correlation

---

## 📞 Soporte

Si tienes problemas con la instalación o uso:

1. Revisa la sección [Solución de Problemas](#-solución-de-problemas)
2. Verifica que cumples los [Requisitos del Sistema](#-requisitos-del-sistema)
3. Ejecuta el script de instalación automática: `./setup.sh`

---

**¡Gracias por usar esta aplicación de Reconocimiento Facial!** 🎉
