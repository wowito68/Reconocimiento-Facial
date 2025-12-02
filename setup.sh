#!/bin/bash

###############################################################################
# Script de Configuración Automática
# Proyecto: Aplicación de Reconocimiento Facial
# Descripción: Instala dependencias y configura el entorno virtual
###############################################################################

# Colores para output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # Sin color

# Funciones de utilidad
print_header() {
    echo -e "${BLUE}============================================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}============================================================${NC}"
}

print_success() {
    echo -e "${GREEN}✓${NC} $1"
}

print_error() {
    echo -e "${RED}✗${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}⚠${NC} $1"
}

print_info() {
    echo -e "${BLUE}ℹ${NC} $1"
}

# Verificar si el script se ejecuta con bash
if [ -z "$BASH_VERSION" ]; then
    echo "Este script debe ejecutarse con bash"
    exit 1
fi

# Banner de inicio
clear
print_header "INSTALACIÓN AUTOMÁTICA - RECONOCIMIENTO FACIAL"
echo ""
print_info "Este script configurará automáticamente el proyecto"
print_info "Instalará dependencias y creará el entorno virtual"
echo ""

# Paso 1: Verificar Python
print_header "Paso 1: Verificando Python"
if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
    print_success "Python3 encontrado: versión $PYTHON_VERSION"
    
    # Verificar versión mínima (3.7+)
    PYTHON_MAJOR=$(echo $PYTHON_VERSION | cut -d. -f1)
    PYTHON_MINOR=$(echo $PYTHON_VERSION | cut -d. -f2)
    
    if [ "$PYTHON_MAJOR" -lt 3 ] || ([ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -lt 7 ]); then
        print_error "Se requiere Python 3.7 o superior"
        print_info "Tu versión: $PYTHON_VERSION"
        exit 1
    fi
else
    print_error "Python3 no encontrado"
    print_info "Instala Python3 con: sudo apt install python3 python3-pip python3-venv"
    exit 1
fi
echo ""

# Paso 2: Verificar python3-venv
print_header "Paso 2: Verificando python3-venv"
if python3 -m venv --help &> /dev/null; then
    print_success "Módulo venv disponible"
else
    print_warning "Módulo venv no encontrado, intentando instalar..."
    sudo apt update
    sudo apt install -y python3-venv
    
    if python3 -m venv --help &> /dev/null; then
        print_success "Módulo venv instalado correctamente"
    else
        print_error "No se pudo instalar python3-venv"
        exit 1
    fi
fi
echo ""

# Paso 3: Verificar pip
print_header "Paso 3: Verificando pip"
if command -v pip3 &> /dev/null; then
    print_success "pip3 encontrado"
else
    print_warning "pip3 no encontrado, intentando instalar..."
    sudo apt install -y python3-pip
    
    if command -v pip3 &> /dev/null; then
        print_success "pip3 instalado correctamente"
    else
        print_error "No se pudo instalar pip3"
        exit 1
    fi
fi
echo ""

# Paso 4: Crear entorno virtual
print_header "Paso 4: Creando entorno virtual"
if [ -d ".venv" ]; then
    print_warning "El entorno virtual ya existe"
    read -p "¿Deseas recrearlo? (s/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Ss]$ ]]; then
        print_info "Eliminando entorno virtual anterior..."
        rm -rf .venv
        print_info "Creando nuevo entorno virtual..."
        python3 -m venv .venv
        print_success "Entorno virtual recreado"
    else
        print_info "Usando entorno virtual existente"
    fi
else
    print_info "Creando entorno virtual..."
    python3 -m venv .venv
    print_success "Entorno virtual creado"
fi
echo ""

# Paso 5: Activar entorno virtual e instalar dependencias
print_header "Paso 5: Instalando dependencias"
print_info "Activando entorno virtual..."
source .venv/bin/activate

print_info "Actualizando pip..."
pip install --upgrade pip > /dev/null 2>&1

if [ -f "requirements.txt" ]; then
    print_info "Instalando paquetes desde requirements.txt..."
    pip install -r requirements.txt
    
    if [ $? -eq 0 ]; then
        print_success "Todas las dependencias instaladas correctamente"
    else
        print_error "Hubo errores al instalar algunas dependencias"
        print_warning "Intenta instalar manualmente con: pip install -r requirements.txt"
    fi
else
    print_error "Archivo requirements.txt no encontrado"
    print_info "Instalando dependencias manualmente..."
    pip install opencv-python pillow numpy
fi
echo ""

# Paso 6: Verificar instalación de OpenCV
print_header "Paso 6: Verificando instalación"
print_info "Verificando OpenCV..."
python3 -c "import cv2; print('OpenCV versión:', cv2.__version__)" 2>/dev/null
if [ $? -eq 0 ]; then
    print_success "OpenCV instalado correctamente"
else
    print_error "Error al importar OpenCV"
fi

print_info "Verificando Pillow..."
python3 -c "import PIL; print('Pillow versión:', PIL.__version__)" 2>/dev/null
if [ $? -eq 0 ]; then
    print_success "Pillow instalado correctamente"
else
    print_error "Error al importar Pillow"
fi

print_info "Verificando NumPy..."
python3 -c "import numpy; print('NumPy versión:', numpy.__version__)" 2>/dev/null
if [ $? -eq 0 ]; then
    print_success "NumPy instalado correctamente"
else
    print_error "Error al importar NumPy"
fi
echo ""

# Paso 7: Crear carpetas necesarias
print_header "Paso 7: Creando estructura de directorios"
if [ ! -d "fotos" ]; then
    mkdir -p fotos
    print_success "Carpeta 'fotos' creada"
else
    print_info "Carpeta 'fotos' ya existe"
fi
echo ""

# Paso 8: Verificar archivo principal
print_header "Paso 8: Verificando archivos del proyecto"
if [ -f "app-reconocimiento.py" ]; then
    print_success "Archivo principal encontrado: app-reconocimiento.py"
else
    print_error "Archivo principal no encontrado: app-reconocimiento.py"
    print_warning "Asegúrate de que el archivo esté en el directorio actual"
fi
echo ""

# Resumen final
print_header "INSTALACIÓN COMPLETADA"
echo ""
print_success "El entorno está configurado y listo para usar"
echo ""
print_info "Para ejecutar la aplicación:"
echo -e "  ${GREEN}1.${NC} Activa el entorno virtual: ${YELLOW}source .venv/bin/activate${NC}"
echo -e "  ${GREEN}2.${NC} Ejecuta la aplicación:     ${YELLOW}python app-reconocimiento.py${NC}"
echo ""
print_info "O usa el script directo:"
echo -e "  ${YELLOW}./run.sh${NC}"
echo ""
print_warning "Nota: Necesitas una cámara web conectada para usar la aplicación"
echo ""
print_header "¡Disfruta tu aplicación de reconocimiento facial!"
echo ""
