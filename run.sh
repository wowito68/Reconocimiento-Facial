#!/bin/bash

###############################################################################
# Script de Ejecución Rápida
# Proyecto: Aplicación de Reconocimiento Facial
###############################################################################

# Verificar si existe el entorno virtual
if [ ! -d ".venv" ]; then
    echo "❌ Entorno virtual no encontrado"
    echo "Por favor ejecuta primero: ./setup.sh"
    exit 1
fi

# Activar entorno virtual y ejecutar aplicación
echo "🚀 Iniciando aplicación de Reconocimiento Facial..."
source .venv/bin/activate
python app-reconocimiento.py
