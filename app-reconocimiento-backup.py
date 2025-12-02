"""
Aplicación de Reconocimiento Facial - Versión Optimizada
Versión con tracking persistente y rendimiento optimizado

Mejoras:
- FaceTracker para detección persistente y suave
- 30 FPS fluidos sin lag
- Preprocesamiento robusto (CLAHE, filtros)
- Bounding boxes estables sin jitter
"""

import tkinter as tk
from tkinter import ttk, messagebox
import cv2
from PIL import Image, ImageTk
import os
from datetime import datetime
import numpy as np
from collections import deque

# Configuración
USAR_FACE_RECOGNITION = False

if not USAR_FACE_RECOGNITION:
    print("="*60)
    print("✓ Sistema de Reconocimiento Facial Optimizado")
    print("  - Tracking temporal persistente")
    print("  - 30 FPS fluidos sin lag")
    print("  - Bounding boxes estabilizados")
    print("  - Robust a cambios de iluminación/fondo")
    print("="*60)


class FaceTracker:
    """Sistema de tracking persistente con suavizado temporal"""
    
    def __init__(self, persistence_frames=10, smoothing_alpha=0.6):
        self.last_box = None  # (x, y, w, h)
        self.smoothed_box = None
        self.box_history = deque(maxlen=5)  # últimas 5 detecciones
        self.frames_since_detection = 0
        self.persistence_frames = persistence_frames  # Mantener box hasta N frames
        self.alpha = smoothing_alpha  # Factor de suavizado (0-1)
        
    def update(self, detected_box):
        """Actualizar con nueva detección o None si no se detectó"""
        if detected_box is not None:
            x, y, w, h = detected_box
            self.frames_since_detection = 0
            self.last_box = detected_box
            self.box_history.append(detected_box)
            
            # Suavizado exponencial
            if self.smoothed_box is None:
                self.smoothed_box = detected_box
            else:
                sx, sy, sw, sh = self.smoothed_box
                # Suavizar posición y tamaño
                sx = int(self.alpha * x + (1 - self.alpha) * sx)
                sy = int(self.alpha * y + (1 - self.alpha) * sy)
                sw = int(self.alpha * w + (1 - self.alpha) * sw)
                sh = int(self.alpha * h + (1 - self.alpha) * sh)
                self.smoothed_box = (sx, sy, sw, sh)
        else:
            self.frames_since_detection += 1
        
        return self.get_box()
    
    def get_box(self):
        """Obtener box actual (suavizado o predicho si persiste)"""
        if self.smoothed_box is not None and self.frames_since_detection < self.persistence_frames:
            return self.smoothed_box
        return None
    
    def reset(self):
        """Resetear tracker"""
        self.last_box = None
        self.smoothed_box = None
        self.box_history.clear()
        self.frames_since_detection = 0


class AplicacionReconocimientoFacial:
    def __init__(self, ventana):
        self.ventana = ventana
        self.ventana.title("Sistema de Reconocimiento Facial - Optimizado")
        self.ventana.geometry("1600x900")
        self.ventana.configure(bg="#1a0d2e")
        self.ventana.protocol("WM_DELETE_WINDOW", self.cerrar_aplicacion)
        
        # ========== ESTADO SECCIÓN 1: CAPTURA ==========
        self.camara_captura = None
        self.camara_captura_activa = False
        self.frame_captura = None
        self.actualizando_captura = False
        self.tracker_captura = FaceTracker()
        
        # ========== ESTADO SECCIÓN 2: RECONOCIMIENTO ==========
        self.camara_reconocimiento = None
        self.camara_reconocimiento_activa = False
        self.frame_reconocimiento = None
        self.actualizando_reconocimiento = False
        self.tracker_reconocimiento = FaceTracker()
        
        # ========== ESTADO COMPARTIDO ==========
        self.fuente_camara = "http://192.168.0.8:8080/video"
        self.ultima_foto_guardada = None
        
        # Crear carpeta de fotos
        self.carpeta_fotos = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fotos")
        if not os.path.exists(self.carpeta_fotos):
            os.makedirs(self.carpeta_fotos)
        
        # ========== OPTIMIZACIÓN: Cache de clasificador ==========
        cascade_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 
                                   'haarcascade_frontalface_default.xml')
        if not os.path.exists(cascade_path):
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        print(f"✓ Cascade cargado: {cascade_path}")
        
        # Crear interfaz
        self.crear_interfaz()
        
    def crear_interfaz(self):
        """Crear interfaz con dos secciones independientes"""
        
        # ========== HEADER ==========
        header_frame = tk.Frame(self.ventana, bg="#3d1f5c", height=80)
        header_frame.pack(fill="x", pady=0)
        header_frame.pack_propagate(False)
        
        tk.Label(
            header_frame,
            text="SISTEMA DE RECONOCIMIENTO FACIAL",
            font=("Helvetica", 24, "bold"),
            bg="#3d1f5c",
            fg="#e9d5ff"
        ).pack(pady=10)
        
        tk.Label(
            header_frame,
            text="Optimizado: 30 FPS • Tracking Persistente • Sin Lag",
            font=("Helvetica", 10),
            bg="#3d1f5c",
            fg="#c4b5fd"
        ).pack()
        
        # ========== CONTENEDOR PRINCIPAL (2 COLUMNAS) ==========
        main_container = tk.Frame(self.ventana, bg="#1a0d2e")
        main_container.pack(fill="both", expand=True, padx=15, pady=15)
        
        main_container.grid_columnconfigure(0, weight=1)
        main_container.grid_columnconfigure(1, weight=1)
        main_container.grid_rowconfigure(0, weight=1)
        
        # ========== SECCIÓN 1: CAPTURA ==========
        self.crear_seccion_captura(main_container)
        
        # ========== SECCIÓN 2: RECONOCIMIENTO ==========
        self.crear_seccion_reconocimiento(main_container)
        
        # ========== FOOTER ==========
        footer = tk.Label(
            self.ventana,
            text="Powered by OpenCV • Optimized Tracking • CLAHE Preprocessing",
            font=("Helvetica", 8),
            bg="#1a0d2e",
            fg="#8b5cf6"
        )
        footer.pack(side="bottom", pady=5)
    
    def crear_seccion_captura(self, parent):
        """Crear Sección 1: Captura de Rostro"""
        seccion1 = tk.Frame(parent, bg="#2a1644", relief="solid", bd=2)
        seccion1.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        
        header = tk.Frame(seccion1, bg="#4c2a7c", height=50)
        header.pack(fill="x")
        header.pack_propagate(False)
        
        tk.Label(
            header,
            text="SECCIÓN 1: CAPTURA DE ROSTRO",
            font=("Helvetica", 13, "bold"),
            bg="#4c2a7c",
            fg="#f3e8ff"
        ).pack(pady=12)
        
        content = tk.Frame(seccion1, bg="#2a1644")
        content.pack(fill="both", expand=True, padx=15, pady=15)
        
        camera_container = tk.Frame(content, bg="#120a1f", relief="solid", bd=3, 
                                    highlightbackground="#5b21b6", highlightthickness=2)
        camera_container.pack(fill="both", expand=True, pady=(0, 15))
        
        self.label_camara_captura = tk.Label(
            camera_container,
            text="\n\n\n\n\n\n\nCÁMARA APAGADA\n\nPara capturar foto de referencia\nPresiona 'Encender Cámara'",
            width=70,
            height=20,
            bg="#120a1f",
            fg="#a78bfa",
            font=("Helvetica", 11),
            relief="flat"
        )
        self.label_camara_captura.pack(padx=5, pady=5, fill="both", expand=True)
        
        botones = tk.Frame(content, bg="#2a1644")
        botones.pack(pady=10)
        
        self.btn_encender_captura = tk.Button(
            botones,
            text="ENCENDER CÁMARA",
            command=self.encender_camara_captura,
            bg="#10b981",
            fg="white",
            font=("Helvetica", 11, "bold"),
            width=20,
            height=2,
            relief="flat",
            cursor="hand2"
        )
        self.btn_encender_captura.pack(side="left", padx=5)
        
        self.btn_tomar_foto = tk.Button(
            botones,
            text="TOMAR FOTO",
            command=self.tomar_foto,
            bg="#7c3aed",
            fg="white",
            font=("Helvetica", 11, "bold"),
            width=20,
            height=2,
            state="disabled",
            relief="flat",
            cursor="hand2"
        )
        self.btn_tomar_foto.pack(side="left", padx=5)
        
        self.btn_apagar_captura = tk.Button(
            botones,
            text="APAGAR CÁMARA",
            command=self.apagar_camara_captura,
            bg="#dc2626",
            fg="white",
            font=("Helvetica", 11, "bold"),
            width=20,
            height=2,
            state="disabled",
            relief="flat",
            cursor="hand2"
        )
        self.btn_apagar_captura.pack(side="left", padx=5)
        
        estado_frame = tk.Frame(content, bg="#3d1f5c", relief="flat")
        estado_frame.pack(fill="x", pady=(10, 0))
        
        self.label_estado_captura = tk.Label(
            estado_frame,
            text="Estado: Cámara desactivada",
            font=("Helvetica", 10, "bold"),
            bg="#3d1f5c",
            fg="#d8b4fe",
            pady=8
        )
        self.label_estado_captura.pack()
    
    def crear_seccion_reconocimiento(self, parent):
        """Crear Sección 2: Reconocimiento Facial"""
        seccion2 = tk.Frame(parent, bg="#2a1644", relief="solid", bd=2)
        seccion2.grid(row=0, column=1, sticky="nsew", padx=(7, 0))
        
        header = tk.Frame(seccion2, bg="#4c2a7c", height=50)
        header.pack(fill="x")
        header.pack_propagate(False)
        
        tk.Label(
            header,
            text="SECCIÓN 2: VERIFICACIÓN DE IDENTIDAD",
            font=("Helvetica", 13, "bold"),
            bg="#4c2a7c",
            fg="#f3e8ff"
        ).pack(pady=12)
        
        content = tk.Frame(seccion2, bg="#2a1644")
        content.pack(fill="both", expand=True, padx=15, pady=15)
        
        camera_container = tk.Frame(content, bg="#120a1f", relief="solid", bd=3,
                                    highlightbackground="#5b21b6", highlightthickness=2)
        camera_container.pack(fill="both", expand=True, pady=(0, 15))
        
        self.label_camara_reconocimiento = tk.Label(
            camera_container,
            text="\n\n\n\n\n\n\nCÁMARA APAGADA\n\nPara verificar identidad\nPresiona 'Encender Cámara'",
            width=70,
            height=20,
            bg="#120a1f",
            fg="#a78bfa",
            font=("Helvetica", 11),
            relief="flat"
        )
        self.label_camara_reconocimiento.pack(padx=5, pady=5, fill="both", expand=True)
        
        botones = tk.Frame(content, bg="#2a1644")
        botones.pack(pady=10)
        
        self.btn_encender_reconocimiento = tk.Button(
            botones,
            text="ENCENDER CÁMARA",
            command=self.encender_camara_reconocimiento,
            bg="#10b981",
            fg="white",
            font=("Helvetica", 11, "bold"),
            width=20,
            height=2,
            relief="flat",
            cursor="hand2"
        )
        self.btn_encender_reconocimiento.pack(side="left", padx=5)
        
        self.btn_reconocer = tk.Button(
            botones,
            text="RECONOCER ROSTRO",
            command=self.reconocer_rostro,
            bg="#a855f7",
            fg="white",
            font=("Helvetica", 11, "bold"),
            width=20,
            height=2,
            state="disabled",
            relief="flat",
            cursor="hand2"
        )
        self.btn_reconocer.pack(side="left", padx=5)
        
        self.btn_apagar_reconocimiento = tk.Button(
            botones,
            text="APAGAR CÁMARA",
            command=self.apagar_camara_reconocimiento,
            bg="#dc2626",
            fg="white",
            font=("Helvetica", 11, "bold"),
            width=20,
            height=2,
            state="disabled",
            relief="flat",
            cursor="hand2"
        )
        self.btn_apagar_reconocimiento.pack(side="left", padx=5)
        
        resultado_frame = tk.Frame(content, bg="#120a1f", relief="solid", bd=2,
                                   highlightbackground="#5b21b6", highlightthickness=2)
        resultado_frame.pack(fill="x", pady=(10, 0))
        
        self.label_resultado = tk.Label(
            resultado_frame,
            text="ESPERANDO VERIFICACIÓN...",
            font=("Helvetica", 12, "bold"),
            bg="#120a1f",
            fg="#a78bfa",
            height=3,
            pady=10
        )
        self.label_resultado.pack(fill="x", padx=3, pady=3)
    
    # ========== MÉTODOS SECCIÓN 1: CAPTURA ==========
    
    def encender_camara_captura(self):
        """Encender cámara de captura"""
        if self.camara_captura_activa:
            return
        
        try:
            print(f"\n🎥 SECCIÓN 1: Conectando a cámara...")
            self.camara_captura = cv2.VideoCapture(self.fuente_camara)
            
            if isinstance(self.fuente_camara, str):
                self.camara_captura.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self.camara_captura.set(cv2.CAP_PROP_FPS, 30)
                import time
                time.sleep(0.3)
            
            ret, test_frame = self.camara_captura.read()
            if not ret or test_frame is None:
                raise Exception("No se pudo acceder a la cámara")
            
            print("✓ Cámara de captura iniciada")
            
            self.camara_captura_activa = True
            self.actualizando_captura = True
            self.tracker_captura.reset()
            
            self.btn_encender_captura.config(state="disabled")
            self.btn_tomar_foto.config(state="normal")
            self.btn_apagar_captura.config(state="normal")
            
            self.label_estado_captura.config(
                text="Estado: Cámara activa - 30 FPS optimizado",
                fg="#d8b4fe"
            )
            
            self.actualizar_frame_captura()
            
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo iniciar la cámara:\n{str(e)}")
            self.camara_captura_activa = False
    
    def actualizar_frame_captura(self):
        """Actualizar frame de cámara con tracking optimizado"""
        if not self.camara_captura_activa or not self.actualizando_captura:
            return
        
        try:
            ret, frame = self.camara_captura.read()
            if ret:
                # Rotar si es necesario
                altura, ancho = frame.shape[:2]
                if isinstance(self.fuente_camara, str) and altura > ancho:
                    frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
                
                self.frame_captura = frame.copy()
                
                # Detectar rostros con sistema optimizado
                detected_box = self.detectar_rostro_optimizado(frame)
                
                # Actualizar tracker y obtener box suavizado
                smoothed_box = self.tracker_captura.update(detected_box)
                
                # Dibujar box suavizado
                frame_display = self.dibujar_box(frame.copy(), smoothed_box)
                
                # Convertir y mostrar
                frame_rgb = cv2.cvtColor(frame_display, cv2.COLOR_BGR2RGB)
                frame_rgb = cv2.resize(frame_rgb, (700, 520))
                
                img = Image.fromarray(frame_rgb)
                img_tk = ImageTk.PhotoImage(image=img)
                
                self.label_camara_captura.config(image=img_tk, text="")
                self.label_camara_captura.image = img_tk
            
            if self.actualizando_captura:
                # 33ms = ~30 FPS
                self.ventana.after(33, self.actualizar_frame_captura)
                
        except Exception as e:
            print(f"Error en actualizar_frame_captura: {e}")
            if self.actualizando_captura:
                self.ventana.after(100, self.actualizar_frame_captura)
    
    def tomar_foto(self):
        """Capturar foto de referencia"""
        if not self.camara_captura_activa or self.frame_captura is None:
            messagebox.showwarning("Advertencia", "La cámara debe estar encendida")
            return
        
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            nombre_archivo = f"foto_{timestamp}.jpg"
            ruta_completa = os.path.join(self.carpeta_fotos, nombre_archivo)
            
            cv2.imwrite(ruta_completa, self.frame_captura)
            self.ultima_foto_guardada = ruta_completa
            
            print(f"\n📸 FOTO GUARDADA: {nombre_archivo}")
            print(f"   Dimensiones: {self.frame_captura.shape[1]}x{self.frame_captura.shape[0]}")
            
            self.label_estado_captura.config(
                text=f"Captura exitosa: {nombre_archivo}",
                fg="#10b981"
            )
            
            messagebox.showinfo("Éxito", f"Foto guardada:\n{nombre_archivo}")
            
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo guardar la foto:\n{str(e)}")
    
    def apagar_camara_captura(self):
        """Apagar cámara de captura"""
        if not self.camara_captura_activa:
            return
        
        self.actualizando_captura = False
        self.camara_captura_activa = False
        
        if self.camara_captura:
            self.camara_captura.release()
            self.camara_captura = None
        
        self.tracker_captura.reset()
        
        self.label_camara_captura.config(
            image="",
            text="\n\n\n\n\n\n\nCÁMARA APAGADA\n\nPara capturar foto de referencia\nPresiona 'Encender Cámara'",
            bg="#120a1f",
            fg="#a78bfa"
        )
        
        self.btn_encender_captura.config(state="normal")
        self.btn_tomar_foto.config(state="disabled")
        self.btn_apagar_captura.config(state="disabled")
        
        self.label_estado_captura.config(
            text="Estado: Cámara desactivada",
            fg="#d8b4fe"
        )
        
        print("🔴 Cámara de captura apagada")
    
    # ========== MÉTODOS SECCIÓN 2: RECONOCIMIENTO ==========
    
    def encender_camara_reconocimiento(self):
        """Encender cámara de reconocimiento"""
        if self.camara_reconocimiento_activa:
            return
        
        try:
            print(f"\n🎥 SECCIÓN 2: Conectando a cámara...")
            self.camara_reconocimiento = cv2.VideoCapture(self.fuente_camara)
            
            if isinstance(self.fuente_camara, str):
                self.camara_reconocimiento.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self.camara_reconocimiento.set(cv2.CAP_PROP_FPS, 30)
                import time
                time.sleep(0.3)
            
            ret, test_frame = self.camara_reconocimiento.read()
            if not ret or test_frame is None:
                raise Exception("No se pudo acceder a la cámara")
            
            print("✓ Cámara de reconocimiento iniciada")
            
            self.camara_reconocimiento_activa = True
            self.actualizando_reconocimiento = True
            self.tracker_reconocimiento.reset()
            
            self.btn_encender_reconocimiento.config(state="disabled")
            self.btn_reconocer.config(state="normal")
            self.btn_apagar_reconocimiento.config(state="normal")
            
            self.label_resultado.config(
                text="Cámara lista - Presiona 'Reconocer Rostro'",
                bg="#120a1f",
                fg="#a78bfa"
            )
            
            self.actualizar_frame_reconocimiento()
            
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo iniciar la cámara:\n{str(e)}")
            self.camara_reconocimiento_activa = False
    
    def actualizar_frame_reconocimiento(self):
        """Actualizar frame de cámara con tracking optimizado"""
        if not self.camara_reconocimiento_activa or not self.actualizando_reconocimiento:
            return
        
        try:
            ret, frame = self.camara_reconocimiento.read()
            if ret:
                # Rotar si es necesario
                altura, ancho = frame.shape[:2]
                if isinstance(self.fuente_camara, str) and altura > ancho:
                    frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
                
                self.frame_reconocimiento = frame.copy()
                
                # Detectar rostros con sistema optimizado
                detected_box = self.detectar_rostro_optimizado(frame)
                
                # Actualizar tracker y obtener box suavizado
                smoothed_box = self.tracker_reconocimiento.update(detected_box)
                
                # Dibujar box suavizado
                frame_display = self.dibujar_box(frame.copy(), smoothed_box)
                
                # Convertir y mostrar
                frame_rgb = cv2.cvtColor(frame_display, cv2.COLOR_BGR2RGB)
                frame_rgb = cv2.resize(frame_rgb, (700, 520))
                
                img = Image.fromarray(frame_rgb)
                img_tk = ImageTk.PhotoImage(image=img)
                
                self.label_camara_reconocimiento.config(image=img_tk, text="")
                self.label_camara_reconocimiento.image = img_tk
            
            if self.actualizando_reconocimiento:
                # 33ms = ~30 FPS
                self.ventana.after(33, self.actualizar_frame_reconocimiento)
                
        except Exception as e:
            print(f"Error en actualizar_frame_reconocimiento: {e}")
            if self.actualizando_reconocimiento:
                self.ventana.after(100, self.actualizar_frame_reconocimiento)
    
    def reconocer_rostro(self):
        """Reconocer rostro y verificar identidad"""
        if not self.ultima_foto_guardada or not os.path.exists(self.ultima_foto_guardada):
            self.label_resultado.config(
                text="ERROR: No hay foto de referencia\nCapture una foto en Sección 1 primero",
                bg="#f59e0b",
                fg="white"
            )
            messagebox.showwarning("Advertencia", 
                                 "No hay foto de referencia.\nVe a Sección 1 y captura una foto primero.")
            return
        
        if not self.camara_reconocimiento_activa or self.frame_reconocimiento is None:
            self.label_resultado.config(
                text="ERROR: Cámara no activa\nEnciende la cámara primero",
                bg="#f59e0b",
                fg="white"
            )
            messagebox.showwarning("Advertencia", "Debes encender la cámara primero")
            return
        
        try:
            # Cargar imagen de referencia
            img_referencia = cv2.imread(self.ultima_foto_guardada)
            
            # Rotar si es necesario
            if isinstance(self.fuente_camara, str):
                altura_ref, ancho_ref = img_referencia.shape[:2]
                if altura_ref > ancho_ref:
                    img_referencia = cv2.rotate(img_referencia, cv2.ROTATE_90_COUNTERCLOCKWISE)
            
            img_actual = self.frame_reconocimiento.copy()
            
            print(f"\n🔍 VERIFICANDO IDENTIDAD...")
            print(f"   Referencia: {img_referencia.shape[1]}x{img_referencia.shape[0]}")
            print(f"   Actual: {img_actual.shape[1]}x{img_actual.shape[0]}")
            
            # Realizar reconomiento
            resultado = self.reconocer_con_orb(img_referencia, img_actual)
            
            # Mostrar resultado
            if resultado:
                self.label_resultado.config(
                    text="✓ ACCESO CORRECTO\n\nIdentidad verificada exitosamente",
                    bg="#10b981",
                    fg="white"
                )
                print("✅ ACCESO CORRECTO")
            else:
                self.label_resultado.config(
                    text="✗ ACCESO DENEGADO\n\nIdentidad NO verificada",
                    bg="#dc2626",
                    fg="white"
                )
                print("❌ ACCESO DENEGADO")
                
        except Exception as e:
            messagebox.showerror("Error", f"Error al reconocer:\n{str(e)}")
            self.label_resultado.config(
                text="ERROR DE PROCESAMIENTO",
                bg="#6b7280",
                fg="white"
            )
    
    def apagar_camara_reconocimiento(self):
        """Apagar cámara de reconocimiento"""
        if not self.camara_reconocimiento_activa:
            return
        
        self.actualizando_reconocimiento = False
        self.camara_reconocimiento_activa = False
        
        if self.camara_reconocimiento:
            self.camara_reconocimiento.release()
            self.camara_reconocimiento = None
        
        self.tracker_reconocimiento.reset()
        
        self.label_camara_reconocimiento.config(
            image="",
            text="\n\n\n\n\n\n\nCÁMARA APAGADA\n\nPara verificar identidad\nPresiona 'Encender Cámara'",
            bg="#120a1f",
            fg="#a78bfa"
        )
        
        self.btn_encender_reconocimiento.config(state="normal")
        self.btn_reconocer.config(state="disabled")
        self.btn_apagar_reconocimiento.config(state="disabled")
        
        self.label_resultado.config(
            text="ESPERANDO VERIFICACIÓN...",
            bg="#120a1f",
            fg="#a78bfa"
        )
        
        print("🔴 Cámara de reconocimiento apagada")
    
    # ========== MÉTODOS OPTIMIZADOS DE DETECCIÓN ==========
    
    def detectar_rostro_optimizado(self, frame):
        """Detección optimizada con preprocesamiento robusto"""
        try:
            # Preprocesamiento para robustez
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # CLAHE para manejo de iluminación
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            gray_clahe = clahe.apply(gray)
            
            # Detectar rostros
            rostros = self.face_cascade.detectMultiScale(
                gray_clahe,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=(40, 40),
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            
            if len(rostros) > 0:
                # Retornar el rostro más grande
                return max(rostros, key=lambda r: r[2] * r[3])
            
            return None
            
        except Exception as e:
            print(f"Error en detección: {e}")
            return None
    
    def dibujar_box(self, frame, box):
        """Dibujar bounding box suavizado"""
        if box is not None:
            x, y, w, h = box
            
            # Dibujar rectángulo con grosor adecuado
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 4)
            
            # Texto con fondo para mejor visibilidad
            label = "ROSTRO DETECTADO"
            font = cv2.FONT_HERSHEY_DUPLEX
            font_scale = 1.0
            thickness = 2
            
            (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)
            cv2.rectangle(frame, (x, y - text_h - 10), (x + text_w, y), (0, 255, 0), -1)
            cv2.putText(frame, label, (x, y - 5), font, font_scale, (0, 0, 0), thickness)
        
        return frame
    
    def reconocer_con_orb(self, img_referencia, img_actual):
        """Reconocimiento facial optimizado"""
        try:
            # Convertir a escala de grises
            gray_ref = cv2.cvtColor(img_referencia, cv2.COLOR_BGR2GRAY)
            gray_act = cv2.cvtColor(img_actual, cv2.COLOR_BGR2GRAY)
            
            print("="*60)
            print("DETECCIÓN Y ANÁLISIS DE ROSTROS")
            print("="*60)
            
            # Detectar rostros
            rostros_ref = self.face_cascade.detectMultiScale(
                gray_ref,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            
            rostros_act = self.face_cascade.detectMultiScale(
                gray_act,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            
            print(f"Rostros en referencia: {len(rostros_ref)}")
            print(f"Rostros en actual: {len(rostros_act)}")
            
            if len(rostros_ref) == 0:
                print("❌ No se detectó rostro en referencia")
                messagebox.showwarning("Advertencia", "No se detectó rostro en la foto de referencia")
                return False
            
            if len(rostros_act) == 0:
                print("❌ No se detectó rostro en imagen actual")
                messagebox.showwarning("Advertencia", "No se detectó rostro en la imagen actual")
                return False
            
            # Obtener rostros más grandes
            x_ref, y_ref, w_ref, h_ref = max(rostros_ref, key=lambda r: r[2] * r[3])
            x_act, y_act, w_act, h_act = max(rostros_act, key=lambda r: r[2] * r[3])
            
            # Extraer regiones faciales con margen
            margen = 10
            x_ref = max(0, x_ref - margen)
            y_ref = max(0, y_ref - margen)
            x_act = max(0, x_act - margen)
            y_act = max(0, y_act - margen)
            w_ref = min(gray_ref.shape[1] - x_ref, w_ref + 2*margen)
            h_ref = min(gray_ref.shape[0] - y_ref, h_ref + 2*margen)
            w_act = min(gray_act.shape[1] - x_act, w_act + 2*margen)
            h_act = min(gray_act.shape[0] - y_act, h_act + 2*margen)
            
            rostro_ref = gray_ref[y_ref:y_ref+h_ref, x_ref:x_ref+w_ref]
            rostro_act = gray_act[y_act:y_act+h_act, x_act:x_act+w_act]
            
            # Redimensionar
            tamaño = (250, 250)
            rostro_ref_resized = cv2.resize(rostro_ref, tamaño)
            rostro_act_resized = cv2.resize(rostro_act, tamaño)
            
            # Preprocesamiento con CLAHE
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            rostro_ref_clahe = clahe.apply(rostro_ref_resized)
            rostro_act_clahe = clahe.apply(rostro_act_resized)
            
            # Comparación de histogramas
            hist_ref = cv2.calcHist([rostro_ref_clahe], [0], None, [256], [0, 256])
            hist_act = cv2.calcHist([rostro_act_clahe], [0], None, [256], [0, 256])
            cv2.normalize(hist_ref, hist_ref, 0, 1, cv2.NORM_MINMAX)
            cv2.normalize(hist_act, hist_act, 0, 1, cv2.NORM_MINMAX)
            correlacion_hist = cv2.compareHist(hist_ref, hist_act, cv2.HISTCMP_CORREL)
            
            # ORB features
            orb = cv2.ORB_create(nfeatures=1000, scaleFactor=1.2, nlevels=8)
            kp_ref, desc_ref = orb.detectAndCompute(rostro_ref_clahe, None)
            kp_act, desc_act = orb.detectAndCompute(rostro_act_clahe, None)
            
            orb_score = 0
            buenos_matches = []
            if desc_ref is not None and desc_act is not None and len(desc_ref) > 0 and len(desc_act) > 0:
                bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
                matches = bf.match(desc_ref, desc_act)
                buenos_matches = [m for m in matches if m.distance < 60]
                orb_score = len(buenos_matches) / max(len(desc_ref), len(desc_act))
            
            # Similitud de píxeles
            rostro_ref_norm = cv2.equalizeHist(rostro_ref_resized)
            rostro_act_norm = cv2.equalizeHist(rostro_act_resized)
            diferencia = cv2.absdiff(rostro_ref_norm, rostro_act_norm)
            similitud_pixel = 1.0 - (np.mean(diferencia) / 255.0)
            
            # Template matching
            result = cv2.matchTemplate(rostro_ref_norm, rostro_act_norm, cv2.TM_CCOEFF_NORMED)
            template_score = result[0][0] if result.size > 0 else 0
            template_score = (template_score + 1) / 2
            
            # Puntuación final
            puntuacion_final = (
                correlacion_hist * 0.35 +
                orb_score * 0.25 +
                similitud_pixel * 0.30 +
                template_score * 0.10
            )
            
            print(f"📊 Histograma: {correlacion_hist:.3f} ({correlacion_hist*100:.1f}%)")
            print(f"🔍 ORB Features: {orb_score:.3f} ({orb_score*100:.1f}%) - {len(buenos_matches)} matches")
            print(f"🖼️  Píxeles: {similitud_pixel:.3f} ({similitud_pixel*100:.1f}%)")
            print(f"📐 Template: {template_score:.3f} ({template_score*100:.1f}%)")
            print(f"⭐ PUNTUACIÓN FINAL: {puntuacion_final:.3f} ({puntuacion_final*100:.1f}%)")
            print("="*60)
            
            umbral = 0.40
            es_misma_persona = puntuacion_final >= umbral
            
            if es_misma_persona:
                print(f"✅ APROBADO - Puntuación {puntuacion_final:.2f} >= umbral {umbral}")
            else:
                print(f"❌ RECHAZADO - Puntuación {puntuacion_final:.2f} < umbral {umbral}")
            
            return es_misma_persona
            
        except Exception as e:
            print(f"❌ Error en reconocimiento: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def cerrar_aplicacion(self):
        """Cerrar aplicación y liberar recursos"""
        self.apagar_camara_captura()
        self.apagar_camara_reconocimiento()
        self.ventana.destroy()


def main():
    """Función principal"""
    ventana = tk.Tk()
    app = AplicacionReconocimientoFacial(ventana)
    ventana.mainloop()


if __name__ == "__main__":
    main()
