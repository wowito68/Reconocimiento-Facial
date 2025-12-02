"""
Aplicación de Reconocimiento Facial
Laboratorio - Entregable

Dependencias necesarias:
pip install opencv-python pillow face_recognition

Nota: face_recognition requiere dlib. Si no se puede instalar dlib,
el código usa automáticamente un fallback con ORB (OpenCV) que no requiere dlib.
"""

import tkinter as tk
from tkinter import ttk, messagebox
import cv2
from PIL import Image, ImageTk
import os
from datetime import datetime
import numpy as np

# Por defecto usar ORB (más confiable y sin dependencias problemáticas)
# Si desea usar face_recognition, descomente las siguientes líneas y comente USAR_FACE_RECOGNITION = False
USAR_FACE_RECOGNITION = False

# try:
#     import face_recognition
#     USAR_FACE_RECOGNITION = True
#     print("✓ Usando face_recognition library para reconocimiento facial")
# except:
#     USAR_FACE_RECOGNITION = False
#     print("⚠ Usando método ORB (OpenCV) para reconocimiento facial")

if not USAR_FACE_RECOGNITION:
    print("="*60)
    print("✓ Sistema de Reconocimiento Facial Activo")
    print("  Método: Haar Cascades + Comparación Multi-Métrica")
    print("  - Detección de rostros con Haar Cascades")
    print("  - Comparación de histogramas faciales")
    print("  - Análisis de características ORB en región facial")
    print("  - Similitud estructural de píxeles")
    print("="*60)


class AplicacionReconocimientoFacial:
    def __init__(self, ventana):
        self.ventana = ventana
        self.ventana.title("Aplicación de Reconocimiento Facial")
        self.ventana.geometry("900x700")
        self.ventana.protocol("WM_DELETE_WINDOW", self.cerrar_aplicacion)
        
        # Variables de estado
        self.camara = None
        self.camara_encendida = False
        self.ultima_foto_guardada = None
        self.frame_actual = None
        self.actualizando_camara = False
        
        # Crear carpeta de fotos si no existe
        self.carpeta_fotos = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fotos")
        if not os.path.exists(self.carpeta_fotos):
            os.makedirs(self.carpeta_fotos)
        
        # Crear interfaz
        self.crear_interfaz()
        
    def crear_interfaz(self):
        """Crear la interfaz gráfica con dos apartados"""
        
        # Título principal
        titulo = tk.Label(
            self.ventana,
            text="Sistema de Reconocimiento Facial",
            font=("Arial", 18, "bold"),
            bg="#2c3e50",
            fg="white",
            pady=10
        )
        titulo.pack(fill="x")
        
        # ========== APARTADO 1 ==========
        frame_apartado1 = tk.LabelFrame(
            self.ventana,
            text="APARTADO 1 - Captura de Foto",
            font=("Arial", 12, "bold"),
            padx=10,
            pady=10,
            bg="#ecf0f1"
        )
        frame_apartado1.pack(padx=10, pady=5, fill="both", expand=True)
        
        # Área de visualización de cámara
        self.label_camara = tk.Label(
            frame_apartado1,
            text="Cámara apagada",
            width=80,
            height=20,
            bg="black",
            fg="white",
            font=("Arial", 14)
        )
        self.label_camara.pack(pady=10)
        
        # Botones del Apartado 1
        frame_botones1 = tk.Frame(frame_apartado1, bg="#ecf0f1")
        frame_botones1.pack(pady=5)
        
        self.btn_encender1 = tk.Button(
            frame_botones1,
            text="▶ Encender Cámara",
            command=self.encender_camara,
            bg="#27ae60",
            fg="white",
            font=("Arial", 11, "bold"),
            width=18,
            height=2
        )
        self.btn_encender1.pack(side="left", padx=5)
        
        self.btn_tomar_foto = tk.Button(
            frame_botones1,
            text="📷 Tomar Foto",
            command=self.tomar_foto,
            bg="#3498db",
            fg="white",
            font=("Arial", 11, "bold"),
            width=18,
            height=2,
            state="disabled"
        )
        self.btn_tomar_foto.pack(side="left", padx=5)
        
        self.btn_apagar = tk.Button(
            frame_botones1,
            text="⏹ Apagar Cámara",
            command=self.apagar_camara,
            bg="#e74c3c",
            fg="white",
            font=("Arial", 11, "bold"),
            width=18,
            height=2,
            state="disabled"
        )
        self.btn_apagar.pack(side="left", padx=5)
        
        # Indicador de estado
        self.label_estado1 = tk.Label(
            frame_apartado1,
            text="Estado: Cámara apagada",
            font=("Arial", 10),
            bg="#ecf0f1",
            fg="#7f8c8d"
        )
        self.label_estado1.pack(pady=5)
        
        # ========== APARTADO 2 ==========
        frame_apartado2 = tk.LabelFrame(
            self.ventana,
            text="APARTADO 2 - Reconocimiento Facial",
            font=("Arial", 12, "bold"),
            padx=10,
            pady=10,
            bg="#ecf0f1"
        )
        frame_apartado2.pack(padx=10, pady=5, fill="both", expand=True)
        
        # Área de resultados
        self.label_resultado = tk.Label(
            frame_apartado2,
            text="Esperando reconocimiento...",
            font=("Arial", 16, "bold"),
            bg="#ecf0f1",
            fg="#7f8c8d",
            height=3
        )
        self.label_resultado.pack(pady=10)
        
        # Botones del Apartado 2
        frame_botones2 = tk.Frame(frame_apartado2, bg="#ecf0f1")
        frame_botones2.pack(pady=5)
        
        self.btn_reconocer = tk.Button(
            frame_botones2,
            text="🔍 Reconocer Rostro",
            command=self.reconocer_rostro,
            bg="#9b59b6",
            fg="white",
            font=("Arial", 11, "bold"),
            width=25,
            height=2
        )
        self.btn_reconocer.pack(pady=5)
        
        # Indicador de estado
        self.label_estado2 = tk.Label(
            frame_apartado2,
            text="Información: Primero tome una foto en el Apartado 1",
            font=("Arial", 10),
            bg="#ecf0f1",
            fg="#7f8c8d"
        )
        self.label_estado2.pack(pady=5)
        
    def encender_camara(self):
        """Encender la cámara para visualización"""
        if self.camara_encendida:
            return
        
        try:
            self.camara = cv2.VideoCapture(0)
            if not self.camara.isOpened():
                raise Exception("No se pudo acceder a la cámara")
            
            self.camara_encendida = True
            self.actualizando_camara = True
            
            # Actualizar estado de botones
            self.btn_encender1.config(state="disabled")
            self.btn_apagar.config(state="normal")
            self.btn_tomar_foto.config(state="normal")
            
            self.label_estado1.config(
                text="Estado: Cámara encendida - Listo para capturar",
                fg="#27ae60"
            )
            
            # Iniciar actualización de frames
            self.actualizar_frame()
            
        except Exception as e:
            messagebox.showerror(
                "Error de Cámara",
                f"No se pudo acceder a la cámara.\n\nError: {str(e)}"
            )
            self.camara_encendida = False
            
    def actualizar_frame(self):
        """Actualizar el frame de la cámara en tiempo real"""
        if not self.camara_encendida or not self.actualizando_camara:
            return
        
        try:
            ret, frame = self.camara.read()
            if ret:
                self.frame_actual = frame.copy()
                
                # Convertir de BGR a RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Redimensionar para ajustar a la interfaz
                frame_rgb = cv2.resize(frame_rgb, (640, 480))
                
                # Convertir a ImageTk
                img = Image.fromarray(frame_rgb)
                img_tk = ImageTk.PhotoImage(image=img)
                
                # Actualizar label
                self.label_camara.config(image=img_tk, text="")
                self.label_camara.image = img_tk
            
            # Programar siguiente actualización
            if self.actualizando_camara:
                self.ventana.after(10, self.actualizar_frame)
                
        except Exception as e:
            print(f"Error al actualizar frame: {e}")
            self.apagar_camara()
            
    def tomar_foto(self):
        """Capturar el rostro actual y guardar la imagen"""
        if not self.camara_encendida or self.frame_actual is None:
            messagebox.showwarning(
                "Advertencia",
                "La cámara debe estar encendida para tomar una foto"
            )
            return
        
        try:
            # Generar nombre con timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            nombre_archivo = f"foto_{timestamp}.jpg"
            ruta_completa = os.path.join(self.carpeta_fotos, nombre_archivo)
            
            # Guardar imagen
            cv2.imwrite(ruta_completa, self.frame_actual)
            
            # Actualizar variable de última foto guardada
            self.ultima_foto_guardada = ruta_completa
            
            # Actualizar estado
            self.label_estado1.config(
                text=f"Estado: Foto guardada como {nombre_archivo}",
                fg="#27ae60"
            )
            
            self.label_estado2.config(
                text=f"Información: Foto de referencia guardada. Puede reconocer rostros ahora.",
                fg="#27ae60"
            )
            
            messagebox.showinfo(
                "Éxito",
                f"Foto capturada y guardada exitosamente:\n{nombre_archivo}"
            )
            
        except Exception as e:
            messagebox.showerror(
                "Error",
                f"No se pudo guardar la foto.\n\nError: {str(e)}"
            )
            
    def apagar_camara(self):
        """Apagar y liberar la cámara"""
        if not self.camara_encendida:
            return
        
        self.actualizando_camara = False
        self.camara_encendida = False
        
        if self.camara:
            self.camara.release()
            self.camara = None
        
        # Limpiar visualización
        self.label_camara.config(
            image="",
            text="Cámara apagada",
            bg="black",
            fg="white"
        )
        
        # Actualizar estado de botones
        self.btn_encender1.config(state="normal")
        self.btn_apagar.config(state="disabled")
        self.btn_tomar_foto.config(state="disabled")
        
        self.label_estado1.config(
            text="Estado: Cámara apagada",
            fg="#7f8c8d"
        )
        
    def reconocer_rostro(self):
        """Reconocer rostro comparando con la última foto guardada"""
        
        # Verificar que existe foto guardada
        if not self.ultima_foto_guardada or not os.path.exists(self.ultima_foto_guardada):
            self.label_resultado.config(
                text="⚠ ADVERTENCIA ⚠\nNo hay foto de referencia guardada.\nPor favor, tome una foto primero en el Apartado 1.",
                bg="#f39c12",
                fg="white"
            )
            messagebox.showwarning(
                "Advertencia",
                "No hay ninguna foto guardada.\n\nPrimero debe tomar una foto en el Apartado 1."
            )
            return
        
        # Verificar que hay un frame actual (cámara debe haber estado encendida)
        if self.frame_actual is None:
            self.label_resultado.config(
                text="⚠ ADVERTENCIA ⚠\nDebe encender la cámara primero\npara capturar un rostro actual.",
                bg="#f39c12",
                fg="white"
            )
            messagebox.showwarning(
                "Advertencia",
                "Debe encender la cámara y capturar un rostro actual antes de reconocer."
            )
            return
        
        try:
            # Cargar imagen de referencia
            img_referencia = cv2.imread(self.ultima_foto_guardada)
            img_actual = self.frame_actual.copy()
            
            # Realizar reconocimiento
            if USAR_FACE_RECOGNITION:
                resultado = self.reconocer_con_face_recognition(img_referencia, img_actual)
            else:
                resultado = self.reconocer_con_orb(img_referencia, img_actual)
            
            # Mostrar resultado
            if resultado:
                self.label_resultado.config(
                    text="✓ ACCESO CORRECTO ✓\n\nRostro coincide con la foto guardada",
                    bg="#27ae60",
                    fg="white"
                )
                self.label_estado2.config(
                    text="Resultado: Reconocimiento exitoso - Es la misma persona",
                    fg="#27ae60"
                )
            else:
                self.label_resultado.config(
                    text="✗ NO ES LA MISMA PERSONA ✗\n\nEl rostro NO coincide con la foto guardada",
                    bg="#e74c3c",
                    fg="white"
                )
                self.label_estado2.config(
                    text="Resultado: Rostros diferentes - Acceso denegado",
                    fg="#e74c3c"
                )
                
        except Exception as e:
            messagebox.showerror(
                "Error de Reconocimiento",
                f"Error al procesar el reconocimiento facial.\n\nError: {str(e)}"
            )
            self.label_resultado.config(
                text="⚠ ERROR ⚠\nNo se pudo realizar el reconocimiento",
                bg="#95a5a6",
                fg="white"
            )
            
    def reconocer_con_face_recognition(self, img_referencia, img_actual):
        """Reconocimiento usando la librería face_recognition"""
        try:
            # Convertir BGR a RGB
            rgb_referencia = cv2.cvtColor(img_referencia, cv2.COLOR_BGR2RGB)
            rgb_actual = cv2.cvtColor(img_actual, cv2.COLOR_BGR2RGB)
            
            # Obtener encodings
            encodings_referencia = face_recognition.face_encodings(rgb_referencia)
            encodings_actual = face_recognition.face_encodings(rgb_actual)
            
            if len(encodings_referencia) == 0:
                messagebox.showwarning(
                    "Advertencia",
                    "No se detectó ningún rostro en la foto de referencia."
                )
                return False
            
            if len(encodings_actual) == 0:
                messagebox.showwarning(
                    "Advertencia",
                    "No se detectó ningún rostro en la imagen actual.\nAsegúrese de estar frente a la cámara."
                )
                return False
            
            # Comparar rostros
            encoding_ref = encodings_referencia[0]
            encoding_act = encodings_actual[0]
            
            resultados = face_recognition.compare_faces([encoding_ref], encoding_act, tolerance=0.6)
            
            return resultados[0]
            
        except Exception as e:
            print(f"Error en reconocimiento face_recognition: {e}")
            raise
            
    def reconocer_con_orb(self, img_referencia, img_actual):
        """
        Reconocimiento facial mejorado usando:
        1. Detección de rostros con Haar Cascades
        2. Comparación de histogramas del rostro
        3. ORB features en la región facial
        4. Similitud estructural (SSIM)
        """
        try:
            # Cargar clasificador Haar Cascade para detección de rostros
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            face_cascade = cv2.CascadeClassifier(cascade_path)
            
            # Convertir a escala de grises
            gray_ref = cv2.cvtColor(img_referencia, cv2.COLOR_BGR2GRAY)
            gray_act = cv2.cvtColor(img_actual, cv2.COLOR_BGR2GRAY)
            
            # Detectar rostros
            rostros_ref = face_cascade.detectMultiScale(gray_ref, 1.3, 5)
            rostros_act = face_cascade.detectMultiScale(gray_act, 1.3, 5)
            
            # Verificar que se detectaron rostros
            if len(rostros_ref) == 0:
                messagebox.showwarning(
                    "Advertencia",
                    "No se detectó ningún rostro en la foto de referencia.\nAsegúrese de que el rostro sea visible."
                )
                return False
            
            if len(rostros_act) == 0:
                messagebox.showwarning(
                    "Advertencia",
                    "No se detectó ningún rostro en la imagen actual.\nAsegúrese de estar frente a la cámara."
                )
                return False
            
            # Obtener el rostro más grande (asumiendo que es el principal)
            x_ref, y_ref, w_ref, h_ref = max(rostros_ref, key=lambda r: r[2] * r[3])
            x_act, y_act, w_act, h_act = max(rostros_act, key=lambda r: r[2] * r[3])
            
            # Extraer regiones de rostro
            rostro_ref = gray_ref[y_ref:y_ref+h_ref, x_ref:x_ref+w_ref]
            rostro_act = gray_act[y_act:y_act+h_act, x_act:x_act+w_act]
            
            # Redimensionar rostros al mismo tamaño para comparación
            tamaño_comun = (200, 200)
            rostro_ref_resized = cv2.resize(rostro_ref, tamaño_comun)
            rostro_act_resized = cv2.resize(rostro_act, tamaño_comun)
            
            # === MÉTODO 1: Comparación de histogramas ===
            hist_ref = cv2.calcHist([rostro_ref_resized], [0], None, [256], [0, 256])
            hist_act = cv2.calcHist([rostro_act_resized], [0], None, [256], [0, 256])
            
            cv2.normalize(hist_ref, hist_ref, 0, 1, cv2.NORM_MINMAX)
            cv2.normalize(hist_act, hist_act, 0, 1, cv2.NORM_MINMAX)
            
            correlacion_hist = cv2.compareHist(hist_ref, hist_act, cv2.HISTCMP_CORREL)
            print(f"Correlación de histogramas: {correlacion_hist:.3f}")
            
            # === MÉTODO 2: ORB en región facial ===
            orb = cv2.ORB_create(nfeatures=500)
            kp_ref, desc_ref = orb.detectAndCompute(rostro_ref_resized, None)
            kp_act, desc_act = orb.detectAndCompute(rostro_act_resized, None)
            
            orb_score = 0
            if desc_ref is not None and desc_act is not None:
                bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
                matches = bf.match(desc_ref, desc_act)
                buenos_matches = [m for m in matches if m.distance < 50]
                orb_score = len(buenos_matches) / max(len(desc_ref), len(desc_act))
                print(f"ORB score: {orb_score:.3f} ({len(buenos_matches)} matches)")
            
            # === MÉTODO 3: Similitud estructural (SSIM básica) ===
            # Normalizar imágenes
            rostro_ref_norm = cv2.equalizeHist(rostro_ref_resized)
            rostro_act_norm = cv2.equalizeHist(rostro_act_resized)
            
            # Calcular diferencia absoluta
            diferencia = cv2.absdiff(rostro_ref_norm, rostro_act_norm)
            similitud_pixel = 1.0 - (np.mean(diferencia) / 255.0)
            print(f"Similitud de píxeles: {similitud_pixel:.3f}")
            
            # === DECISIÓN FINAL: Combinar todos los métodos ===
            # Pesos para cada método
            peso_hist = 0.3
            peso_orb = 0.4
            peso_pixel = 0.3
            
            puntuacion_final = (
                correlacion_hist * peso_hist +
                orb_score * peso_orb +
                similitud_pixel * peso_pixel
            )
            
            print(f"Puntuación final: {puntuacion_final:.3f}")
            
            # Umbral: 0.6 o superior indica que es la misma persona
            umbral_reconocimiento = 0.55
            
            es_misma_persona = puntuacion_final >= umbral_reconocimiento
            
            # Mensaje de debug para el usuario
            mensaje_debug = f"Análisis facial:\n"
            mensaje_debug += f"• Histograma: {correlacion_hist:.2%}\n"
            mensaje_debug += f"• Características ORB: {orb_score:.2%}\n"
            mensaje_debug += f"• Similitud estructural: {similitud_pixel:.2%}\n"
            mensaje_debug += f"• Puntuación total: {puntuacion_final:.2%}"
            print(mensaje_debug)
            
            return es_misma_persona
            
        except Exception as e:
            print(f"Error en reconocimiento facial: {e}")
            import traceback
            traceback.print_exc()
            raise
            
    def cerrar_aplicacion(self):
        """Cerrar la aplicación y liberar recursos"""
        self.apagar_camara()
        self.ventana.destroy()


def main():
    """Función principal"""
    ventana = tk.Tk()
    app = AplicacionReconocimientoFacial(ventana)
    ventana.mainloop()


if __name__ == "__main__":
    main()
