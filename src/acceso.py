import cv2
import os
import numpy as np
from collections import deque
import time

# =============================================
#     RUTAS DEL PROYECTO
# =============================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "modelo_lbph.xml")
CASCADE_PATH = os.path.join(os.path.dirname(__file__), "haarcascade_frontalface_default.xml")
DATA_DIR = os.path.join(BASE_DIR, "data")

# =============================================
#     LOGS
# =============================================
LOG_DIR = os.path.join(BASE_DIR, "logs")
LOG_FILE = os.path.join(LOG_DIR, "anomalias.log")
os.makedirs(LOG_DIR, exist_ok=True)

# =============================================
#     LEER NOMBRES DE USUARIOS
# =============================================
nombres = {}
for i, carpeta in enumerate(os.listdir(DATA_DIR)):
    ruta = os.path.join(DATA_DIR, carpeta)
    if os.path.isdir(ruta):
        nombres[i] = carpeta.replace("_", " ").title()

# =============================================
#     PREPROCESAMIENTO
# =============================================
def preprocess_frame(frame):
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gris = cv2.GaussianBlur(gris, (5, 5), 0)
    gris = cv2.equalizeHist(gris)
    return gris

# =============================================
#     REGISTRO DE EVENTOS
# =============================================
def registrar_evento(usuario, evento):
    fecha = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"{fecha} | Usuario: {usuario} | {evento}\n")

# =============================================
#     CONFIGURACIONES
# =============================================
UMBRAL = 80

VENTANA_SEGUNDOS = 60
REPETICIONES_MIRADA_LATERAL = 3
REPETICIONES_MULTI_ROSTROS = 3
REPETICIONES_CELULAR = 3

LADO_IZQ = 0.30
LADO_DER = 0.70
BORDE_INFERIOR = 0.70

hist_mirada_lateral = deque(maxlen=50)
hist_multi_rostros = deque(maxlen=50)
hist_celular = deque(maxlen=50)

# =============================================
#     CONTROL DE REGISTRO (ANTI-DUPLICADOS)
# =============================================
evento_mirada_registrado = False
evento_multi_rostro_registrado = False
evento_celular_registrado = False

# =============================================
#     USUARIO PERSISTENTE
# =============================================
usuario_identificado = "No identificado"

# =============================================
#     FUNCIÓN PRINCIPAL
# =============================================
def iniciar():
    global evento_mirada_registrado
    global evento_multi_rostro_registrado
    global evento_celular_registrado
    global usuario_identificado

    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    reconocedor = cv2.face.LBPHFaceRecognizer_create()
    reconocedor.read(MODEL_PATH)

    cam = cv2.VideoCapture(0)
    print("[INFO] Sistema SAVIA-Ev iniciado.")
    print("[INFO] Presione ESC para salir.")

    try:
        while True:
            ret, frame = cam.read()
            if not ret:
                print("[ERROR] No se puede acceder a la cámara.")
                break

            gris = preprocess_frame(frame)
            caras = face_cascade.detectMultiScale(
                gris, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80)
            )

            ahora = time.time()
            alto, ancho = frame.shape[:2]

            # -------- VARIAS PERSONAS --------
            if len(caras) > 1:
                hist_multi_rostros.append(ahora)

            # Limpiar historiales
            for hist in (hist_mirada_lateral, hist_multi_rostros, hist_celular):
                while hist and (ahora - hist[0] > VENTANA_SEGUNDOS):
                    hist.popleft()

            if len(caras) == 0:
                cv2.putText(
                    frame, "NO SE DETECTA ROSTRO",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

            # -------- RECONOCIMIENTO --------
            for (x, y, w, h) in caras:
                rostro = gris[y:y+h, x:x+w]
                rostro = cv2.resize(rostro, (200, 200))
                rostro = cv2.equalizeHist(rostro)

                etiqueta, confianza = reconocedor.predict(rostro)
                porcentaje = max(0, 100 - confianza)

                if confianza < UMBRAL:
                    usuario_identificado = nombres.get(etiqueta, "Desconocido")
                    acceso_final = True
                else:
                    acceso_final = False

                centro_x = (x + w / 2) / float(ancho)
                centro_y = (y + h / 2) / float(alto)

                if centro_x < LADO_IZQ or centro_x > LADO_DER:
                    hist_mirada_lateral.append(ahora)

                if centro_y > BORDE_INFERIOR:
                    hist_celular.append(ahora)

                color = (0, 255, 0) if acceso_final else (0, 0, 255)
                estado = "PERMITIDO" if acceso_final else "DENEGADO"

                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, f"{estado} {porcentaje:.1f}%",
                            (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.putText(frame, usuario_identificado,
                            (x, y + h + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

            # =============================================
            #     ALERTAS + LOG (ETIQUETADAS)
            # =============================================
            linea = 60

            if len(hist_mirada_lateral) >= REPETICIONES_MIRADA_LATERAL:
                cv2.putText(frame, "ALERTA: MIRADAS LATERALES",
                            (10, linea), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                linea += 30

                if not evento_mirada_registrado and usuario_identificado != "No identificado":
                    registrar_evento(usuario_identificado, "ALERTA: MIRADAS LATERALES")
                    evento_mirada_registrado = True
            else:
                evento_mirada_registrado = False

            if len(hist_multi_rostros) >= REPETICIONES_MULTI_ROSTROS:
                cv2.putText(frame, "ALERTA: VARIAS PERSONAS",
                            (10, linea), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
                linea += 30

                if not evento_multi_rostro_registrado and usuario_identificado != "No identificado":
                    registrar_evento(usuario_identificado, "ALERTA: VARIAS PERSONAS EN CUADRO")
                    evento_multi_rostro_registrado = True
            else:
                evento_multi_rostro_registrado = False

            if len(hist_celular) >= REPETICIONES_CELULAR:
                cv2.putText(frame, "ALERTA: POSIBLE USO DE CELULAR",
                            (10, linea), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2)

                if not evento_celular_registrado and usuario_identificado != "No identificado":
                    registrar_evento(usuario_identificado, "ALERTA: POSIBLE USO DE DISPOSITIVO MOVIL")
                    evento_celular_registrado = True
            else:
                evento_celular_registrado = False

            cv2.imshow("Control de Acceso - SAVIA-Ev", frame)

            if cv2.waitKey(1) & 0xFF == 27:
                break

    except KeyboardInterrupt:
        print("\n[INFO] Programa detenido por el usuario.")

    cam.release()
    cv2.destroyAllWindows()
    print("[INFO] Cámara liberada correctamente.")

# =============================================
#     INICIO
# =============================================
if __name__ == "__main__":
    iniciar()
