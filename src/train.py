import cv2
import os
import numpy as np
import random

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
CASCADE = os.path.join(os.path.dirname(__file__), "haarcascade_frontalface_default.xml")
MODEL = os.path.join(BASE, "modelo_lbph.xml")

face_cascade = cv2.CascadeClassifier(CASCADE)


# ============================
#   PREPROCESAMIENTO MEJORADO
# ============================
def preprocess(img):
    """Aplica limpieza de ruido + normalización de iluminación."""
    
    # Convertir a gris
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ↓↓↓ ELIMINACIÓN DE RUIDO ↓↓↓
    gris = cv2.GaussianBlur(gris, (5, 5), 0)

    # ↓↓↓ NORMALIZACIÓN DE ILUMINACIÓN ↓↓↓
    gris = cv2.equalizeHist(gris)

    return gris


# ============================
#  AUMENTACIÓN MEJORADA
# ============================
def aumentar_imagen(img):
    """Genera variaciones adicionales del rostro para entrenamiento."""

    augmentadas = []

    # 1. Espejado
    augmentadas.append(cv2.flip(img, 1))

    # 2. Variación de brillo
    hsv = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    hsv = cv2.cvtColor(hsv, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    factor = random.randint(25, 45)
    v = cv2.add(v, factor)
    v = np.clip(v, 0, 255)
    hsv = cv2.merge((h, s, v))
    bright = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    bright = cv2.cvtColor(bright, cv2.COLOR_BGR2GRAY)
    augmentadas.append(bright)

    # 3. Desenfoque ligero
    augmentadas.append(cv2.GaussianBlur(img, (5, 5), 0))

    # 4. Contraste mejorado
    contraste = cv2.equalizeHist(img)
    augmentadas.append(contraste)

    return augmentadas


# ============================
#     ENTRENAMIENTO PRINCIPAL
# ============================
def entrenar():
    rostros = []
    etiquetas = []
    nombres = {}
    label_id = 0

    print("[INFO] Leyendo carpetas de usuarios...\n")

    for carpeta in os.listdir(DATA):
        ruta_usuario = os.path.join(DATA, carpeta)
        if not os.path.isdir(ruta_usuario):
            continue

        nombres[label_id] = carpeta.replace("_", " ").title()
        print(f"[INFO] Usuario encontrado: {nombres[label_id]}")

        for archivo in os.listdir(ruta_usuario):
            if not archivo.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            ruta_img = os.path.join(ruta_usuario, archivo)
            img = cv2.imread(ruta_img)

            if img is None:
                continue

            # === PREPROCESAMIENTO COMPLETO ===
            gris = preprocess(img)

            caras = face_cascade.detectMultiScale(
                gris, 
                scaleFactor=1.2, 
                minNeighbors=5
            )

            for (x, y, w, h) in caras:
                rostro = gris[y:y + h, x:x + w]

                # Normalización final del rostro
                rostro = cv2.resize(rostro, (200, 200))
                rostro = cv2.equalizeHist(rostro)

                # Agregar rostro original
                rostros.append(rostro)
                etiquetas.append(label_id)

                # Agregar aumentaciones
                for aug in aumentar_imagen(rostro):
                    rostros.append(aug)
                    etiquetas.append(label_id)

        label_id += 1

    print("\n[RESULTADO] Total de rostros procesados:", len(rostros))

    if len(rostros) < 6:
        print("[ERROR] Muy pocas imágenes para entrenar correctamente.")
        return

    print("[INFO] Entrenando modelo LBPH mejorado...")

    # Parámetros más robustos contra falsos positivos/negativos
    reconocedor = cv2.face.LBPHFaceRecognizer_create(
        radius=2,
        neighbors=12,
        grid_x=8,
        grid_y=8
    )

    reconocedor.train(rostros, np.array(etiquetas))
    reconocedor.write(MODEL)

    print("[OK] Modelo entrenado y guardado en:", MODEL)
    print("[INFO] Usuarios registrados:", nombres)


if __name__ == "__main__":
    entrenar()
