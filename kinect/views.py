# tu_app/views.py
import csv
import io
import zipfile
import base64
import requests
import freenect
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from django.http import HttpResponse, JsonResponse
from django.conf import settings
from rest_framework.views import APIView
from rest_framework.parsers import MultiPartParser, FormParser
import pandas as pd

# ==============================================================================
# NUEVAS IMPORTACIONES PARA GRADIO_CLIENT
# ==============================================================================
import os
import tempfile
from gradio_client import Client, handle_file

# Asumiendo que ping_service.py existe en la misma carpeta
try:
    from .ping_service import PingService
except ImportError:
    class PingService:
        def __init__(self, host):
            pass
        def is_reachable(self):
            return False

# ==============================================================================
# FUNCIÓN DE AYUDA MODIFICADA PARA USAR GRADIO_CLIENT
# Esta función ahora usa la librería oficial de Gradio para comunicarse con el modelo.
# ==============================================================================
def llamar_api_gradio_client(csv_filepath, patologia_label):
    """
    Se conecta al Space de Hugging Face usando gradio_client y predice la gravedad.

    Args:
        csv_filepath (str): La ruta al archivo CSV temporal guardado en el disco.
        patologia_label (str): El tipo de patología a evaluar.

    Returns:
        dict: Un diccionario con la predicción o un error.
    """
    space_id = getattr(settings, "HUGGINGFACE_SPACE_ID", None)
    api_token = getattr(settings, "HUGGINGFACE_API_TOKEN", None)
    print(f"DEBUG: Conectando a Space '{space_id}' con el token: '{api_token}'")

    if not space_id:
        return {"error": "El ID del Space de Hugging Face no está configurado en settings.py."}

    try:
        # Se conecta al cliente de Gradio. Usa el token si está disponible.
        client = Client(space_id, hf_token=api_token)

        # Realiza la predicción enviando la ruta del archivo y el label de la patología
        result = client.predict(
            archivo_csv=handle_file(csv_filepath),
            patologia=patologia_label,
            api_name="/predict"
        )

        # La respuesta de gradio_client suele ser un diccionario o una estructura de datos
        # que debemos adaptar a lo que nuestra API espera devolver.
        # Asumimos que 'result' puede tener una clave 'label' o similar.
        # Si la respuesta es más compleja, ajusta esta parte según lo que imprima `print(result)`.
        if isinstance(result, dict) and "label" in result:
             # Si devuelve confianza u otros datos, puedes extraerlos aquí.
            confianza = result.get("confidences")
            return {
                "prediccion_gravedad": result["label"],
                "confianza": confianza
            }
        else:
            # Si la respuesta no es como esperamos, la devolvemos tal cual para depuración.
            return {"respuesta_modelo": result}

    except Exception as e:
        print(f"Error al conectar con el modelo de Gradio: {e}")
        return {"error": f"Error de comunicación con el servicio de IA: {str(e)}"}


# ==============================================================================
# VISTA MODIFICADA PARA TRABAJAR CON LA NUEVA FUNCIÓN
# Ahora guarda un archivo temporal para que gradio_client pueda usarlo.
# ==============================================================================
class EvaluarConModeloView(APIView):
    """
    Recibe un archivo CSV y una patología, lo envía al modelo en Hugging Face
    para predecir la gravedad, y devuelve un resultado JSON.
    """
    parser_classes = (MultiPartParser, FormParser)

    def post(self, request, *args, **kwargs):
        archivo_csv = request.FILES.get('archivo_csv')
        patologia = request.data.get('patologia')

        if not archivo_csv:
            return JsonResponse({"error": "Se requiere el campo 'archivo_csv' en la petición."}, status=400)
        if not patologia:
            return JsonResponse({"error": "Se requiere el campo 'patologia' en la petición."}, status=400)

        # CRÍTICO: Se crea un archivo temporal para que gradio_client pueda leerlo
        temp_file_path = None
        try:
            # Crear un archivo temporal con la extensión .csv
            with tempfile.NamedTemporaryFile(delete=False, mode='w+', suffix='.csv', encoding='utf-8') as temp_f:
                # Escribir el contenido del archivo subido al archivo temporal
                temp_f.write(archivo_csv.read().decode('utf-8'))
                temp_file_path = temp_f.name

            # Llamar a la nueva función de ayuda con la ruta del archivo temporal
            resultado = llamar_api_gradio_client(temp_file_path, patologia)

            return JsonResponse(resultado)

        except Exception as e:
            # Manejo de errores generales durante el proceso
            return JsonResponse({"error": f"Ocurrió un error inesperado: {str(e)}"}, status=500)

        finally:
            # CRÍTICO: Asegurarse de que el archivo temporal se elimine siempre,
            # incluso si ocurre un error.
            if temp_file_path and os.path.exists(temp_file_path):
                os.remove(temp_file_path)


# ==============================================================================
# TU CÓDIGO ORIGINAL - NO NECESITA CAMBIOS
# El resto de tus vistas y clases base permanecen intactas.
# ==============================================================================
class KinectBaseView(APIView):
    def capturar_depth(self):
        try:
            depth, _ = freenect.sync_get_depth()
            if depth is None:
                return np.zeros((480, 640), dtype=np.uint16)
            return depth
        except (TypeError, NameError):
            print("ADVERTENCIA: Falla al iniciar freenect. Usando matriz de ceros.")
            return np.zeros((480, 640), dtype=np.uint16)

    def procesar_depth_data(self, depth, patch_size=16):
        h, w = depth.shape
        parches = {}
        for i in range(0, h, patch_size):
            for j in range(0, w, patch_size):
                parche = depth[i:i+patch_size, j:j+patch_size].flatten()
                prof_media = parche.mean() / 1000.0
                prof_std = parche.std() / 1000.0
                prof_min = parche.min() / 1000.0
                prof_max = parche.max() / 1000.0
                prof_range = prof_max - prof_min
                parches[(i//patch_size, j//patch_size)] = (prof_media, prof_std, prof_min, prof_max, prof_range)
        return parches

    def generar_grafica_3d(self, depth):
        h, w = depth.shape
        x, y = np.arange(0, w), np.arange(0, h)
        X, Y = np.meshgrid(x, y); Z = depth / 1000.0
        fig = plt.figure(figsize=(10, 7)); ax = fig.add_subplot(111, projection='3d')
        ax.plot_surface(X, Y, Z, cmap="viridis")
        ax.set_xlabel("Ancho (px)"); ax.set_ylabel("Alto (px)"); ax.set_zlabel("Profundidad (m)")
        ax.set_title("Mapa de Profundidad 3D")
        img_buffer = io.BytesIO(); plt.savefig(img_buffer, format="png")
        img_buffer.seek(0); plt.close(fig)
        return img_buffer

    def exportar_csv(self, mediciones, gravedad):
        csv_buffer = io.StringIO()
        writer = csv.writer(csv_buffer)
        writer.writerow(["Patch", "Profundidad Media", "Desviación Estándar", "Mínimo", "Máximo", "Rango", "Gravedad"])
        for k, v in mediciones.items():
            writer.writerow([str(k), *v, gravedad])
        csv_buffer.seek(0)
        return csv_buffer

    def generar_zip(self, depth, mediciones, tipo_patologia, gravedad):
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w") as zip_file:
            img_buffer = self.generar_grafica_3d(depth)
            zip_file.writestr(f"{tipo_patologia}_grafica_3d.png", img_buffer.getvalue())
            csv_buffer = self.exportar_csv(mediciones, gravedad)
            zip_file.writestr(f"{tipo_patologia}_mediciones.csv", csv_buffer.getvalue())
        zip_buffer.seek(0)
        return zip_buffer

class BacheView(KinectBaseView):
    def post(self, request):
        data = request.data
        gravedad = data.get("gravedad", "No especificada")
        depth = self.capturar_depth()
        mediciones = self.procesar_depth_data(depth)
        zip_buffer = self.generar_zip(depth, mediciones, "bache", gravedad)
        response = HttpResponse(zip_buffer.getvalue(), content_type="application/zip")
        response["Content-Disposition"] = 'attachment; filename="bache_datos.zip"'
        return response

class GrietaLongitudinalView(KinectBaseView):
    def post(self, request):
        data = request.data
        gravedad = data.get("gravedad", "No especificada")
        depth = self.capturar_depth()
        mediciones = self.procesar_depth_data(depth)
        zip_buffer = self.generar_zip(depth, mediciones, "grieta_longitudinal", gravedad)
        response = HttpResponse(zip_buffer.getvalue(), content_type="application/zip")
        response["Content-Disposition"] = 'attachment; filename="grieta_longitudinal_datos.zip"'
        return response

# ... (El resto de tus vistas como PielCocodriloView, FisuraBordeView, etc., siguen aquí sin cambios)

class PielCocodriloView(KinectBaseView):
    def post(self, request):
        data = request.data
        gravedad = data.get("gravedad", "No especificada")
        depth = self.capturar_depth()
        mediciones = self.procesar_depth_data(depth)
        zip_buffer = self.generar_zip(depth, mediciones, "piel_cocodrilo", gravedad)
        response = HttpResponse(zip_buffer.getvalue(), content_type="application/zip")
        response["Content-Disposition"] = 'attachment; filename="piel_cocodrilo_datos.zip"'
        return response

class FisuraBordeView(KinectBaseView):
    def post(self, request):
        data = request.data
        gravedad = data.get("gravedad", "No especificada")
        depth = self.capturar_depth()
        mediciones = self.procesar_depth_data(depth)
        zip_buffer = self.generar_zip(depth, mediciones, "fisura_borde", gravedad)
        response = HttpResponse(zip_buffer.getvalue(), content_type="application/zip")
        response["Content-Disposition"] = 'attachment; filename="fisura_borde_datos.zip"'
        return response

class FallaPorBloqueView(KinectBaseView):
    def post(self, request):
        data = request.data
        gravedad = data.get("gravedad", "No especificada")
        depth = self.capturar_depth()
        mediciones = self.procesar_depth_data(depth)
        zip_buffer = self.generar_zip(depth, mediciones, "falla_por_bloque", gravedad)
        response = HttpResponse(zip_buffer.getvalue(), content_type="application/zip")
        response["Content-Disposition"] = 'attachment; filename="falla_por_bloque_datos.zip"'
        return response

class GrietaTransversalView(KinectBaseView):
    def post(self, request):
        data = request.data
        gravedad = data.get("gravedad", "No especificada")
        depth = self.capturar_depth()
        mediciones = self.procesar_depth_data(depth)
        zip_buffer = self.generar_zip(depth, mediciones, "grieta_transversal", gravedad)
        response = HttpResponse(zip_buffer.getvalue(), content_type="application/zip")
        response["Content-Disposition"] = 'attachment; filename="grieta_transversal_datos.zip"'
        return response

class PingView(APIView):
    def get(self, request):
        host = request.GET.get("host", "8.8.8.8")
        ping_service = PingService(host)
        connected = ping_service.is_reachable()
        return JsonResponse({"connected": connected})
class EvaluarConKinectView(KinectBaseView):
    """
    Activa el Kinect, genera un CSV con las mediciones y lo envía al modelo
    para predecir la gravedad, devolviendo un resultado JSON.
    """
    def get(self, request, *args, **kwargs):
        # 1. Obtener la patología de los parámetros de la URL
        patologia = request.GET.get('patologia')
        if not patologia:
            return JsonResponse({"error": "Se requiere el parámetro 'patologia' en la URL (ej: ?patologia=baches)."}, status=400)

        temp_file_path = None
        try:
            # 2. Capturar y procesar datos del Kinect usando los métodos heredados
            print("Iniciando captura de datos del sensor Kinect...")
            depth_data = self.capturar_depth()
            print("Procesando datos de profundidad para obtener mediciones...")
            mediciones = self.procesar_depth_data(depth_data)

            # 3. Generar el contenido del CSV en memoria
            print("Generando archivo CSV en memoria...")
            # La función `exportar_csv` necesita un valor para 'gravedad', pero para la predicción
            # no lo tenemos. Le pasamos un placeholder como "a_evaluar".
            csv_buffer = self.exportar_csv(mediciones, "a_evaluar")

            # 4. Guardar el CSV en un archivo temporal para que gradio_client lo pueda leer
            with tempfile.NamedTemporaryFile(delete=False, mode='w+', newline='', suffix='.csv', encoding='utf-8') as temp_f:
                temp_f.write(csv_buffer.getvalue())
                temp_file_path = temp_f.name
            
            print(f"Archivo temporal creado en: {temp_file_path}")

            # 5. Llamar a la API de Hugging Face con la ruta del archivo temporal
            print(f"Enviando datos para evaluación de patología: {patologia}")
            resultado = llamar_api_gradio_client(temp_file_path, patologia)

            return JsonResponse(resultado)

        except Exception as e:
            # Manejo de errores generales
            print(f"ERROR INESPERADO: {e}")
            return JsonResponse({"error": f"Ocurrió un error inesperado durante el proceso: {str(e)}"}, status=500)

        finally:
            # 6. CRÍTICO: Asegurarse de eliminar siempre el archivo temporal
            if temp_file_path and os.path.exists(temp_file_path):
                print(f"Eliminando archivo temporal: {temp_file_path}")
                os.remove(temp_file_path)
