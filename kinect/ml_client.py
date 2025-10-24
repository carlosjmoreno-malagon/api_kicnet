# en tu_app/ml_client.py

from gradio_client import Client, handle_file
from django.conf import settings
import os

class HuggingFaceClientAPI:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(HuggingFaceClientAPI, cls).__new__(cls)
            cls._instance.client = None
            cls._instance._connect()
        return cls._instance

    def _connect(self):
        space_id = getattr(settings, "HUGGINGFACE_SPACE_ID", None)
        hf_token = getattr(settings, "HUGGINGFACE_API_TOKEN", None)

        if not space_id or "TU-USUARIO" in space_id:
            print("ADVERTENCIA: HUGGINGFACE_SPACE_ID no está configurado en settings.py.")
            return

        print(f"Estableciendo conexión con el Space de Hugging Face: {space_id}...")
        try:
            self.client = Client(space_id, hf_token=hf_token)
            print(">>> Conexión con Hugging Face establecida exitosamente. <<<")
        except Exception as e:
            print(f"!!! ERROR CRÍTICO al conectar con Hugging Face: {e}")

    def predecir(self, csv_buffer, patologia_label):
        if self.client is None:
            return {"error": "El cliente de predicción no está disponible."}
            
        try:
            csv_buffer.seek(0)
            
            # handle_file funciona con buffers en memoria si le das un nombre
            # Lo guardamos temporalmente para que handle_file lo lea
            temp_file_path = "temp_prediction_file.csv"
            with open(temp_file_path, 'w') as f:
                f.write(csv_buffer.read())

            # Los nombres de los argumentos deben coincidir EXACTAMENTE con los de tu función en app.py
            # Revisa tu app.py. Si los argumentos son "archivo_csv" y "patologia", úsalos aquí.
            result = self.client.predict(
                archivo_csv=handle_file(temp_file_path),
                patologia=patologia_label,
                api_name="/predict"
            )
            
            os.remove(temp_file_path) # Limpiar el archivo temporal
            
            # El resultado de client.predict es directamente la salida de la función de Gradio
            if isinstance(result, str) and "Error" in result:
                 return {"error": result}
            elif isinstance(result, str): # Si la salida es solo texto
                 return {"prediccion_gravedad": result.split("**")[-2].strip()}
            elif isinstance(result, dict): # Si la salida es un diccionario de confianzas
                mejor_clase = max(result, key=result.get)
                return {"prediccion_gravedad": mejor_clase, "confianzas": result}
            
            return {"error": "Formato de respuesta desconocido de la API."}

        except Exception as e:
            return {"error": f"Error durante la predicción con la API externa: {e}"}

# Instancia única que será importada por otras partes de la aplicación
hf_client_instance = HuggingFaceClientAPI()
