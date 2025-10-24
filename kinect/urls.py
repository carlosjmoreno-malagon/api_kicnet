# en alojamiento/urls.py

from django.urls import path
from .views import (
    BacheView,
    GrietaLongitudinalView,
    PielCocodriloView,
    FisuraBordeView,
    FallaPorBloqueView,
    GrietaTransversalView,
    PingView,
    EvaluarConModeloView, # La nueva vista
    EvaluarConKinectView
)

urlpatterns = [
    # --- SISTEMA 1: RUTAS ORIGINALES DE CAPTURA CON KINECT ---
    path("sensor/bache/", BacheView.as_view(), name="capturar_bache"),
    path("sensor/grieta-longitudinal/", GrietaLongitudinalView.as_view(), name="capturar_grieta_longitudinal"),
    path("sensor/piel-cocodrilo/", PielCocodriloView.as_view(), name="capturar_piel_cocodrilo"),
    path("sensor/fisura-borde/", FisuraBordeView.as_view(), name="capturar_fisura_borde"),
    path("sensor/falla-por-bloque/", FallaPorBloqueView.as_view(), name="capturar_falla_por_bloque"),
    path("sensor/grieta-transversal/", GrietaTransversalView.as_view(), name="capturar_grieta_transversal"),
    # --- SISTEMA 2: NUEVA RUTA INDEPENDIENTE PARA EL MODELO DE IA ---
    path("modelo/evaluar/", EvaluarConModeloView.as_view(), name="evaluar_modelo"),

    # --- RUTA DE UTILIDAD ---
    path("ping/", PingView.as_view(), name="ping"),
    path('kinect/evaluar/', EvaluarConKinectView.as_view(), name='evaluar_con_kinect'),
]
