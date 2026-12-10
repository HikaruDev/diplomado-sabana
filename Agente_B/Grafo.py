from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from Configuracion import modelo
from Agente_B.Especialistas.Correo import correo
from Agente_B.Especialistas.Calendario import calendario


# 1. Estado compartido por los nodos del grafo.
class Estado(TypedDict):
    prompt_usuario: str
    especializado: str
    respuesta: str


# 2. Instrucciones del orquestador B.
METAPROMPT = """
TODO: distinguir solicitudes para CORREO y CALENDARIO.
TODO: pedir una sola etiqueta, sin explicaciones.
"""


async def orquestador(estado: Estado):
    # TODO: consultar el modelo y validar CORREO o CALENDARIO.
    raise NotImplementedError('Completar orquestador B.')


def crear_grafo(sesion_correo, sesion_calendario):
    grafo = StateGraph(Estado)
    # TODO: crear nodos CORREO y CALENDARIO usando sus especialistas.
    # TODO: conectar START con Orquestador.
    # TODO: enrutar a CORREO o CALENDARIO.
    # TODO: conectar ambos especialistas directamente con END.
    # TODO: devolver grafo.compile().
    raise NotImplementedError('Construir y compilar el grafo B.')


if __name__ == '__main__':
    from Configuracion import URL_B
    from A2A.Protocolo import servir
    from Composio_Services.Conexion import conectar
    # TODO: crear sesiones Gmail y Calendar, iniciar A2A y cerrar las sesiones.
    raise NotImplementedError('Iniciar el servidor A2A del Agente B.')
