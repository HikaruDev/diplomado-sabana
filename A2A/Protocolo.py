"""Recibir una solicitud A2A, ejecutar el grafo y devolver la respuesta."""
from urllib.parse import urlparse

import uvicorn
from starlette.applications import Starlette
from a2a.helpers import get_message_text, new_text_message
from a2a.types import AgentCard, AgentCapabilities, AgentInterface, AgentSkill
from a2a.server.agent_execution import AgentExecutor
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes


# 1. Adaptador requerido por el SDK A2A: conecta el mensaje con nuestro grafo.
class Ejecutor(AgentExecutor):
    def __init__(self, grafo):
        self.grafo = grafo

    async def execute(self, context, event_queue):
        estado = {
            'prompt_usuario': get_message_text(context.message),
            'especializado': '',
            'respuesta': ''
        }
        resultado = await self.grafo.ainvoke(estado, config={'recursion_limit': 12})
        respuesta = new_text_message(resultado['respuesta'])
        await event_queue.enqueue_event(respuesta)

    async def cancel(self, context, event_queue):
        # El SDK exige este método; esta versión no ofrece cancelación de tareas.
        raise NotImplementedError('Cancelación no disponible.')


# 2. Publicar la identidad del agente y conectar las rutas oficiales A2A.
def crear_aplicacion(grafo, nombre, descripcion, url, habilidades):
    skills = []
    for identificador, titulo, detalle in habilidades:
        skills.append(AgentSkill(
            id=identificador, name=titulo, description=detalle, tags=[identificador]))

    tarjeta = AgentCard(
        name=nombre,
        description=descripcion,
        version='1.0.0',
        skills=skills,
        default_input_modes=['text/plain'],
        default_output_modes=['text/plain'],
        capabilities=AgentCapabilities(streaming=False),
        supported_interfaces=[AgentInterface(
            url=url, protocol_binding='JSONRPC', protocol_version='1.0')]
    )
    manejador = DefaultRequestHandler(
        agent_executor=Ejecutor(grafo),
        task_store=InMemoryTaskStore(),
        agent_card=tarjeta
    )
    rutas = create_agent_card_routes(tarjeta)
    rutas += create_jsonrpc_routes(manejador, '/')
    return Starlette(routes=rutas)


# 3. Iniciar el servidor en la dirección configurada.
def servir(grafo, nombre, descripcion, url, habilidades):
    direccion = urlparse(url)
    if direccion.scheme != 'http' or not direccion.hostname or not direccion.port:
        raise ValueError('La URL debe tener el formato http://host:puerto.')
    if direccion.path not in ('', '/'):
        raise ValueError('La URL del agente no debe incluir una ruta.')
    app = crear_aplicacion(grafo, nombre, descripcion, url, habilidades)
    uvicorn.run(app, host=direccion.hostname, port=direccion.port)
