"""Enviar una pregunta a otro agente mediante el SDK A2A."""
import httpx
from a2a.client import A2ACardResolver, ClientConfig, create_client
from a2a.helpers import new_text_message, get_message_text
from a2a.types import Role, SendMessageRequest


async def consultar_agente(url, pregunta):
    async with httpx.AsyncClient(timeout=600.0) as http:
        # 1. Consultar la identidad y dirección del agente remoto.
        descubridor = A2ACardResolver(httpx_client=http, base_url=url)
        tarjeta = await descubridor.get_agent_card()

        # 2. Crear el cliente y el mensaje oficial A2A.
        configuracion = ClientConfig(streaming=False, httpx_client=http)
        cliente = await create_client(agent=tarjeta, client_config=configuracion)
        try:
            mensaje = new_text_message(pregunta, role=Role.ROLE_USER)
            solicitud = SendMessageRequest(message=mensaje)

            # 3. Enviar la solicitud y leer la respuesta.
            async for evento in cliente.send_message(solicitud):
                if evento.HasField('message'):
                    return get_message_text(evento.message)
            raise RuntimeError('El agente remoto no devolvió una respuesta de texto.')
        finally:
            await cliente.close()
