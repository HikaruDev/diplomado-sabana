"""Seguridad de las herramientas externas. No modificar durante la práctica."""

import asyncio
import json

from langchain.agents.middleware import wrap_tool_call
from langchain_core.messages import ToolMessage

LECTURA = {
    "GMAIL_FETCH_EMAILS",
    "GOOGLECALENDAR_EVENTS_LIST",
    "GOOGLECALENDAR_FIND_FREE_SLOTS",
}
ESCRITURA = {
    "GMAIL_CREATE_EMAIL_DRAFT",
    "GMAIL_SEND_EMAIL",
    "GOOGLECALENDAR_CREATE_EVENT",
}
cerrojo = asyncio.Lock()  # Una confirmación en consola a la vez.


def ocultar_secretos(valor):
    campos = ("token", "secret", "password", "api_key", "authorization", "headers")
    if isinstance(valor, dict):
        return {
            k: "[oculto]"
            if any(c in k.lower() for c in campos)
            else ocultar_secretos(v)
            for k, v in valor.items()
        }
    if isinstance(valor, list):
        return [ocultar_secretos(v) for v in valor]
    return valor


def crear_confirmacion():
    acciones = []
    rechazado = False

    @wrap_tool_call
    async def confirmar(request, handler):
        nonlocal rechazado
        llamada = request.tool_call
        nombre = llamada["name"].upper()
        print("MCP B:", nombre)
        if nombre in LECTURA:
            return await handler(request)

        # Solo se autorizan las operaciones de escritura conocidas.
        async with cerrojo:
            if nombre not in ESCRITURA or rechazado:
                permiso = ""
            else:
                print("Acción:", nombre)
                print(
                    json.dumps(
                        ocultar_secretos(llamada["args"]), ensure_ascii=False, indent=2
                    )
                )
                try:
                    permiso = await asyncio.to_thread(input, "¿Autorizar? Escribe SI: ")
                except (EOFError, OSError):
                    permiso = ""
            if permiso.strip() != "SI":
                rechazado = True
                acciones.append(f"{nombre}: no autorizado")
                return ToolMessage(
                    content="Acción rechazada. No se ejecutó.",
                    tool_call_id=llamada["id"],
                    status="error",
                )
            respuesta = await handler(request)
            acciones.append(f"{nombre}: {getattr(respuesta, 'content', respuesta)}")
            return respuesta

    return confirmar, acciones
