from Composio_Services.Conexion import ejecutar
from datetime import datetime
from zoneinfo import ZoneInfo
from Configuracion import CONFIG


async def calendario(solicitud, sesion):
    zona = CONFIG['calendario']['zona_horaria']
    ahora = datetime.now(ZoneInfo(zona)).isoformat()
    # TODO: escribir el metaprompt con fecha, zona y reglas para agendar.
    system = ''
    if not system.strip():
        raise NotImplementedError('Completar metaprompt de calendario.')
    return await ejecutar(sesion, 'googlecalendar', solicitud, system)
