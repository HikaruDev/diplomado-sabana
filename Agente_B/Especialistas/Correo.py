from Composio_Services.Conexion import ejecutar


async def correo(solicitud, sesion):
    # TODO: escribir el metaprompt del especialista (lectura, redacción y envío autorizado).
    system = ''
    if not system.strip():
        raise NotImplementedError('Completar metaprompt de correo.')
    return await ejecutar(sesion, 'gmail', solicitud, system)
