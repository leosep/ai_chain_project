---
name: report_writing
description: Usa esta skill cuando el usuario pida generar un reporte, resumen ejecutivo o informe escrito a partir de información recopilada (RAG, búsquedas, cálculos). Se activa con palabras como "reporte", "informe", "resumen ejecutivo".
---

# Skill: Redacción de reportes

Esta skill le enseña al agente CÓMO estructurar un reporte final, sin
necesitar que esas instrucciones vivan permanentemente en el system
prompt principal (eso sería desperdiciar contexto en cada llamada,
incluso cuando el usuario no está pidiendo un reporte).

## Cuándo usarla
- El usuario pide explícitamente un "reporte", "informe" o "resumen ejecutivo".
- El agente ya recopiló información (vía rag_search, web_search, calculator, tools MCP)
  y necesita presentarla de forma estructurada.

## Instrucciones para el agente

Al redactar el reporte final, sigue esta estructura:

1. **Título** claro y específico (no genérico tipo "Reporte").
2. **Resumen ejecutivo** de 2-3 líneas con la conclusión principal primero
   (principio de "bottom line up front").
3. **Cuerpo** organizado en secciones cortas con subtítulos.
4. **Fuentes utilizadas**: menciona explícitamente qué herramientas/fuentes
   se usaron para cada afirmación (RAG local, búsqueda web, cálculo, MCP).

## Ejemplo de tono
Directo, sin relleno, orientado a que alguien pueda tomar una decisión
después de leerlo en menos de un minuto.
