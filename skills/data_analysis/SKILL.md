---
name: data_analysis
description: Usa esta skill cuando el usuario pida hacer cálculos, comparaciones numéricas o análisis cuantitativo simple sobre algún dato. Se activa con palabras como "calcula", "cuánto", "compara números", "porcentaje".
---

# Skill: Análisis cuantitativo simple

## Cuándo usarla
- El usuario pide un cálculo, porcentaje, comparación numérica o estimación.

## Instrucciones para el agente
1. Usa siempre la tool `calculator` para cualquier operación aritmética;
   NUNCA calcules "de memoria" cuando hay una tool disponible para eso
   (los LLMs cometen errores aritméticos con facilidad; delegar a una
   tool determinista es más confiable).
2. Muestra la fórmula/expresión usada, no solo el resultado final, para
   que el usuario pueda auditar el cálculo.
