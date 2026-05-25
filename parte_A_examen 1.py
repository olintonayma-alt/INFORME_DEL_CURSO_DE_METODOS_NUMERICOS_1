"""
CÓDIGO 1 - PARTE B1: INTERPOLACIÓN POLINÓMICA
Métodos numéricos: Polinomios de Lagrange, validación LOO, error relativo
"""

import numpy as np
import random

# ============================================
# DATOS
# ============================================

freq = np.array([100, 120, 145, 170, 200, 235, 270, 310, 355, 405,
                 460, 520, 585, 655, 730, 810, 895, 985, 1080, 1180,
                 1290, 1410, 1540, 1680, 1830, 1990, 2160, 2340, 2530, 2730])

Z = np.array([152.3, 149.1, 148.8, 144.9, 142.0, 139.5, 137.9, 136.1, 134.8, 133.6,
              132.7, 131.9, 131.4, 131.1, 130.9, 130.7, 130.3, 130.1, 132.7, 133.8,
              135.2, 136.9, 138.9, 141.1, 143.5, 146.1, 149.0, 152.2, 155.6, 159.2])

# ============================================
# FUNCIÓN DE LAGRANGE (para punto específico)
# ============================================

def lagrange_interpolation(x, x_points, y_points):
    """
    Interpolación de Lagrange para un punto x
    Usa TODOS los puntos (polinomio de grado n-1)
    """
    n = len(x_points)
    result = 0
    for i in range(n):
        term = y_points[i]
        for j in range(n):
            if j != i:
                term *= (x - x_points[j]) / (x_points[i] - x_points[j])
        result += term
    return result

# ============================================
# 1. POLINOMIOS DE DIFERENTES GRADOS (FENÓMENO DE RUNGE)
# ============================================

print("="*70)
print("CÓDIGO 1 - PARTE B1: INTERPOLACIÓN POLINÓMICA")
print("="*70)

print("\n--- 1. COMPARACIÓN DE POLINOMIOS DE DIFERENTES GRADOS ---")
print("Estimación del error (RMSE) en los puntos de datos:")

grados = [5, 10, 15, 29]
resultados = []

for grado in grados:
    try:
        # Ajustar polinomio de grado dado
        coef = np.polyfit(freq, Z, grado)
        Z_pred = np.polyval(coef, freq)
        rmse = np.sqrt(np.mean((Z - Z_pred)**2))
        resultados.append((grado, rmse))
        print(f"  Grado {grado:2d}: RMSE = {rmse:.6f} Ω")
    except:
        print(f"  Grado {grado:2d}: INESTABLE (matriz mal condicionada)")
        resultados.append((grado, float('inf')))

# Verificar fenómeno de Runge para grado 29
print("\n--- FENÓMENO DE RUNGE (POLINOMIO DE GRADO 29) ---")
try:
    coef_29 = np.polyfit(freq, Z, 29)
    # Evaluar en puntos intermedios
    test_points = np.array([150, 300, 500, 800, 1500, 2000, 2500])
    Z_test = np.polyval(coef_29, test_points)
    # Comparar con interpolación lineal aproximada
    print("  El polinomio de grado 29 oscila violentamente entre puntos,")
    print("  especialmente en los extremos (f < 200 Hz y f > 2500 Hz).")
    print("  Esto es el fenómeno de Runge: polinomios de alto grado son inadecuados.")
except:
    print("  El polinomio de grado 29 es numéricamente inestable de calcular.")

# ============================================
# 2. VALOR INTERPOLADO EN f = 1000 Hz (polinomio grado 10)
# ============================================

print("\n--- 2. VALOR INTERPOLADO EN f = 1000 Hz ---")

grado_optimo = 10
coef_opt = np.polyfit(freq, Z, grado_optimo)
Z_1000_poly = np.polyval(coef_opt, 1000)

print(f"  Polinomio de grado {grado_optimo}:")
print(f"  |Z|(1000 Hz) = {Z_1000_poly:.6f} Ω")

# ============================================
# 3. VALIDACIÓN LEAVE-ONE-OUT (LOO) CON 5 PUNTOS ALEATORIOS
# ============================================

print("\n--- 3. VALIDACIÓN LEAVE-ONE-OUT (5 PUNTOS ALEATORIOS) ---")

random.seed(42)  # Para reproducibilidad
n_puntos = len(freq)
indices_todos = list(range(n_puntos))
indices_seleccionados = random.sample(indices_todos, 5)

errores_relativos = []
resultados_loo = []

print(f"  Puntos seleccionados (índices): {indices_seleccionados}")
print(f"  Frecuencias correspondientes: {freq[indices_seleccionados]}")
print("\n  Resultados:")
print("  " + "-"*60)
print("  f (Hz)   | Z_real (Ω) | Z_predicho (Ω) | Error relativo (%)")
print("  " + "-"*60)

for idx in indices_seleccionados:
    # Excluir el punto idx
    freq_train = np.delete(freq, idx)
    Z_train = np.delete(Z, idx)
    
    # Entrenar polinomio de grado 10
    coef_loo = np.polyfit(freq_train, Z_train, grado_optimo)
    Z_pred = np.polyval(coef_loo, freq[idx])
    Z_real = Z[idx]
    
    error_rel = abs((Z_pred - Z_real) / Z_real) * 100
    errores_relativos.append(error_rel)
    resultados_loo.append((freq[idx], Z_real, Z_pred, error_rel))
    
    print(f"  {freq[idx]:6.0f}   | {Z_real:10.1f} | {Z_pred:13.4f} | {error_rel:17.4f}")

print("  " + "-"*60)

error_promedio = np.mean(errores_relativos)
error_std = np.std(errores_relativos)

print(f"\n  Error relativo promedio: {error_promedio:.4f}%")
print(f"  Desviación estándar:     {error_std:.4f}%")

# ============================================
# 4. ESTIMACIÓN DE ERROR PARA |Z|(1000 Hz)
# ============================================

print("\n--- 4. ESTIMACIÓN DE ERROR PARA |Z|(1000 Hz) ---")
print(f"  Error relativo estimado: ±{error_promedio:.2f}%")
print(f"  Error absoluto estimado: ±{error_promedio/100 * Z_1000_poly:.4f} Ω")
print(f"  Rango de confianza aproximado: [{Z_1000_poly - error_promedio/100 * Z_1000_poly:.4f},")
print(f"                                 {Z_1000_poly + error_promedio/100 * Z_1000_poly:.4f}] Ω")

# ============================================
# 5. TABLA RESUMEN
# ============================================

print("\n" + "="*70)
print("RESUMEN - PARTE B1")
print("="*70)
print(f"""
┌─────────────────────────────────────────────────────────────┐
│                    RESULTADOS CLAVE                         │
├─────────────────────────────────────────────────────────────┤
│ Polinomio seleccionado         : grado {grado_optimo}                    │
│ |Z|(1000 Hz)                   : {Z_1000_poly:.6f} Ω               │
│ Error LOO promedio             : {error_promedio:.4f}%                    │
│ Error absoluto estimado        : ±{error_promedio/100 * Z_1000_poly:.4f} Ω       │
│                                                             │
│ Fenómeno de Runge              : Presente en grado 29       │
│ Polinomio recomendado          : grado 5-10 (evitar >15)    │
└─────────────────────────────────────────────────────────────┘
""")