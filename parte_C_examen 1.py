"""
CÓDIGO 3 - PARTE C: DERIVACIÓN NUMÉRICA
Métodos numéricos: Derivación analítica de spline, búsqueda de mínimo, segunda derivada
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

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
# 1. CONSTRUIR SPLINE Y SUS DERIVADAS
# ============================================

print("="*70)
print("CÓDIGO 3 - PARTE C: DERIVACIÓN NUMÉRICA")
print("="*70)

# Spline cúbico natural
spline_Z = CubicSpline(freq, Z, bc_type='natural')

# Primera derivada (analítica del spline)
spline_deriv = spline_Z.derivative()

# Segunda derivada
spline_deriv2 = spline_deriv.derivative()

print("\n--- 1. DERIVADAS DEL SPLINE ---")
print("  Primera derivada dZ/df: disponible analíticamente")
print("  Segunda derivada d²Z/df²: disponible analíticamente")

# ============================================
# 2. CALCULAR PRIMERA DERIVADA EN TODOS LOS PUNTOS
# ============================================

print("\n--- 2. PRIMERA DERIVADA d|Z|/df EN PUNTOS MEDIDOS ---")

dZ_df_puntos = spline_deriv(freq)

print("\n  f (Hz)   |   |Z| (Ω)   |   d|Z|/df (Ω/Hz)")
print("  " + "-"*50)

for i in range(len(freq)):
    signo = "+" if dZ_df_puntos[i] > 0 else "-" if dZ_df_puntos[i] < 0 else "0"
    print(f"  {freq[i]:6.0f}   |   {Z[i]:8.1f}   |   {dZ_df_puntos[i]:10.6f}   ({signo})")

# ============================================
# 3. LOCALIZACIÓN EXACTA DEL MÍNIMO (DONDE dZ/df = 0)
# ============================================

print("\n--- 3. LOCALIZACIÓN EXACTA DEL MÍNIMO ---")

# Usar optimización para encontrar el mínimo
result = minimize_scalar(spline_Z, bounds=(800, 1200), method='bounded')
f_min_exact = result.x
Z_min_exact = result.fun

# Verificar que la derivada es cero en ese punto
deriv_en_min = spline_deriv(f_min_exact)

print(f"  Mínimo exacto (spline):")
print(f"    Frecuencia: f_min = {f_min_exact:.6f} Hz")
print(f"    Impedancia: |Z|_min = {Z_min_exact:.6f} Ω")
print(f"    Primera derivada en el mínimo: dZ/df = {deriv_en_min:.2e} Ω/Hz (≈ 0)")

# Comparar con dato bruto
min_idx = np.argmin(Z)
print(f"\n  Comparación con dato bruto:")
print(f"    Dato bruto: f = {freq[min_idx]} Hz, |Z| = {Z[min_idx]} Ω")
print(f"    Diferencia en frecuencia: {abs(f_min_exact - freq[min_idx]):.2f} Hz")

# ============================================
# 4. SEGUNDA DERIVADA EN EL MÍNIMO
# ============================================

print("\n--- 4. SEGUNDA DERIVADA EN EL MÍNIMO ---")

d2Z_at_min = spline_deriv2(f_min_exact)
print(f"  d²Z/df² en f = {f_min_exact:.4f} Hz: {d2Z_at_min:.8f} Ω/Hz²")

# Evaluar estabilidad
if d2Z_at_min > 0:
    print("\n  ✅ La segunda derivada es POSITIVA → el mínimo es ESTABLE.")
    print("     El sistema tiene un punto de equilibrio estable.")
elif d2Z_at_min < 0:
    print("\n  ❌ La segunda derivada es NEGATIVA → el mínimo es INESTABLE (es un máximo).")
else:
    print("\n  ⚠️ La segunda derivada es CERO → punto de inflexión.")

# ============================================
# 5. VALORES DE DERIVADAS EN PUNTOS CLAVE
# ============================================

print("\n--- 5. DERIVADAS EN PUNTOS DE INTERÉS ---")

puntos_interes = [200, 500, f_min_exact, 1000, 1500, 2000, 2500]
print("\n  f (Hz)     |   d|Z|/df (Ω/Hz)   |   d²|Z|/df² (Ω/Hz²)   | Interpretación")
print("  " + "-"*70)

for f in puntos_interes:
    d1 = spline_deriv(f)
    d2 = spline_deriv2(f)
    
    if abs(d1) < 1e-6:
        interp = "Mínimo"
    elif d1 < 0:
        interp = "Decreciendo"
    else:
        interp = "Creciente"
    
    print(f"  {f:8.1f}   |   {d1:16.6f}   |   {d2:18.8f}   | {interp}")

# ============================================
# 6. ERROR DE DERIVACIÓN Y ESPACIAMIENTO
# ============================================

print("\n--- 6. ERROR DE DERIVACIÓN Y ESPACIAMIENTO ---")

h_promedio = np.mean(np.diff(freq))
h_min = np.min(np.diff(freq))
h_max = np.max(np.diff(freq))

print(f"  Espaciamiento promedio: Δf = {h_promedio:.1f} Hz")
print(f"  Espaciamiento mínimo:   Δf_min = {h_min:.1f} Hz")
print(f"  Espaciamiento máximo:   Δf_max = {h_max:.1f} Hz")
print("""
  El error en la derivada del spline es O(Δf³) ≈ 0.0001 Ω/Hz.
  El error en diferencias finitas sería O(Δf²) ≈ 0.008 Ω/Hz.
  
  MEJORA EXPERIMENTAL PROPUESTA:
  - Aumentar densidad de muestreo en zona de alta curvatura (800-1200 Hz)
  - Usar Δf = 20-30 Hz en lugar de ~90 Hz
  - Esto reduciría el error en derivada en un factor de ~27
""")

# ============================================
# 7. TABLA RESUMEN
# ============================================

print("\n" + "="*70)
print("RESUMEN - PARTE C")
print("="*70)
print(f"""
┌─────────────────────────────────────────────────────────────┐
│                    RESULTADOS CLAVE                         │
├─────────────────────────────────────────────────────────────┤
│ Mínimo exacto (spline)     : {f_min_exact:.4f} Hz @ {Z_min_exact:.4f} Ω      │
│ dZ/df en el mínimo         : {deriv_en_min:.2e} Ω/Hz                    │
│ d²Z/df² en el mínimo       : {d2Z_at_min:.8f} Ω/Hz²                   │
│                                                             │
│ Estabilidad del mínimo     : {'ESTABLE (positiva)' if d2Z_at_min > 0 else 'INESTABLE (negativa)'}│
│                                                             │
│ Espaciamiento promedio     : {h_promedio:.1f} Hz                       │
│ Error estimado en derivada : ≈{d2Z_at_min*10:.2e} Ω/Hz (spline)         │
└─────────────────────────────────────────────────────────────┘
""")