"""
CÓDIGO 2 - PARTE B2: SPLINES CÚBICOS
Métodos numéricos: Spline cúbico natural, comparación con polinomio
"""

import numpy as np
from scipy.interpolate import CubicSpline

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
# 1. CONSTRUCCIÓN DEL SPLINE CÚBICO NATURAL
# ============================================

print("="*70)
print("CÓDIGO 2 - PARTE B2: SPLINES CÚBICOS")
print("="*70)

print("\n--- 1. CONSTRUCCIÓN DEL SPLINE CÚBICO NATURAL ---")

# Crear spline con condiciones de borde natural (segunda derivada = 0 en extremos)
spline_Z = CubicSpline(freq, Z, bc_type='natural')

print("  Spline cúbico natural construido correctamente.")
print(f"  Número de intervalos: {len(freq)-1}")
print("  Condiciones de borde: S''(f_min) = 0, S''(f_max) = 0")

# ============================================
# 2. EVALUACIÓN EN MALLA FINA
# ============================================

print("\n--- 2. EVALUACIÓN EN MALLA FINA ---")

# Malla fina para evaluación
f_fine = np.linspace(100, 2730, 500)
Z_spline_fine = spline_Z(f_fine)

# Puntos intermedios de ejemplo
puntos_prueba = [150, 300, 500, 800, 1200, 1800, 2200, 2600]
print("\n  Valores interpolados por el spline en puntos intermedios:")
print("  " + "-"*40)
print("  f (Hz)   |   |Z|(f) (Ω)   ")
print("  " + "-"*40)
for f in puntos_prueba:
    Z_val = spline_Z(f)
    print(f"  {f:6.0f}   |   {Z_val:10.4f}   ")
print("  " + "-"*40)

# ============================================
# 3. COMPARACIÓN CON POLINOMIO (GRADO 10)
# ============================================

print("\n--- 3. COMPARACIÓN CON POLINOMIO DE GRADO 10 ---")

# Polinomio grado 10
coef_poly = np.polyfit(freq, Z, 10)
Z_poly_fine = np.polyval(coef_poly, f_fine)

# Calcular diferencias
diferencias = np.abs(Z_spline_fine - Z_poly_fine)
diferencia_max = np.max(diferencias)
diferencia_media = np.mean(diferencias)

print(f"  Diferencia máxima entre spline y polinomio: {diferencia_max:.6f} Ω")
print(f"  Diferencia media: {diferencia_media:.6f} Ω")

# ============================================
# 4. EVALUACIÓN EN f = 1000 Hz
# ============================================

print("\n--- 4. EVALUACIÓN EN f = 1000 Hz ---")

Z_1000_spline = spline_Z(1000)
Z_1000_poly = np.polyval(coef_poly, 1000)

print(f"  Spline cúbico natural: |Z|(1000 Hz) = {Z_1000_spline:.6f} Ω")
print(f"  Polinomio grado 10:     |Z|(1000 Hz) = {Z_1000_poly:.6f} Ω")
print(f"  Diferencia: {abs(Z_1000_spline - Z_1000_poly):.6f} Ω")

# ============================================
# 5. DISCUSIÓN DE CONFIABILIDAD
# ============================================

print("\n--- 5. DISCUSIÓN: ¿CUÁL ES MÁS CONFIABLE? ---")
print("""
  El SPLINE CÚBICO es más confiable para predicción en contexto biomédico porque:
  
  1. NO sufre del fenómeno de Runge (oscilaciones en los extremos)
  2. Proporciona continuidad en primera y segunda derivada
  3. Modela mejor la curvatura local del tejido biológico
  4. Es más robusto frente a errores de medición (efecto local)
  5. Permite derivación analítica precisa
  
  El polinomio de grado 10 puede ser aceptable para interpolación,
  pero el spline es superior para análisis de derivadas y extrapolación.
""")

# ============================================
# 6. TABLA RESUMEN
# ============================================

print("\n" + "="*70)
print("RESUMEN - PARTE B2")
print("="*70)
print(f"""
┌─────────────────────────────────────────────────────────────┐
│                    RESULTADOS CLAVE                         │
├─────────────────────────────────────────────────────────────┤
│ Spline cúbico natural construido con 30 puntos              │
│ |Z|(1000 Hz) por spline     : {Z_1000_spline:.6f} Ω               │
│ |Z|(1000 Hz) por polinomio  : {Z_1000_poly:.6f} Ω               │
│ Diferencia                   : {abs(Z_1000_spline - Z_1000_poly):.6f} Ω        │
│                                                             │
│ Diferencia máxima spline vs polinomio: {diferencia_max:.6f} Ω      │
│                                                             │
│ Método más confiable         : SPLINE CÚBICO                │
│ Razón principal              : Derivadas continuas          │
└─────────────────────────────────────────────────────────────┘
""")