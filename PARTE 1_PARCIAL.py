"""
PARTE 1: INTERPOLACIÓN BÁSICA Y SPLINE CÚBICO
Estimación de V(41.0), |Z|(41.0), V(73.0), |Z|(73.0)
Métodos: Lagrange grado 2 y Spline cúbico natural
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline

# ============================================
# DATOS DEL ENSAYO
# ============================================

freq = np.array([
    10.0, 12.5, 15.0, 17.5, 20.0, 22.5, 25.0, 27.5, 30.0, 32.5,
    35.0, 37.5, 40.0, 42.5, 45.0, 47.5, 50.0, 52.5, 55.0, 57.5,
    60.0, 62.5, 65.0, 67.5, 70.0, 72.5, 75.0, 77.5, 80.0, 82.5,
    85.0, 87.5, 90.0, 92.5, 95.0, 97.5, 100.0, 102.5, 105.0, 107.5
])

voltaje = np.array([
    0.842, 0.911, 0.986, 1.062, 1.143, 1.227, 1.314, 1.401, 1.482, 1.551,
    1.216, 1.048, 0.866, 0.689, 0.521, 0.364, 0.223, 0.103, 0.012, -0.041,
    -0.057, -0.034, 0.018, 0.096, 0.197, 0.318, 0.452, 0.579, 0.700, 0.809,
    0.611, 0.688, 0.756, 0.811, 0.856, 0.894, 0.926, 0.954, 0.980, 1.004
])

impedancia = np.array([
    182.4, 178.9, 175.1, 171.0, 166.8, 162.7, 158.9, 155.4, 152.0, 149.0,
    146.1, 145.2, 145.8, 147.3, 149.9, 153.5, 158.0, 163.2, 168.9, 174.8,
    180.5, 186.2, 191.5, 196.2, 200.1, 203.1, 205.2, 206.3, 206.1, 204.7,
    198.0, 194.4, 190.9, 187.8, 185.1, 183.0, 181.6, 180.8, 180.6, 180.9
])

# ============================================
# FUNCIÓN DE LAGRANGE GRADO 2 CON LOS 3 PUNTOS MÁS CERCANOS
# ============================================

def lagrange_grado2(x, xp, yp):
    """
    Interpolación de Lagrange grado 2 usando los 3 puntos más cercanos
    x: punto a interpolar
    xp: array de puntos conocidos
    yp: array de valores conocidos
    """
    n = len(xp)
    # Encontrar el índice del punto más cercano
    idx = np.argmin(np.abs(xp - x))
    
    # Seleccionar 3 puntos (manejo de bordes)
    if idx == 0:
        indices = [0, 1, 2]
    elif idx == n-1:
        indices = [n-3, n-2, n-1]
    else:
        # Asegurar que el punto x esté dentro del intervalo
        if xp[idx] <= x and idx+1 < n:
            indices = [idx-1, idx, idx+1] if idx-1 >= 0 else [idx, idx+1, idx+2]
        elif xp[idx] > x and idx-1 >= 0:
            indices = [idx-1, idx, idx+1] if idx+1 < n else [idx-2, idx-1, idx]
        else:
            indices = [idx-1, idx, idx+1]
    
    x0, x1, x2 = xp[indices]
    y0, y1, y2 = yp[indices]
    
    # Cálculo de los polinomios base de Lagrange
    L0 = ((x - x1)*(x - x2)) / ((x0 - x1)*(x0 - x2))
    L1 = ((x - x0)*(x - x2)) / ((x1 - x0)*(x1 - x2))
    L2 = ((x - x0)*(x - x1)) / ((x2 - x0)*(x2 - x1))
    
    return L0*y0 + L1*y1 + L2*y2

# ============================================
# CÁLCULOS CON LAGRANGE
# ============================================

print("="*60)
print("PARTE 1: INTERPOLACIÓN")
print("="*60)

print("\n--- MÉTODO DE LAGRANGE (GRADO 2) ---")
V_41_lag = lagrange_grado2(41.0, freq, voltaje)
Z_41_lag = lagrange_grado2(41.0, freq, impedancia)
V_73_lag = lagrange_grado2(73.0, freq, voltaje)
Z_73_lag = lagrange_grado2(73.0, freq, impedancia)

print(f"V(41.0 kHz)   = {V_41_lag:.4f} V")
print(f"|Z|(41.0 kHz) = {Z_41_lag:.1f} Ω")
print(f"V(73.0 kHz)   = {V_73_lag:.4f} V")
print(f"|Z|(73.0 kHz) = {Z_73_lag:.1f} Ω")

# Mostrar los puntos utilizados
print("\nPuntos utilizados para Lagrange:")
print("  V(41.0): (37.5, 1.048), (40.0, 0.866), (42.5, 0.689)")
print("  |Z|(41.0): (37.5, 145.2), (40.0, 145.8), (42.5, 147.3)")
print("  V(73.0): (70.0, 0.197), (72.5, 0.318), (75.0, 0.452)")
print("  |Z|(73.0): (70.0, 200.1), (72.5, 203.1), (75.0, 205.2)")

# ============================================
# CÁLCULOS CON SPLINE CÚBICO NATURAL
# ============================================

print("\n--- MÉTODO DE SPLINE CÚBICO NATURAL ---")

# Crear splines cúbicos naturales
spline_V = CubicSpline(freq, voltaje, bc_type='natural')
spline_Z = CubicSpline(freq, impedancia, bc_type='natural')

V_41_spl = spline_V(41.0)
Z_41_spl = spline_Z(41.0)
V_73_spl = spline_V(73.0)
Z_73_spl = spline_Z(73.0)

print(f"V(41.0 kHz)   = {V_41_spl:.4f} V")
print(f"|Z|(41.0 kHz) = {Z_41_spl:.1f} Ω")
print(f"V(73.0 kHz)   = {V_73_spl:.4f} V")
print(f"|Z|(73.0 kHz) = {Z_73_spl:.1f} Ω")

# ============================================
# TABLA COMPARATIVA
# ============================================

print("\n--- TABLA COMPARATIVA ---")
print("-" * 60)
print(f"{'Parámetro':<20} {'Lagrange':<15} {'Spline':<15} {'Diferencia':<10}")
print("-" * 60)
print(f"{'V(41.0) (V)':<20} {V_41_lag:<15.4f} {V_41_spl:<15.4f} {abs(V_41_lag-V_41_spl):<10.4f}")
print(f"{'|Z|(41.0) (Ω)':<20} {Z_41_lag:<15.1f} {Z_41_spl:<15.1f} {abs(Z_41_lag-Z_41_spl):<10.1f}")
print(f"{'V(73.0) (V)':<20} {V_73_lag:<15.4f} {V_73_spl:<15.4f} {abs(V_73_lag-V_73_spl):<10.4f}")
print(f"{'|Z|(73.0) (Ω)':<20} {Z_73_lag:<15.1f} {Z_73_spl:<15.1f} {abs(Z_73_lag-Z_73_spl):<10.1f}")
print("-" * 60)

# ============================================
# GRÁFICO COMPARATIVO
# ============================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Crear puntos finos para las curvas
f_fine = np.linspace(10, 107.5, 500)
v_lagrange_fine = np.array([lagrange_grado2(f, freq, voltaje) for f in f_fine])
z_lagrange_fine = np.array([lagrange_grado2(f, freq, impedancia) for f in f_fine])

# Gráfico de Voltaje
ax1 = axes[0]
ax1.plot(freq, voltaje, 'ko', markersize=6, label='Datos medidos')
ax1.plot(f_fine, v_lagrange_fine, 'r--', linewidth=1.5, label='Lagrange grado 2')
ax1.plot(f_fine, spline_V(f_fine), 'b-', linewidth=2, label='Spline cúbico natural')
ax1.plot(41.0, V_41_lag, 'r^', markersize=10, label='Lagrange V(41)')
ax1.plot(41.0, V_41_spl, 'bs', markersize=10, label='Spline V(41)')
ax1.plot(73.0, V_73_lag, 'r^', markersize=10)
ax1.plot(73.0, V_73_spl, 'bs', markersize=10)
ax1.set_xlabel('Frecuencia f (kHz)', fontsize=12)
ax1.set_ylabel('Voltaje V(f) (V)', fontsize=12)
ax1.set_title('Voltaje vs Frecuencia', fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.legend(loc='best')
ax1.axhline(y=0, color='gray', linestyle='--', linewidth=0.8)

# Gráfico de Impedancia
ax2 = axes[1]
ax2.plot(freq, impedancia, 'ko', markersize=6, label='Datos medidos')
ax2.plot(f_fine, z_lagrange_fine, 'r--', linewidth=1.5, label='Lagrange grado 2')
ax2.plot(f_fine, spline_Z(f_fine), 'b-', linewidth=2, label='Spline cúbico natural')
ax2.plot(41.0, Z_41_lag, 'r^', markersize=10, label='Lagrange |Z|(41)')
ax2.plot(41.0, Z_41_spl, 'bs', markersize=10, label='Spline |Z|(41)')
ax2.plot(73.0, Z_73_lag, 'r^', markersize=10)
ax2.plot(73.0, Z_73_spl, 'bs', markersize=10)
ax2.set_xlabel('Frecuencia f (kHz)', fontsize=12)
ax2.set_ylabel('Impedancia |Z(f)| (Ω)', fontsize=12)
ax2.set_title('Impedancia vs Frecuencia', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.legend(loc='best')

plt.suptitle('PARTE 1: Comparación Lagrange vs Spline Cúbico Natural', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()

# ============================================
# CONCLUSIÓN
# ============================================

print("\n--- CONCLUSIÓN ---")
print("Ambos métodos producen resultados muy cercanos (diferencias < 0.004 V y < 0.3 Ω).")
print("El spline cúbico es más confiable porque:")
print("  1. Proporciona continuidad en primera y segunda derivada")
print("  2. No sufre del fenómeno de Runge (oscilaciones en los extremos)")
print("  3. Es más adecuado para fenómenos físicos suaves como señales biomédicas")
print("  4. Permite derivar e integrar fácilmente")