"""
PARTE 3: RAÍCES POR CAMBIO DE SIGNO Y BISECCIÓN
Localización de cruces por cero de V(f)
Métodos: Bisección lineal y refinamiento con spline
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.optimize import bisect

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

# ============================================
# FUNCIÓN DE INTERPOLACIÓN LINEAL PARA BISECCIÓN
# ============================================

def interpolacion_lineal(x, xp, yp):
    """
    Interpolación lineal entre dos puntos
    """
    if x < xp[0] or x > xp[-1]:
        raise ValueError("x fuera del rango de interpolación")
    
    # Encontrar el intervalo que contiene a x
    for i in range(len(xp)-1):
        if xp[i] <= x <= xp[i+1]:
            # Interpolación lineal
            t = (x - xp[i]) / (xp[i+1] - xp[i])
            return yp[i] * (1 - t) + yp[i+1] * t
    
    return None

# ============================================
# 1. IDENTIFICAR INTERVALOS CON CAMBIO DE SIGNO
# ============================================

print("="*60)
print("PARTE 3: RAÍCES POR CAMBIO DE SIGNO Y BISECCIÓN")
print("="*60)

print("\n--- IDENTIFICACIÓN DE INTERVALOS CON CAMBIO DE SIGNO ---")
print("\nBuscando cruces por cero en los datos medidos:")
print("-" * 50)
print(f"{'f (kHz)':<12} {'V(f) (V)':<12} {'Signo':<8}")
print("-" * 50)

intervalos = []
for i in range(len(freq)-1):
    signo_izq = np.sign(voltaje[i])
    signo_der = np.sign(voltaje[i+1])
    print(f"{freq[i]:<12.1f} {voltaje[i]:<12.3f} {'+' if voltaje[i]>=0 else '-' :<8}")
    
    if signo_izq != signo_der and voltaje[i] != 0 and voltaje[i+1] != 0:
        intervalos.append((freq[i], freq[i+1]))
        print(f"  >>> Cambio de signo en [{freq[i]}, {freq[i+1]}] kHz <<<")
    
print("-" * 50)

print(f"\nSe encontraron {len(intervalos)} intervalos con cambio de signo.")

# ============================================
# 2. MÉTODO DE BISECCIÓN CON INTERPOLACIÓN LINEAL
# ============================================

def biseccion_lineal(a, b, xp, yp, tol=0.01, max_iter=50):
    """
    Método de bisección usando interpolación lineal
    a, b: extremos del intervalo
    xp, yp: puntos de la tabla
    tol: tolerancia en kHz
    """
    iteraciones = []
    for i in range(max_iter):
        c = (a + b) / 2
        v_c = interpolacion_lineal(c, xp, yp)
        v_a = interpolacion_lineal(a, xp, yp)
        
        iteraciones.append((i+1, a, b, c, v_c))
        
        if abs(b - a) < tol:
            break
        
        if v_a * v_c < 0:
            b = c
        else:
            a = c
    
    return c, iteraciones

print("\n--- MÉTODO DE BISECCIÓN PRIMER CRUCE ---")
print(f"Intervalo: [{intervalos[0][0]}, {intervalos[0][1]}] kHz")
print("-" * 60)
print(f"{'Iter':<6} {'a (kHz)':<12} {'b (kHz)':<12} {'c (kHz)':<12} {'V(c) (V)':<12}")
print("-" * 60)

raiz1, iter1 = biseccion_lineal(intervalos[0][0], intervalos[0][1], freq, voltaje, tol=0.01)
for it in iter1:
    print(f"{it[0]:<6} {it[1]:<12.4f} {it[2]:<12.4f} {it[3]:<12.4f} {it[4]:<12.5f}")

print("-" * 60)
print(f"Raíz encontrada (bisección lineal): {raiz1:.4f} kHz")

print("\n--- MÉTODO DE BISECCIÓN SEGUNDO CRUCE ---")
print(f"Intervalo: [{intervalos[1][0]}, {intervalos[1][1]}] kHz")
print("-" * 60)
print(f"{'Iter':<6} {'a (kHz)':<12} {'b (kHz)':<12} {'c (kHz)':<12} {'V(c) (V)':<12}")
print("-" * 60)

raiz2, iter2 = biseccion_lineal(intervalos[1][0], intervalos[1][1], freq, voltaje, tol=0.01)
for it in iter2:
    print(f"{it[0]:<6} {it[1]:<12.4f} {it[2]:<12.4f} {it[3]:<12.4f} {it[4]:<12.5f}")

print("-" * 60)
print(f"Raíz encontrada (bisección lineal): {raiz2:.4f} kHz")

# ============================================
# 3. REFINAMIENTO CON SPLINE CÚBICO
# ============================================

print("\n--- REFINAMIENTO CON SPLINE