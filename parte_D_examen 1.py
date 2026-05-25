"""
CÓDIGO 4 - PARTE D: BÚSQUEDA DE RAÍCES
Métodos numéricos: Bisección, Newton-Raphson, sensibilidad df/dZ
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

# Umbral
Z_th = 150

# Spline
spline_Z = CubicSpline(freq, Z, bc_type='natural')
spline_deriv = spline_Z.derivative()

# Función para raíces: f(x) = |Z|(x) - Z_th
def f_root(x):
    return spline_Z(x) - Z_th

# ============================================
# 1. IDENTIFICAR INTERVALOS CON CAMBIO DE SIGNO
# ============================================

print("="*70)
print("CÓDIGO 4 - PARTE D: BÚSQUEDA DE RAÍCES")
print("="*70)

print("\n--- 1. IDENTIFICACIÓN DE INTERVALOS CON CAMBIO DE SIGNO ---")

Z_rel = Z - Z_th
intervalos = []

print("\n  Buscando cambios de signo en |Z| - 150:")
print("  " + "-"*50)

for i in range(len(freq)-1):
    if Z_rel[i] * Z_rel[i+1] < 0:
        intervalos.append((freq[i], freq[i+1]))
        print(f"  Intervalo {len(intervalos)}: [{freq[i]:.0f}, {freq[i+1]:.0f}] Hz")
        print(f"    |Z|({freq[i]:.0f}) = {Z[i]:.1f} Ω → {'>' if Z[i] > Z_th else '<'} {Z_th}")
        print(f"    |Z|({freq[i+1]:.0f}) = {Z[i+1]:.1f} Ω → {'>' if Z[i+1] > Z_th else '<'} {Z_th}")

print(f"\n  Se encontraron {len(intervalos)} raíces.")

# ============================================
# 2. MÉTODO DE BISECCIÓN
# ============================================

print("\n--- 2. MÉTODO DE BISECCIÓN ---")

def biseccion(f, a, b, tol=1e-8, max_iter=100):
    """
    Método de bisección para encontrar raíz en [a, b]
    """
    if f(a) * f(b) >= 0:
        return None, None
    
    iteraciones = []
    for i in range(max_iter):
        c = (a + b) / 2
        fc = f(c)
        iteraciones.append((i+1, a, b, c, fc))
        
        if abs(b - a) < tol or abs(fc) < tol:
            break
        
        if f(a) * fc < 0:
            b = c
        else:
            a = c
    
    return c, iteraciones

raices_bisec = []
for intervalo in intervalos:
    raiz, iters = biseccion(f_root, intervalo[0], intervalo[1])
    raices_bisec.append(raiz)
    print(f"\n  Raíz en [{intervalo[0]:.0f}, {intervalo[1]:.0f}] Hz:")
    print(f"    Resultado: {raiz:.8f} Hz")
    print(f"    Iteraciones: {len(iters)}")
    print(f"    |Z|(raíz) - 150 = {f_root(raiz):.2e} Ω")

# ============================================
# 3. MÉTODO DE NEWTON-RAPHSON
# ============================================

print("\n--- 3. MÉTODO DE NEWTON-RAPHSON ---")

def newton_raphson(f, fprime, x0, tol=1e-8, max_iter=50):
    """
    Método de Newton-Raphson
    """
    iteraciones = []
    x = x0
    
    for i in range(max_iter):
        fx = f(x)
        fpx = fprime(x)
        
        if abs(fpx) < 1e-12:
            return None, iteraciones
        
        x_new = x - fx / fpx
        iteraciones.append((i+1, x, x_new, fx))
        
        if abs(x_new - x) < tol or abs(f(x_new)) < tol:
            x = x_new
            break
        
        x = x_new
    
    return x, iteraciones

raices_newton = []
for i, intervalo in enumerate(intervalos):
    x0 = (intervalo[0] + intervalo[1]) / 2  # Punto medio como aproximación inicial
    raiz, iters = newton_raphson(f_root, spline_deriv, x0)
    raices_newton.append(raiz)
    
    print(f"\n  Raíz {i+1} (aprox. inicial = {x0:.1f} Hz):")
    print(f"    Resultado: {raiz:.8f} Hz")
    print(f"    Iteraciones: {len(iters)}")
    print(f"    |Z|(raíz) - 150 = {f_root(raiz):.2e} Ω")

# ============================================
# 4. COMPARACIÓN DE MÉTODOS
# ============================================

print("\n--- 4. COMPARACIÓN BISECCIÓN vs NEWTON-RAPHSON ---")

print("\n  " + "-"*65)
print("  Raíz     |   Bisección (Hz)   |   Newton-Raphson (Hz)   |   Diferencia (Hz)")
print("  " + "-"*65)

for i in range(len(raices_bisec)):
    diff = abs(raices_bisec[i] - raices_newton[i])
    print(f"  {i+1:5d}   |   {raices_bisec[i]:15.8f}   |   {raices_newton[i]:19.8f}   |   {diff:.2e}")

print("  " + "-"*65)

print("\n  Comparación de convergencia:")
print("  " + "-"*50)
print("  Característica     |   Bisección       |   Newton-Raphson")
print("  " + "-"*50)
print("  Tipo convergencia  |   Lineal          |   Cuadrática")
print("  Iteraciones (est.) |   ~40-50          |   ~5-6")
print("  Requiere derivada  |   No              |   Sí")
print("  Robustez           |   Siempre converge|   Puede diverger")
print("  Precisión final    |   1e-8 Hz         |   1e-8 Hz")
print("  " + "-"*50)

# ============================================
# 5. SENSIBILIDAD df/dZ
# ============================================

print("\n--- 5. SENSIBILIDAD df/dZ CERCA DE LA RAÍZ ---")

# Usar la raíz superior (alrededor de 2000 Hz)
raiz_2000 = raices_bisec[1] if len(raices_bisec) > 1 else raices_bisec[0]
dZ_at_root = spline_deriv(raiz_2000)
sensibilidad = 1 / dZ_at_root

print(f"\n  Ra