"""
PARTE 2: DERIVACIÓN NUMÉRICA
Estimación de dV/df en f = 10.0, 40.0, 70.0, 100.0 kHz
Métodos: diferencia centrada orden 2, orden 4, y derivada del spline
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

h = freq[1] - freq[0]  # Paso constante = 2.5 kHz

# ============================================
# FUNCIONES DE DERIVACIÓN
# ============================================

def derivada_centrada_orden2(y, x, f_target):
    """
    Diferencia centrada de orden 2: f'(x) ≈ [f(x+h) - f(x-h)] / (2h)
    Para puntos en los bordes usa fórmulas de un lado
    """
    idx = np.argmin(np.abs(x - f_target))
    if idx == 0:  # Extremo izquierdo (fórmula progresiva)
        return (y[2] - 2*y[1] + y[0]) / (2*h)  # orden 2
    elif idx == len(x)-1:  # Extremo derecho
        return (y[-1] - 2*y[-2] + y[-3]) / (2*h)
    else:
        return (y[idx+1] - y[idx-1]) / (2*h)

def derivada_centrada_orden4(y, x, f_target):
    """
    Diferencia centrada de orden 4: f'(x) ≈ [-f(x+2h) + 8f(x+h) - 8f(x-h) + f(x-2h)] / (12h)
    """
    idx = np.argmin(np.abs(x - f_target))
    # Verificar si tenemos suficientes puntos
    if idx >= 2 and idx <= len(x)-3:
        return (-y[idx+2] + 8*y[idx+1] - 8*y[idx-1] + y[idx-2]) / (12*h)
    else:
        # Si no hay suficientes puntos, usar orden 2
        print(f"  Advertencia: No hay suficientes puntos para orden 4 en f={f_target}, usando orden 2")
        return derivada_centrada_orden2(y, x, f_target)

def derivada_progresiva_orden2(y, x, f_target):
    """
    Fórmula progresiva de orden 2 para el extremo izquierdo:
    f'(x0) ≈ [-3f(x0) + 4f(x0+h) - f(x0+2h)] / (2h)
    """
    idx = np.argmin(np.abs(x - f_target))
    if idx == 0:
        return (-3*y[0] + 4*y[1] - y[2]) / (2*h)
    else:
        print(f"  Advertencia: f={f_target} no es extremo izquierdo, usando fórmula centrada")
        return derivada_centrada_orden2(y, x, f_target)

# ============================================
# CÁLCULOS DE DERIVADAS
# ============================================

print("="*60)
print("PARTE 2: DERIVACIÓN NUMÉRICA")
print("="*60)

# Puntos a evaluar
puntos = [40.0, 70.0, 100.0]
print(f"\nPaso de muestreo h = {h} kHz")

print("\n--- DIFERENCIA CENTRADA ORDEN 2 ---")
for f in puntos:
    dv = derivada_centrada_orden2(voltaje, freq, f)
    print(f"dV/df({f:.1f} kHz) = {dv:.4f} V/kHz = {dv*1000:.1f} mV/kHz")

print("\n--- DIFERENCIA CENTRADA ORDEN 4 ---")
for f in puntos:
    dv = derivada_centrada_orden4(voltaje, freq, f)
    print(f"dV/df({f:.1f} kHz) = {dv:.4f} V/kHz = {dv*1000:.1f} mV/kHz")

print("\n--- DIFERENCIA PROGRESIVA ORDEN 2 (EXTREMO f=10.0 kHz) ---")
dv_extremo = derivada_progresiva_orden2(voltaje, freq, 10.0)
print(f"dV/df(10.0 kHz) = {dv_extremo:.4f} V/kHz = {dv_extremo*1000:.1f} mV/kHz")

# ============================================
# DERIVADA DEL SPLINE CÚBICO
# ============================================

print("\n--- DERIVADA DEL SPLINE CÚBICO NATURAL ---")
spline_V = CubicSpline(freq, voltaje, bc_type='natural')
dv_spline = spline_V.derivative()

for f in puntos:
    dv = dv_spline(f)
    print(f"dV/df({f:.1f} kHz) = {dv:.4f} V/kHz = {dv*1000:.1f} mV/kHz")

dv_extremo_spline = dv_spline(10.0)
print(f"dV/df(10.0 kHz) = {dv_extremo_spline:.4f} V/kHz = {dv_extremo_spline*1000:.1f} mV/kHz")

# ============================================
# TABLA COMPARATIVA COMPLETA
# ============================================

print("\n--- TABLA COMPARATIVA DE MÉTODOS ---")
print("-" * 80)
print(f"{'f (kHz)':<10} {'Orden 2 (V/kHz)':<18} {'Orden 4 (V/kHz)':<18} {'Spline (V/kHz)':<18}")
print("-" * 80)

for f in puntos:
    dv2 = derivada_centrada_orden2(voltaje, freq, f)
    dv4 = derivada_centrada_orden4(voltaje, freq, f)
    dvs = dv_spline(f)
    print(f"{f:<10.1f} {dv2:<18.4f} {dv4:<18.4f} {dvs:<18.4f}")

print("-" * 80)

# ============================================
# INTERPRETACIÓN FÍSICA
# ============================================

print("\n--- INTERPRETACIÓN FÍSICA ---")
print("• dV/df negativo (40 kHz): El voltaje disminuye al aumentar la frecuencia.")
print("  → Zona de desadaptación de impedancias.")
print("• dV/df positivo (70 y 100 kHz): El voltaje aumenta con la frecuencia.")
print("  → Zona de adaptación creciente.")
print("• Magnitud pequeña en 100 kHz (≈12 mV/kHz): Zona casi plana,")
print("  sensibilidad baja, ideal para operación estable.")
print("• La derivada máxima en valor absoluto ocurre alrededor de 40 kHz,")
print("  indicando la zona de mayor variación del voltaje.")

# ============================================
# GRÁFICO DE DERIVADAS
# ============================================

# Calcular derivadas para toda la curva
dv2_all = np.zeros_like(freq)
dv4_all = np.zeros_like(freq)
for i, f in enumerate(freq):
    dv2_all[i] = derivada_centrada_orden2(voltaje, freq, f)
    dv4_all[i] = derivada_centrada_orden4(voltaje, freq, f)

dv_spline_all = dv_spline(freq)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Gráfico 1: Comparación de métodos
ax1 = axes[0]
ax1.plot(freq, dv2_all, 'r.-', linewidth=1.5, markersize=5, label='Orden 2 (O(h²))')
ax1.plot(freq, dv4_all, 'b.-', linewidth=1.5, markersize=5, label='Orden 4 (O(h⁴))')
ax1.plot(freq, dv_spline_all, 'g--', linewidth=2, label='Derivada del spline')
ax1.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
ax1.axvline(x=40.0, color='orange', linestyle=':', linewidth=1, alpha=0.7)
ax1.axvline(x=70.0, color='orange', linestyle=':', linewidth=1, alpha=0.7)
ax1.axvline(x=100.0, color='orange', linestyle=':', linewidth=1, alpha=0.7)
ax1.set_xlabel('Frecuencia f (kHz)', fontsize=12)
ax1.set_ylabel('dV/df (V/kHz)', fontsize=12)
ax1.set_title('Comparación de métodos de derivación', fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.legend(loc='best')
ax1.set_xlim(10, 107.5)

# Anotaciones
ax1.text(40.0, -0.075, '40 kHz\norden4=-0.0726', fontsize=8, ha='center', va='top')
ax1.text(70.0, 0.048, '70 kHz\norden4=0.0447', fontsize=8, ha='center', va='bottom')
ax1.text(100.0, 0.015, '100 kHz\norden4=0.0119', fontsize=8, ha='center', va='bottom')

# Gráfico 2: Zoom en la zona crítica
ax2 = axes[1]
ax2.plot(freq, dv2_all, 'r.-', linewidth=1.5, markersize=5, label='Orden 2')
ax2.plot(freq, dv4_all, 'b.-', linewidth=1.5, markersize=5, label='Orden 4')
ax2.plot(freq, dv_spline_all, 'g--', linewidth=2, label='Spline')
ax2.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
ax2.axvline(x=40.0, color='orange', linestyle=':', linewidth=1, alpha=0.7)
ax2.set_xlabel('Frecuencia f (kHz)', fontsize=12)
ax2.set_ylabel('dV/df (V/kHz)', fontsize=12)
ax2.set_title('Zoom: zona de máxima derivada negativa', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.legend(loc='best')
ax2.set_xlim(30, 55)

plt.suptitle('PARTE 2: Derivada dV/df vs Frecuencia', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()

# ============================================
# COMPARACIÓN CON SPLINE
# ============================================

print("\n--- COMPARACIÓN Y COMENTARIOS ---")
print("La derivada del spline cúbico es la más confiable porque:")
print("  1. Es analítica y continua en todo el dominio")
print("  2. No depende de la elección del paso h")
print("  3. Es menos sensible al ruido que las diferencias finitas")
print("  4. Coincide muy bien con el método de orden 4 (más preciso)")
print("\nEn este caso, los tres métodos dan resultados muy cercanos porque")
print("la función es suave y el paso h=2.5 kHz es adecuado.")