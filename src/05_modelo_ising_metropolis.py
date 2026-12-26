import numpy as np
import matplotlib.pyplot as plt

N = 16                  
J = 1.0                 
pasos_termalizacion = 1000  
pasos_medicion = 1000       
T_array = np.linspace(1.5, 3.2, 35) 

def calcular_energia_cambio(config, a, b):
    """Calcula el delta V si damos vuelta el espín en (a,b) usando condiciones periódicas"""
    S = config[a, b]
    vecinos = config[(a+1)%N, b] + config[(a-1)%N, b] + config[a, (b+1)%N] + config[a, (b-1)%N]
    return 2 * J * S * vecinos

#  Barrido termico
magnetizacion_promedio = []
varianza_magnetizacion = [] # Susceptibilidad

print("Simulando barrido térmico... (puede tardar unos 10-15 segundos)")

for T in T_array:
    #  inicializo grilla al azar (ruido)
    config = 2 * np.random.randint(2, size=(N, N)) - 1
    
    # Dejo que se estabilice a esta temperatura
    for _ in range(pasos_termalizacion):
        for _ in range(N * N):
            a, b = np.random.randint(0, N, 2)
            dV = calcular_energia_cambio(config, a, b)
            if dV <= 0 or np.random.rand() < np.exp(-dV / T):
                config[a, b] *= -1

    #  guardo la magnetización paso a paso
    mediciones_M = []
    for _ in range(pasos_medicion):
        for _ in range(N * N):
            a, b = np.random.randint(0, N, 2)
            dV = calcular_energia_cambio(config, a, b)
            if dV <= 0 or np.random.rand() < np.exp(-dV / T):
                config[a, b] *= -1
        
        # guardo la magnetización absoluta de este paso
        M_actual = np.abs(np.sum(config)) / (N * N)
        mediciones_M.append(M_actual)
    
    
    # Promedio simple
    magnetizacion_promedio.append(np.mean(mediciones_M))
    
    # VARIANZA: Esta es la fluctuación 
    varianza = np.var(mediciones_M) / T
    varianza_magnetizacion.append(varianza)
    
    print(f"T: {T:.2f} | Mag Promedio: {magnetizacion_promedio[-1]:.2f} | Varianza: {varianza_magnetizacion[-1]:.4f}")

# Tc empírica buscando el máximo de la varianza
indice_pico = np.argmax(varianza_magnetizacion)
Tc_encontrada = T_array[indice_pico]


fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

Tc_teorica = 2.269

ax1.plot(T_array, magnetizacion_promedio, 'o-', color='#4C72B0', label='Magnetización <|M|>')
ax1.axvline(x=Tc_teorica, color='black', linestyle='--', alpha=0.5, label=f'Tc Teórica ({Tc_teorica:.3f})')
ax1.axvline(x=Tc_encontrada, color='red', linestyle=':', linewidth=2, label=f'Tc Medida ({Tc_encontrada:.3f})')
ax1.set_ylabel('Magnetización Absoluta', fontsize=12)
ax1.set_title('Modelo de Ising 2D: Transición de Fase y Suceptibilidad Magnetica', fontsize=14, fontweight='bold')
ax1.grid(True, linestyle=':', alpha=0.7)
ax1.legend()

ax2.plot(T_array, varianza_magnetizacion, 's-', color='#C44E52', label='Suceptibilidad Magnetica')
ax2.axvline(x=Tc_teorica, color='black', linestyle='--', alpha=0.5)
ax2.axvline(x=Tc_encontrada, color='red', linestyle=':', linewidth=2)
ax2.set_xlabel('Temperatura (T)', fontsize=12)
ax2.set_ylabel('Suceptibilidad Magnetica', fontsize=12)
ax2.annotate(f'PICO DE INESTABILIDAD\nTc = {Tc_encontrada:.2f}', 
             xy=(Tc_encontrada, max(varianza_magnetizacion)), 
             xytext=(Tc_encontrada + 0.2, max(varianza_magnetizacion) * 0.8),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=8))
ax2.grid(True, linestyle=':', alpha=0.7)
ax2.legend()

plt.tight_layout()
plt.show()

print("="*50)
print(f" RESULTADO DEL ALGORITMO:")
print(f" La Temperatura de Corte (Tc) encontrada por el pico de varianza es: {Tc_encontrada:.3f}")
print("="*50)