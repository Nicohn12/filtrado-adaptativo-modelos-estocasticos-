import numpy as np
import matplotlib.pyplot as plt

def simular_ou_discreto(T, N, theta, mu, sigma):
    """
    Simula un proceso de Ornstein-Uhlenbeck usando el modelo discreto de Nacimiento/Muerte.
    """
    dt = T / N
    dx = sigma * np.sqrt(dt)
    
    t = np.linspace(0, T, N+1)
    X = np.zeros(N+1)
    X[0] = 0.0 
    
    for i in range(N):
        x = X[i]
        
        # 1. Calculamos la probabilidad dinámica de subir
        p_up = 0.5 + (theta * (mu - x) * np.sqrt(dt)) / (2 * sigma)
        
        # Por seguridad numérica (si los pasos son muy grandes), acotamos entre 0 y 1
        p_up = np.clip(p_up, 0.0, 1.0)
        
        # 2. Tiramos la moneda virtual
        if np.random.rand() < p_up:
            X[i+1] = x + dx  # Nacimiento (Sube)
        else:
            X[i+1] = x - dx  # Muerte (Baja)
            
    return t, X

# Parametros 

T_total = 100.0
N_pasos = 20000
volatilidad_sigma = 1.0

np.random.seed(43)

# CASO 1: Ornstein-Uhlenbeck Clásico

t, X_ou = simular_ou_discreto(T=T_total, N=N_pasos, 
                              theta = 0.5,   # Resorte fuerte
                              mu=0.0,      # Anclado en 0
                              sigma=volatilidad_sigma)


# CASO 2: Theta = 0

t, X_browniano = simular_ou_discreto(T=T_total, N=N_pasos, 
                                     theta=0.0,   # SIN resorte
                                     mu=0.0,      # Media engañosa (no debería afectarle)
                                     sigma=volatilidad_sigma)


plt.figure(figsize=(12, 6))

plt.plot(t, X_ou, label=r'OU Clásico ($\theta=0.5$, $\mu=0$)', color='#C44E52', alpha=0.9, linewidth=1.5)
plt.plot(t, X_browniano, label=r'Movimiento Browniano ($\theta=0$, $\mu=0$)', color='#4C72B0', alpha=0.7, linewidth=1.5)

plt.axhline(0.0, color='black', linestyle='--', alpha=0.5, label='Media del OU (0.0)')

plt.title('Comparación: Ornstein-Uhlenbeck vs Movimiento Browniano ($\ttheta=0$)', fontsize=14, fontweight='bold')
plt.xlabel('Tiempo (t)', fontsize=12)
plt.ylabel('Valor del Proceso $X_t$', fontsize=12)
plt.legend(loc='upper left', fontsize=11)
plt.grid(True, linestyle=':', alpha=0.7)

plt.tight_layout()
plt.show()