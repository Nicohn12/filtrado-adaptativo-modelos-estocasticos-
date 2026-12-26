import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import root_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

# =================================================================
# 1. MATRIZ MULTICLASE P(X, Y)
# =================================================================
# X (Salida): 3 Clases (0, 1, 2). Por ende, |X| = 3.
# Y (Entrada): 4 Estados del sensor (0, 1, 2, 3)

# Filas: X=0, X=1, X=2. Columnas: Y=0, Y=1, Y=2, Y=3
# Diseñada para que el sensor 3 sea muy confuso y meta entropía.
P_XY = np.array([
    [0.20, 0.02, 0.02, 0.08],  # X=0 
    [0.02, 0.20, 0.02, 0.08],  # X=1 
    [0.02, 0.02, 0.20, 0.12]   # X=2 
])

num_clases = P_XY.shape[0] 

# Cota de fano generalizada

P_XY_plana = P_XY.flatten()
H_XY = -np.sum(P_XY_plana[P_XY_plana > 0] * np.log2(P_XY_plana[P_XY_plana > 0]))

P_Y = np.sum(P_XY, axis=0)
H_Y = -np.sum(P_Y[P_Y > 0] * np.log2(P_Y[P_Y > 0]))

# Entropía Condicional (La duda del dataset)
H_X_cond_Y = H_XY - H_Y

# LA FÓRMULA DEL PIZARRÓN: H(Pe) + Pe * log2(|X| - 1)
def fano_general(pe):
    if pe <= 0 or pe >= 1: return 0
    termino_1 = -pe * np.log2(pe) - (1 - pe) * np.log2(1 - pe) # Entropía binaria
    termino_2 = pe * np.log2(num_clases - 1)                   # Incertidumbre residual
    return termino_1 + termino_2

# Función objetivo para despejar Pe
def f_opt(pe):
    return fano_general(pe) - H_X_cond_Y

# Buscamos la raíz. Para 3 clases, el error máximo teórico es 66% (2/3)
res = root_scalar(f_opt, bracket=[0.0001, 0.66])
Pe_fano = res.root

print("="*50)
print(" RESULTADOS FANO GENERALIZADO (|X| = 3)")
print("="*50)
print(f"Entropía Condicional H(X|Y) : {H_X_cond_Y:.4f} bits")
print(f"Cota Inferior de Fano (Pe)  : {Pe_fano:.2%} de error mínimo absoluto")
print("="*50)


N_muestras = 20000

indices = np.random.choice(len(P_XY_plana), size=N_muestras, p=P_XY_plana)
X_data = indices // P_XY.shape[1]
Y_data = indices % P_XY.shape[1]
Y_data_sk = Y_data.reshape(-1, 1)


modelos = {
    "Regresión Logística": LogisticRegression(multi_class='multinomial'),
    "Naive Bayes": GaussianNB(),
    "Árbol de Decisión": DecisionTreeClassifier(),
    "Red Neuronal MLP": MLPClassifier(hidden_layer_sizes=(16, 16), max_iter=2000)
}

errores_empiricos = {}

print("\nEntrenando modelos multiclase...")
for nombre, modelo in modelos.items():
    modelo.fit(Y_data_sk, X_data)
    predicciones = modelo.predict(Y_data_sk)
    error_rate = np.mean(predicciones != X_data)
    errores_empiricos[nombre] = error_rate

nombres = list(errores_empiricos.keys())
valores_error = list(errores_empiricos.values())

plt.figure(figsize=(10, 6))
bars = plt.bar(nombres, valores_error, color=['#C44E52', '#DD8452', '#55A868', '#4C72B0'])

plt.axhline(y=Pe_fano, color='black', linestyle='--', linewidth=3, 
            label=f'Fano Generalizado (Mínimo = {Pe_fano:.2%})')

plt.ylim(0, max(max(valores_error) + 0.05, Pe_fano + 0.1))
plt.ylabel('Probabilidad de Error (Pe)')
plt.title('Clasificación Multiclase (|X|=3) vs Cota de Fano General')
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.7)

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.005, 
             f'{yval:.2%}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.show()