import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import root_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier



P_XY = np.array([
    [0.2125, 0.0375, 0.2125, 0.0375],  # Probabilidades de que sea X=0
    [0.0375, 0.2125, 0.0375, 0.2125]   # Probabilidades de que sea X=1
])


P_XY_plana = P_XY.flatten()
H_XY = -np.sum(P_XY_plana * np.log2(P_XY_plana))

P_Y = np.sum(P_XY, axis=0)
H_Y = -np.sum(P_Y * np.log2(P_Y))

# Entropía Condicional
H_X_cond_Y = H_XY - H_Y

# Función de Entropía Binaria
def entropia_binaria(pe):
    return -pe * np.log2(pe) - (1 - pe) * np.log2(1 - pe)

def f_opt(pe):
    return entropia_binaria(pe) - H_X_cond_Y

# busco la raíz para encontrar el Pe_min
res = root_scalar(f_opt, bracket=[0.0001, 0.4999])
Pe_fano = res.root

print("="*50)
print(" RESULTADOS DE TEORÍA DE LA INFORMACIÓN")
print("="*50)
print(f"Entropía Condicional H(X|Y) : {H_X_cond_Y:.4f} bits")
print(f"Cota Inferior de Fano (Pe)  : {Pe_fano:.2%} de error mínimo absoluto")
print("="*50)

# Generacion de los datos sinteticos

N_muestras = 20000

indices = np.random.choice(len(P_XY_plana), size=N_muestras, p=P_XY_plana)
X_data = indices // P_XY.shape[1]
Y_data = indices % P_XY.shape[1]

Y_data_sk = Y_data.reshape(-1, 1)


modelos = {
    "Regresión Logística\n(Modelo Lineal)": LogisticRegression(),
    "Naive Bayes\n(Probabilístico)": GaussianNB(),
    "Árbol de Decisión\n(No Lineal)": DecisionTreeClassifier(),
    "Red Neuronal MLP\n(Deep Learning)": MLPClassifier(hidden_layer_sizes=(16, 8), 
                                                       activation='relu', 
                                                       max_iter=2000, 
                                                       random_state=42)
}

errores_empiricos = {}

print("\nEntrenando modelos... (La Red Neuronal puede tardar un par de segundos)")
for nombre, modelo in modelos.items():
    modelo.fit(Y_data_sk, X_data)
    predicciones = modelo.predict(Y_data_sk)
    error_rate = np.mean(predicciones != X_data)
    errores_empiricos[nombre] = error_rate


nombres = list(errores_empiricos.keys())
valores_error = list(errores_empiricos.values())

plt.figure(figsize=(12, 7))
colores = ['#C44E52', '#DD8452', '#55A868', '#4C72B0']
bars = plt.bar(nombres, valores_error, color=colores)

plt.axhline(y=Pe_fano, color='black', linestyle='--', linewidth=3, 
            label=f'Cota Teórica de Fano (Error Mínimo Físico = {Pe_fano:.2%})')

plt.ylim(0, max(max(valores_error) + 0.05, 0.55))
plt.ylabel('Probabilidad de Error Empírica (Pe)', fontsize=12)
plt.title('Comparación: Modelos Clásicos vs Red Neuronal vs Cota de Fano\n(Dataset No Lineal con 15% de ruido)', fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(axis='y', linestyle='--', alpha=0.7)

for bar in bars:
    yval = bar.get_height()
    color_texto = 'darkgreen' if abs(yval - Pe_fano) < 0.01 else 'black'
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, 
             f'{yval:.2%}', ha='center', va='bottom', fontweight='bold', color=color_texto, fontsize=12)

plt.tight_layout()
plt.show()