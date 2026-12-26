import numpy as np
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt

import matplotlib.pyplot as plt


plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman", "Times New Roman"],
    "mathtext.fontset": "cm",
    "font.size": 14,          
    "axes.titlesize": 16,     
    "axes.labelsize": 14,
    "legend.fontsize": 11,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "figure.figsize": (8, 6), 
    "lines.linewidth": 2.0
})

np.random.seed(42)          # reproducibilidad

T       = 100.0              # duración total [s]
dt      = 0.001             # paso de tiempo  [s]
LAMBDA  = 3.0               # tasa de cambios de la señal telegráfica [Hz]

# Filtros
M       = 5                 # orden del filtro (taps)
MU      = 0.05              # paso LMS
LAM_RLS = 0.95  # factor de olvido RLS
DELTA   = 0.5            # inicialización P = I/DELTA  (chico → P grande → RLS agresivo)

# Canal BSC
P_ERROR_BSC = 0.15          # prob. de flip de bit

# Canal Pólya estacionario
R0_EST  = 5                 # bolas rojas iniciales
N0_EST  = 45                # bolas negras iniciales
ADD_EST = 3                 # bolas que se agregan por extracción (estacionario: misma cantidad)

# Canal Pólya no estacionario
R0_NE   = 3
N0_NE   = 47
ADD_R   = 4                 # se agrega más rojo → prob. error crece con el tiempo
ADD_N   = 2

# Resolución temporal del canal (el canal cambia cada DT_CH segundos)
DT_CH   = 0.05             # 50 ms

# ─────────────────────────────────────────────
#  1. SEÑAL TELEGRÁFICA
# ─────────────────────────────────────────────
t = np.arange(0, T, dt)
N = len(t)

# Genera tiempos de cambio con proceso de Poisson
cambios = np.cumsum(np.random.exponential(1/LAMBDA, int(T * LAMBDA * 3)))
cambios = cambios[cambios < T]

x = np.empty(N)
estado, idx = 1, 0
for c in cambios:
    fin = int(c / dt)
    x[idx:fin] = estado
    estado, idx = -estado, fin
x[idx:] = estado

# ─────────────────────────────────────────────
#  2. CANALES DE RUIDO
# ─────────────────────────────────────────────
N_ch = int(T / DT_CH)          # cantidad de muestras de canal
rep  = int(DT_CH / dt)         # factor de repetición al dominio continuo

def expandir(v):
    """Pasa vector de resolución canal → resolución señal."""
    return np.repeat(v, rep)[:N]

# --- BSC ---
bits_bsc = np.random.choice([1, -1], size=N_ch, p=[1-P_ERROR_BSC, P_ERROR_BSC])
ruido_bsc = expandir(bits_bsc)
d_bsc = x * ruido_bsc           # flip de bit = multiplicar por -1

# --- Pólya estacionario ---
def generar_polya(N_ch, r0, n0, add_r, add_n):
    ruido = np.zeros(N_ch)
    r, n = r0, n0
    for i in range(N_ch):
        p = r / (r + n)
        if np.random.rand() < p:
            ruido[i] = -1       # error (flip)
            r += add_r
        else:
            ruido[i] = 1        # correcto
            n += add_n
    return ruido

ruido_polya_est = expandir(generar_polya(N_ch, R0_EST, N0_EST, ADD_EST, ADD_EST))
d_polya_est = x * ruido_polya_est

# --- Pólya no estacionario ---
ruido_polya_ne = expandir(generar_polya(N_ch, R0_NE, N0_NE, ADD_R, ADD_N))
d_polya_ne = x * ruido_polya_ne


def lms(d, ref, M, mu):
    """
    d   : señal recibida (con ruido) → entrada al filtro
    ref : señal original             → señal deseada (para calcular error)
    Devuelve: estimación y, error e
    """
    N = len(d)
    w = np.zeros(M)
    y = np.zeros(N)
    e = np.zeros(N)
    buf = np.zeros(M)           # buffer circular (más eficiente que lista)

    for n in range(N):
        buf = np.roll(buf, 1)
        buf[0] = d[n]

        y[n] = w @ buf
        e[n] = ref[n] - y[n]
        w   += mu * e[n] * buf  # gradiente normalizado simple
    return y, e


def rls(d, ref, M, lam, delta):
    N  = len(d)
    w  = np.zeros(M)
    P  = np.eye(M) / delta      # P grande → aprendizaje agresivo al inicio
    y  = np.zeros(N)
    e  = np.zeros(N)
    buf = np.zeros(M)

    for n in range(N):
        buf = np.roll(buf, 1)
        buf[0] = d[n]

        y[n] = w @ buf
        e[n] = ref[n] - y[n]

        Pu   = P @ buf
        k    = Pu / (lam + buf @ Pu)   # ganancia de Kalman
        w   += k * e[n]
        P    = (P - np.outer(k, Pu)) / lam
        P    = (P + P.T) /  2   # ← esta línea es el fix
    return y, e


def hibrido(d, ref, M, mu, lam, delta, t_switch):
    """RLS durante t_switch segundos, luego LMS."""
    N  = len(d)
    w  = np.zeros(M)
    P  = np.eye(M) / delta
    y  = np.zeros(N)
    e  = np.zeros(N)
    buf = np.zeros(M)
    n_sw = int(t_switch / dt)

    for n in range(N):
        buf = np.roll(buf, 1)
        buf[0] = d[n]

        y[n] = w @ buf
        e[n] = ref[n] - y[n]

        if n < n_sw:                    # fase RLS
            Pu   = P @ buf
            k    = Pu / (lam + buf @ Pu)
            w   += k * e[n]
            P    = (P - np.outer(k, Pu)) / lam
        else:                           # fase LMS
            w   += mu * e[n] * buf

    return y, e

def hibrido_inverso(d, ref, M, mu, lam, delta, t_switch, dt=0.001):
    """
    Híbrido Inverso (LMS -> RLS):
    Usa LMS durante los primeros t_switch segundos para estabilizar los pesos 
    de forma segura. Luego conmuta a RLS para lograr el error mínimo absoluto.
    """
    N = len(d)
    w = np.zeros(M)
    
    # Matriz P para el RLS (se inicializa pero no se usa hasta el switch)
    P = np.eye(M) / delta 
    
    y = np.zeros(N)
    e = np.zeros(N)
    buf = np.zeros(M)
    
    n_sw = int(t_switch / dt)

    for n in range(N):
        buf = np.roll(buf, 1)
        buf[0] = d[n]

        # La salida y el error se calculan igual sin importar qué filtro opere
        y[n] = w @ buf
        e[n] = ref[n] - y[n]

        if n < n_sw:
            w += mu * e[n] * buf
            
        else:
            # Hereda los pesos 'w' pre-entrenados por el LMS, evitando los 
            # sobreimpulsos masivos del arranque ciego.
            Pu = P @ buf
            k = Pu / (lam + buf @ Pu)
            w += k * e[n]
            
            P = (P - np.outer(k, Pu)) / lam
            P = (P + P.T) / 2

    return y, e




def hibrido_dinamico(d, ref, M, mu, lam, delta, ventana=50):
    """
    Híbrido Dinámico: Evalúa el MSE de LMS y RLS en una ventana de 'N' muestras.
    Cuando el MSE del RLS supera al del LMS, apaga el RLS permanentemente.
    """
    N = len(d)
    
    # Pesos independientes para cada filtro
    w_lms = np.zeros(M)
    w_rls = np.zeros(M)
    P = np.eye(M) / delta
    
    y = np.zeros(N)
    e = np.zeros(N)
    buf = np.zeros(M)
    
    # Historiales para calcular el MSE de corto plazo
    err_hist_lms = np.zeros(ventana)
    err_hist_rls = np.zeros(ventana)
    
    usando_rls = True
    
    for n in range(N):
        buf = np.roll(buf, 1)
        buf[0] = d[n]
        
        y_lms_val = w_lms @ buf
        e_lms_val = ref[n] - y_lms_val
        w_lms += mu * e_lms_val * buf
        
        if usando_rls:
            y_rls_val = w_rls @ buf
            e_rls_val = ref[n] - y_rls_val
            
            Pu = P @ buf
            k = Pu / (lam + buf @ Pu)
            w_rls += k * e_rls_val
            P = (P - np.outer(k, Pu)) / lam
            P = (P + P.T) / 2
            
            idx = n % ventana
            err_hist_lms[idx] = e_lms_val**2
            err_hist_rls[idx] = e_rls_val**2
            
            if n >= ventana:
                mse_local_lms = np.mean(err_hist_lms)
                mse_local_rls = np.mean(err_hist_rls)
                
                if mse_local_rls > mse_local_lms:
                    usando_rls = False 
                    print(f"Corte dinámico a LMS en t = {n*dt:.3f} s")

            y[n] = y_rls_val
            e[n] = e_rls_val
            
        else:
            y[n] = y_lms_val
            e[n] = e_lms_val

    return y, e



T_SW = 0.5      

y_lms_bsc,  e_lms_bsc  = lms(d_bsc,       x, M, MU)
y_rls_bsc,  e_rls_bsc  = rls(d_bsc,       x, M, LAM_RLS, DELTA)
y_hib_bsc,  e_hib_bsc  = hibrido(d_bsc,   x, M, MU, LAM_RLS, DELTA, T_SW)

y_lms_est,  e_lms_est  = lms(d_polya_est,  x, M, MU)
y_rls_est,  e_rls_est  = rls(d_polya_est,  x, M, LAM_RLS, DELTA)
y_hib_est,  e_hib_est  = hibrido(d_polya_est, x, M, MU, LAM_RLS, DELTA, T_SW)

y_lms_ne,   e_lms_ne   = lms(d_polya_ne,   x, M, MU)
y_rls_ne,   e_rls_ne   = rls(d_polya_ne,   x, M, LAM_RLS, DELTA)
y_hib_ne,   e_hib_ne   = hibrido(d_polya_ne,  x, M, MU, LAM_RLS, DELTA, T_SW)

VENTANA_MSE = 100 
y_hib_bsc,  e_hib_bsc  = hibrido_dinamico(d_bsc,       x, M, MU, LAM_RLS, DELTA, VENTANA_MSE)
y_hib_est,  e_hib_est  = hibrido_dinamico(d_polya_est, x, M, MU, LAM_RLS, DELTA, VENTANA_MSE)
y_hib_ne,   e_hib_ne   = hibrido_dinamico(d_polya_ne,  x, M, MU, LAM_RLS, DELTA, VENTANA_MSE)

T_SW = 0.5  

y_hib_bsc,  e_hib_bsc  = hibrido_inverso(d_bsc,       x, M, MU, LAM_RLS, DELTA, T_SW)
y_hib_est,  e_hib_est  = hibrido_inverso(d_polya_est, x, M, MU, LAM_RLS, DELTA, T_SW)
y_hib_ne,   e_hib_ne   = hibrido_inverso(d_polya_ne,  x, M, MU, LAM_RLS, DELTA, T_SW)


ZOOM = 5.0      # segundos que se muestran en los gráficos de señal

fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
fig.suptitle("Señales transmitidas por cada canal", fontsize=15, fontweight='bold')

datos = [
    (x,             "Señal Original",               'black'),
    (d_bsc,         "Canal BSC (Ruido Blanco)",     '#2980B9'),
    (d_polya_est,   "Canal Pólya Estacionario",     '#C0392B'),
    (d_polya_ne,    "Canal Pólya No Estacionario",  '#D35400'),
]

for ax, (señal, titulo, color) in zip(axes, datos):
    ax.plot(t, señal, color=color, linewidth=0.8, alpha=0.8)
    ax.plot(t, x, color='black', linewidth=1.0, linestyle='--', alpha=0.2)
    ax.set_title(titulo, fontsize=12, fontweight='bold', loc='left')
    ax.set_ylim(-1.5, 1.5)
    ax.set_xlim(0, ZOOM)
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel("Tiempo [s]", fontsize=12)
plt.tight_layout()
fig.subplots_adjust(top=0.92) 

fig.savefig("grafico_comparativa_canales.pdf", format='pdf', bbox_inches='tight')
plt.show()
def plot_comparacion(canal_name, d_canal, y_lms, y_rls, color_lms, color_rls):
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    fig.suptitle(f"LMS vs RLS — {canal_name}", fontsize=13, fontweight='bold')

    for ax, y, color, label in zip(axes,
                                   [y_lms, y_rls],
                                   [color_lms, color_rls],
                                   ['LMS', 'RLS']):
        ax.plot(t, x,        color='black',  linewidth=1.5, linestyle='--', label='Original', alpha=0.6)
        ax.plot(t, d_canal,  color='orange', linewidth=0.8, alpha=0.5,      label='Recibida')
        ax.plot(t, y,        color=color,    linewidth=1.5,                 label=label)
        ax.set_title(label)
        ax.set_ylim(-1.5, 1.5)
        ax.set_xlim(0, ZOOM)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.4)

    axes[-1].set_xlabel("Tiempo [s]")
    plt.tight_layout()
    
    nombre_archivo = canal_name.replace(' ', '_')
    fig.savefig(f"grafico_completo_{nombre_archivo}.pdf", format='pdf', bbox_inches='tight')
    
    return fig

fig2 = plot_comparacion("Canal BSC",             d_bsc,       y_lms_bsc, y_rls_bsc, 'steelblue', 'seagreen')
fig3 = plot_comparacion("Canal Polya Estacionario", d_polya_est, y_lms_est, y_rls_est, 'tomato', 'seagreen')
fig4 = plot_comparacion("Canal Polya No Estacionario", d_polya_ne, y_lms_ne, y_rls_ne, 'darkorange', 'seagreen')


def mse_suavizado(e, ventana=200):
    kernel = np.ones(ventana) / ventana
    return np.convolve(e**2, kernel, mode='valid')

t_s = t[:len(mse_suavizado(e_lms_bsc))]

fig_mse, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
fig_mse.suptitle("Curvas de aprendizaje — MSE suavizado", fontsize=13, fontweight='bold')

canales = [
    ("BSC",                e_lms_bsc, e_rls_bsc, e_hib_bsc),
    ("Polya Estacionario", e_lms_est, e_rls_est, e_hib_est),
    ("Polya No Estacionario", e_lms_ne, e_rls_ne, e_hib_ne),
]

for ax, (nombre, e_l, e_r, e_h) in zip(axes, canales):
    ax.plot(t_s, mse_suavizado(e_l), color='steelblue',  label='LMS',     alpha=0.85)
    ax.plot(t_s, mse_suavizado(e_r), color='seagreen',   label='RLS',     alpha=0.85)
    ax.plot(t_s, mse_suavizado(e_h), color='mediumpurple', label='Híbrido', linewidth=2)
    ax.axvline(T_SW, color='black', linestyle=':', linewidth=1.5, label=f'Switch ({T_SW}s)')
    ax.set_title(nombre)
    ax.set_ylabel("MSE")
    ax.set_yscale('log')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, which='both', alpha=0.35)

axes[-1].set_xlabel("Tiempo [s]")
plt.tight_layout()
fig_mse.savefig("grafico_Curvas_MSE.pdf", format='pdf', bbox_inches='tight')



skip = int(1.0 / dt)  

def mse_permanente(e): return np.mean(e[skip:]**2)
def mse_total(e): return np.mean(e**2)

print("\n" + "="*75)
print(" 1. MSE GLOBAL (INCLUYE TRANSITORIO DE ARRANQUE)")
print(" ¿Quién minimiza el error total en los 100 segundos?")
print("="*75)
print(f"  {'CANAL':<24} {'LMS':>10} {'RLS':>10} {'HÍBRIDO DINÁMICO':>20}")
print("-" * 75)
for nombre, el, er, eh in [
    ("BSC",                  e_lms_bsc, e_rls_bsc, e_hib_bsc),
    ("Polya Estacionario",   e_lms_est, e_rls_est, e_hib_est),
    ("Polya No Estacionario", e_lms_ne,  e_rls_ne,  e_hib_ne),
]:
    print(f"  {nombre:<24} {mse_total(el):>10.4f} {mse_total(er):>10.4f} {mse_total(eh):>20.4f}")

print("\n\n" + "="*75)
print(" 2. MSE EN RÉGIMEN PERMANENTE (DESCARTANDO 1er SEGUNDO)")
print(" ¿Quién es más estable a largo plazo?")
print("="*75)
print(f"  {'CANAL':<24} {'LMS':>10} {'RLS':>10} {'HÍBRIDO DINÁMICO':>20}")
print("-" * 75)
for nombre, el, er, eh in [
    ("BSC",                  e_lms_bsc, e_rls_bsc, e_hib_bsc),
    ("Polya Estacionario",   e_lms_est, e_rls_est, e_hib_est),
    ("Polya No Estacionario", e_lms_ne,  e_rls_ne,  e_hib_ne),
]:
    print(f"  {nombre:<24} {mse_permanente(el):>10.4f} {mse_permanente(er):>10.4f} {mse_permanente(eh):>20.4f}")
print("="*75 + "\n")


inicio_zoom = int((T - 5.0) / dt) 

def plot_zoom_final(canal_name, d_canal, y_lms, y_rls, color_lms, color_rls):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    fig.suptitle(f"Detalle final (Últimos 5s) — {canal_name}", fontsize=18, fontweight='bold')

    for ax, y, color_filtro, label in zip(axes,
                                          [y_lms, y_rls],
                                          [color_lms, color_rls],
                                          ['LMS', 'RLS']):
        
        # 1. Señal Original
        ax.plot(t[inicio_zoom:], x[inicio_zoom:], color='black', linewidth=3.0, linestyle='--', label='Original', zorder=3)
        
        # 2. Ruido
        ax.plot(t[inicio_zoom:], d_canal[inicio_zoom:], color='#B0BEC5', linewidth=1.5, label='Recibida', zorder=1)
        
        # 3. Filtro (Estimación)
        ax.plot(t[inicio_zoom:], y[inicio_zoom:], color=color_filtro, linewidth=2.5, label='Estimación', zorder=2)
        
        ax.set_title(f"Filtro {label}", fontsize=15, fontweight='bold')
        ax.set_ylim(-1.8, 1.8)
        
        ax.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='black', framealpha=1.0, fontsize=12)
        
        ax.grid(True, linestyle='--', linewidth=0.7, alpha=0.7)

    axes[-1].set_xlabel("Tiempo [s]", fontsize=14, fontweight='bold')
    
    nombre_archivo = canal_name.replace(' ', '_')
    fig.savefig(f"grafico_zoom_{nombre_archivo}.pdf", format='pdf', bbox_inches='tight')
    
    return fig

fig_zoom_bsc = plot_zoom_final("Canal BSC", d_bsc, y_lms_bsc, y_rls_bsc, '#0000FF', '#CC0000')
fig_zoom_est = plot_zoom_final("Canal Polya Estacionario", d_polya_est, y_lms_est, y_rls_est, '#0000FF', '#CC0000')
fig_zoom_ne  = plot_zoom_final("Canal Polya No Estacionario", d_polya_ne, y_lms_ne, y_rls_ne, '#0000FF', '#CC0000')

plt.show()