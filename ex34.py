"""
Item 34 - Temperatura da bateria durante a carga em carregador de 20 kW e de 80 kW.
Pack 230S1P com células EVE LF230 (LFP), carga de 10% a 80% de SOC.

Modelo: condução transiente 1D ao longo da altura de UMA célula (diferenças finitas).
Por simetria, células vizinhas idênticas (mesma corrente em série) não trocam calor
pelas faces laterais; o topo fica voltado para o ar da caixa (adiabático) e a base
troca calor com a placa fria pela almofada térmica.
Geração de calor uniforme no volume: q''' = (I²R + termo entrópico) / V_célula.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# DADOS DE ENTRADA

# --- Pack (seção 3.10) ---
N_SERIE = 230                # células em série (230S1P)
CAPACIDADE = 230.0           # Ah, capacidade da célula (datasheet EVE LF230)
R_EXT_PACK = 0.015           # Ω, barramentos e conexões (aquece fora das células)
SOC_INI, SOC_FIM = 0.10, 0.80   # janela de carga (seção 3.10)
ETA_CARREGADOR = 0.95        # eficiência do carregador (seção 3.10): bateria recebe η·P
OCV_SOC = [0.10, 0.30, 0.50, 1.00]    # curva OCV típica de LFP usada na seção 3.10
OCV_V = [3.20, 3.26, 3.29, 3.40]      # V por célula

# --- Célula EVE LF230 ---
MASSA_CEL = 4.14             # kg (datasheet)
COMP_CEL = 0.1739            # m, comprimento (datasheet)
ESP_CEL = 0.0539             # m, espessura (datasheet)
ALT_CEL = 0.2072             # m, altura (datasheet) -> direção do modelo 1D
CP_CEL = 1050.0              # J/kg·K, calor específico (literatura LFP prismática: 1000-1100)
K_ALTURA = 25.0              # W/m·K, condutividade ao longo das camadas (literatura: 20-30)
R_CEL_CASOS = [0.30e-3, 0.50e-3]   # Ω: impedância AC do datasheet (otimista) e DCR de revenda (conservador)
DUDT = 0.0                   # V/K, coeficiente entrópico (0 = termo reversível desprezado)
ETA_CELULA = 0.95            # eficiência da célula usada na seção 3.14.2 (caso limite: Q = P·(1-η))
T_MAX_CARGA = 60.0           # °C, limite de carga do datasheet
FAIXA_OPERACAO = (20.0, 35.0)  # °C, faixa desejada (seção 3.14.2)

# --- Placa fria (BTMS TKT-BCS5-CW) ---
T_FLUIDO_C = 25.0            # °C, temperatura de entrada do fluido entregue pelo BTMS
ESP_TIM = 1.5e-3             # m, espessura da almofada térmica célula -> placa
K_TIM = 2.0                  # W/m·K, condutividade da almofada térmica
H_PLACA = 1000.0             # W/m²K, convecção do água-glicol no canal da placa fria

# --- Condições iniciais e casos ---
T0_C = 25.0                  # °C, temperatura inicial (enunciado)
POTENCIAS = [20e3, 80e3]     # W, carregadores (enunciado)

# --- Malha ---
NZ = 60                      # nós ao longo da altura da célula
CFL = 0.45                   # fração do passo estável explícito


# PRÉ-CÁLCULOS

V_CEL = COMP_CEL * ESP_CEL * ALT_CEL          # m³, volume da célula
A_BASE = COMP_CEL * ESP_CEL                   # m², base em contato com a placa fria
RHO_CEL = MASSA_CEL / V_CEL                   # kg/m³, densidade efetiva
R2_BASE = ESP_TIM / K_TIM + 1 / H_PLACA       # m²K/W, resistência base -> fluido (por área)


def ocv(soc):
    return np.interp(soc, OCV_SOC, OCV_V)


def corrente(P_bat, soc, R_cel):
    """Corrente a potência constante nos terminais do pack:
    P = V·I, V = N·(OCV + I·R_cel) + I·R_ext  ->  (N·R_cel + R_ext)·I² + N·OCV·I - P = 0."""
    a = N_SERIE * R_cel + R_EXT_PACK
    b = N_SERIE * ocv(soc)
    return (-b + np.sqrt(b**2 + 4 * a * P_bat)) / (2 * a)


# SOLVER 1D (diferenças finitas, explícito)

def simular(P_carregador, R_cel, placa_fria=True, por_eficiencia=False):
    """por_eficiencia=True: calor da seção 3.14.2, Q_pack = P·(1-η), dividido entre as células."""
    P_bat = ETA_CARREGADOR * P_carregador
    dz = ALT_CEL / NZ
    alpha = K_ALTURA / (RHO_CEL * CP_CEL)
    dt = CFL * dz**2 / alpha
    C = RHO_CEL * CP_CEL * A_BASE * dz                 # J/K por volume de controle
    G_int = K_ALTURA * A_BASE / dz                     # W/K entre volumes
    G_base = A_BASE / (dz / (2 * K_ALTURA) + R2_BASE) if placa_fria else 0.0   # W/K, base -> fluido

    T = np.full(NZ, T0_C)                              # z = 0 na base (placa fria)
    soc, t = SOC_INI, 0.0
    hist = dict(t=[0.0], T_max=[T0_C], T_media=[T0_C], soc=[soc], I=[], Q=[])
    E_ger = E_placa = 0.0

    while soc < SOC_FIM:
        I = corrente(P_bat, soc, R_cel)
        if por_eficiencia:
            Q = P_carregador * (1 - ETA_CELULA) / N_SERIE      # W por célula
        else:
            Q = I**2 * R_cel + I * (np.mean(T) + 273.15) * DUDT   # W por célula
        q_vol = Q / NZ                                       # W por volume de controle

        fluxo = np.full(NZ, q_vol)
        dT = (T[1:] - T[:-1]) * G_int
        fluxo[:-1] += dT
        fluxo[1:] -= dT
        q_placa = G_base * (T[0] - T_FLUIDO_C)
        fluxo[0] -= q_placa                                  # topo (z = H) adiabático

        T = T + dt * fluxo / C
        soc += I * dt / (CAPACIDADE * 3600)
        t += dt
        E_ger += Q * dt
        E_placa += q_placa * dt
        hist["t"].append(t)
        hist["T_max"].append(T.max())
        hist["T_media"].append(T.mean())
        hist["soc"].append(soc)
        hist["I"].append(I)
        hist["Q"].append(Q)

    for k in hist:
        hist[k] = np.array(hist[k])
    E_arm = C * np.sum(T - T0_C)
    return dict(P=P_carregador, R=R_cel, placa=placa_fria, eta=por_eficiencia, T=T, hist=hist, dt=dt,
                z=(np.arange(NZ) + 0.5) * dz, E_ger=E_ger, E_placa=E_placa, E_arm=E_arm)


# SAÍDA

def tabela(casos):
    print("=" * 96)
    print("ITEM 34 - Temperatura da célula EVE LF230 durante a carga (10% -> 80% SOC)")
    print("=" * 96)
    print(f"Célula: {MASSA_CEL} kg, {V_CEL*1e3:.2f} L, c = {CP_CEL:.0f} J/kg·K, k_altura = {K_ALTURA} W/m·K")
    print(f"Placa fria: fluido a {T_FLUIDO_C} °C, R'' base->fluido = {R2_BASE*1e3:.2f} mK·m²/W "
          f"(R = {R2_BASE/A_BASE:.3f} K/W por célula)")
    print()
    print(f"{'P carreg.':>9s}{'R_cel':>8s}{'Arrefec.':>11s}{'t carga':>9s}{'I [A]':>13s}{'C-rate':>8s}"
          f"{'Q cél.':>8s}{'Q pack':>9s}{'T máx':>8s}{'ΔT int.':>9s}{'Bal.':>8s}")
    print(f"{'[kW]':>9s}{'[mΩ]':>8s}{'':>11s}{'[h]':>9s}{'':>13s}{'':>8s}{'[W]':>8s}{'[kW]':>9s}"
          f"{'[°C]':>8s}{'[K]':>9s}{'[%]':>8s}")
    for c in casos:
        h = c["hist"]
        Q_med = np.mean(h["Q"])
        bal = (c["E_ger"] - c["E_placa"] - c["E_arm"]) / c["E_ger"] * 100
        rot_R = "η=95%" if c["eta"] else f"{c['R']*1e3:.2f}"
        print(f"{c['P']/1e3:>9.0f}{rot_R:>8s}{'placa fria' if c['placa'] else 'adiabático':>11s}"
              f"{h['t'][-1]/3600:>9.2f}{h['I'].min():>6.1f}-{h['I'].max():<6.1f}{h['I'].mean()/CAPACIDADE:>8.2f}"
              f"{Q_med:>8.2f}{Q_med*N_SERIE/1e3:>9.2f}{h['T_max'].max():>8.1f}"
              f"{c['T'].max()-c['T'].min():>9.2f}{bal:>8.0e}")
    print()
    print(f"Limite de carga do datasheet: {T_MAX_CARGA:.0f} °C | faixa desejada: "
          f"{FAIXA_OPERACAO[0]:.0f}-{FAIXA_OPERACAO[1]:.0f} °C")
    for P in POTENCIAS:
        Q4 = P * (1 - 0.95)
        print(f"Referência seção 3.14.2 (P·(1-η), η = 95%) a {P/1e3:.0f} kW: {Q4/1e3:.1f} kW no pack")


TXT1, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
CORES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]


def rotulo(c):
    fonte = "Q = P·(1−η), η = 95%" if c["eta"] else f"I²R, R = {c['R']*1e3:.2f} mΩ"
    return f"{fonte}, {'placa fria' if c['placa'] else 'adiabático'}"


def estilo(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TXT2)
    ax.tick_params(colors=TXT2, labelsize=9)
    ax.xaxis.label.set_color(TXT1)
    ax.yaxis.label.set_color(TXT1)
    ax.title.set_color(TXT1)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def graficos(casos):
    # (a) temperatura máxima da célula x tempo, um painel por carregador
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200, sharey=True)
    for ax, P in zip(axs, POTENCIAS):
        sel = [c for c in casos if c["P"] == P]
        for cor, c in zip(CORES, sel):
            ax.plot(c["hist"]["t"] / 3600, c["hist"]["T_max"], color=cor, lw=2, label=rotulo(c))
        ax.axhspan(*FAIXA_OPERACAO, color="#e6e6e6", alpha=0.5, lw=0)
        ax.set_title(f"Carregador de {P/1e3:.0f} kW", fontsize=11, loc="left")
        ax.set_xlabel("Tempo [h]")
        estilo(ax)
    axs[0].set_ylabel("Temperatura máxima da célula [°C]")
    axs[0].legend(frameon=False, fontsize=8, labelcolor=TXT1, loc="upper left")
    fig.text(0.01, 0.01, "Faixa cinza: 20 a 35 °C (operação desejada, seção 3.14.2)",
             fontsize=8, color=TXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig("item34_temperatura_tempo.png")
    plt.close(fig)

    # (b) perfil ao longo da altura no fim da carga de 80 kW
    fig, ax = plt.subplots(figsize=(7, 5.2), dpi=200)
    sel = [c for c in casos if c["P"] == 80e3]
    for cor, c in zip(CORES, sel):
        ax.plot(c["T"], c["z"] * 1000, color=cor, lw=2, label=rotulo(c))
    ax.set_xlabel("Temperatura [°C]")
    ax.set_ylabel("Altura na célula [mm]  (0 = base, na placa fria)")
    ax.set_title("Perfil na célula ao fim da carga de 80 kW", fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=TXT1, loc="upper center",
              bbox_to_anchor=(0.5, -0.15), ncol=2)
    estilo(ax)
    fig.tight_layout()
    fig.savefig("item34_perfil_altura.png")
    plt.close(fig)


# EXECUÇÃO

if __name__ == "__main__":
    casos = []
    for P in POTENCIAS:
        for R in R_CEL_CASOS:
            for placa in (True, False):
                casos.append(simular(P, R, placa))
        for placa in (True, False):   # caso limite da seção 3.14.2
            casos.append(simular(P, R_CEL_CASOS[-1], placa, por_eficiencia=True))
    tabela(casos)
    graficos(casos)
    print("\nFiguras salvas: item34_temperatura_tempo.png, item34_perfil_altura.png")