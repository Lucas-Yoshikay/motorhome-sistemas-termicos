"""
Item 33 - Temperatura do disco de freio durante frenagem de 30 m/s para 10 m/s
em 5 s, partindo de 25 C. Simulacao multidimensional (2D axissimetrica r-z)
por volumes finitos / diferencas finitas, esquema explicito.

Pecas (catalogo Brembo):
  Disco dianteiro 09.9762.10 (Iveco Daily): ventilado, 301 x 30 mm, esp. min. 27 mm
  Pastilha P A6 031 (WVA 29122): 175 x 86 x 22 mm (dimensoes da plaqueta)

Dominio simulado: UM dos dois aneis de atrito do disco ventilado, em (r, z):
    z = 0      -> face de atrito (recebe o fluxo q''(r,t) na coroa da pastilha)
    z = e_anel -> face interna, lado das aletas (adiabatica por hipotese)
    r = r_anel_i, r = r_ext -> bordas (adiabaticas)
Por simetria, o outro anel de atrito do mesmo disco tem comportamento identico.

"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIGMA = 5.670374419e-8
G = 9.81


# DADOS DE ENTRADA

# --- Veiculo ---
MASSA = 4000.0               # kg (item 18)
V0, V1, T_FREN = 30.0, 10.0, 5.0   # m/s, m/s, s (enunciado)
T0_C = 25.0                  # C, temperatura inicial (enunciado)
T_AR_C = 25.0                # C, ar ambiente

# Geometria. x medido a partir da frente do veiculo.
X_EIXO_DIANT = 842.54 + 393.32 + 999.81 / 2          # mm
X_EIXO_TRAS = X_EIXO_DIANT + 999.81 / 2 + 3230.2 + 999.81 / 2  # mm
X_CG = 7999.88 / 2                                    # mm, CG no meio do veiculo
ALTURA_CARROCERIA = 1904.65 + 841.86                  # mm 
VAO_LIVRE = 350.0            # mm
H_CG = (ALTURA_CARROCERIA + VAO_LIVRE) / 4            # mm, CG a 1/4 da altura total
R_RODA = 0.35                # m, raio da roda (pneu ~225/65 R16, hipotese)
N_DISCOS_DIANT = 2

# --- Disco (Brembo 09.9762.10) ---
R_EXT = 0.301 / 2            # m (catalogo)
ESP_TOTAL = 0.030            # m (catalogo)
ESP_ANEL = 0.0095           # m, espessura de cada anel de atrito (hipotese: ~9-10 mm)
R_ANEL_INT = 0.090           # m, raio interno do anel de atrito (hipotese)
K_D, RHO_D, C_D = 50.0, 7200.0, 480.0   # ferro fundido cinzento (FC-250 / GG25)
EPS_D = 0.55                 # emissividade do ferro fundido oxidado

# --- Pastilha (Brembo P A6 031) - coroa de atrito (hipoteses) ---
R_PAST_I = 0.095             # m
R_PAST_E = 0.148             # m
ANG_PASTILHA_GRAUS = 72.0    # setor do material de atrito
K_P, RHO_P, C_P = 1.5, 2400.0, 1000.0   # material de atrito semimetalico (ordem de grandeza)
DISTRIBUICAO = "pressao_uniforme"        # ou "desgaste_uniforme"

# --- Malha e tempo ---
NR, NZ = 120, 38             # celulas em r e z
CFL = 0.9                    # fracao do passo maximo estavel
T_FINAL = T_FREN             # s (pode estender para ver o pos-frenagem)



# PRE-CALCULOS

def preparar():
    a = (V0 - V1) / T_FREN
    L = (X_EIXO_TRAS - X_EIXO_DIANT) / 1000
    b = (X_EIXO_TRAS - X_CG) / 1000           # distancia CG -> eixo traseiro
    h = H_CG / 1000
    frac_diant = b / L + (a / G) * (h / L)

    e_d = np.sqrt(K_D * RHO_D * C_D)
    e_p = np.sqrt(K_P * RHO_P * C_P)
    gamma = e_d / (e_d + e_p)                 # fracao do calor que vai ao disco

    # fracao da potencia total que entra em UM anel de atrito do disco dianteiro
    frac_anel = frac_diant / N_DISCOS_DIANT / 2 * gamma
    frac_coberta = np.radians(ANG_PASTILHA_GRAUS) / (2 * np.pi)
    return dict(a=a, L=L, b=b, h=h, frac_diant=frac_diant, gamma=gamma,
                frac_anel=frac_anel, frac_coberta=frac_coberta, e_d=e_d, e_p=e_p)


def velocidade(t):
    return V0 - (V0 - V1) / T_FREN * t if t <= T_FREN else V1


def potencia_total(t, a):
    """Potencia de frenagem do veiculo inteiro [W]."""
    return MASSA * a * velocidade(t) if t <= T_FREN else 0.0


def peso_radial(r_f):
    """Integral de w(r)·2πr dr em cada célula (fração do fluxo do anel por célula).
    r_f: faces radiais. Retorna fração por célula (soma = 1)."""
    ri = np.clip(r_f[:-1], R_PAST_I, R_PAST_E)
    re = np.clip(r_f[1:], R_PAST_I, R_PAST_E)
    if DISTRIBUICAO == "pressao_uniforme":       # q'' ∝ r
        num = (re**3 - ri**3)
        den = (R_PAST_E**3 - R_PAST_I**3)
    else:                                         # q'' uniforme
        num = (re**2 - ri**2)
        den = (R_PAST_E**2 - R_PAST_I**2)
    return num / den


def q2_local(r, P_anel):
    """Fluxo médio local q''(r) [W/m²] na face, para potência P_anel no anel."""
    if not (R_PAST_I <= r <= R_PAST_E):
        return 0.0
    if DISTRIBUICAO == "pressao_uniforme":
        return P_anel * r / (2 * np.pi * (R_PAST_E**3 - R_PAST_I**3) / 3)
    return P_anel / (np.pi * (R_PAST_E**2 - R_PAST_I**2))


def props_ar(T):
    mu = 1.716e-5 * (T / 273.15) ** 1.5 * (273.15 + 110.4) / (T + 110.4)
    k = 0.0241 * (T / 273.15) ** 1.5 * (273.15 + 194.0) / (T + 194.0)
    rho = 101325 / (287.05 * T)
    return k, mu / rho


def h_disco_girante(t, T_sup):
    """Estimativa de h médio de disco girante em ar parado (ordem de grandeza):
    laminar Nu = 0,36 Re^0,5 (Re < 2,4e5); turbulento Nu = 0,015 Re^0,8."""
    w = velocidade(t) / R_RODA
    Tf = 0.5 * (T_sup + T_AR_C + 273.15)
    k, nu = props_ar(Tf)
    Re = w * R_EXT**2 / nu
    Nu = 0.36 * Re**0.5 if Re < 2.4e5 else 0.015 * Re**0.8
    return Nu * k / R_EXT



# SOLVER 2D AXISSIMETRICO (volumes finitos)

def simular(nr=NR, nz=NZ, t_final=T_FINAL, salvar_em=(1.0, 3.0, 5.0), verbose=True):
    p = preparar()
    r_f = np.linspace(R_ANEL_INT, R_EXT, nr + 1)
    z_f = np.linspace(0.0, ESP_ANEL, nz + 1)
    r_c = 0.5 * (r_f[:-1] + r_f[1:])
    z_c = 0.5 * (z_f[:-1] + z_f[1:])
    dr, dz = r_f[1] - r_f[0], z_f[1] - z_f[0]

    A_anel = np.pi * (r_f[1:] ** 2 - r_f[:-1] ** 2)          # área da face de cada anel
    V = np.outer(A_anel, np.full(nz, dz))                      # volume [nr, nz]
    C = RHO_D * C_D * V                                        # capacidade térmica

    # condutâncias entre células
    Gr = K_D * (2 * np.pi * r_f[1:-1] * dz) / dr               # faces radiais internas [nr-1]
    Gz = K_D * A_anel / dz                                     # faces axiais internas [nr]
    Gr2 = np.repeat(Gr[:, None], nz, axis=1)
    Gz2 = np.repeat(Gz[:, None], nz - 1, axis=1)

    # passo de tempo estável (soma das condutâncias por célula)
    Gsum = np.zeros((nr, nz))
    Gsum[:-1, :] += Gr2
    Gsum[1:, :] += Gr2
    Gsum[:, :-1] += Gz2
    Gsum[:, 1:] += Gz2
    Gsum[:, 0] += (300.0 + 4 * EPS_D * SIGMA * 900**3) * A_anel   # folga p/ perdas
    dt = CFL * np.min(C / Gsum)
    n_passos = int(np.ceil(t_final / dt))
    dt = t_final / n_passos

    w_cel = peso_radial(r_f)                                   # fração do fluxo por anel
    T = np.full((nr, nz), T0_C + 273.15)
    T_ar = T_AR_C + 273.15

    hist = dict(t=[0.0], T_sup_max=[T0_C], T_sup_ref=[T0_C], T_media=[T0_C], r_max=[np.nan])
    i_ref = int(np.argmin(abs(r_c - 0.5 * (R_PAST_I + R_PAST_E))))
    campos = {}
    E_in = E_perdas = 0.0

    for n in range(n_passos):
        t = n * dt
        tm = t + 0.5 * dt
        P_anel = p["frac_anel"] * potencia_total(tm, p["a"])
        q_cel = P_anel * w_cel                                 # W por anel na face z=0

        fluxo = np.zeros_like(T)
        # condução radial
        dTr = (T[1:, :] - T[:-1, :]) * Gr2
        fluxo[:-1, :] += dTr
        fluxo[1:, :] -= dTr
        # condução axial
        dTz = (T[:, 1:] - T[:, :-1]) * Gz2
        fluxo[:, :-1] += dTz
        fluxo[:, 1:] -= dTz
        # face de atrito: fonte + perdas na fração não coberta pela pastilha
        T_s = T[:, 0] + q_cel / A_anel * (dz / 2) / K_D          # T na superfície (extrap.)
        h = h_disco_girante(tm, float(np.max(T_s)))
        perdas = (1 - p["frac_coberta"]) * A_anel * (
            h * (T_s - T_ar) + EPS_D * SIGMA * (T_s**4 - T_ar**4))
        fluxo[:, 0] += q_cel - perdas

        T = T + dt * fluxo / C
        E_in += q_cel.sum() * dt
        E_perdas += perdas.sum() * dt

        t_novo = (n + 1) * dt
        q_s = P_anel * w_cel / A_anel
        T_s = T[:, 0] + q_s * (dz / 2) / K_D
        hist["t"].append(t_novo)
        hist["T_sup_max"].append(T_s.max() - 273.15)
        hist["T_sup_ref"].append(T_s[i_ref] - 273.15)
        hist["T_media"].append(np.sum(C * T) / C.sum() - 273.15)
        hist["r_max"].append(r_c[np.argmax(T_s)])
        for ts in salvar_em:
            if ts not in campos and t_novo >= ts - 1e-12:
                campos[ts] = dict(T=T.copy() - 273.15, T_s=T_s.copy() - 273.15)

    for k in hist:
        hist[k] = np.array(hist[k])
    E_arm = np.sum(C * (T - (T0_C + 273.15)))
    res = dict(p=p, r_c=r_c, z_c=z_c, r_f=r_f, z_f=z_f, dt=dt, n=n_passos,
               T=T - 273.15, hist=hist, campos=campos,
               E_in=E_in, E_perdas=E_perdas, E_arm=E_arm,
               massa_anel=RHO_D * V.sum())
    if verbose:
        relatorio(res)
    return res



# Validacao: solido semi-infinito com fluxo linearmente decrescente

def analitico_semi_infinito(t, q0, c):
    """ΔT_superfície para q''(t) = q0 - c·t (Duhamel):
    ΔT = (2/k)·sqrt(α t/π)·(q0 - (2/3)·c·t)."""
    alpha = K_D / (RHO_D * C_D)
    return 2 / K_D * np.sqrt(alpha * t / np.pi) * (q0 - 2 / 3 * c * t)


def relatorio(res):
    p, h = res["p"], res["hist"]
    print("=" * 72)
    print("ITEM 33 - Disco de freio dianteiro (um anel de atrito, 2D r-z)")
    print("=" * 72)
    E_veic = 0.5 * MASSA * (V0**2 - V1**2)
    print(f"Energia dissipada pelo veículo     = {E_veic/1e3:.0f} kJ  (a = {p['a']:.1f} m/s²)")
    print(f"Entre-eixos = {p['L']*1000:.0f} mm | CG -> eixo tras. = {p['b']*1000:.0f} mm | h_CG = {p['h']*1000:.0f} mm")
    print(f"Fração no eixo dianteiro (dinâmica) = {p['frac_diant']*100:.1f} %")
    print(f"Partição de calor ao disco (efusividades) = {p['gamma']*100:.1f} %")
    print(f"Fração da potência total por anel   = {p['frac_anel']*100:.2f} %")
    print(f"Massa do anel simulado              = {res['massa_anel']:.2f} kg")
    print(f"Malha {NR}x{NZ}, dt = {res['dt']*1e3:.3f} ms, {res['n']} passos")
    print()
    print(f"T máx. na superfície (t = {T_FINAL:.0f} s) = {h['T_sup_max'][-1]:.0f} °C "
          f"(em r = {h['r_max'][-1]*1000:.0f} mm)")
    print(f"T máx. ao longo da frenagem         = {h['T_sup_max'].max():.0f} °C "
          f"(t = {h['t'][np.argmax(h['T_sup_max'])]:.2f} s)")
    print(f"T média do anel (t = {T_FINAL:.0f} s)         = {h['T_media'][-1]:.0f} °C")
    print(f"T na face interna (aletas), máx.    = {res['T'][:, -1].max():.0f} °C")
    print()
    print("Balanço de energia no anel")
    print(f"  Entrada  = {res['E_in']/1e3:.2f} kJ")
    print(f"  Perdas   = {res['E_perdas']/1e3:.3f} kJ ({res['E_perdas']/res['E_in']*100:.2f} %)")
    print(f"  Armazen. = {res['E_arm']/1e3:.2f} kJ | erro = "
          f"{(res['E_in']-res['E_perdas']-res['E_arm'])/res['E_in']*100:.2e} %")


def validar(res, t_val=0.5):
    """Compara T na superfície em r_ref (meio da coroa) com o semi-infinito 1D."""
    p = res["p"]
    r_ref = 0.5 * (R_PAST_I + R_PAST_E)
    P0 = p["frac_anel"] * potencia_total(0.0, p["a"])
    q0 = q2_local(r_ref, P0)
    c = q0 * (V0 - V1) / T_FREN / V0          # q'' ∝ v(t)
    # simulação curta só para validação
    r2 = simular(t_final=t_val, salvar_em=(t_val,), verbose=False)
    i = np.argmin(abs(r2["r_c"] - r_ref))
    T_num = r2["campos"][t_val]["T_s"][i]
    T_ana = T0_C + analitico_semi_infinito(t_val, q0, c)
    print()
    print(f"Validação (t = {t_val} s, r = {r_ref*1000:.0f} mm, penetração "
          f"√(αt) = {np.sqrt(K_D/(RHO_D*C_D)*t_val)*1000:.1f} mm < anel {ESP_ANEL*1000:.1f} mm)")
    print(f"  Numérico = {T_num:.2f} °C | Analítico semi-infinito = {T_ana:.2f} °C | "
          f"diferença = {abs(T_num-T_ana)/(T_ana-T0_C)*100:.2f} % do ΔT")
    return q0, c


def convergencia():
    print()
    print("Convergência de malha (T máx. superfície em t = 5 s)")
    for nr, nz in [(60, 19), (120, 38), (240, 76)]:
        r = simular(nr=nr, nz=nz, verbose=False)
        print(f"  {nr:>4d} x {nz:<3d} -> {r['hist']['T_sup_max'][-1]:.2f} °C")



#GRAFICOS

TXT1, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
AZUL, LARANJA, AQUA = "#257de0", "#f47230", "#00b894"
RAMPA = ["#9dc8f7", "#338ced", "#0f4a96"]   # sequencial (tempo crescente)


def estilo(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TXT2)
    ax.tick_params(colors=TXT2, labelsize=9)
    ax.xaxis.label.set_color(TXT1)
    ax.yaxis.label.set_color(TXT1)
    ax.title.set_color(TXT1)


def graficos(res, q0, c):
    h, campos = res["hist"], res["campos"]
    r_mm, z_mm = res["r_f"] * 1000, res["z_f"] * 1000

    # (a) campo de temperatura em t = 5 s
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=200)
    m = ax.pcolormesh(r_mm, z_mm, res["T"].T, cmap="Oranges", shading="flat")
    ax.invert_yaxis()
    for rr in (R_PAST_I, R_PAST_E):
        ax.axvline(rr * 1000, color=TXT2, lw=1, ls="--")
    ax.set_xlabel("Raio r [mm]")
    ax.set_ylabel("Profundidade z [mm]\n(0 = face de atrito)")
    ax.set_title(f"Campo de temperatura no anel de atrito em t = {T_FINAL:.0f} s\n"
                 "tracejado: limites da coroa da pastilha", fontsize=10, loc="left")
    cb = fig.colorbar(m, ax=ax)
    cb.set_label("T [°C]", color=TXT1)
    cb.ax.tick_params(colors=TXT2, labelsize=9)
    estilo(ax)
    fig.tight_layout()
    fig.savefig("item33_campo_temperatura.png")
    plt.close(fig)

    # (b) evolução temporal
    fig, ax = plt.subplots(figsize=(7, 4), dpi=200)
    ax.plot(h["t"], h["T_sup_max"], color=AZUL, lw=2, label="Superfície (máx.)")
    r_ref = 0.5 * (R_PAST_I + R_PAST_E) * 1000
    ax.plot(h["t"], h["T_sup_ref"], color=AQUA, lw=2, label=f"Superfície em r = {r_ref:.0f} mm")
    ax.plot(h["t"], h["T_media"], color=LARANJA, lw=2, label="Média do anel de atrito")
    tt = np.linspace(1e-3, 1.0, 100)
    ax.plot(tt, T0_C + analitico_semi_infinito(tt, q0, c), color=TXT2, lw=1.5, ls="--",
            label=f"Semi-infinito 1D em r = {r_ref:.0f} mm (validação)")
    ax.set_xlabel("Tempo [s]")
    ax.set_ylabel("Temperatura [°C]")
    ax.set_title("Temperatura do disco durante a frenagem 30 → 10 m/s", fontsize=11, loc="left")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, labelcolor=TXT1)
    estilo(ax)
    fig.tight_layout()
    fig.savefig("item33_temperatura_tempo.png")
    plt.close(fig)

    # (c) perfil radial na superfície
    fig, ax = plt.subplots(figsize=(7, 4), dpi=200)
    for cor, ts in zip(RAMPA, sorted(campos)):
        ax.plot(res["r_c"] * 1000, campos[ts]["T_s"], color=cor, lw=2, label=f"t = {ts:.0f} s")
    for rr in (R_PAST_I, R_PAST_E):
        ax.axvline(rr * 1000, color=TXT2, lw=1, ls="--")
    ax.set_xlabel("Raio r [mm]")
    ax.set_ylabel("Temperatura da superfície [°C]")
    ax.set_title("Perfil radial na face de atrito", fontsize=11, loc="left")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, labelcolor=TXT1)
    estilo(ax)
    fig.tight_layout()
    fig.savefig("item33_perfil_radial.png")
    plt.close(fig)


if __name__ == "__main__":
    res = simular()
    q0, c = validar(res)
    convergencia()
    graficos(res, q0, c)
    print("\nFiguras salvas: item33_campo_temperatura.png, item33_temperatura_tempo.png, "
          "item33_perfil_radial.png")