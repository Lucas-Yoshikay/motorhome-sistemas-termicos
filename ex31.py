"""
Item 31 - Temperatura interna do motorhome estacionado ao meio-dia
(fechado, sem ar-condicionado, sem passageiros), em regime permanente.
Rede de resistências térmicas (nós concentrados) resolvida com fsolve.
"""

import numpy as np
from scipy.optimize import fsolve

SIGMA = 5.670374419e-8       # W/m²K⁴, constante de Stefan-Boltzmann
G_GRAV = 9.81                # m/s²
R_AR = 287.05                # J/kg·K, constante do ar seco


# DADOS DE ENTRADA

# --- Local e ambiente ---
LATITUDE = -22.02            # graus, São Carlos
ALTITUDE = 856.0             # m, São Carlos
DIA_DO_ANO = 172             # 21 de junho (enunciado)
T_EXT_C = 25.0               # °C, temperatura ambiente (enunciado)
UR = 0.50                    # umidade relativa (enunciado)
CLIMA_HOTTEL = "tropical"    # correção climática do modelo de céu limpo de Hottel
SOL_A_PINO = True            # True: ângulo zenital = 0 | False: posição real do sol em 21/jun
RHO_SOLO = 0.20              # refletância solar do solo (asfalto/concreto)

# --- Dimensões do veículo ---
COMPRIMENTO = 7.99988        # m, comprimento total (vista lateral)
LARGURA = 2.400              # m, largura (1780 + 2 x 310, vista superior)
ALTURA_PAREDE = 1.90465      # m, parte vertical do perfil; o restante conta como teto

# --- Dimensões das janelas ---
H_JANELA = 0.700             # m, altura de todas as janelas laterais
J_PEQUENA = 1.250            # m, janela dianteira (igual nas duas laterais)
J_MEDIA = 2.500              # m, janela traseira da lateral 2
J_GRANDE = 0.200 + 0.900 + 0.200 + 2.500   # m, lateral 1: recuo + porta + distância porta-janela + janela
A_VIDRO_LATERAL_1 = H_JANELA * (J_PEQUENA + J_GRANDE)   # m², lateral com a janela grande
A_VIDRO_LATERAL_2 = H_JANELA * (J_PEQUENA + J_MEDIA)    # m², lateral com a porta 900 x 1900

# --- Painel fotovoltaico (teto): Euronergy Dandelion EUQJH57J430 ---
N_PAINEIS = 6                # quantidade de módulos (seção 3.9)
A_PAINEL = 1.7636 * 1.0982   # m², área de um módulo (1763,6 x 1098,2 mm)
FRACAO_TETO_PV = N_PAINEIS * A_PAINEL / (COMPRIMENTO * LARGURA)   # fração do teto coberta
ALPHA_PV = 0.90              # absortividade solar do painel
EPS_PV = 0.85                # emissividade no infravermelho do painel
ETA_PV_REF = 0.222           # eficiência nominal a 25 °C (ficha técnica)
COEF_T_PV = 0.0024           # 1/K, coeficiente de temperatura (-0,24 %/°C, ficha técnica)
BATERIA_ACEITA_CARGA = True  # False: controlador corta a carga e toda a radiação absorvida vira calor

# --- Alumínio polido (carenagem) ---
ALPHA_AL = 0.12              # absortividade solar
EPS_AL = 0.05                # emissividade no infravermelho

# --- Vidro claro (~4 mm) ---
TAU_VIDRO = 0.80             # transmissividade solar
ALPHA_VIDRO = 0.10           # absortividade solar
EPS_VIDRO = 0.84             # emissividade no infravermelho

# --- Fatores de forma das faces verticais ---
F_CEU = 0.5                  # parede -> céu
F_SOLO = 0.5                 # parede -> solo (solo a T_ext)


# PROPRIEDADES DO AR E CORRELAÇÕES
P_ATM = 101325.0 * (1.0 - 2.25577e-5 * ALTITUDE) ** 5.25588


def props_ar(T):
    mu = 1.716e-5 * (T / 273.15) ** 1.5 * (273.15 + 110.4) / (T + 110.4)
    k = 0.0241 * (T / 273.15) ** 1.5 * (273.15 + 194.0) / (T + 194.0)
    cp = 1007.0
    rho = P_ATM / (R_AR * T)
    return k, mu / rho, k / (rho * cp), mu * cp / k


def rayleigh(Ts, Tinf, L):
    Tf = 0.5 * (Ts + Tinf)
    k, nu, alpha, Pr = props_ar(Tf)
    dT = max(abs(Ts - Tinf), 1e-3)
    return G_GRAV * (1 / Tf) * dT * L**3 / (nu * alpha), k, Pr


def h_horizontal(Ts, Tinf, L, face):
    """face = 'cima' (superfície voltada para cima) ou 'baixo'.
    Escolhe a correlação pela estabilidade:
      instável (cima-quente ou baixo-fria): 0,54 Ra^1/4 / 0,15 Ra^1/3
      estável  (cima-fria ou baixo-quente): 0,52 Ra^1/5 (Incropera 7ª ed.)"""
    Ra, k, _ = rayleigh(Ts, Tinf, L)
    quente = Ts > Tinf
    instavel = (face == "cima" and quente) or (face == "baixo" and not quente)
    if instavel:
        Nu = 0.54 * Ra**0.25 if Ra < 1e7 else 0.15 * Ra ** (1 / 3)
    else:
        Nu = 0.52 * Ra**0.2
    return Nu * k / L


def h_vertical(Ts, Tinf, L):
    """Churchill-Chu."""
    Ra, k, Pr = rayleigh(Ts, Tinf, L)
    Nu = (0.825 + 0.387 * Ra ** (1 / 6) / (1 + (0.492 / Pr) ** (9 / 16)) ** (8 / 27)) ** 2
    return Nu * k / L


def regime_horizontal(Ts, Tinf, face):
    quente = Ts > Tinf
    inst = (face == "cima" and quente) or (face == "baixo" and not quente)
    return "instável" if inst else "estável"


# IRRADIÂNCIA E TEMPERATURA DE CÉU
def irradiancia(sol_a_pino):
    """Hottel (direta) + Liu & Jordan (difusa), meio-dia solar.
    Retorna G horizontal, componentes e ângulo zenital."""
    n = DIA_DO_ANO
    G_on = 1367.0 * (1 + 0.033 * np.cos(np.radians(360 * n / 365)))
    decl = 23.45 * np.sin(np.radians(360 * (284 + n) / 365))
    theta_z = 0.0 if sol_a_pino else abs(LATITUDE - decl)
    cz = np.cos(np.radians(theta_z))
    A = ALTITUDE / 1000.0
    r = {"tropical": (0.95, 0.98, 1.02),
         "lat_media_verao": (0.97, 0.99, 1.02),
         "lat_media_inverno": (1.03, 1.01, 1.00)}[CLIMA_HOTTEL]
    a0 = (0.4237 - 0.00821 * (6.0 - A) ** 2) * r[0]
    a1 = (0.5055 + 0.00595 * (6.5 - A) ** 2) * r[1]
    k = (0.2711 + 0.01858 * (2.5 - A) ** 2) * r[2]
    tau_b = a0 + a1 * np.exp(-k / cz)
    tau_d = 0.271 - 0.294 * tau_b
    G_bn = G_on * tau_b              # direta normal ao raio
    G_b = G_bn * cz                  # direta no horizontal
    G_d = G_on * tau_d * cz          # difusa no horizontal
    return dict(G_h=G_b + G_d, G_b=G_b, G_d=G_d, G_bn=G_bn, theta_z=theta_z, decl=decl)


def irradiancia_vertical(sol, voltada_para_o_sol):
    """Face vertical ao meio-dia solar. Sol ao norte (hemisfério sul, junho):
    face norte recebe direta com cos(theta) = sen(theta_z); sul, leste e oeste não.
    Difusa isotrópica: G_d/2. Refletida pelo solo: rho_solo·G_h/2."""
    direta = sol["G_bn"] * np.sin(np.radians(sol["theta_z"])) if voltada_para_o_sol else 0.0
    return direta + sol["G_d"] / 2 + RHO_SOLO * sol["G_h"] / 2


def ceu(T_ext_K):
    b, c = 17.62, 243.12
    g = np.log(UR) + b * T_EXT_C / (c + T_EXT_C)
    T_po = c * g / (b - g)
    x = T_po / 100.0
    eps_ceu = 0.711 + 0.56 * x + 0.73 * x**2      # Berdahl & Martin (1984)
    return T_ext_K * eps_ceu**0.25, T_po, eps_ceu


# MONTAGEM E SOLUÇÃO
def resolver(sol_a_pino=SOL_A_PINO, bateria=BATERIA_ACEITA_CARGA, verbose=True):
    T_ext = T_EXT_C + 273.15
    T_solo = T_ext
    sol = irradiancia(sol_a_pino)
    T_ceu, T_po, eps_ceu = ceu(T_ext)

    A_teto = COMPRIMENTO * LARGURA
    L_teto = A_teto / (2 * (COMPRIMENTO + LARGURA))
    H = ALTURA_PAREDE
    A_lat, A_fr = COMPRIMENTO * H, LARGURA * H

    # --- Nós de superfície ---
    nos = []
    if FRACAO_TETO_PV > 0:
        nos.append(dict(nome="Teto: painel FV", tipo="teto", A=FRACAO_TETO_PV * A_teto,
                        alpha=ALPHA_PV, eps=EPS_PV, G=sol["G_h"], pv=True))
    if FRACAO_TETO_PV < 1:
        nos.append(dict(nome="Teto: alumínio", tipo="teto", A=(1 - FRACAO_TETO_PV) * A_teto,
                        alpha=ALPHA_AL, eps=EPS_AL, G=sol["G_h"], pv=False))
    faces = [  # (nome, área total, área de vidro, voltada para o sol?)
        ("Lateral 1 (norte)", A_lat, A_VIDRO_LATERAL_1, True),
        ("Lateral 2 (sul)", A_lat, A_VIDRO_LATERAL_2, False),
        ("Frente (leste)", A_fr, 0.0, False),
        ("Traseira (oeste)", A_fr, 0.0, False),
    ]
    Q_trans = 0.0
    for nome, A_tot, A_v, ao_sol in faces:
        G_v = irradiancia_vertical(sol, ao_sol)
        nos.append(dict(nome=f"{nome}: alumínio", tipo="parede", A=A_tot - A_v,
                        alpha=ALPHA_AL, eps=EPS_AL, G=G_v, pv=False))
        if A_v > 0:
            nos.append(dict(nome=f"{nome}: vidro", tipo="parede", A=A_v,
                            alpha=ALPHA_VIDRO, eps=EPS_VIDRO, G=G_v, pv=False))
            Q_trans += TAU_VIDRO * G_v * A_v
    n = len(nos)

    def eta(T):
        return max(ETA_PV_REF * (1 - COEF_T_PV * (T - 298.15)), 0.0) if bateria else 0.0

    def trocas(no, T, T_int):
        """Retorna (q_abs, q_ele, q_conv_ext, q_rad_ext, q_int, h_ext, h_int)."""
        A = no["A"]
        q_abs = no["alpha"] * no["G"] * A
        q_ele = eta(T) * no["G"] * A if no["pv"] else 0.0
        if no["tipo"] == "teto":
            h_ext = h_horizontal(T, T_ext, L_teto, "cima")
            h_int = h_horizontal(T, T_int, L_teto, "baixo")
            q_rad = no["eps"] * SIGMA * A * (T**4 - T_ceu**4)
        else:
            h_ext = h_vertical(T, T_ext, H)
            h_int = h_vertical(T, T_int, H)
            q_rad = no["eps"] * SIGMA * A * (F_CEU * (T**4 - T_ceu**4) + F_SOLO * (T**4 - T_solo**4))
        return q_abs, q_ele, h_ext * A * (T - T_ext), q_rad, h_int * A * (T - T_int), h_ext, h_int

    def residuos(x):
        Ts, T_int = x[:n], x[n]
        r, soma_int = [], Q_trans
        for no, T in zip(nos, Ts):
            q_abs, q_ele, q_ce, q_re, q_int, _, _ = trocas(no, T, T_int)
            r.append(q_abs - q_ele - q_ce - q_re - q_int)
            soma_int += q_int
        r.append(soma_int)                      # ar interno: soma dos ganhos = 0
        return np.array(r)

    x0 = np.array([T_ext + (30.0 if no["tipo"] == "teto" else 5.0) for no in nos] + [T_ext + 10.0])
    x, info, ier, msg = fsolve(residuos, x0, full_output=True, xtol=1e-10)
    if ier != 1:
        raise RuntimeError(f"fsolve não convergiu: {msg}")

    Ts, T_int = x[:n], x[n]
    linhas = []
    for no, T in zip(nos, Ts):
        q_abs, q_ele, q_ce, q_re, q_int, h_ext, h_int = trocas(no, T, T_int)
        reg = (regime_horizontal(T, T_int, "baixo") if no["tipo"] == "teto" else "vertical")
        linhas.append(dict(no=no, T=T, q_abs=q_abs, q_ele=q_ele, q_ce=q_ce, q_re=q_re,
                           q_int=q_int, h_ext=h_ext, h_int=h_int, regime_int=reg))
    res = dict(sol=sol, T_ceu=T_ceu, T_po=T_po, eps_ceu=eps_ceu, T_int=T_int,
               linhas=linhas, Q_trans=Q_trans, residuo=np.max(np.abs(info["fvec"])),
               sol_a_pino=sol_a_pino, bateria=bateria)
    if verbose:
        imprimir(res)
    return res


# SAÍDA

def imprimir(res):
    C = lambda T: T - 273.15
    s = res["sol"]
    print("=" * 78)
    cenario = "sol a pino (theta_z = 0)" if res["sol_a_pino"] else "21/jun real (theta_z = %.1f°)" % s["theta_z"]
    print(f"ITEM 31 | {cenario} | bateria aceitando carga: {res['bateria']}")
    print("=" * 78)
    print(f"G horizontal = {s['G_h']:.0f} W/m² (direta {s['G_b']:.0f} + difusa {s['G_d']:.0f}) | "
          f"T_céu = {C(res['T_ceu']):.1f} °C")
    print(f"Área de vidro: lateral 1 = {A_VIDRO_LATERAL_1:.3f} m², lateral 2 = {A_VIDRO_LATERAL_2:.3f} m²")
    print()
    print(f"{'Nó':<30s}{'A [m²]':>8s}{'G [W/m²]':>10s}{'T [°C]':>9s}{'q→int [W]':>11s}{'h_int':>8s}")
    for l in res["linhas"]:
        no = l["no"]
        print(f"{no['nome']:<30s}{no['A']:>8.2f}{no['G']:>10.0f}{C(l['T']):>9.1f}"
              f"{l['q_int']:>11.0f}{l['h_int']:>8.2f}")
    print(f"{'Solar transmitida pelos vidros':<30s}{'':>8s}{'':>10s}{'':>9s}{res['Q_trans']:>11.0f}")
    print("-" * 78)
    print(f"T AR INTERNO = {C(res['T_int']):.1f} °C   (resíduo fsolve = {res['residuo']:.1e} W)")
    for l in res["linhas"]:
        if l["no"]["tipo"] == "teto":
            print(f"  regime da convecção interna em '{l['no']['nome']}': {l['regime_int']}")
    print()


# EXECUÇÃO

if __name__ == "__main__":
    a = resolver(sol_a_pino=True)
    b = resolver(sol_a_pino=False)
    print("Comparação: T ar interno = "
          f"{a['T_int']-273.15:.1f} °C (sol a pino) x {b['T_int']-273.15:.1f} °C (21/jun real)")