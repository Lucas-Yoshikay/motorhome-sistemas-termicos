"""
Item 32 - Potência do ar-condicionado para manter o interior a 25 °C
com 33 °C no exterior ao meio-dia, com passageiros, em regime permanente.
Mesma rede de resistências do item 31, mas com T_int imposta (condição de contorno):
cada superfície é um nó com T desconhecida e a carga térmica sai por soma direta.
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
T_EXT_C = 33.0               # °C, temperatura externa (enunciado, item 32)
UR_EXT = 0.50                # umidade relativa externa (enunciado)
CLIMA_HOTTEL = "tropical"    # correção climática do modelo de céu limpo de Hottel
RHO_SOLO = 0.20              # refletância solar do solo (asfalto/concreto)

# --- Condição interna ---
T_INT_C = 25.0               # °C, temperatura interna desejada (enunciado)
UR_INT = 0.50                # umidade relativa interna de projeto (hipótese de conforto)

# --- Ocupação e cargas internas ---
N_PASSAGEIROS = 2            # pessoas (projeto: mínimo de duas pessoas)
Q_PESSOA_SENS = 75.0         # W/pessoa, calor sensível, sentado em atividade leve (ASHRAE)
Q_PESSOA_LAT = 55.0          # W/pessoa, calor latente, sentado em atividade leve (ASHRAE)
Q_EQUIPAMENTOS = 0.0         # W, geladeira/eletrônicos (item 13), 0 se desconsiderado
VAZAO_AR_EXT = 7.5           # L/s por pessoa, renovação de ar (mínimo ASHRAE 62)
H_FG = 2.45e6                # J/kg, calor latente de vaporização da água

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
BATERIA_ACEITA_CARGA = True  # False: toda a radiação absorvida vira calor

# --- Alumínio polido (carenagem e piso) ---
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

P_ATM = 101325.0 * (1.0 - 2.25577e-5 * ALTITUDE) ** 5.25588   # Pa, pressão local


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
    """face = 'cima' ou 'baixo'. Instável: 0,54 Ra^1/4 / 0,15 Ra^1/3. Estável: 0,52 Ra^1/5."""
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


# PSICROMETRIA

def p_sat(T_c):
    """Pa, pressão de saturação do vapor (Magnus)."""
    return 610.94 * np.exp(17.625 * T_c / (T_c + 243.04))


def umidade_absoluta(T_c, ur):
    """kg vapor / kg ar seco, na pressão local."""
    pv = ur * p_sat(T_c)
    return 0.622 * pv / (P_ATM - pv)


def ponto_de_orvalho(T_c, ur):
    b, c = 17.62, 243.12
    g = np.log(ur) + b * T_c / (c + T_c)
    return c * g / (b - g)


# IRRADIÂNCIA E TEMPERATURA DE CÉU

def irradiancia(sol_a_pino):
    """Hottel (direta) + Liu & Jordan (difusa), meio-dia solar."""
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
    G_bn = G_on * tau_b
    G_b = G_bn * cz
    G_d = G_on * tau_d * cz
    return dict(G_h=G_b + G_d, G_b=G_b, G_d=G_d, G_bn=G_bn, theta_z=theta_z)


def irradiancia_vertical(sol, voltada_para_o_sol):
    """Face vertical ao meio-dia (sol ao norte): direta só na face norte."""
    direta = sol["G_bn"] * np.sin(np.radians(sol["theta_z"])) if voltada_para_o_sol else 0.0
    return direta + sol["G_d"] / 2 + RHO_SOLO * sol["G_h"] / 2


def temperatura_ceu(T_ext_K):
    """Berdahl & Martin (1984)."""
    x = ponto_de_orvalho(T_EXT_C, UR_EXT) / 100.0
    eps_ceu = 0.711 + 0.56 * x + 0.73 * x**2
    return T_ext_K * eps_ceu**0.25


# MONTAGEM E SOLUÇÃO

def resolver(sol_a_pino=False, bateria=BATERIA_ACEITA_CARGA, verbose=True):
    T_ext = T_EXT_C + 273.15
    T_int = T_INT_C + 273.15
    T_solo = T_ext
    sol = irradiancia(sol_a_pino)
    T_ceu = temperatura_ceu(T_ext)

    A_teto = COMPRIMENTO * LARGURA
    L_horiz = A_teto / (2 * (COMPRIMENTO + LARGURA))
    H = ALTURA_PAREDE
    A_lat, A_fr = COMPRIMENTO * H, LARGURA * H

    # nós de superfície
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
    # piso: sem sol embaixo do veículo; troca com o ar sob o veículo e com o solo
    nos.append(dict(nome="Piso: alumínio", tipo="piso", A=A_teto,
                    alpha=0.0, eps=EPS_AL, G=0.0, pv=False))
    n = len(nos)

    def eta(T):
        return max(ETA_PV_REF * (1 - COEF_T_PV * (T - 298.15)), 0.0) if bateria else 0.0

    def trocas(no, T):
        """(q_abs, q_ele, q_conv_ext, q_rad_ext, q_para_interior)."""
        A = no["A"]
        q_abs = no["alpha"] * no["G"] * A
        q_ele = eta(T) * no["G"] * A if no["pv"] else 0.0
        if no["tipo"] == "teto":
            h_ext = h_horizontal(T, T_ext, L_horiz, "cima")
            h_int = h_horizontal(T, T_int, L_horiz, "baixo")
            q_rad = no["eps"] * SIGMA * A * (T**4 - T_ceu**4)
        elif no["tipo"] == "piso":
            h_ext = h_horizontal(T, T_ext, L_horiz, "baixo")
            h_int = h_horizontal(T, T_int, L_horiz, "cima")
            q_rad = no["eps"] * SIGMA * A * (T**4 - T_solo**4)
        else:
            h_ext = h_vertical(T, T_ext, H)
            h_int = h_vertical(T, T_int, H)
            q_rad = no["eps"] * SIGMA * A * (F_CEU * (T**4 - T_ceu**4) + F_SOLO * (T**4 - T_solo**4))
        return q_abs, q_ele, h_ext * A * (T - T_ext), q_rad, h_int * A * (T - T_int)

    def residuos(x):
        r = []
        for no, T in zip(nos, x):
            q_abs, q_ele, q_ce, q_re, q_int = trocas(no, T)
            r.append(q_abs - q_ele - q_ce - q_re - q_int)   # balanço em cada superfície
        return np.array(r)

    x0 = np.array([T_ext + (30.0 if no["tipo"] == "teto" else 3.0) for no in nos])
    x, info, ier, msg = fsolve(residuos, x0, full_output=True, xtol=1e-10)
    if ier != 1:
        raise RuntimeError(f"fsolve não convergiu: {msg}")

    # cargas térmicas
    envelope = [(no, T, trocas(no, T)[4]) for no, T in zip(nos, x)]
    Q_envelope = sum(q for _, _, q in envelope)
    Q_pessoas_s = N_PASSAGEIROS * Q_PESSOA_SENS
    Q_pessoas_l = N_PASSAGEIROS * Q_PESSOA_LAT
    m_ar = N_PASSAGEIROS * VAZAO_AR_EXT / 1000 * P_ATM / (R_AR * T_ext)   # kg/s
    Q_vent_s = m_ar * 1007.0 * (T_ext - T_int)
    Q_vent_l = m_ar * H_FG * (umidade_absoluta(T_EXT_C, UR_EXT) - umidade_absoluta(T_INT_C, UR_INT))
    Q_sens = Q_envelope + Q_trans + Q_pessoas_s + Q_EQUIPAMENTOS + Q_vent_s
    Q_lat = Q_pessoas_l + Q_vent_l
    Q_total = Q_sens + Q_lat

    res = dict(sol=sol, sol_a_pino=sol_a_pino, T_ceu=T_ceu, envelope=envelope,
               Q_envelope=Q_envelope, Q_trans=Q_trans, Q_pessoas_s=Q_pessoas_s,
               Q_pessoas_l=Q_pessoas_l, Q_vent_s=Q_vent_s, Q_vent_l=Q_vent_l,
               Q_sens=Q_sens, Q_lat=Q_lat, Q_total=Q_total,
               m_ar=m_ar, residuo=np.max(np.abs(info["fvec"])))
    if verbose:
        imprimir(res)
    return res


# SAÍDA

def imprimir(r):
    C = lambda T: T - 273.15
    s = r["sol"]
    cen = "sol a pino (theta_z = 0)" if r["sol_a_pino"] else f"21/jun real (theta_z = {s['theta_z']:.1f}°)"
    print("=" * 74)
    print(f"ITEM 32 | {cen} | T_ext = {T_EXT_C:.0f} °C, T_int = {T_INT_C:.0f} °C")
    print("=" * 74)
    print(f"G horizontal = {s['G_h']:.0f} W/m² | T_céu = {C(r['T_ceu']):.1f} °C | "
          f"pressão = {P_ATM/1000:.1f} kPa")
    print()
    print(f"{'Superfície':<30s}{'A [m²]':>8s}{'G [W/m²]':>10s}{'T [°C]':>9s}{'q→int [W]':>11s}")
    for no, T, q in r["envelope"]:
        print(f"{no['nome']:<30s}{no['A']:>8.2f}{no['G']:>10.0f}{C(T):>9.1f}{q:>11.0f}")
    print("-" * 74)
    print("Carga térmica [W]")
    print(f"  Envelope (convecção das superfícies)  {r['Q_envelope']:>8.0f}")
    print(f"  Solar transmitida pelos vidros        {r['Q_trans']:>8.0f}")
    print(f"  {'Passageiros (' + str(N_PASSAGEIROS) + '), sensível':<38s}{r['Q_pessoas_s']:>8.0f}")
    print(f"  Equipamentos                          {Q_EQUIPAMENTOS:>8.0f}")
    print(f"  Renovação de ar, sensível             {r['Q_vent_s']:>8.0f}")
    print(f"  {'SENSÍVEL':<38s}{r['Q_sens']:>8.0f}")
    print(f"  Passageiros, latente                  {r['Q_pessoas_l']:>8.0f}")
    print(f"  Renovação de ar, latente              {r['Q_vent_l']:>8.0f}")
    print(f"  {'LATENTE':<38s}{r['Q_lat']:>8.0f}")
    print(f"  {'TOTAL (capacidade de refrigeração)':<38s}{r['Q_total']:>8.0f}")
    print(f"  Fator de calor sensível               {r['Q_sens']/r['Q_total']:>8.2f}")
    print(f"  (resíduo fsolve = {r['residuo']:.1e} W, vazão de ar externo = {r['m_ar']*1000:.1f} g/s)")
    print()


# EXECUÇÃO

if __name__ == "__main__":
    resolver(sol_a_pino=False)