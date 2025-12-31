import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import simpson  # pour l'intégration numérique (Gibbs-Duhem)

# Définition de la fonction UNIQUAC binaire

def uniquac_binary(x1, T, r1, r2, q1, q2, a12, a21):
    """
    Calcul des coefficients d'activité gamma1 et gamma2 pour un mélange binaire
    selon le modèle UNIQUAC.


    Paramètres
    ----------
    x1 : float ou array
        Fraction molaire du constituant 1 (ex : Acétone)
    T : float
        Température (K)
    r1, r2 : float
        Paramètres de volume
    q1, q2 : float
        Paramètres de surface
    a12, a21 : float
        Paramètres d'énergie (K)

    Retourne
    -------
    gamma1, gamma2 : float ou array
        Coefficients d'activité
    """
    R = 8.314  # J/(mol.K)
    z = 10     # Nombre de coordination
    x2 = 1 - x1 # Fraction molaire du constituant 2

    """
    Fractions de volume et de surface
    -------------------------------
    phi_i : fraction volumique occupée par le composant i
    theta_i : fraction de surface exposée par le composant i
    Ces valeurs tiennent compte de la taille et de la forme des molécules
    """
    phi1 = x1 * r1 / (x1 * r1 + x2 * r2)
    phi2 = x2 * r2 / (x1 * r1 + x2 * r2)
    theta1 = x1 * q1 / (x1 * q1 + x2 * q2)
    theta2 = x2 * q2 / (x1 * q1 + x2 * q2)

    # Paramètres combinatoires l
    # l_i corrige la contribution entropique combinatoire en fonction de la forme moléculaire
    # r_i - q_i : différence entre volume et surfac
    l1 = (z / 2) * (r1 - q1) - (r1 - 1)
    l2 = (z / 2) * (r2 - q2) - (r2 - 1)

    # Partie combinatoire de ln(gamma)
    # ln_gamma_comb : contribution entropique (taille et forme des molécules)
    # np.log(phi/x) : ajustement pour la fraction molaire
    # (z/2)*q*ln(theta/phi) : contribution de surface
    # l_i - (phi_i/x_i) * sum_j x_j l_j : correction pour la forme géométrique
    ln_gamma1_comb = np.log(phi1 / x1) + (z / 2) * q1 * np.log(theta1 / phi1) + \
                     l1 - (phi1 / x1) * (x1 * l1 + x2 * l2)
    ln_gamma2_comb = np.log(phi2 / x2) + (z / 2) * q2 * np.log(theta2 / phi2) + \
                     l2 - (phi2 / x2) * (x1 * l1 + x2 * l2)

    # Paramètres tau
    # tau_ij = exp(-a_ij / T)
    # Représente l'effet des interactions énergétiques (enthalpie) sur le coefficient d'activité
    tau12 = np.exp(-a12 / T)
    tau21 = np.exp(-a21 / T)

    # Partie résiduelle
    # ln_gamma_res : contribution énergétique (interactions entre molécules)
    ln_gamma1_res = q1 * (1 - np.log(theta1 + theta2 * tau21) -theta1 / (theta1 + theta2 * tau21) -
                          theta2 * tau12 / (theta2 + theta1 * tau12))
    ln_gamma2_res = q2 * (1 - np.log(theta2 + theta1 * tau12) - theta2 / (theta2 + theta1 * tau12) -
                          theta1 * tau21 / (theta1 + theta2 * tau21))

    # Coefficient d'activité total
    # gamma_i = exp(ln_gamma_comb + ln_gamma_res)
    # Combine entropie (combinatoire) + enthalpie (résiduelle)
    gamma1 = np.exp(ln_gamma1_comb + ln_gamma1_res)
    gamma2 = np.exp(ln_gamma2_comb + ln_gamma2_res)

    return gamma1, gamma2

# Exemple : Acétone (1) - Chloroforme (2) à 50°C
T = 323.15  # K
r1, q1 = 2.574, 2.336  # Acétone
r2, q2 = 2.870, 2.410  # Chloroforme
a12, a21 = -52.39, 340.35  # Paramètres d’énergie (K)

# Affichage des résultats numériques
x1_range = np.linspace(0.001, 0.999, 100)
gamma1_vals, gamma2_vals = uniquac_binary(x1_range, T, r1, r2, q1, q2, a12, a21)

# Affichage des résultats
print("Résultats UNIQUAC pour Acétone (1) - Chloroforme (2) à T = 50°C")
print("="*60)
print(f"{'x_acetone':<12} {'gamma_acetone':<15} {'gamma_chloro':<15}")
print("-"*60)
for i in [0, 24, 49, 74, 99]:
    print(f"{x1_range[i]:<12.3f} {gamma1_vals[i]:<15.4f} {gamma2_vals[i]:<15.4f}")

# Vérification de Gibbs-Duhem (aire sous les courbes)
# Selon Gibbs-Duhem : somme pondérée des dérivées de ln(gamma_i) = 0
# On approxime par intégration numérique sur x1
area1 = simpson(np.log(gamma1_vals) * x1_range, x1_range)
area2 = simpson(np.log(gamma2_vals) * (1 - x1_range), x1_range)
print("\nVérification Gibbs-Duhem :")
print(f"Aire ln(gamma1) : {area1:.6f}")
print(f"Aire ln(gamma2) : {area2:.6f}")
print(f"Différence : {abs(area1 - area2):.6f} (devrait être proche de 0)")

# Graphiques
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# 1.Coefficients d'activité
ax1.plot(x1_range, gamma1_vals, 'b-', linewidth=2, label='Acétone')
ax1.plot(x1_range, gamma2_vals, 'r-', linewidth=2, label='Chloroforme')
ax1.axhline(y=1, color='k', linestyle='--', alpha=0.3)
ax1.set_xlabel('Fraction molaire Acétone, x', fontsize=11)
ax1.set_ylabel('Coefficient d\'activité', fontsize=11)
ax1.set_title('UNIQUAC : Coefficients d\'activité', fontweight='bold')
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)

# 2.Énergie de Gibbs excédentaire
GE_RT = x1_range * (1 - x1_range) * (np.log(gamma1_vals) + np.log(gamma2_vals))
ax2.plot(x1_range, GE_RT, 'g-', linewidth=2)
ax2.set_xlabel('Fraction molaire Acétone, x', fontsize=11)
ax2.set_ylabel('$G^E / RT$', fontsize=11)
ax2.set_title('Énergie de Gibbs excédentaire', fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.axhline(y=0, color='k', linestyle='-', linewidth=0.5)

plt.tight_layout()
plt.savefig('uniquac_acetone_chloroforme.png', dpi=300, bbox_inches='tight')
plt.show()