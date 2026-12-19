
"""
Restricted Hartree-Fock (RHF) for HeH+ using STO-3G.

The calculation is performed in atomic units:
    Distance: bohr
    Energy: Hartree

Required library:
    pip install numpy
"""

from math import erf, exp, pi, sqrt
import numpy as np


# ============================================================
# STEP 1: DEFINE MOLECULAR PARAMETERS AND BASIS SET
# ============================================================

# HeH+ contains two electrons.
# Place He at coordinate 0 and H at coordinate R.
# Since both orbitals are s-type, we can represent
# their nuclear positions along one Cartesian axis.

BOND_LENGTH = 1.4632

# Atomic numbers of helium and hydrogen.
NUCLEAR_CHARGE = np.array([2.0, 1.0])

# Slater orbital exponents for He and H.
ZETA = np.array([2.0925, 1.2400])

# STO-3G approximates one Slater orbital using three
# primitive Gaussian functions.
STO3G_EXPONENTS = np.array([
    0.109818,
    0.405771,
    2.227660
])

STO3G_COEFFICIENTS = np.array([
    0.444635,
    0.535328,
    0.154329
])

# Stop SCF when the density matrix converges.
CONVERGENCE_TOL = 1e-10
MAX_ITERATIONS = 100


# ============================================================
# STEP 2: DEFINE THE BOYS FUNCTION
# ============================================================

# The Boys function appears in analytical integrals
# involving the Coulomb operator.
#
# F0(t) = integral[0,1] exp(-t*u^2) du
#
# For t > 0:
# F0(t) = sqrt(pi)/(2*sqrt(t)) * erf(sqrt(t))
#
# For very small t, the Taylor expansion avoids
# numerical instability.

def boys0(t):

    if t < 1e-8:
        return 1.0 - t/3.0 + t*t/10.0

    return 0.5 * sqrt(pi/t) * erf(sqrt(t))


# ============================================================
# STEP 3: COMPUTE ALL ATOMIC-ORBITAL INTEGRALS
# ============================================================

# Three types of integrals are required:
#
# 1. Overlap:
#    S(mu,nu) = <chi_mu | chi_nu>
#
# 2. One-electron Hamiltonian:
#    Hcore = T + V
#
#    T: electron kinetic energy
#    V: electron-nucleus attraction
#
# 3. Two-electron repulsion integrals:
#    (mu nu | lambda sigma)
#
#    These describe Coulomb repulsion between
#    electron-density distributions.


def compute_integrals(alpha, dcoef, positions, charges):

    n_basis = len(positions)
    n_primitive = alpha.shape[0]

    # Each atom has one basis function.
    # Therefore, S and Hcore are 2 x 2 matrices.
    overlap = np.zeros((n_basis, n_basis))
    hcore = np.zeros((n_basis, n_basis))

    # Electron-repulsion integrals form a 4D array.
    eri = np.zeros((
        n_basis,
        n_basis,
        n_basis,
        n_basis
    ))

    # --------------------------------------------------------
    # 3A. OVERLAP, KINETIC AND NUCLEAR ATTRACTION INTEGRALS
    # --------------------------------------------------------

    for mu in range(n_basis):
        for nu in range(n_basis):

            # Squared distance between Gaussian centres.
            rab2 = (positions[mu] - positions[nu])**2

            # Each contracted orbital contains 3 primitives.
            for ia in range(n_primitive):
                for ib in range(n_primitive):

                    a = alpha[ia, mu]
                    b = alpha[ib, nu]

                    p_ab = a + b

                    # Gaussian product centre.
                    center_p = (
                        a*positions[mu] +
                        b*positions[nu]
                    ) / p_ab

                    reduced_ab = a*b/p_ab

                    prefactor = exp(-reduced_ab*rab2)

                    # Overlap between primitive Gaussians.
                    s = (pi/p_ab)**1.5 * prefactor

                    # Kinetic-energy integral.
                    t = (
                        reduced_ab *
                        (3.0 - 2.0*reduced_ab*rab2) *
                        s
                    )

                    # Nuclear-attraction integral.
                    # Sum contributions from both nuclei.
                    v = -(2.0*pi/p_ab)*prefactor*sum(
                        charges[k] *
                        boys0(
                            p_ab *
                            (center_p-positions[k])**2
                        )
                        for k in range(n_basis)
                    )

                    # Multiply by contraction coefficients.
                    weight = (
                        dcoef[ia, mu] *
                        dcoef[ib, nu]
                    )

                    # Accumulate contracted integrals.
                    overlap[mu, nu] += weight*s

                    hcore[mu, nu] += weight*(t+v)

    # Original implementation uses normalized
    # contracted atomic orbitals.
    np.fill_diagonal(overlap, 1.0)

    # --------------------------------------------------------
    # 3B. TWO-ELECTRON REPULSION INTEGRALS
    # --------------------------------------------------------

    # Each integral (mu nu | lam sig) combines four
    # atomic orbitals.
    #
    # Each orbital contains three primitive Gaussians.
    # Therefore, four primitive loops are needed.

    for mu in range(n_basis):
        for nu in range(n_basis):

            rab2 = (positions[mu] - positions[nu])**2

            for lam in range(n_basis):
                for sig in range(n_basis):

                    rcd2 = (
                        positions[lam] -
                        positions[sig]
                    )**2

                    for ia in range(n_primitive):

                        a = alpha[ia, mu]

                        for ib in range(n_primitive):

                            b = alpha[ib, nu]

                            p_ab = a+b

                            center_p = (
                                a*positions[mu] +
                                b*positions[nu]
                            ) / p_ab

                            exp_ab = exp(
                                -a*b*rab2/p_ab
                            )

                            for ic in range(n_primitive):

                                c = alpha[ic, lam]

                                for id_ in range(n_primitive):

                                    d = alpha[id_, sig]

                                    q_cd = c+d

                                    center_q = (
                                        c*positions[lam] +
                                        d*positions[sig]
                                    ) / q_cd

                                    exp_cd = exp(
                                        -c*d*rcd2/q_cd
                                    )

                                    # Product of four
                                    # contraction coefficients.
                                    weight = (
                                        dcoef[ia, mu] *
                                        dcoef[ib, nu] *
                                        dcoef[ic, lam] *
                                        dcoef[id_, sig]
                                    )

                                    # Analytical Coulomb integral.
                                    eri[mu, nu, lam, sig] += (
                                        weight *
                                        2.0*pi**2.5 /
                                        (
                                            p_ab*q_cd *
                                            sqrt(p_ab+q_cd)
                                        ) *
                                        exp_ab *
                                        exp_cd *
                                        boys0(
                                            p_ab*q_cd /
                                            (p_ab+q_cd) *
                                            (center_p-center_q)**2
                                        )
                                    )

    return overlap, hcore, eri


# ============================================================
# STEP 4: CONSTRUCT THE COULOMB-EXCHANGE MATRIX
# ============================================================

# The Fock matrix is:
#
# F = Hcore + G(P)
#
# P is the density matrix.
#
# G(mu,nu) = sum_lam,sig P(lam,sig) *
#            [(mu nu | lam sig)
#             - 1/2 (mu sig | lam nu)]
#
# The first part is the Coulomb contribution.
# The second part is the exchange contribution.


def build_g(density, eri):

    n_basis = density.shape[0]

    g = np.zeros_like(density)

    for mu in range(n_basis):
        for nu in range(n_basis):
            for lam in range(n_basis):
                for sig in range(n_basis):

                    coulomb = eri[mu, nu, lam, sig]

                    exchange = eri[mu, sig, lam, nu]

                    g[mu, nu] += (
                        density[lam, sig] *
                        (coulomb - 0.5*exchange)
                    )

    return g


# ============================================================
# STEP 5: START SELF-CONSISTENT-FIELD ITERATIONS
# ============================================================

def run_scf():

    # --------------------------------------------------------
    # 5A. DEFINE ATOMIC POSITIONS AND GAUSSIAN PARAMETERS
    # --------------------------------------------------------

    positions = np.array([
        0.0,
        BOND_LENGTH
    ])

    # Primitive Gaussian exponents depend on zeta^2.
    alpha = (
        STO3G_EXPONENTS[:, None] *
        ZETA[None, :]**2
    )

    # Normalize primitive s-type Gaussian functions.
    dcoef = (
        STO3G_COEFFICIENTS[:, None] *
        (2.0*alpha/pi)**0.75
    )

    # Calculate the integrals only once.
    overlap, hcore, eri = compute_integrals(
        alpha,
        dcoef,
        positions,
        NUCLEAR_CHARGE
    )

    # --------------------------------------------------------
    # 5B. ORTHOGONALIZE THE BASIS
    # --------------------------------------------------------

    # The AO basis functions are not orthogonal.
    #
    # Therefore, we solve:
    #
    # F C = S C epsilon
    #
    # Transform to an orthonormal basis:
    #
    # F' = X.T F X
    #
    # Then solve F' C' = C' epsilon.
    #
    # X.T S X = I.

    s12 = overlap[0, 1]

    xmat = np.array([
        [
            1.0/sqrt(2.0*(1.0+s12)),
            1.0/sqrt(2.0*(1.0-s12))
        ],
        [
            1.0/sqrt(2.0*(1.0+s12)),
            -1.0/sqrt(2.0*(1.0-s12))
        ]
    ])

    # --------------------------------------------------------
    # 5C. INITIAL DENSITY MATRIX
    # --------------------------------------------------------

    # Start without electron-electron contributions.
    # The density will be updated after diagonalization.

    density = np.zeros((2, 2))
    converged = False

    # --------------------------------------------------------
    # 5D. SCF LOOP
    # --------------------------------------------------------

    for iteration in range(1, MAX_ITERATIONS+1):

        # Construct Fock matrix using current density.
        fock = hcore + build_g(density, eri)

        # Transform Fock matrix to orthogonal basis.
        fprime = xmat.T @ fock @ xmat

        # Diagonalization gives orbital energies
        # and molecular-orbital coefficients.
        orbital_energies, cprime = np.linalg.eigh(
            fprime
        )

        # Transform MO coefficients back to AO basis.
        coeff = xmat @ cprime

        # HeH+ has two electrons.
        # Both occupy the lowest spatial orbital.
        #
        # P(mu,nu) = 2*C(mu,0)*C(nu,0)

        new_density = 2.0*np.outer(
            coeff[:, 0],
            coeff[:, 0]
        )

        # Root-mean-square change in density.
        delta = sqrt(
            np.sum((new_density-density)**2)/4.0
        )

        # Check whether the density is converged.
        if delta < CONVERGENCE_TOL:

            density = new_density
            converged = True
            break

        # Otherwise use new density for next iteration.
        density = new_density

    if not converged:
        raise RuntimeError(
            "SCF did not converge"
        )

    # ========================================================
    # STEP 6: CALCULATE THE HARTREE-FOCK TOTAL ENERGY
    # ========================================================

    # Rebuild the Fock matrix at the converged density.
    fock = hcore + build_g(density, eri)

    # RHF electronic energy:
    #
    # E_elec = 1/2 sum_mu,nu
    #          P(mu,nu)*(Hcore(mu,nu)+F(mu,nu))
    #
    # The factor 1/2 prevents double counting.

    electronic_energy = 0.5*np.sum(
        density*(hcore+fock)
    )

    # Repulsion between He and H nuclei.
    #
    # E_nuc = Z_He*Z_H / R

    nuclear_repulsion = (
        NUCLEAR_CHARGE[0] *
        NUCLEAR_CHARGE[1] /
        BOND_LENGTH
    )

    # Total molecular energy.
    total_energy = (
        electronic_energy +
        nuclear_repulsion
    )

    # ========================================================
    # STEP 7: MULLIKEN POPULATIONS AND OUTPUT
    # ========================================================

    # Mulliken populations distribute electron
    # density among atomic basis functions.
    #
    # For this basis, one AO belongs to each atom.
    #
    # Population(A) = (P*S)_AA

    mulliken_populations = np.diag(
        density @ overlap
    )

    print("RHF Calculation for HeH+")
    print("-----------------------------")

    print("Bond length:", BOND_LENGTH, "bohr")

    print("SCF iterations:", iteration)

    print("Density convergence:", delta)

    print(
        "Electronic energy:",
        electronic_energy,
        "Hartree"
    )

    print(
        "Total energy:",
        total_energy,
        "Hartree"
    )

    print(
        "Orbital energies:",
        orbital_energies
    )

    print(
        "Mulliken populations:",
        mulliken_populations
    )

    return total_energy


# ============================================================
# EXECUTE THE PROGRAM
# ============================================================

if __name__ == "__main__":
    run_scf()
