! Two-electron restricted Hartree-Fock calculation in an STO-nG basis.
! Adapted into modern, free-form Fortran from the program printed in
! Appendix B of Szabo and Ostlund, Modern Quantum Chemistry (user PDF).
! Default test case: HeH+ with R = 1.4632 bohr, STO-3G.
! The original appendix uses a rational approximation to erf; this
! version uses the more accurate Fortran intrinsic erf().
!
! Compile: gfortran -O2 -Wall -Wextra hfcalc.f90 -o hfcalc
! Run:     ./hfcalc                 (Windows: .\hfcalc.exe)
!
program hfcalc
  implicit none
  integer, parameter :: dp = selected_real_kind(15, 300)
  integer, parameter :: nprim = 3, max_iter = 100
  real(dp), parameter :: pi = 3.1415926535897932384626433832795_dp
  real(dp), parameter :: tolerance = 1.0e-10_dp

  ! Change these values to study a different two-electron diatomic.
  real(dp), parameter :: bond_length = 1.4632_dp   ! bohr
  real(dp), parameter :: zeta(2) = [2.0925_dp, 1.2400_dp]
  real(dp), parameter :: nuclear_charge(2) = [2.0_dp, 1.0_dp]

  ! STO-1G / STO-2G / STO-3G contractions of a 1s Slater orbital.
  ! Each column represents a contraction with n = 1, 2, or 3.
  real(dp), parameter :: coef(3,3) = reshape([ &
      1.000000_dp, 0.000000_dp, 0.000000_dp, &
      0.678914_dp, 0.430129_dp, 0.000000_dp, &
      0.444635_dp, 0.535328_dp, 0.154329_dp ], [3,3])
  real(dp), parameter :: exponents(3,3) = reshape([ &
      0.270950_dp, 0.000000_dp, 0.000000_dp, &
      0.151623_dp, 0.851819_dp, 0.000000_dp, &
      0.109818_dp, 0.405771_dp, 2.227660_dp ], [3,3])

  real(dp) :: centers(2), alpha(nprim,2), dcoef(nprim,2)
  real(dp) :: overlap(2,2), hcore(2,2), eri(2,2,2,2)
  real(dp) :: xmat(2,2), density(2,2), new_density(2,2)
  real(dp) :: gmat(2,2), fock(2,2), fprime(2,2)
  real(dp) :: cprime(2,2), coeff(2,2), orbital_energy(2)
  real(dp) :: electronic_energy, total_energy, delta, s12
  real(dp) :: ps(2,2)
  integer :: i, j, iteration
  logical :: converged

  centers = [0.0_dp, bond_length]

  do i = 1, 2
    do j = 1, nprim
      alpha(j,i) = exponents(j,nprim) * zeta(i)**2
      dcoef(j,i) = coef(j,nprim) * (2.0_dp*alpha(j,i)/pi)**0.75_dp
    end do
  end do

  call compute_integrals(alpha, dcoef, centers, nuclear_charge, &
                         overlap, hcore, eri)

  s12 = overlap(1,2)
  xmat(1,1) = 1.0_dp / sqrt(2.0_dp*(1.0_dp+s12))
  xmat(2,1) = xmat(1,1)
  xmat(1,2) = 1.0_dp / sqrt(2.0_dp*(1.0_dp-s12))
  xmat(2,2) = -xmat(1,2)

  density = 0.0_dp
  converged = .false.

  do iteration = 1, max_iter
    call build_g(density, eri, gmat)
    fock = hcore + gmat
    fprime = matmul(transpose(xmat), matmul(fock, xmat))
    call diagonalize_2x2(fprime, orbital_energy, cprime)
    coeff = matmul(xmat, cprime)

    ! Two opposite-spin electrons occupy the lowest spatial orbital.
    do i = 1, 2
      do j = 1, 2
        new_density(i,j) = 2.0_dp*coeff(i,1)*coeff(j,1)
      end do
    end do

    delta = sqrt(sum((new_density-density)**2)/4.0_dp)
    if (delta < tolerance) then
      converged = .true.
      exit
    end if
    density = new_density
  end do

  if (.not. converged) then
    print *, 'SCF did not converge within ', max_iter, ' iterations.'
    stop 1
  end if

  density = new_density
  call build_g(density, eri, gmat)
  fock = hcore + gmat
  electronic_energy = 0.5_dp*sum(density*(hcore+fock))
  total_energy = electronic_energy + &
                 nuclear_charge(1)*nuclear_charge(2)/bond_length

  print '(a)', 'STO-3G two-electron RHF calculation: HeH+'
  print '(a,f12.6)', 'Bond distance (bohr):        ', bond_length
  print '(a,f12.6)', 'STO exponent on He:         ', zeta(1)
  print '(a,f12.6)', 'STO exponent on H:          ', zeta(2)
  print '(a,i5)',    'SCF iterations:             ', iteration
  print '(a,es12.4)', 'Density convergence:        ', delta
  print '(a,f18.10)', 'Electronic energy (hartree): ', electronic_energy
  print '(a,f18.10)', 'Total energy (hartree):      ', total_energy
  print '(a,2f15.8)', 'Orbital energies (hartree): ', orbital_energy
  ps = matmul(density, overlap)
  print '(a,2f15.8)', 'Mulliken populations (He,H):', ps(1,1),ps(2,2)

contains

  real(dp) function boys0(t)
    real(dp), intent(in) :: t
    if (t < 1.0e-8_dp) then
      boys0 = 1.0_dp-t/3.0_dp+t*t/10.0_dp
    else
      boys0 = 0.5_dp*sqrt(pi/t)*erf(sqrt(t))
    end if
  end function boys0

  subroutine compute_integrals(a, dc, pos, charge, smat, hmat, twoe)
    real(dp), intent(in) :: a(nprim,2), dc(nprim,2), pos(2), charge(2)
    real(dp), intent(out) :: smat(2,2), hmat(2,2), twoe(2,2,2,2)
    integer :: mu, nu, lam, sig, ia, ib, ic, id
    real(dp) :: aa, bb, cc, dd, ab, cd, rab2, rcd2, p, q
    real(dp) :: base, olap, kinetic, attraction, wt, expab, expcd

    smat = 0.0_dp
    hmat = 0.0_dp
    twoe = 0.0_dp

    do mu = 1, 2
      do nu = 1, 2
        rab2 = (pos(mu)-pos(nu))**2
        do ia = 1, nprim
          do ib = 1, nprim
            aa = a(ia,mu)
            bb = a(ib,nu)
            ab = aa + bb
            p = (aa*pos(mu)+bb*pos(nu))/ab
            base = exp(-aa*bb*rab2/ab)
            olap = (pi/ab)**1.5_dp * base
            kinetic = aa*bb/ab * (3.0_dp-2.0_dp*aa*bb*rab2/ab) * olap
            attraction = -2.0_dp*pi/ab*base * &
              (charge(1)*boys0(ab*(p-pos(1))**2) + &
               charge(2)*boys0(ab*(p-pos(2))**2))
            wt = dc(ia,mu)*dc(ib,nu)
            smat(mu,nu) = smat(mu,nu)+wt*olap
            hmat(mu,nu) = hmat(mu,nu)+wt*(kinetic+attraction)
          end do
        end do
      end do
    end do

    ! The contracted STO-nG 1s functions are normalized.
    ! This also reproduces the original textbook's overlap convention.
    smat(1,1) = 1.0_dp
    smat(2,2) = 1.0_dp

    do mu = 1, 2
      do nu = 1, 2
        rab2 = (pos(mu)-pos(nu))**2
        do lam = 1, 2
          do sig = 1, 2
            rcd2 = (pos(lam)-pos(sig))**2
            do ia = 1, nprim
              aa = a(ia,mu)
              do ib = 1, nprim
                bb = a(ib,nu)
                ab = aa+bb
                p = (aa*pos(mu)+bb*pos(nu))/ab
                expab = exp(-aa*bb*rab2/ab)
                do ic = 1, nprim
                  cc = a(ic,lam)
                  do id = 1, nprim
                    dd = a(id,sig)
                    cd = cc+dd
                    q = (cc*pos(lam)+dd*pos(sig))/cd
                    expcd = exp(-cc*dd*rcd2/cd)
                    wt = dc(ia,mu)*dc(ib,nu)*dc(ic,lam)*dc(id,sig)
                    twoe(mu,nu,lam,sig) = twoe(mu,nu,lam,sig) + &
                      wt * 2.0_dp*pi**2.5_dp/(ab*cd*sqrt(ab+cd)) * &
                      expab*expcd*boys0(ab*cd/(ab+cd)*(p-q)**2)
                  end do
                end do
              end do
            end do
          end do
        end do
      end do
    end do
  end subroutine compute_integrals

  subroutine build_g(p, twoe, g)
    real(dp), intent(in) :: p(2,2), twoe(2,2,2,2)
    real(dp), intent(out) :: g(2,2)
    integer :: mu, nu, lam, sig
    g = 0.0_dp
    do mu = 1, 2
      do nu = 1, 2
        do lam = 1, 2
          do sig = 1, 2
            g(mu,nu) = g(mu,nu) + p(lam,sig) * &
                 (twoe(mu,nu,lam,sig)-0.5_dp*twoe(mu,sig,lam,nu))
          end do
        end do
      end do
    end do
  end subroutine build_g

  subroutine diagonalize_2x2(f, eigenvalues, eigenvectors)
    real(dp), intent(in) :: f(2,2)
    real(dp), intent(out) :: eigenvalues(2), eigenvectors(2,2)
    real(dp) :: v1, v2, vnorm, a, b, d, gap
    a = f(1,1)
    b = f(1,2)
    d = f(2,2)
    gap = sqrt((a-d)**2+4.0_dp*b*b)
    eigenvalues(1) = 0.5_dp*(a+d-gap)
    eigenvalues(2) = 0.5_dp*(a+d+gap)

    if (abs(b) < 1.0e-14_dp) then
      if (a <= d) then
        v1 = 1.0_dp
        v2 = 0.0_dp
      else
        v1 = 0.0_dp
        v2 = 1.0_dp
      end if
    else
      v1 = b
      v2 = eigenvalues(1)-a
      vnorm = sqrt(v1*v1+v2*v2)
      v1 = v1/vnorm
      v2 = v2/vnorm
    end if
    eigenvectors(:,1) = [v1,v2]
    eigenvectors(:,2) = [-v2,v1]
  end subroutine diagonalize_2x2
end program hfcalc

! gfortran -O2 -Wall -Wextra hfcalc.f90 -o hfcalc
!  ./hfcalc