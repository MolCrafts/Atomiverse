! Link against QE 7.6 XClib. Only the minority channel has a gradient.
program point
  use exch_lda, only: slater_spin
  use corr_lda, only: pw_spin
  use corr_gga, only: pbec_spin
  implicit none
  real(8) :: n, z, ex, vx, wx, ec, vc, wc, h, v, w, flux
  n = 0.04d0
  z = 1.d0
  call slater_spin(n, z, ex, vx, wx)
  call pw_spin(0.6203504908994d0 / n**(1.d0/3.d0), z, ec, vc, wc)
  print *, 'QE 7.6 local', n*(ex+ec), vx+vc, wx+wc
  z = 1.d0 - 1.d-6
  call pbec_spin(n, z, 0.01d0**2, 1, h, v, w, flux)
  print *, 'QE 7.6 endpoint', n*(ex+ec)+h, vx+vc+v, wx+wc+w, flux*0.01d0
end program
