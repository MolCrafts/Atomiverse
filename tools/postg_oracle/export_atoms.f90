! Offline adapter for a separately built postg. Keep its data outside the tree.
program export_atoms
  use param, only: frepol, frevol, chf, chf_pbe
  use atomicdata, only: atomic_init, ftot
  use tools_math, only: spline
  implicit none
  integer :: z, n, i
  real(8) :: a(0:400), b(0:400), c(0:400)
  call atomic_init()
  chf = chf_pbe
  do z = 1, 8, 7
     n = merge(200,400,z == 1)
     call spline(1d0/(n+1),ftot(0:n,z),a,b,c,n,0d0)
     print *, z, frevol(z), frepol(z), n+1
     do i = 0,n
        print *, ftot(i,z), a(i), b(i), c(i)
     end do
  end do
end program
