! Isolated TS. Follow mbd_calc_update_vdw_params_from_ratios and
! mbd_calc_get_vdw_params_ratios_gradients in libMBD src/mbd.F90.
program pin_ts
    use mbd_constants, only: dp
    use mbd_geom, only: geom_t
    use mbd_ts, only: get_ts_energy
    use mbd_damping, only: damping_t
    use mbd_vdw_param, only: ts_vdw_params, species_index
    use mbd_gradients, only: grad_request_t, grad_t
    use mbd_formulas, only: scale_with_ratio
    use mbd_utils, only: result_t
    use mbd_version
    implicit none
    integer :: i,n
    type(geom_t) :: geom
    type(damping_t) :: damp
    type(result_t) :: res
    type(grad_request_t) :: grad
    type(grad_t) :: da,dc,dr
    real(dp), allocatable :: v(:),ones(:),free(:,:),alpha(:),c6(:),dv(:)
    character(2), allocatable :: symbols(:)
    read(*,*) n
    allocate(geom%coords(3,n),symbols(n),v(n),ones(n))
    do i=1,n
        read(*,*) symbols(i),geom%coords(:,i),v(i)
    end do
    call geom%init()
    free=ts_vdw_params(:,species_index(symbols))
    ones=1d0
    grad%dV=.true.
    alpha=scale_with_ratio(free(1,:),v,ones,1d0,da,grad)
    c6=scale_with_ratio(free(2,:),v,ones,2d0,dc,grad)
    damp%r_vdw=scale_with_ratio(free(3,:),v,ones,1d0/3,dr,grad)
    damp%version='fermi'
    damp%ts_sr=0.94d0
    damp%ts_d=20d0
    grad=grad_request_t(dcoords=.true.,dalpha=.true.,dC6=.true.,dr_vdw=.true.)
    res=get_ts_energy(geom,alpha,c6,damp,grad)
    dv=res%dE%dalpha*da%dV+res%dE%dC6*dc%dV+res%dE%dr_vdw*dr%dV
    print '(a,i0,a,i0,a,i0,a,a)', 'libMBD ',mbd_version_major,'.',mbd_version_minor,'.',mbd_version_patch,'-',trim(mbd_version_suffix)
    print *, res%energy
    do i=1,n
        print *,alpha(i),c6(i),damp%r_vdw(i),dv(i),-res%dE%dcoords(i,:)
    end do
    call geom%destroy()
end program
