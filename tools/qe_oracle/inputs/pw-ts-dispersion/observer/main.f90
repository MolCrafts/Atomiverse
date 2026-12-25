! Standalone sequence from Quantum ESPRESSO 7.6 PW/src/pwscf.f90 (GPL v2).
program observer
  use environment, only: environment_start
  use mp_global, only: mp_startup
  use read_input, only: read_input_file
  use command_line_options, only: input_file_
  implicit none
  integer :: status
  call mp_startup(start_images=.true., images_only=.true.)
  call environment_start('PWSCF')
  call read_input_file('PW', input_file_)
  call run_pwscf(status)
  call laxlib_end()
  call stop_run(status)
  call do_stop(status)
end program

subroutine observe() bind(C,name='__wrap_forces_')
  use ions_base, only: ityp, nat
  use tsvdw_module, only: VefftsvdW, vfree_pub, EtsvdW
  implicit none
  integer :: i
  interface
    subroutine forces() bind(C,name='__real_forces_')
    end subroutine
  end interface
  if (allocated(VefftsvdW)) then
    do i=1,nat
      write(*,'(A,I4,2ES26.16)') 'TS_SITE ',i,VefftsvdW(i),vfree_pub(ityp(i))
    end do
    write(*,'(A,ES26.16)') 'TS_HA ',EtsvdW
  end if
  call forces()
end subroutine
