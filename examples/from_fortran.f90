! The library from Fortran, through its C interface: F_0(x) to F_4(x) at many x.
! Link the compiled library (boys::compiled) and the C++ run-time library.

module boys
  use, intrinsic :: iso_c_binding, only: c_int, c_double, c_size_t
  implicit none

  interface
    ! out(n + 1) = F_n(x) for n = 0, ..., nmax
    function boys_all_orders(nmax, x, out) bind(c) result(code)
      import :: c_int, c_double
      integer(c_int), value :: nmax
      real(c_double), value :: x
      real(c_double), intent(out) :: out(*)
      integer(c_int) :: code
    end function

    ! out(n + 1, i) = F_n(x(i)) with a stride of the first dimension of out
    function boys_all_n_by_argument(nmax, x, out, count, stride) bind(c) result(code)
      import :: c_int, c_double, c_size_t
      integer(c_int), value :: nmax
      real(c_double), intent(in) :: x(*)
      real(c_double), intent(out) :: out(*)
      integer(c_size_t), value :: count, stride
      integer(c_int) :: code
    end function
  end interface
end module

program from_fortran
  use, intrinsic :: iso_c_binding, only: c_double, c_size_t
  use boys
  implicit none
  integer, parameter :: nmax = 4, count = 100
  real(c_double) :: x(count), f(0:nmax, count), one(0:nmax)
  integer :: i

  x = [(0.4_c_double * i, i = 1, count)]

  if (boys_all_n_by_argument(nmax, x, f, int(count, c_size_t), int(nmax + 1, c_size_t)) /= 0) stop 1
  if (boys_all_orders(nmax, x(5), one) /= 0) stop 1

  print '(a, f4.1, a, es23.16)', 'F_4(', x(5), ') = ', f(4, 5)
  if (abs(one(4) - f(4, 5)) > 1e-14_c_double * f(4, 5)) stop 1
end program
