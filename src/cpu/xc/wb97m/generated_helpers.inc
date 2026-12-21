// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2015 Narbe Mardirossian and Susi Lehtola
// From libxc 7.1.2, src/maple2c/mgga_exc/hyb_mgga_xc_wb97mv.c.
// Upstream SHA256: b712f5d08b86339a308d222eee8f2e19a00b50aa0d13a28172948c943a7d64e7
// Generated upstream by python/libxc_codegen.py from
// python/mgga_exc/hyb_mgga_xc_wb97mv.py. Only EXC and VXC retained.
// Unused parameters and forwarding helpers removed after specialization.
// Literal xc_powr calls use the oracle compiler's folded hex values.
// MPL 2.0 terms: see MPL-2.0.txt alongside this file.

static inline void XC_CAT(opz_pow_n_4_3_k, _KMAX)(const xc_func_type *p, double z, double *out) {

  const double _t1 = z + 0.1e1;
  const double _t2 = _t1 <= p->zeta_threshold;

  const double f = my_piecewise3(_t2, xc_powr(p->zeta_threshold, 4, 3), xc_powr(_t1, 4, 3));
  out[0] = f;
#if _KMAX >= 1
  const double df_dz = my_piecewise3(_t2, 0, (0.4e1 / 0.3e1)*xc_powr(_t1, 1, 3));
  out[1] = df_dz;
#endif
}

static inline void XC_CAT(f_zeta_k, _KMAX)(const xc_func_type *p, double z, double *out) {

  const double _t1 = (0.1e1 / (-0.2e1 + 0.2e1*M_CBRT2));
  const double _t2 = z + 0.1e1 <= p->zeta_threshold;
  const double _t3 = xc_powr(p->zeta_threshold, 4, 3) - 0.1e1;
  const double _t4 = p->zeta_threshold - 0.1e1;
  const double _t5 = z > _t4;
  const double _t6 = my_piecewise3(_t5, z, _t4);
  const double _t7 = std::expm1((0.4e1 / 0.3e1)*std::log1p(_t6));
  const double _t8 = 0.1e1 - z <= p->zeta_threshold;
  const double _t9 = -z;
  const double _t10 = _t9 > _t4;
  const double _t11 = my_piecewise3(_t10, _t9, _t4);
  const double _t12 = std::expm1((0.4e1 / 0.3e1)*std::log1p(_t11));
#if _KMAX >= 1
  const double _t13 = my_piecewise3(_t5, 0.1e1, 0);
  const double _t14 = _t6 + 0.1e1;
  const double _t15 = _t7 + 0.1e1;
  const double _t16 = my_piecewise3(_t10, -0.1e1, 0);
  const double _t17 = _t11 + 0.1e1;
  const double _t18 = _t12 + 0.1e1;
#endif

  const double f = _t1*(my_piecewise3(_t2, _t3, _t7) + my_piecewise3(_t8, _t3, _t12));
  out[0] = f;
#if _KMAX >= 1
  const double df_dz = _t1*(my_piecewise3(_t2, 0, (0.4e1 / 0.3e1)*_t13*_t15/_t14) + my_piecewise3(_t8, 0, (0.4e1 / 0.3e1)*_t16*_t18/_t17));
  out[1] = df_dz;
#endif
}

static inline void XC_CAT(b97_u_k, _KMAX)(double mgamma, double x2, double *out) {

  const double _t1 = mgamma*x2;
  const double _t2 = _t1 + 0.1e1;
  const double _t3 = (0.1e1 / _t2);
#if _KMAX >= 1
  const double _t4 = (0.1e1 / (_t2 * _t2));
  const double _t5 = (mgamma * mgamma);
  const double _t6 = _t4*_t5;
  const double _t7 = (x2 * x2);
  const double _t8 = _t4*_t7;
#endif

  const double f = _t1*_t3;
  out[0] = f;
#if _KMAX >= 1
  const double df_dx2 = _t3*mgamma - _t6*x2;
  out[1] = df_dx2;
  const double df_dmgamma = _t3*x2 - _t8*mgamma;
  out[2] = df_dmgamma;
#endif
}

static inline void XC_CAT(opz_pow_n_m1_k, _KMAX)(const xc_func_type *p, double z, double n, double *out) {

  const double _t1 = z + 0.1e1 <= p->zeta_threshold;
  const double _t2 = pow(p->zeta_threshold, n);
  const double _t3 = p->zeta_threshold - 0.1e1;
  const double _t4 = z > _t3;
  const double _t5 = my_piecewise3(_t4, z, _t3);
  const double _t6 = std::log1p(_t5);
  const double _t7 = _t6*n;
  const double _t8 = std::expm1(_t7);
#if _KMAX >= 1
  const double _t9 = log(p->zeta_threshold);
  const double _t10 = _t8 + 0.1e1;
  const double _t11 = _t10*_t6;
  const double _t12 = _t5 + 0.1e1;
  const double _t13 = my_piecewise3(_t4, 0.1e1, 0);
  const double _t14 = _t13/_t12;
  const double _t15 = _t10*_t14;
#endif

  const double f = my_piecewise3(_t1, _t2 - 0.1e1, _t8);
  out[0] = f;
#if _KMAX >= 1
  const double df_dn = my_piecewise3(_t1, _t2*_t9, _t11);
  out[1] = df_dn;
  const double df_dz = my_piecewise3(_t1, 0, _t15*n);
  out[2] = df_dz;
#endif
}

static inline void XC_CAT(att_erf_aux1_k, _KMAX)(double a, double *out) {

#if _KMAX >= 1
  const double _t1 = (0.1e1 / (a * a));
  const double _t2 = exp(-0.1e1 / 0.4e1*_t1);
#endif

  const double f = xc_powr(M_PI_VALUE, 1, 2)*erf((0.1e1 / 0.2e1)/a);
  out[0] = f;
#if _KMAX >= 1
  const double df_da = -_t1*_t2;
  out[1] = df_da;
#endif
}

static inline void XC_CAT(att_erf_aux2_k, _KMAX)(double a, double *out) {

  const double _t1 = std::expm1(-(0.1e1 / 0.4e1)/(a * a));
#if _KMAX >= 1
  const double _t2 = _t1 + 0.1e1;
#endif

  const double f = _t1;
  out[0] = f;
#if _KMAX >= 1
  const double df_da = (0.1e1 / 0.2e1)*_t2/(a * a * a);
  out[1] = df_da;
#endif
}

static inline void XC_CAT(att_erf_aux3_k, _KMAX)(double a, double *out) {

  double _hc0[(_KMAX) >= 1 ? 2 : 1];
  XC_CAT(att_erf_aux2_k, _KMAX)(a, _hc0);
  const double _t1 = 0.2e1*(a * a);
#if _KMAX >= 1
  const double _t2 = 0.4e1*_hc0[0];
#endif

  const double f = _hc0[0]*_t1 + 0.1e1 / 0.2e1;
  out[0] = f;
#if _KMAX >= 1
  const double df_da = _hc0[1]*_t1 + _t2*a;
  out[1] = df_da;
#endif
}

static inline void XC_CAT(attenuation_erf0_k, _KMAX)(double a, double *out) {

  double _hc0[(_KMAX) >= 1 ? 2 : 1];
  XC_CAT(att_erf_aux3_k, _KMAX)(a, _hc0);
  double _hc1[(_KMAX) >= 1 ? 2 : 1];
  XC_CAT(att_erf_aux2_k, _KMAX)(a, _hc1);
  double _hc2[(_KMAX) >= 1 ? 2 : 1];
  XC_CAT(att_erf_aux1_k, _KMAX)(a, _hc2);
  const double _t1 = a*(-_hc0[0] + _hc1[0]);
  const double _t2 = (0.8e1 / 0.3e1)*a;
#if _KMAX >= 1
  const double _t3 = a*(-_hc0[1] + _hc1[1]);
#endif

  const double f = -_t2*(_hc2[0] + 0.2e1*_t1) + 0.1e1;
  out[0] = f;
#if _KMAX >= 1
  const double df_da = -0.8e1 / 0.3e1*_hc2[0] - 0.16e2 / 0.3e1*_t1 - _t2*(-0.2e1*_hc0[0] + 0.2e1*_hc1[0] + _hc2[1] + 0.2e1*_t3);
  out[1] = df_da;
#endif
}

static inline void XC_CAT(attenuation_erf_k, _KMAX)(double a, double *out) {

  const double _t1 = a > 1.3500000000000001;
  const double _t2 = a >= 1.3500000000000001;
  const double _t3 = my_piecewise3(_t1, a, 1.3500000000000001);
  const double _t4 = xc_powi(_t3, -14);
  const double _t5 = xc_powi(_t3, -12);
  const double _t6 = xc_powi(_t3, -10);
  const double _t7 = xc_powi(_t3, -8);
  const double _t8 = xc_powi(_t3, -6);
  const double _t9 = (0.1e1 / (_t3 * _t3 * _t3 * _t3));
#if _KMAX >= 1
  const double _t10 = my_piecewise3(_t1, 0.1e1, 0);
  const double _t11 = xc_powi(_t3, -15);
  const double _t12 = xc_powi(_t3, -13);
  const double _t13 = xc_powi(_t3, -11);
  const double _t14 = xc_powi(_t3, -9);
  const double _t15 = xc_powi(_t3, -7);
  const double _t16 = xc_powi(_t3, -5);
  const double _t17 = my_piecewise3(_t1, 0, 0.1e1);
#endif
  double _hc0[(_KMAX) >= 1 ? 2 : 1] = {0.};
  if(!(_t2)) XC_CAT(attenuation_erf0_k, _KMAX)(my_piecewise3(_t1, 1.3500000000000001, a), _hc0);

  const double f = my_piecewise3(_t2, (0.1e1 / 0.44590694400e11)*_t4 - 0.1e1 / 0.1073479680e10*_t5 + (0.1e1 / 0.28385280e8)*_t6 - 0.1e1 / 0.829440e6*_t7 + (0.1e1 / 0.26880e5)*_t8 - 0.1e1 / 0.960e3*_t9 + (0.1e1 / 0.36e2)/(_t3 * _t3), _hc0[0]);
  out[0] = f;
#if _KMAX >= 1
  const double df_da = my_piecewise3(_t2, -0.1e1 / 0.3185049600e10*_t10*_t11 + (0.1e1 / 0.89456640e8)*_t10*_t12 - 0.1e1 / 0.2838528e7*_t10*_t13 + (0.1e1 / 0.103680e6)*_t10*_t14 - 0.1e1 / 0.4480e4*_t10*_t15 + (0.1e1 / 0.240e3)*_t10*_t16 - 0.1e1 / 0.18e2*_t10/(_t3 * _t3 * _t3), _hc0[1]*_t17);
  out[1] = df_da;
#endif
}

static inline void XC_CAT(lda_x_erf_spin_k, _KMAX)(const xc_func_type *p, double rs, double z, double *out) {

  double _hc0[(_KMAX) >= 1 ? 3 : 1];
  XC_CAT(opz_pow_n_m1_k, _KMAX)(p, z, 0.1e1 / 0.3e1, _hc0);
  const double _t1 = (0.1e1 / (M_CBRTPI));
  const double _t2 = _hc0[0] + 0.1e1;
  const double _t3 = (0.1e1 / _t2);
  const double _t4 = _t3*p->cam_omega;
  const double _t5 = 0x1.965fea53d6e3cp+0;
  const double _t6 = _t5*rs;
  const double _t7 = (0.1e1 / rs);
  const double _t8 = (0.1e1 / M_CBRTPI);
  const double _t9 = M_CBRT3*_t8;
  const double _t12 = 0x1.d12ed0af1a27fp+0;
#if _KMAX >= 1
  const double _t18 = 0x1.0a402fcc79298p+1;
  const double _t19 = (0.1e1 / (M_CBRTPI * M_CBRTPI));
  const double _t22 = (0.1e1 / (_t2 * _t2));
  const double _t23 = _t22*p->cam_omega;
  const double _t25 = (rs * rs);
  const double _t26 = (0.1e1 / _t25);
#endif
  double _hc1[(_KMAX) >= 1 ? 2 : 1];
  XC_CAT(attenuation_erf_k, _KMAX)((0.1e1 / 0.6e1)*M_CBRT3*_t1*_t4*_t6, _hc1);
  double _hc2[(_KMAX) >= 1 ? 2 : 1];
  XC_CAT(opz_pow_n_4_3_k, _KMAX)(p, z, _hc2);
  const double _t10 = _hc2[0]*_t9;
  const double _t11 = _t10*_t7;
  const double _t13 = _hc1[0]*_t1*_t12;
  const double _t14 = (0.3e1 / 0.16e2)*_t13;
#if _KMAX >= 1
  const double _t15 = _t14*_t9;
  const double _t16 = _t15*_t7;
  const double _t17 = _hc0[2]*_t10;
  const double _t20 = _hc1[1]*_t18*_t19;
  const double _t21 = (0.1e1 / 0.16e2)*_t20;
  const double _t24 = _t21*_t23;
  const double _t27 = _t10*_t26;
  const double _t28 = _t21*_t4;
#endif

  const double f = -_t11*_t14;
  out[0] = f;
#if _KMAX >= 1
  const double df_dz = -_hc2[1]*_t16 + _t17*_t24;
  out[1] = df_dz;
  const double df_drs = -_t11*_t28 + _t14*_t27;
  out[2] = df_drs;
#endif
}

static inline void XC_CAT(f_pw_k, _KMAX)(const xc_func_type *p, double rs, double zeta, double *out) {

  double _hc0[(_KMAX) >= 1 ? 2 : 1];
  XC_CAT(f_zeta_k, _KMAX)(p, zeta, _hc0);
  const double _t1 = 0.01328816518*rs + 0.062181399999999998;
  const double _t2 = -_t1;
  const double _t3 = pow(rs, 1.5);
  const double _t4 = xc_powr(rs, 1, 2);
  const double _t5 = (rs * rs);
  const double _t6 = 0.10186556948*_t3 + 0.47231125997999995*_t4 + 0.030651699315999998*_t5 + 0.22308199064000001*rs;
  const double _t7 = (0.1e1 / _t6);
  const double _t8 = std::log1p(_t7);
  const double _t9 = _t2*_t8;
  const double _t10 = 0.029729725187999999*_t3 + 0.3497952466*_t4 + 0.016775784198*_t5 + 0.12236585478000001*rs;
  const double _t11 = (0.1e1 / _t10);
  const double _t12 = std::log1p(_t11);
  const double _t13 = -0.00375733525*rs - 0.0337738;
  const double _t14 = 0.58482236226346462*_t13;
  const double _t15 = _t12*_t14;
  const double _t16 = (zeta * zeta * zeta * zeta);
  const double _t17 = 0.0063885170359999997*rs + 0.031090699999999999;
  const double _t18 = -_t17;
  const double _t19 = 0.10465751433999999*_t3 + 0.43896648423000001*_t4 + 0.019436972918999998*_t5 + 0.19269083139000001*rs;
  const double _t20 = (0.1e1 / _t19);
  const double _t21 = std::log1p(_t20);
  const double _t22 = _t15 + _t18*_t21 - _t9;
  const double _t23 = _t16*_t22;
#if _KMAX >= 1
  const double _t24 = _hc0[0]*_t22;
  const double _t25 = (zeta * zeta * zeta);
  const double _t26 = 0.4e1*_t25;
  const double _t27 = 0.0021973736767207854*_t12;
  const double _t28 = sqrt(rs);
  const double _t29 = (0.1e1 / _t4);
  const double _t30 = -0.15698627151*_t28 - 0.219483242115*_t29 - 0.038873945837999996*rs - 0.19269083139000001;
  const double _t31 = (0.1e1 / (_t19 * _t19));
  const double _t32 = _t20 + 0.1e1;
  const double _t33 = (0.1e1 / _t32);
  const double _t34 = -0.044594587781999998*_t28 - 0.1748976233*_t29 - 0.033551568396000001*rs - 0.12236585478000001;
  const double _t35 = (0.1e1 / (_t10 * _t10));
  const double _t36 = _t11 + 0.1e1;
  const double _t37 = (0.1e1 / _t36);
  const double _t38 = _t7 + 0.1e1;
  const double _t39 = (0.1e1 / _t38);
  const double _t40 = _t39/(_t6 * _t6);
  const double _t41 = -0.15279835421999999*_t28 - 0.23615562998999998*_t29 - 0.061303398631999996*rs - 0.22308199064000001;
  const double _t42 = _t2*_t41;
  const double _t43 = _t40*_t42 - 0.01328816518*_t8;
  const double _t44 = 0.58482236226346462*_t13*_t34*_t35*_t37 + _t18*_t30*_t31*_t33 - 0.0063885170359999997*_t21 - _t27 - _t43;
  const double _t45 = _t16*_t44;
  const double _t46 = _t35*_t37;
  const double _t47 = _t34*_t46;
  const double _t48 = _t14*_t47;
#endif

  const double f = -_hc0[0]*_t15 + _hc0[0]*_t23 + _t9;
  out[0] = f;
#if _KMAX >= 1
  const double df_dzeta = -_hc0[1]*_t15 + _hc0[1]*_t23 + _t24*_t26;
  out[1] = df_dzeta;
  const double df_drs = _hc0[0]*_t27 + _hc0[0]*_t45 - _hc0[0]*_t48 + _t43;
  out[2] = df_drs;
#endif
}

static inline void XC_CAT(b97mv_ux_ss_k, _KMAX)(double mgamma, double x, double *out) {

  const double _t1 = (x * x);
  double _hc0[(_KMAX) >= 1 ? 3 : 1];
  XC_CAT(b97_u_k, _KMAX)(mgamma, _t1, _hc0);
#if _KMAX >= 1
  const double _t2 = 0.2e1*_hc0[1];
#endif

  const double f = _hc0[0];
  out[0] = f;
#if _KMAX >= 1
  const double df_dx = _t2*x;
  out[1] = df_dx;
  const double df_dmgamma = _hc0[2];
  out[2] = df_dmgamma;
#endif
}

static inline void XC_CAT(b97mv_ux_os_k, _KMAX)(double mgamma, double x, double *out) {

  const double _t1 = (x * x);
  double _hc0[(_KMAX) >= 1 ? 3 : 1];
  XC_CAT(b97_u_k, _KMAX)(mgamma, _t1, _hc0);
#if _KMAX >= 1
  const double _t2 = 0.2e1*_hc0[1];
#endif

  const double f = _hc0[0];
  out[0] = f;
#if _KMAX >= 1
  const double df_dx = _t2*x;
  out[1] = df_dx;
  const double df_dmgamma = _hc0[2];
  out[2] = df_dmgamma;
#endif
}

static inline void XC_CAT(b97mv_p_k, _KMAX)(double t, double *out) {

  const double _t1 = t + (0.3e1 / 0.10e2)*0x1.a6a58d55e307cp+1*(M_PI_VALUE * M_CBRTPI);
  const double _t2 = (0.1e1 / _t1);
#if _KMAX >= 1
  const double _t3 = (0.1e1 / (_t1 * _t1));
#endif

  const double f = _t2*t;
  out[0] = f;
#if _KMAX >= 1
  const double df_dt = _t2 - _t3*t;
  out[1] = df_dt;
#endif
}

static inline void XC_CAT(b97mv_ww_k, _KMAX)(double t, double *out) {

  const double _t1 = 0x1.a6a58d55e307cp+1;
  const double _t2 = (M_PI_VALUE * M_CBRTPI);
  const double _t3 = (0.3e1 / 0.10e2)*_t1*_t2 - t;
  const double _t4 = (0.3e1 / 0.10e2)*_t1*_t2 + t;
  const double _t5 = (0.1e1 / _t4);
#if _KMAX >= 1
  const double _t6 = (0.1e1 / (_t4 * _t4));
#endif

  const double f = _t3*_t5;
  out[0] = f;
#if _KMAX >= 1
  const double df_dt = -_t3*_t6 - _t5;
  out[1] = df_dt;
#endif
}

static inline void XC_CAT(b97mv_wx_os_k, _KMAX)(double ts0, double ts1, double *out) {

  double _hc0[(_KMAX) >= 1 ? 2 : 1];
  XC_CAT(b97mv_p_k, _KMAX)(ts0, _hc0);
  double _hc1[(_KMAX) >= 1 ? 2 : 1];
  XC_CAT(b97mv_p_k, _KMAX)(ts1, _hc1);
  double _hc2[(_KMAX) >= 1 ? 2 : 1];
  XC_CAT(b97mv_ww_k, _KMAX)(ts1, _hc2);
  double _hc3[(_KMAX) >= 1 ? 2 : 1];
  XC_CAT(b97mv_ww_k, _KMAX)(ts0, _hc3);
  const double _t1 = _hc0[0] + _hc1[0];
  const double _t2 = (0.1e1 / _t1);
  const double _t3 = _hc0[0]*_hc2[0] + _hc1[0]*_hc3[0];
#if _KMAX >= 1
  const double _t4 = _hc0[0]*_hc2[1] + _hc1[1]*_hc3[0];
  const double _t5 = (0.1e1 / (_t1 * _t1));
  const double _t6 = _t3*_t5;
  const double _t7 = _hc0[1]*_hc2[0] + _hc1[0]*_hc3[1];
#endif

  const double f = _t2*_t3;
  out[0] = f;
#if _KMAX >= 1
  const double df_dts1 = -_hc1[1]*_t6 + _t2*_t4;
  out[1] = df_dts1;
  const double df_dts0 = -_hc0[1]*_t6 + _t2*_t7;
  out[2] = df_dts0;
#endif
}

static inline void XC_CAT(b97_u_mgamma0p00400000000000000_k, _KMAX)(double x2, double *out) {

  const double _t1 = 0.0040000000000000001*x2;
  const double _t2 = _t1 + 0.1e1;
  const double _t3 = (0.1e1 / _t2);
#if _KMAX >= 1
  const double _t4 = (0.1e1 / (_t2 * _t2));
#endif

  const double f = _t1*_t3;
  out[0] = f;
#if _KMAX >= 1
  const double df_dx2 = 0.0040000000000000001*_t3 - 1.5999999999999999e-5*_t4*x2;
  out[1] = df_dx2;
#endif
}

static inline void XC_CAT(wb97mv_fx_u0_pf_k, _KMAX)(const xc_func_type *p, double xs2, double ts, double *out) {
  const hyb_mgga_xc_wb97_mv_params *params = (const hyb_mgga_xc_wb97_mv_params *)(p->params);

  double _hc0[(_KMAX) >= 1 ? 2 : 1];
  XC_CAT(b97_u_mgamma0p00400000000000000_k, _KMAX)(xs2, _hc0);
  double _hc1[(_KMAX) >= 1 ? 2 : 1];
  XC_CAT(b97mv_ww_k, _KMAX)(ts, _hc1);

  const double f = _hc0[0]*params->c_x[1] + _hc1[0]*params->c_x[2] + params->c_x[0];
  out[0] = f;
#if _KMAX >= 1
  const double df_dts = _hc1[1]*params->c_x[2];
  out[1] = df_dts;
  const double df_dxs2 = _hc0[1]*params->c_x[1];
  out[2] = df_dxs2;
#endif
}

static inline void XC_CAT(wb97mv_f_z1_pf_k, _KMAX)(const xc_func_type *p, double rs, double xs02, double ts0, double *out) {

  double _hc0[(_KMAX) >= 1 ? 3 : 1];
  XC_CAT(lda_x_erf_spin_k, _KMAX)(p, rs, 0.1e1 - p->zeta_threshold, _hc0);
  double _hc1[(_KMAX) >= 1 ? 3 : 1];
  XC_CAT(wb97mv_fx_u0_pf_k, _KMAX)(p, xs02, ts0, _hc1);
  const double _t1 = -p->dens_threshold + (0.3e1 / 0.4e1)/(M_PI_VALUE*(rs * rs * rs)) <= 0;

  const double f = my_piecewise3(_t1, 0, _hc0[0]*_hc1[0]);
  out[0] = f;
#if _KMAX >= 1
  const double df_dts0 = my_piecewise3(_t1, 0, _hc0[0]*_hc1[1]);
  out[1] = df_dts0;
  const double df_dxs02 = my_piecewise3(_t1, 0, _hc0[0]*_hc1[2]);
  out[2] = df_dxs02;
  const double df_drs = my_piecewise3(_t1, 0, _hc0[2]*_hc1[0]);
  out[3] = df_drs;
#endif
}

static inline void XC_CAT(xchan_k, _KMAX)(const xc_func_type *p, double n_s, double sigma_ss, double tau_s, double *out) {
  const double _t1 = 0x1.d12ed0af1a27fp+0;
  const double _t2 = (0.1e1 / (M_CBRTPI));
  const double _t3 = _t1*_t2;
  const double _t4 = (0.1e1 / 0.2e1)*_t3;
  const double _t5 = xc_powr(n_s, -8, 3);
  const double _t6 = xc_powr(n_s, -5, 3);
  const double _t7 = -p->dens_threshold + n_s <= 0;
#if _KMAX >= 1
  const double _t8 = (0.5e1 / 0.3e1)*_t5;
  const double _t10 = xc_powr(n_s, -11, 3);
  const double _t11 = (0.8e1 / 0.3e1)*_t10;
  const double _t13 = xc_powr(n_s, -4, 3);
  const double _t14 = (0.1e1 / 0.6e1)*_t3;
  const double _t15 = _t13*_t14;
#endif
  double _hc0[(_KMAX) >= 1 ? 4 : 1] = {0.};
  if(!(_t7)) XC_CAT(wb97mv_f_z1_pf_k, _KMAX)(p, _t4/xc_powr(n_s, 1, 3), _t5*sigma_ss, _t6*tau_s, _hc0);
#if _KMAX >= 1
  const double _t9 = _hc0[1]*_t8;
  const double _t12 = _hc0[2]*_t11;
#endif

  const double f = my_piecewise3(_t7, 0, _hc0[0]*n_s);
  out[0] = f;
#if _KMAX >= 1
  const double df_dtau_s = my_piecewise3(_t7, 0, _hc0[1]/xc_powr(n_s, 2, 3));
  out[1] = df_dtau_s;
  const double df_dlapl_s = 0;
  out[2] = df_dlapl_s;
  const double df_dsigma_ss = my_piecewise3(_t7, 0, _hc0[2]*_t6);
  out[3] = df_dsigma_ss;
  const double df_dn_s = my_piecewise3(_t7, 0, _hc0[0] + n_s*(-_hc0[3]*_t15 - _t12*sigma_ss - _t9*tau_s));
  out[4] = df_dn_s;
#endif
}

static inline void XC_CAT(f_pw_zeta1_k, _KMAX)(const xc_func_type *p, double rs, double *out) {

  const double _t1 = 0.01328816518*rs + 0.062181399999999998;
  const double _t2 = -_t1;
  const double _t3 = pow(rs, 1.5);
  const double _t4 = xc_powr(rs, 1, 2);
  const double _t5 = (rs * rs);
  const double _t6 = 0.10186556948*_t3 + 0.47231125997999995*_t4 + 0.030651699315999998*_t5 + 0.22308199064000001*rs;
  const double _t7 = (0.1e1 / _t6);
  const double _t8 = std::log1p(_t7);
  const double _t9 = _t2*_t8;
  const double _t10 = 0.029729725187999999*_t3 + 0.3497952466*_t4 + 0.016775784198*_t5 + 0.12236585478000001*rs;
  const double _t11 = (0.1e1 / _t10);
  const double _t12 = std::log1p(_t11);
  const double _t13 = -0.00375733525*rs - 0.0337738;
  const double _t14 = 0.58482236226346462*_t13;
  const double _t15 = _t12*_t14;
  const double _t16 = (0.1e1 / (-0.2e1 + 0.2e1*M_CBRT2));
  const double _t17 = xc_powr(p->zeta_threshold, 4, 3);
  const double _t18 = std::expm1((0.4e1 / 0.3e1)*std::log1p(0.1e1));
  const double _t19 = _t16*(_t17 + _t18 - 0.1e1);
  const double _t20 = 0.0063885170359999997*rs + 0.031090699999999999;
  const double _t21 = -_t20;
  const double _t22 = 0.10465751433999999*_t3 + 0.43896648423000001*_t4 + 0.019436972918999998*_t5 + 0.19269083139000001*rs;
  const double _t23 = (0.1e1 / _t22);
  const double _t24 = std::log1p(_t23);
#if _KMAX >= 1
  const double _t25 = 0.0021973736767207854*_t12;
  const double _t26 = sqrt(rs);
  const double _t27 = (0.1e1 / _t4);
  const double _t28 = -0.15698627151*_t26 - 0.219483242115*_t27 - 0.038873945837999996*rs - 0.19269083139000001;
  const double _t29 = (0.1e1 / (_t22 * _t22));
  const double _t30 = _t23 + 0.1e1;
  const double _t31 = (0.1e1 / _t30);
  const double _t32 = -0.044594587781999998*_t26 - 0.1748976233*_t27 - 0.033551568396000001*rs - 0.12236585478000001;
  const double _t33 = (0.1e1 / (_t10 * _t10));
  const double _t34 = _t11 + 0.1e1;
  const double _t35 = (0.1e1 / _t34);
  const double _t36 = -0.15279835421999999*_t26 - 0.23615562998999998*_t27 - 0.061303398631999996*rs - 0.22308199064000001;
  const double _t37 = _t7 + 0.1e1;
  const double _t38 = (0.1e1 / _t37);
  const double _t39 = _t38/(_t6 * _t6);
  const double _t40 = _t2*_t39;
  const double _t41 = _t36*_t40 - 0.01328816518*_t8;
  const double _t42 = _t33*_t35;
  const double _t43 = _t14*_t42;
#endif

  const double f = -_t15*_t19 + _t19*(_t15 + _t21*_t24 - _t9) + _t9;
  out[0] = f;
#if _KMAX >= 1
  const double df_drs = _t19*_t25 - _t19*_t32*_t43 + _t19*(0.58482236226346462*_t13*_t32*_t33*_t35 + _t21*_t28*_t29*_t31 - 0.0063885170359999997*_t24 - _t25 - _t41) + _t41;
  out[1] = df_drs;
#endif
}

static inline void XC_CAT(f_pw_zeta0_k, _KMAX)(double rs, double *out) {

  const double _t1 = 0.01328816518*rs + 0.062181399999999998;
  const double _t2 = -_t1;
  const double _t3 = pow(rs, 1.5);
  const double _t4 = xc_powr(rs, 1, 2);
  const double _t5 = 0.10186556948*_t3 + 0.47231125997999995*_t4 + 0.030651699315999998*(rs * rs) + 0.22308199064000001*rs;
  const double _t6 = (0.1e1 / _t5);
  const double _t7 = std::log1p(_t6);
#if _KMAX >= 1
  const double _t8 = sqrt(rs);
  const double _t9 = (0.1e1 / _t4);
  const double _t10 = -0.15279835421999999*_t8 - 0.23615562998999998*_t9 - 0.061303398631999996*rs - 0.22308199064000001;
  const double _t11 = (0.1e1 / (_t5 * _t5));
  const double _t12 = _t6 + 0.1e1;
  const double _t13 = (0.1e1 / _t12);
#endif

  const double f = _t2*_t7;
  out[0] = f;
#if _KMAX >= 1
  const double df_drs = _t10*_t11*_t13*_t2 - 0.01328816518*_t7;
  out[1] = df_drs;
#endif
}

static inline void XC_CAT(b97_u_mgamma0p00600000000000000_k, _KMAX)(double x2, double *out) {

  const double _t1 = 0.0060000000000000001*x2;
  const double _t2 = _t1 + 0.1e1;
  const double _t3 = (0.1e1 / _t2);
#if _KMAX >= 1
  const double _t4 = (0.1e1 / (_t2 * _t2));
#endif

  const double f = _t1*_t3;
  out[0] = f;
#if _KMAX >= 1
  const double df_dx2 = 0.0060000000000000001*_t3 - 3.6000000000000001e-5*_t4*x2;
  out[1] = df_dx2;
#endif
}

static inline void XC_CAT(b97mv_ux_os_mgamma0p00600000000000000_k, _KMAX)(double x, double *out) {

  const double _t1 = (x * x);
  double _hc0[(_KMAX) >= 1 ? 2 : 1];
  XC_CAT(b97_u_mgamma0p00600000000000000_k, _KMAX)(_t1, _hc0);
#if _KMAX >= 1
  const double _t2 = 0.2e1*_hc0[1];
#endif

  const double f = _hc0[0];
  out[0] = f;
#if _KMAX >= 1
  const double df_dx = _t2*x;
  out[1] = df_dx;
#endif
}

static inline void XC_CAT(b97_u_mgamma0p200000000000000_k, _KMAX)(double x2, double *out) {

  const double _t1 = 0.20000000000000001*x2;
  const double _t2 = _t1 + 0.1e1;
  const double _t3 = (0.1e1 / _t2);
#if _KMAX >= 1
  const double _t4 = (0.1e1 / (_t2 * _t2));
#endif

  const double f = _t1*_t3;
  out[0] = f;
#if _KMAX >= 1
  const double df_dx2 = 0.20000000000000001*_t3 - 0.040000000000000008*_t4*x2;
  out[1] = df_dx2;
#endif
}

static inline void XC_CAT(b97mv_ux_ss_mgamma0p200000000000000_k, _KMAX)(double x, double *out) {

  const double _t1 = (x * x);
  double _hc0[(_KMAX) >= 1 ? 2 : 1];
  XC_CAT(b97_u_mgamma0p200000000000000_k, _KMAX)(_t1, _hc0);
#if _KMAX >= 1
  const double _t2 = 0.2e1*_hc0[1];
#endif

  const double f = _hc0[0];
  out[0] = f;
#if _KMAX >= 1
  const double df_dx = _t2*x;
  out[1] = df_dx;
#endif
}
