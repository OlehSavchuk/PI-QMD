#pragma once

#include "piqmd/config.hpp"

namespace piqmd {

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;

    PIQMD_HD Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    PIQMD_HD Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    PIQMD_HD Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    PIQMD_HD Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    PIQMD_HD Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }

    PIQMD_HD double dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }
    PIQMD_HD double norm2() const { return x * x + y * y + z * z; }
    PIQMD_HD double norm() const { return std::sqrt(norm2()); }

    PIQMD_HD Vec3 cross(const Vec3& o) const {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }
};

PIQMD_HD Vec3 operator*(double s, const Vec3& v) { return v * s; }

// Compact 6-component 3x3 real symmetric matrix:
// [ xx  xy  xz ]
// [ xy  yy  yz ]
// [ xz  yz  zz ]
struct SymMat3 {
    double xx = 0.0, yy = 0.0, zz = 0.0;
    double xy = 0.0, xz = 0.0, yz = 0.0;

    PIQMD_HD static SymMat3 identity(double scale = 1.0) {
        return {scale, scale, scale, 0.0, 0.0, 0.0};
    }

    PIQMD_HD static SymMat3 outer(const Vec3& u) {
        return {u.x * u.x, u.y * u.y, u.z * u.z, u.x * u.y, u.x * u.z, u.y * u.z};
    }

    PIQMD_HD static SymMat3 outer_sym(const Vec3& u, const Vec3& v) {
        return {
            u.x * v.x, u.y * v.y, u.z * v.z,
            0.5 * (u.x * v.y + u.y * v.x),
            0.5 * (u.x * v.z + u.z * v.x),
            0.5 * (u.y * v.z + u.z * v.y)
        };
    }

    // Nonsingular Lorentz-contracted width A_R = A0 * (I_3 + gamma^2 * v * v^T)
    PIQMD_HD static SymMat3 lorentz_contracted(double A0, const Vec3& v, double gamma) {
        const double g2 = gamma * gamma;
        return identity(A0) + outer(v) * (A0 * g2);
    }

    PIQMD_HD SymMat3 operator+(const SymMat3& o) const {
        return {xx + o.xx, yy + o.yy, zz + o.zz, xy + o.xy, xz + o.xz, yz + o.yz};
    }
    PIQMD_HD SymMat3 operator-(const SymMat3& o) const {
        return {xx - o.xx, yy - o.yy, zz - o.zz, xy - o.xy, xz - o.xz, yz - o.yz};
    }
    PIQMD_HD SymMat3 operator*(double s) const {
        return {xx * s, yy * s, zz * s, xy * s, xz * s, yz * s};
    }
    PIQMD_HD SymMat3& operator+=(const SymMat3& o) {
        xx += o.xx; yy += o.yy; zz += o.zz;
        xy += o.xy; xz += o.xz; yz += o.yz;
        return *this;
    }

    PIQMD_HD Vec3 mul_vec(const Vec3& v) const {
        return {
            xx * v.x + xy * v.y + xz * v.z,
            xy * v.x + yy * v.y + yz * v.z,
            xz * v.x + yz * v.y + zz * v.z
        };
    }

    PIQMD_HD double quad_form(const Vec3& v) const { return v.dot(mul_vec(v)); }
    PIQMD_HD double trace() const { return xx + yy + zz; }

    PIQMD_HD double det() const {
        return xx * (yy * zz - yz * yz)
             - xy * (xy * zz - xz * yz)
             + xz * (xy * yz - yy * xz);
    }

    PIQMD_HD SymMat3 inv() const {
        const double c_xx =  (yy * zz - yz * yz);
        const double c_yy =  (xx * zz - xz * xz);
        const double c_zz =  (xx * yy - xy * xy);
        const double c_xy = -(xy * zz - xz * yz);
        const double c_xz =  (xy * yz - yy * xz);
        const double c_yz = -(xx * yz - xy * xz);
        const double d = xx * c_xx + xy * c_xy + xz * c_xz;
        const double inv_d = 1.0 / (std::fabs(d) > 1e-30 ? d : 1e-30);
        return {c_xx * inv_d, c_yy * inv_d, c_zz * inv_d,
                c_xy * inv_d, c_xz * inv_d, c_yz * inv_d};
    }
};

// General 3x3 real matrix (used for mixed position-momentum Hessian C_ij = d^2 H / dx_i dP_j)
struct Mat3 {
    double m[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};

    PIQMD_HD void add_outer(const Vec3& u, const Vec3& v, double scale = 1.0) {
        const double ux = u.x * scale, uy = u.y * scale, uz = u.z * scale;
        m[0][0] += ux * v.x; m[0][1] += ux * v.y; m[0][2] += ux * v.z;
        m[1][0] += uy * v.x; m[1][1] += uy * v.y; m[1][2] += uy * v.z;
        m[2][0] += uz * v.x; m[2][1] += uz * v.y; m[2][2] += uz * v.z;
    }

    // Returns symmetric matrix C * A + A * C^T for symmetric A
    PIQMD_HD SymMat3 sym_prod_sum(const SymMat3& A) const {
        const double a[3][3] = {
            {A.xx, A.xy, A.xz},
            {A.xy, A.yy, A.yz},
            {A.xz, A.yz, A.zz}
        };
        double p[3][3] = {{0.0}};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                p[i][j] = m[i][0] * a[0][j] + m[i][1] * a[1][j] + m[i][2] * a[2][j];
            }
        }
        return {
            2.0 * p[0][0], 2.0 * p[1][1], 2.0 * p[2][2],
            p[0][1] + p[1][0], p[0][2] + p[2][0], p[1][2] + p[2][1]
        };
    }
};

// Symmetrized triple product S = A * M * B + B * M * A for symmetric A, M, B
PIQMD_HD SymMat3 sym_triple_sum(const SymMat3& A, const SymMat3& M, const SymMat3& B) {
    auto get = [](const SymMat3& S, int r, int c) -> double {
        if (r > c) { int tmp = r; r = c; c = tmp; }
        if (r == 0 && c == 0) return S.xx;
        if (r == 1 && c == 1) return S.yy;
        if (r == 2 && c == 2) return S.zz;
        if (r == 0 && c == 1) return S.xy;
        if (r == 0 && c == 2) return S.xz;
        return S.yz;
    };
    double P[3][3] = {{0.0}};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) {
                for (int l = 0; l < 3; ++l) {
                    s += get(A, i, k) * get(M, k, l) * get(B, l, j);
                }
            }
            P[i][j] = s;
        }
    }
    return {
        2.0 * P[0][0], 2.0 * P[1][1], 2.0 * P[2][2],
        P[0][1] + P[1][0], P[0][2] + P[2][0], P[1][2] + P[2][1]
    };
}

// Symmetric sandwich A * M * A for symmetric A, M
PIQMD_HD SymMat3 sym_sandwich(const SymMat3& A, const SymMat3& M) {
    return sym_triple_sum(A, M, A) * 0.5;
}

// Clamp symmetric 3x3 width matrix Ar via Sylvester's criterion so Ar and Sigma = 1/4 Ar^{-1} are strictly SPD!
PIQMD_HD void enforce_spd_width(SymMat3& Ar, double a_min = 0.02, double a_max = 4.0) {
    if (!(Ar.xx >= a_min)) Ar.xx = a_min;
    if (!(Ar.yy >= a_min)) Ar.yy = a_min;
    if (!(Ar.zz >= a_min)) Ar.zz = a_min;
    if (!(Ar.xx <= a_max)) Ar.xx = a_max;
    if (!(Ar.yy <= a_max)) Ar.yy = a_max;
    if (!(Ar.zz <= a_max)) Ar.zz = a_max;
    if (!(std::isfinite(Ar.xy))) Ar.xy = 0.0;
    if (!(std::isfinite(Ar.xz))) Ar.xz = 0.0;
    if (!(std::isfinite(Ar.yz))) Ar.yz = 0.0;
    const double m_xy = 0.82 * std::sqrt(Ar.xx * Ar.yy);
    const double m_xz = 0.82 * std::sqrt(Ar.xx * Ar.zz);
    const double m_yz = 0.82 * std::sqrt(Ar.yy * Ar.zz);
    if (std::fabs(Ar.xy) > m_xy) Ar.xy = (Ar.xy > 0.0 ? m_xy : -m_xy);
    if (std::fabs(Ar.xz) > m_xz) Ar.xz = (Ar.xz > 0.0 ? m_xz : -m_xz);
    if (std::fabs(Ar.yz) > m_yz) Ar.yz = (Ar.yz > 0.0 ? m_yz : -m_yz);
    if (!(Ar.det() > a_min * a_min * a_min * 0.20)) {
        Ar.xy *= 0.4; Ar.xz *= 0.4; Ar.yz *= 0.4;
        if (!(Ar.det() > a_min * a_min * a_min * 0.20)) {
            Ar.xy = 0.0; Ar.xz = 0.0; Ar.yz = 0.0;
        }
    }
}

PIQMD_HD void clamp_phase_chirp(SymMat3& Ai, double c_max = 6.0) {
    auto cl = [c_max](double& v) {
        if (!(std::isfinite(v))) v = 0.0;
        else if (v >  c_max) v =  c_max;
        else if (v < -c_max) v = -c_max;
    };
    cl(Ai.xx); cl(Ai.yy); cl(Ai.zz);
    cl(Ai.xy); cl(Ai.xz); cl(Ai.yz);
}

// True off-shell virtuality Gaussian width helpers for eps_a = E_a - E_{a,shell}(p_a) via Z_E = 1 / A_E = ZEr + i ZEi [fm^-2]:
//   Starts strictly on shell in vacuum: (ZEr, ZEi) = (0, 0) => sigma_E^off = 0 MeV!
//   Broadens in medium via Keldysh HS bath diffusion D_E^bath + temporal curvature T_a, and relaxes -> 0 in vacuum!
PIQMD_HD double initial_ze_real(double /*A0_fm2*/) {
    return 0.0; // Strictly on-shell asymptotic initial state: sigma_E^off(0) == 0 MeV
}

PIQMD_HD void clamp_energy_width_z(double& ZEr, double& ZEi) {
    const double z_max = 4.0 * (62.0 / HBARC_MEV_FM) * (62.0 / HBARC_MEV_FM);
    if (!std::isfinite(ZEr) || ZEr < 0.0) ZEr = 0.0;
    if (ZEr > z_max) ZEr = z_max;
    if (!std::isfinite(ZEi)) ZEi = 0.0;
    // Enforce causal off-shell chirp bound |ZEi| <= 1.5 * ZEr so ZEi -> 0 smoothly whenever ZEr -> 0 in vacuum
    const double max_zi = std::min(1.5 * ZEr, std::sqrt(std::max(0.0, z_max * ZEr - ZEr * ZEr)));
    if (ZEi >  max_zi) ZEi =  max_zi;
    if (ZEi < -max_zi) ZEi = -max_zi;
}

PIQMD_HD double ze_to_AEr(double ZEr, double ZEi) {
    const double d = ZEr * ZEr + ZEi * ZEi;
    return (d > 1e-24) ? (ZEr / d) : 1e24;
}

PIQMD_HD double ze_to_AEi(double ZEr, double ZEi) {
    const double d = ZEr * ZEr + ZEi * ZEi;
    return (d > 1e-24) ? (-ZEi / d) : 0.0;
}

PIQMD_HD double particle_sigma_E_mev(double ZEr, double ZEi) {
    if (!(ZEr > 1e-16)) return 0.0;
    return 0.5 * HBARC_MEV_FM * std::sqrt(ZEr + (ZEi * ZEi) / ZEr);
}

} // namespace piqmd
