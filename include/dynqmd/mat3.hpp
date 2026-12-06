#pragma once

#include "dynqmd/config.hpp"

namespace dynqmd {

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;

    DYNQMD_HD Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    DYNQMD_HD Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    DYNQMD_HD Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    DYNQMD_HD Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    DYNQMD_HD Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }

    DYNQMD_HD double dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }
    DYNQMD_HD double norm2() const { return x * x + y * y + z * z; }
    DYNQMD_HD double norm() const { return std::sqrt(norm2()); }

    DYNQMD_HD Vec3 cross(const Vec3& o) const {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }
};

DYNQMD_HD Vec3 operator*(double s, const Vec3& v) { return v * s; }

// Compact 6-component 3x3 real symmetric matrix:
// [ xx  xy  xz ]
// [ xy  yy  yz ]
// [ xz  yz  zz ]
struct SymMat3 {
    double xx = 0.0, yy = 0.0, zz = 0.0;
    double xy = 0.0, xz = 0.0, yz = 0.0;

    DYNQMD_HD static SymMat3 identity(double scale = 1.0) {
        return {scale, scale, scale, 0.0, 0.0, 0.0};
    }

    DYNQMD_HD static SymMat3 outer(const Vec3& u) {
        return {u.x * u.x, u.y * u.y, u.z * u.z, u.x * u.y, u.x * u.z, u.y * u.z};
    }

    DYNQMD_HD static SymMat3 outer_sym(const Vec3& u, const Vec3& v) {
        return {
            u.x * v.x, u.y * v.y, u.z * v.z,
            0.5 * (u.x * v.y + u.y * v.x),
            0.5 * (u.x * v.z + u.z * v.x),
            0.5 * (u.y * v.z + u.z * v.y)
        };
    }

    // Nonsingular Lorentz-contracted width A_R = A0 * (I_3 + gamma^2 * v * v^T)
    DYNQMD_HD static SymMat3 lorentz_contracted(double A0, const Vec3& v, double gamma) {
        const double g2 = gamma * gamma;
        return identity(A0) + outer(v) * (A0 * g2);
    }

    DYNQMD_HD SymMat3 operator+(const SymMat3& o) const {
        return {xx + o.xx, yy + o.yy, zz + o.zz, xy + o.xy, xz + o.xz, yz + o.yz};
    }
    DYNQMD_HD SymMat3 operator-(const SymMat3& o) const {
        return {xx - o.xx, yy - o.yy, zz - o.zz, xy - o.xy, xz - o.xz, yz - o.yz};
    }
    DYNQMD_HD SymMat3 operator*(double s) const {
        return {xx * s, yy * s, zz * s, xy * s, xz * s, yz * s};
    }
    DYNQMD_HD SymMat3& operator+=(const SymMat3& o) {
        xx += o.xx; yy += o.yy; zz += o.zz;
        xy += o.xy; xz += o.xz; yz += o.yz;
        return *this;
    }

    DYNQMD_HD Vec3 mul_vec(const Vec3& v) const {
        return {
            xx * v.x + xy * v.y + xz * v.z,
            xy * v.x + yy * v.y + yz * v.z,
            xz * v.x + yz * v.y + zz * v.z
        };
    }

    DYNQMD_HD double quad_form(const Vec3& v) const { return v.dot(mul_vec(v)); }
    DYNQMD_HD double trace() const { return xx + yy + zz; }

    DYNQMD_HD double det() const {
        return xx * (yy * zz - yz * yz)
             - xy * (xy * zz - xz * yz)
             + xz * (xy * yz - yy * xz);
    }

    DYNQMD_HD SymMat3 inv() const {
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

// Symmetrized triple product S = A * M * B + B * M * A for symmetric A, M, B
DYNQMD_HD SymMat3 sym_triple_sum(const SymMat3& A, const SymMat3& M, const SymMat3& B) {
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
DYNQMD_HD SymMat3 sym_sandwich(const SymMat3& A, const SymMat3& M) {
    return sym_triple_sum(A, M, A) * 0.5;
}

// Clamp symmetric 3x3 width matrix Ar to remain strictly positive-definite [a_min, a_max]
DYNQMD_HD void enforce_spd_width(SymMat3& Ar, double a_min = 0.02, double a_max = 4.0) {
    if (!(Ar.xx > a_min)) Ar.xx = a_min;
    if (!(Ar.yy > a_min)) Ar.yy = a_min;
    if (!(Ar.zz > a_min)) Ar.zz = a_min;
    if (Ar.xx > a_max) Ar.xx = a_max;
    if (Ar.yy > a_max) Ar.yy = a_max;
    if (Ar.zz > a_max) Ar.zz = a_max;
    if (!(Ar.det() > a_min * a_min * a_min * 0.25)) {
        Ar.xy *= 0.5; Ar.xz *= 0.5; Ar.yz *= 0.5;
        if (!(Ar.det() > a_min * a_min * a_min * 0.25)) {
            Ar.xy = 0.0; Ar.xz = 0.0; Ar.yz = 0.0;
        }
    }
}

} // namespace dynqmd
