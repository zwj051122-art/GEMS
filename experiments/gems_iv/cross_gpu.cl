#pragma OPENCL EXTENSION cl_khr_fp64 : enable

inline double dot_row(__global const int *col, __global const double *value,
                      __global const double *x, int begin, int end) {
    double result = 0;
    for (int k = begin; k < end; ++k) result += value[k] * x[col[k]];
    return result;
}

__kernel void csr_rows(__global const int *ptr, __global const int *col,
                       __global const double *value, __global const double *x,
                       __global double *y, int rows) {
    int i = get_global_id(0);
    if (i < rows) y[i] = dot_row(col, value, x, ptr[i], ptr[i + 1]);
}

__kernel void csr_group(__global const int *ptr, __global const int *col,
                        __global const double *value, __global const double *x,
                        __global double *y, int rows) {
    int row = get_group_id(0), lane = get_local_id(0);
    if (row >= rows) return;
    __local double scratch[WG];
    double result = 0;
    for (int k = ptr[row] + lane; k < ptr[row + 1]; k += WG) result += value[k] * x[col[k]];
    scratch[lane] = result;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = WG / 2; stride > 0; stride /= 2) {
        if (lane < stride) scratch[lane] += scratch[lane + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0) y[row] = scratch[0];
}

__kernel void split_merge(__global const double *left, __global const double *right,
                          __global double *y, int first, int rows, int transpose) {
    int i = get_global_id(0);
    if (i >= rows) return;
    if (transpose) y[i] = left[i] + right[i];
    else y[i] = i < first ? left[i] : right[i - first];
}

__kernel void fused(__global const int *lp, __global const int *lc, __global const double *lv,
                    __global const int *rp, __global const int *rc, __global const double *rv,
                    __global const double *x, __global const double *xr, __global double *y,
                    int first, int rows, int transpose) {
    int i = get_global_id(0);
    if (i >= rows) return;
    if (transpose) {
        y[i] = dot_row(lc, lv, x, lp[i], lp[i + 1]) + dot_row(rc, rv, xr, rp[i], rp[i + 1]);
    } else if (i < first) {
        y[i] = dot_row(lc, lv, x, lp[i], lp[i + 1]);
    } else {
        int j = i - first;
        y[i] = dot_row(rc, rv, x, rp[j], rp[j + 1]);
    }
}

__kernel void scan_tiles(__global const double *x, __global const double *scale,
                         __global double *y, __global double *totals, int count,
                         int reverse, int scaled) {
    int i = get_global_id(0), lane = get_local_id(0);
    __local double tile[WG];
    int j = reverse ? count - i - 1 : i;
    tile[lane] = i < count ? x[j] * (scaled ? scale[j] : 1.) : 0.;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 1; stride < WG; stride *= 2) {
        double previous = lane >= stride ? tile[lane - stride] : 0.;
        barrier(CLK_LOCAL_MEM_FENCE);
        tile[lane] += previous;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (i < count) y[j] = tile[lane];
    if (lane == WG - 1) totals[get_group_id(0)] = tile[lane];
}

__kernel void scan_apply(__global double *y, __global const double *carries,
                         __global const double *scale, int count, int reverse) {
    int i = get_global_id(0), block = get_group_id(0);
    if (i >= count) return;
    int j = reverse ? count - i - 1 : i;
    y[j] = scale[j] * (y[j] + (block ? carries[block - 1] : 0.));
}

__kernel void pc_denominator(__global const int *ptr, __global const double *value,
                              __global double *denominator, int rows) {
    int i = get_global_id(0);
    if (i >= rows) return;
    double sum = 0;
    for (int k = ptr[i]; k < ptr[i + 1]; ++k) sum += fabs(value[k]);
    denominator[i] = sum < 1e-12 ? 1. : sqrt(sum);
}

__kernel void pc_scale(__global const int *ptr, __global const int *col,
                       __global const double *value, __global const double *rows,
                       __global const double *cols, __global double *scaled, int count) {
    int i = get_global_id(0);
    if (i >= count) return;
    for (int k = ptr[i]; k < ptr[i + 1]; ++k) scaled[k] = value[k] / rows[i] / cols[col[k]];
}

__kernel void norm(__global const double *x, __global double *length, int count) {
    int lane = get_local_id(0);
    __local double scratch[WG];
    double sum = 0;
    for (int j = lane; j < count; j += WG) sum += x[j] * x[j];
    scratch[lane] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = WG / 2; stride > 0; stride /= 2) {
        if (lane < stride) scratch[lane] += scratch[lane + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0) length[0] = sqrt(scratch[0]);
}

__kernel void normalize(__global const double *x, __global const double *length,
                        __global double *y, int count) {
    int j = get_global_id(0);
    if (j < count) y[j] = x[j] / length[0];
}
