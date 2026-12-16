/*
 * Native C11 kernels for reddemcee.
 *
 * Uses only the Python C API, NumPy C API (including the documented
 * BitGenerator capsule API), and platform threading (GCD on macOS,
 * POSIX threads on Linux/Unix). Zero external dependencies.
 *
 * FP_CONTRACT is disabled so floating-point arithmetic matches NumPy
 * bit-for-bit without fused multiply-add rounding drift.
 */

#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION

#include <Python.h>
#include <numpy/arrayobject.h>
#include <numpy/arrayscalars.h>
#include <numpy/random/bitgen.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__)
#if __ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__ >= 130300
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#elif defined(__unix__) || defined(__linux__)
#include <pthread.h>
#include <unistd.h>
#endif

#pragma STDC FP_CONTRACT OFF

/* ------------------------------------------------------------------ */
/* Platform parallel-for helper (GCD on macOS, pthreads on Unix)       */
/* ------------------------------------------------------------------ */

typedef void (*parallel_fn_t)(void *ctx, size_t idx);

#if !defined(__APPLE__) && (defined(__unix__) || defined(__linux__))
typedef struct {
    parallel_fn_t fn;
    void *ctx;
    size_t idx, count, stride;
} pthread_job_t;

static void *pthread_trampoline(void *arg) {
    pthread_job_t *job = (pthread_job_t *)arg;
    for (size_t i = job->idx; i < job->count; i += job->stride)
        job->fn(job->ctx, i);
    return NULL;
}
#endif

static void parallel_for(size_t count, void *ctx, parallel_fn_t fn) {
    if (count <= 1) {
        for (size_t i = 0; i < count; i++) {
            fn(ctx, i);
        }
        return;
    }
#if defined(__APPLE__)
    dispatch_apply_f(count, DISPATCH_APPLY_AUTO, ctx, fn);
#elif defined(__unix__) || defined(__linux__)
    /* Bound threads, not tasks: every chunk contributes to the reduction. */
    pthread_t threads[8];
    pthread_job_t jobs[8];
    int started[8] = {0};
    size_t n = count < 8 ? count : 8;
    for (size_t i = 0; i < n; i++) {
        jobs[i] = (pthread_job_t){fn, ctx, i, count, n};
        if (i) started[i] = pthread_create(&threads[i], NULL, pthread_trampoline, &jobs[i]) == 0;
    }
    for (size_t i = 0; i < n; i++) {
        if (started[i]) pthread_join(threads[i], NULL);
        else pthread_trampoline(&jobs[i]);
    }
#else
    for (size_t i = 0; i < count; i++) {
        fn(ctx, i);
    }
#endif
}

/* ------------------------------------------------------------------ */
/* BitGenerator helpers (exact NumPy RandomState MT19937 compatibility) */
/* ------------------------------------------------------------------ */

static inline bitgen_t *extract_bitgen(PyObject *capsule) {
    if (!PyCapsule_CheckExact(capsule)) {
        PyErr_SetString(PyExc_TypeError, "Expected a BitGenerator PyCapsule");
        return NULL;
    }
    bitgen_t *bg = (bitgen_t *)PyCapsule_GetPointer(capsule, "BitGenerator");
    if (bg == NULL) {
        return NULL;
    }
    return bg;
}

static inline uint32_t legacy_interval_u32_masked(uint32_t (*next_u32)(void *), void *st,
                                                   uint32_t max_val, uint32_t mask) {
    uint32_t val;
    while ((val = next_u32(st) & mask) > max_val) {
    }
    return val;
}

static inline uint32_t make_u32_mask(uint32_t max_val) {
    uint32_t mask = max_val;
    mask |= mask >> 1;
    mask |= mask >> 2;
    mask |= mask >> 4;
    mask |= mask >> 8;
    mask |= mask >> 16;
    return mask;
}

/*
 * Follow NumPy’s pairwise summation order for contiguous doubles.
 */
static double numpy_pairwise_sum(const double *a, npy_intp n) {
    if (n < 8) {
        double s = 0.0;
        for (npy_intp i = 0; i < n; i++) {
            s += a[i];
        }
        return s;
    }
    if (n <= 128) {
        double r0 = a[0], r1 = a[1], r2 = a[2], r3 = a[3];
        double r4 = a[4], r5 = a[5], r6 = a[6], r7 = a[7];
        npy_intp i = 8;
        for (; i + 8 <= n; i += 8) {
            r0 += a[i + 0]; r1 += a[i + 1]; r2 += a[i + 2]; r3 += a[i + 3];
            r4 += a[i + 4]; r5 += a[i + 5]; r6 += a[i + 6]; r7 += a[i + 7];
        }
        double s = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
        for (; i < n; i++) {
            s += a[i];
        }
        return s;
    }
    npy_intp n2 = (n / 2) & ~(npy_intp)7;
    return numpy_pairwise_sum(a, n2) + numpy_pairwise_sum(a + n2, n - n2);
}

/*
 * Exact Metropolis acceptance check: returns (diff > log(u)) where u in [0, 1).
 * Skips log(u) whenever diff >= 0.0 (guaranteed true since log(u) < 0) or
 * when diff <= -37.0 and u > 0.0 (since smallest nonzero MT19937 next_double
 * is 2^-53 whose log is -36.7368005696771 > -37.0).
 */
static inline int mh_accept(double diff, double u) {
    if (diff >= 0.0) {
        return 1;
    }
    if (diff <= -37.0 && u > 0.0) {
        return 0;
    }
    return diff > log(u);
}

/* Only native-endian, aligned inputs may be indexed as C buffers. */
static int array_ok(PyArrayObject *a, int rank, int type, int writable) {
    return PyArray_Check(a) && PyArray_NDIM(a) == rank &&
           PyArray_TYPE(a) == type && PyArray_ISNOTSWAPPED(a) &&
           PyArray_ISCARRAY_RO(a) && (!writable || PyArray_ISWRITEABLE(a));
}

/* Fisher-Yates uses the same masked integer draws as RandomState.shuffle. */
static PyObject *split_indices(PyObject *self, PyObject *args) {
    npy_intp nt, nw;
    PyObject *cap;
    PyArrayObject *indices = NULL;
    if (!PyArg_ParseTuple(args, "nnO|O!", &nt, &nw, &cap, &PyArray_Type, &indices)) return NULL;
    bitgen_t *bg = extract_bitgen(cap);
    if (!bg) return NULL;
    if (nt < 1 || nw < 2 || nw > UINT32_MAX) {
        PyErr_SetString(PyExc_ValueError, "Invalid ensemble size");
        return NULL;
    }
    npy_intp dims[] = {nt, nw};
    if (indices) {
        if (!array_ok(indices, 2, NPY_INTP, 1) || PyArray_DIM(indices,0) != nt ||
            PyArray_DIM(indices,1) != nw) {
            PyErr_SetString(PyExc_ValueError, "Invalid split buffer");
            return NULL;
        }
        Py_INCREF(indices);
    } else {
        indices = (PyArrayObject *)PyArray_EMPTY(2, dims, NPY_INTP, 0);
    }
    if (!indices) return NULL;
    for (npy_intp t = 0; t < nt; t++) {
        npy_intp *row = PyArray_GETPTR1(indices, t);
        for (npy_intp i = 0; i < nw; i++) row[i] = i;
        for (npy_intp i = nw-1; i > 0; i--) {
            uint32_t j = legacy_interval_u32_masked(bg->next_uint32, bg->state,
                                                    (uint32_t)i, make_u32_mask((uint32_t)i));
            npy_intp tmp = row[i];
            row[i] = row[j];
            row[j] = tmp;
        }
    }
    return (PyObject *)indices;
}

static int split_ok(PyArrayObject *idx, npy_intp nt, npy_intp nw) {
    if (!PyArray_Check(idx) || PyArray_TYPE(idx) != NPY_INTP ||
        !PyArray_ISNOTSWAPPED(idx) || !PyArray_ISALIGNED(idx) ||
        PyArray_NDIM(idx) != 2 || PyArray_DIM(idx, 0) != nt ||
        PyArray_DIM(idx, 1) < 1 || PyArray_DIM(idx, 1) >= nw) return 0;
    for (npy_intp t = 0; t < nt; t++) {
        for (npy_intp j = 0; j < PyArray_DIM(idx, 1); j++) {
            npy_intp w = *(npy_intp *)PyArray_GETPTR2(idx, t, j);
            if (w < 0 || w >= nw) return 0;
        }
    }
    return 1;
}

/* Mixtures write directly into the selected temperature rows of one batch. */
static int rows_ok(PyArrayObject *rows, npy_intp nt) {
    if (!array_ok(rows, 1, NPY_INTP, 0)) return 0;
    const npy_intp *idx = PyArray_DATA(rows);
    for (npy_intp i = 0; i < PyArray_SIZE(rows); i++)
        if (idx[i] < 0 || idx[i] >= nt || (i && idx[i] <= idx[i-1])) return 0;
    return 1;
}

static int proposal_buffers_ok(PyArrayObject *q, PyArrayObject *f,
                               npy_intp nt, npy_intp ns, npy_intp nd) {
    return f && array_ok(q, 3, NPY_DOUBLE, 1) && array_ok(f, 2, NPY_DOUBLE, 1) &&
           PyArray_DIM(q,0) == nt && PyArray_DIM(q,1) == ns && PyArray_DIM(q,2) == nd &&
           PyArray_DIM(f,0) == nt && PyArray_DIM(f,1) == ns;
}

/* One implementation for an ordinary stretch split (nt=1) and a whole
 * ladder. Draw every scale first, then every partner, in RandomState order. */
static PyObject *stretch(PyObject *self, PyObject *args) {
    PyArrayObject *coords, *active, *comp;
    PyArrayObject *q = NULL, *f = NULL, *rows = NULL;
    PyObject *cap;
    double a;
    if (!PyArg_ParseTuple(args, "O!O!O!dO|O!O!O!", &PyArray_Type, &coords,
                          &PyArray_Type, &active, &PyArray_Type, &comp, &a, &cap,
                          &PyArray_Type, &q, &PyArray_Type, &f, &PyArray_Type, &rows)) return NULL;
    bitgen_t *bg = extract_bitgen(cap);
    if (!bg) return NULL;
    if (!array_ok(coords, 3, NPY_DOUBLE, 0) || !isfinite(a) || a <= 0.) {
        PyErr_SetString(PyExc_ValueError, "Invalid stretch coordinates or scale");
        return NULL;
    }
    npy_intp nt = PyArray_DIM(coords, 0), nw = PyArray_DIM(coords, 1);
    npy_intp nd = PyArray_DIM(coords, 2);
    if (!nt || !nd || nw > UINT32_MAX || !split_ok(active, nt, nw) || !split_ok(comp, nt, nw)) {
        PyErr_SetString(PyExc_ValueError, "Invalid stretch split");
        return NULL;
    }
    npy_intp ns = PyArray_DIM(active, 1);
    npy_intp dims[] = {nt, ns, nd};
    if (q) {
        if (!proposal_buffers_ok(q, f, nt, ns, nd) || (rows && !rows_ok(rows, nt))) {
            PyErr_SetString(PyExc_ValueError, "Invalid stretch buffers");
            return NULL;
        }
        Py_INCREF(q); Py_INCREF(f);
    } else {
        q = (PyArrayObject *)PyArray_EMPTY(3, dims, NPY_DOUBLE, 0);
        f = (PyArrayObject *)PyArray_EMPTY(2, dims, NPY_DOUBLE, 0);
    }
    if (!q || !f) { Py_XDECREF(q); Py_XDECREF(f); return NULL; }
    double *factors = PyArray_DATA(f);
    npy_intp count = rows ? PyArray_SIZE(rows) : nt;
    const npy_intp *idx = rows ? PyArray_DATA(rows) : NULL;
    for (npy_intp i = 0; i < count; i++) {
        npy_intp t = idx ? idx[i] : i;
        for (npy_intp j = 0; j < ns; j++) {
            double x = (a - 1.) * bg->next_double(bg->state) + 1.;
            factors[t*ns+j] = x*x/a;
        }
    }
    uint32_t max = (uint32_t)(PyArray_DIM(comp, 1)-1);
    uint32_t mask = make_u32_mask(max);
    for (npy_intp i = 0; i < count; i++) {
        npy_intp t = idx ? idx[i] : i;
        for (npy_intp j = 0; j < ns; j++) {
            npy_intp w = *(npy_intp *)PyArray_GETPTR2(active, t, j);
            uint32_t r = max ? legacy_interval_u32_masked(bg->next_uint32, bg->state, max, mask) : 0;
            npy_intp p = *(npy_intp *)PyArray_GETPTR2(comp, t, r);
            const double *chosen = PyArray_GETPTR2(coords, t, p);
            const double *sample = PyArray_GETPTR2(coords, t, w);
            double *out = PyArray_GETPTR2(q, t, j);
            double z = factors[t*ns+j];
            factors[t*ns+j] = (nd-1.) * log(z);
            for (npy_intp d = 0; d < nd; d++) out[d] = chosen[d] - (chosen[d] - sample[d])*z;
        }
    }
    return Py_BuildValue("NN", q, f);
}

static int matrix_ok(PyArrayObject *a, npy_intp rows, npy_intp cols, int type, int writable) {
    return array_ok(a, 2, type, writable) && PyArray_DIM(a, 0) == rows && PyArray_DIM(a, 1) == cols;
}

/* Decode emcee's lower-triangle pairs followed by their reversals without
 * building a quadratic table. NumPy draws the normals so RandomState keeps
 * its cached Gaussian for the next split (and for checkpoint/resume). */
static PyObject *differential_evolution(PyObject *self, PyObject *args) {
    PyArrayObject *coords, *active, *comp, *rows, *pairs, *normal, *q, *f;
    double g0, sigma;
    if (!PyArg_ParseTuple(args, "O!O!O!O!O!O!ddO!O!", &PyArray_Type, &coords,
            &PyArray_Type, &active, &PyArray_Type, &comp, &PyArray_Type, &rows,
            &PyArray_Type, &pairs, &PyArray_Type, &normal, &g0, &sigma,
            &PyArray_Type, &q, &PyArray_Type, &f)) return NULL;
    if (!array_ok(coords, 3, NPY_DOUBLE, 0)) {
        PyErr_SetString(PyExc_ValueError, "Invalid DE coordinates");
        return NULL;
    }
    npy_intp nt = PyArray_DIM(coords,0), nw = PyArray_DIM(coords,1), nd = PyArray_DIM(coords,2);
    if (!split_ok(active, nt, nw) || !split_ok(comp, nt, nw) || !rows_ok(rows, nt)) {
        PyErr_SetString(PyExc_ValueError, "Invalid DE split");
        return NULL;
    }
    npy_intp nr = PyArray_SIZE(rows), ns = PyArray_DIM(active,1), nc = PyArray_DIM(comp,1);
    if (nc < 2 || nc > NPY_MAX_INTP/(nc-1) || !matrix_ok(pairs, nr, ns, NPY_INTP, 0) ||
        !matrix_ok(normal, nr, ns, NPY_DOUBLE, 0) || !proposal_buffers_ok(q, f, nt, ns, nd)) {
        PyErr_SetString(PyExc_ValueError, "Invalid DE buffers or complement size");
        return NULL;
    }
    npy_intp half = nc*(nc-1)/2;
    for (npy_intp i = 0; i < nr; i++) {
        npy_intp t = *(npy_intp *)PyArray_GETPTR1(rows, i);
        for (npy_intp j = 0; j < ns; j++) {
            npy_intp k = *(npy_intp *)PyArray_GETPTR2(pairs, i, j);
            if (k < 0 || k >= 2*half) {
                PyErr_SetString(PyExc_ValueError, "Invalid DE pair index");
                return NULL;
            }
            int reverse = k >= half;
            if (reverse) k -= half;
            npy_intp hi = (npy_intp)(0.5 + sqrt(2.*k + 0.25));
            if (hi >= nc || hi*(hi-1)/2 > k) hi--;
            npy_intp lo = k - hi*(hi-1)/2;
            npy_intp a = *(npy_intp *)PyArray_GETPTR2(comp, t, reverse ? lo : hi);
            npy_intp b = *(npy_intp *)PyArray_GETPTR2(comp, t, reverse ? hi : lo);
            npy_intp w = *(npy_intp *)PyArray_GETPTR2(active, t, j);
            const double *left = PyArray_GETPTR2(coords, t, a);
            const double *right = PyArray_GETPTR2(coords, t, b);
            const double *sample = PyArray_GETPTR2(coords, t, w);
            double *out = PyArray_GETPTR2(q, t, j);
            double gamma = g0 * (1. + sigma * *(double *)PyArray_GETPTR2(normal, i, j));
            for (npy_intp d = 0; d < nd; d++) out[d] = sample[d] + gamma*(right[d] - left[d]);
            *(double *)PyArray_GETPTR2(f, t, j) = 0.;
        }
    }
    Py_RETURN_NONE;
}

/* ter Braak & Vrugt (2008), section 2.3. Project a-b onto x-z.
 * Scale the direction before squaring to avoid overflow/underflow.
 * The radial Jacobian is |1 + step/scale|^(nd-1). */
static PyObject *de_snooker(PyObject *self, PyObject *args) {
    PyArrayObject *coords, *active, *comp, *rows, *z, *a, *b, *q, *f;
    double gamma;
    if (!PyArg_ParseTuple(args, "O!O!O!O!O!O!O!dO!O!", &PyArray_Type, &coords,
            &PyArray_Type, &active, &PyArray_Type, &comp, &PyArray_Type, &rows,
            &PyArray_Type, &z, &PyArray_Type, &a, &PyArray_Type, &b, &gamma,
            &PyArray_Type, &q, &PyArray_Type, &f)) return NULL;
    if (!array_ok(coords, 3, NPY_DOUBLE, 0) || !isfinite(gamma) || gamma <= 0.) {
        PyErr_SetString(PyExc_ValueError, "Invalid snooker coordinates or scale");
        return NULL;
    }
    npy_intp nt = PyArray_DIM(coords,0), nw = PyArray_DIM(coords,1), nd = PyArray_DIM(coords,2);
    if (!nd || !split_ok(active, nt, nw) || !split_ok(comp, nt, nw) || !rows_ok(rows, nt)) {
        PyErr_SetString(PyExc_ValueError, "Invalid snooker split");
        return NULL;
    }
    npy_intp nr = PyArray_SIZE(rows), ns = PyArray_DIM(active,1), nc = PyArray_DIM(comp,1);
    if (nc < 3 || !matrix_ok(z, nr, ns, NPY_INTP, 0) || !matrix_ok(a, nr, ns, NPY_INTP, 0) ||
        !matrix_ok(b, nr, ns, NPY_INTP, 0) || !proposal_buffers_ok(q, f, nt, ns, nd)) {
        PyErr_SetString(PyExc_ValueError, "Invalid snooker buffers or complement size");
        return NULL;
    }
    for (npy_intp i = 0; i < nr; i++) {
        npy_intp t = *(npy_intp *)PyArray_GETPTR1(rows, i);
        for (npy_intp j = 0; j < ns; j++) {
            npy_intp iz = *(npy_intp *)PyArray_GETPTR2(z, i, j);
            npy_intp ia = *(npy_intp *)PyArray_GETPTR2(a, i, j);
            npy_intp ib = *(npy_intp *)PyArray_GETPTR2(b, i, j);
            if (iz < 0 || iz >= nc || ia < 0 || ia >= nc || ib < 0 || ib >= nc ||
                iz == ia || iz == ib || ia == ib) {
                PyErr_SetString(PyExc_ValueError, "Invalid snooker partner indices");
                return NULL;
            }
            const double *x = PyArray_GETPTR2(coords, t, *(npy_intp *)PyArray_GETPTR2(active,t,j));
            const double *anchor = PyArray_GETPTR2(coords, t, *(npy_intp *)PyArray_GETPTR2(comp,t,iz));
            const double *left = PyArray_GETPTR2(coords, t, *(npy_intp *)PyArray_GETPTR2(comp,t,ia));
            const double *right = PyArray_GETPTR2(coords, t, *(npy_intp *)PyArray_GETPTR2(comp,t,ib));
            double *out = PyArray_GETPTR2(q, t, j);
            double scale = 0., dot = 0., norm2 = 0.;
            for (npy_intp d = 0; d < nd; d++) {
                out[d] = x[d] - anchor[d];
                if (fabs(out[d]) > scale) scale = fabs(out[d]);
            }
            int valid = scale > 0. && isfinite(scale);
            double factor = -INFINITY;
            if (valid) {
                for (npy_intp d = 0; d < nd; d++) {
                    out[d] /= scale;
                    norm2 += out[d]*out[d];
                    dot += out[d]*(left[d] - right[d]);
                }
                double step = gamma * (dot / norm2);
                double radius = fabs(scale + step);
                valid = radius > 0. && isfinite(radius);
                if (valid) {
                    factor = (nd-1.) * (log(radius) - log(scale));
                    for (npy_intp d = 0; d < nd; d++) {
                        out[d] = x[d] + step*out[d];
                        if (!isfinite(out[d])) valid = 0;
                    }
                }
            }
            if (!valid) {
                memcpy(out, x, nd*sizeof(double));
                factor = -INFINITY;
            }
            *(double *)PyArray_GETPTR2(f, t, j) = factor;
        }
    }
    Py_RETURN_NONE;
}

/* Keep the exponential in NumPy: a libm exp may round differently from
 * np.exp, changing the ladder and eventually the entire trajectory. */
static PyObject *rate_adjustment(PyObject *self, PyObject *args) {
    PyArrayObject *rates;
    double kappa;
    if (!PyArg_ParseTuple(args, "O!d", &PyArray_Type, &rates, &kappa)) return NULL;
    if (!array_ok(rates, 1, NPY_DOUBLE, 0) || PyArray_SIZE(rates) < 2) {
        PyErr_SetString(PyExc_ValueError, "Invalid temperature rates");
        return NULL;
    }
    npy_intp n = PyArray_SIZE(rates) - 1;
    PyArrayObject *adjust = (PyArrayObject *)PyArray_EMPTY(1, &n, NPY_DOUBLE, 0);
    if (!adjust) return NULL;
    const double *r = PyArray_DATA(rates);
    double *out = PyArray_DATA(adjust);
    int changed = 0;
    for (npy_intp i = 0; i < n; i++) {
        double delta = r[i] - r[i+1];
        out[i] = (fabs(delta) < 1e-8 ? 0. : delta) * kappa;
        if (!isfinite(out[i])) {
            Py_DECREF(adjust);
            PyErr_SetString(PyExc_ValueError, "Temperature ladder adaptation returned a non-finite adjustment");
            return NULL;
        }
        changed |= out[i] != 0.;
    }
    if (!changed) { Py_DECREF(adjust); Py_RETURN_NONE; }
    return (PyObject *)adjust;
}

static PyObject *reweight(PyObject *self, PyObject *args) {
    PyArrayObject *betas, *factors, *lp, *ll;
    if (!PyArg_ParseTuple(args, "O!O!O!O!", &PyArray_Type, &betas, &PyArray_Type, &factors,
                         &PyArray_Type, &lp, &PyArray_Type, &ll)) return NULL;
    if (!array_ok(betas, 1, NPY_DOUBLE, 1) || !array_ok(factors, 1, NPY_DOUBLE, 0) ||
        !array_ok(lp, 2, NPY_DOUBLE, 1) || PyArray_SIZE(betas) < 3 ||
        PyArray_SIZE(factors) != PyArray_SIZE(betas)-2 || PyArray_DIM(lp,0) != PyArray_SIZE(betas) ||
        !matrix_ok(ll, PyArray_DIM(lp,0), PyArray_DIM(lp,1), NPY_DOUBLE, 0)) {
        PyErr_SetString(PyExc_ValueError, "Invalid ladder or posterior arrays");
        return NULL;
    }
    double *b = PyArray_DATA(betas);
    const double *scale = PyArray_DATA(factors);
    double start = 1./b[0], previous = start, sum = 0.;
    /* Both endpoints are fixed. In particular never multiply a hot -inf by zero. */
    for (npy_intp t = 1; t < PyArray_SIZE(betas)-1; t++) {
        double old = b[t], inverse = 1./old;
        sum += (inverse - previous) * scale[t-1];
        previous = inverse;
        b[t] = 1./(sum + start);
        double delta = b[t] - old;
        if (delta != 0.) {
            double *prob = PyArray_GETPTR1(lp, t);
            const double *like = PyArray_GETPTR1(ll, t);
            for (npy_intp w = 0; w < PyArray_DIM(lp,1); w++) prob[w] += like[w]*delta;
        }
    }
    Py_RETURN_NONE;
}

/* Check every destination before touching any of them. The backend may
 * grow between calls and no pointers are retained beyond this invocation. */
static PyObject *save_batch(PyObject *self, PyObject *args) {
    PyObject *rows;
    PyArrayObject *coords, *lp, *ll, *betas, *accepted;
    npy_intp index;
    if (!PyArg_ParseTuple(args, "O!nO!O!O!O!O!", &PyList_Type, &rows, &index,
            &PyArray_Type, &coords, &PyArray_Type, &lp, &PyArray_Type, &ll,
            &PyArray_Type, &betas, &PyArray_Type, &accepted)) return NULL;
    if (!array_ok(coords, 3, NPY_DOUBLE, 0) || index < 0) Py_RETURN_FALSE;
    npy_intp nt = PyArray_DIM(coords,0), nw = PyArray_DIM(coords,1), nd = PyArray_DIM(coords,2);
    if (PyList_GET_SIZE(rows) != nt || !matrix_ok(lp, nt, nw, NPY_DOUBLE, 0) ||
        !matrix_ok(ll, nt, nw, NPY_DOUBLE, 0) || !matrix_ok(accepted, nt, nw, NPY_BOOL, 0) ||
        !array_ok(betas, 1, NPY_DOUBLE, 0) || PyArray_SIZE(betas) != nt) Py_RETURN_FALSE;
    for (npy_intp t = 0; t < nt; t++) {
        PyObject *row = PyList_GET_ITEM(rows, t);
        if (!PyTuple_Check(row) || PyTuple_GET_SIZE(row) != 5) Py_RETURN_FALSE;
        PyArrayObject *chain = (PyArrayObject *)PyTuple_GET_ITEM(row, 0);
        PyArrayObject *history = (PyArrayObject *)PyTuple_GET_ITEM(row, 3);
        PyArrayObject *counts = (PyArrayObject *)PyTuple_GET_ITEM(row, 4);
        if (!array_ok(chain, 3, NPY_DOUBLE, 1) || PyArray_DIM(chain,0) <= index ||
            PyArray_DIM(chain,1) != nw || PyArray_DIM(chain,2) != nd ||
            !matrix_ok((PyArrayObject *)PyTuple_GET_ITEM(row,1), PyArray_DIM(chain,0), nw, NPY_DOUBLE, 1) ||
            !matrix_ok((PyArrayObject *)PyTuple_GET_ITEM(row,2), PyArray_DIM(chain,0), nw, NPY_DOUBLE, 1) ||
            !array_ok(history, 1, NPY_DOUBLE, 1) || PyArray_SIZE(history) <= index ||
            !array_ok(counts, 1, NPY_DOUBLE, 1) || PyArray_SIZE(counts) != nw) Py_RETURN_FALSE;
    }
    for (npy_intp t = 0; t < nt; t++) {
        PyObject *row = PyList_GET_ITEM(rows, t);
        PyArrayObject *chain = (PyArrayObject *)PyTuple_GET_ITEM(row, 0);
        PyArrayObject *prob = (PyArrayObject *)PyTuple_GET_ITEM(row, 1);
        PyArrayObject *like = (PyArrayObject *)PyTuple_GET_ITEM(row, 2);
        PyArrayObject *history = (PyArrayObject *)PyTuple_GET_ITEM(row, 3);
        double *counts = PyArray_DATA((PyArrayObject *)PyTuple_GET_ITEM(row, 4));
        const npy_bool *flags = PyArray_GETPTR1(accepted,t);
        memmove(PyArray_GETPTR1(chain,index), PyArray_GETPTR1(coords,t), nw*nd*sizeof(double));
        memmove(PyArray_GETPTR1(prob,index), PyArray_GETPTR1(lp,t), nw*sizeof(double));
        memmove(PyArray_GETPTR1(like,index), PyArray_GETPTR1(ll,t), nw*sizeof(double));
        *(double *)PyArray_GETPTR1(history,index) = *(double *)PyArray_GETPTR1(betas,t);
        for (npy_intp w = 0; w < nw; w++) counts[w] += flags[w];
    }
    Py_RETURN_TRUE;
}

/* Compact prior-supported points for the user's likelihood callback. */
static PyObject *gather_valid(PyObject *self, PyObject *args) {
    PyArrayObject *q, *prior, *out;
    if (!PyArg_ParseTuple(args, "O!O!O!", &PyArray_Type, &q, &PyArray_Type, &prior,
                          &PyArray_Type, &out)) return NULL;
    if (!array_ok(q, 2, NPY_DOUBLE, 0) || !array_ok(prior, 1, NPY_DOUBLE, 0) ||
        PyArray_SIZE(prior) != PyArray_DIM(q,0) ||
        !matrix_ok(out, PyArray_DIM(q,0), PyArray_DIM(q,1), NPY_DOUBLE, 1)) {
        PyErr_SetString(PyExc_ValueError, "Invalid proposal or prior shape");
        return NULL;
    }
    npy_intp n = PyArray_SIZE(prior), row = 0;
    const double *lp = PyArray_DATA(prior);
    while (row < n && lp[row] != -INFINITY) row++;
    if (row < n) {
        size_t bytes = PyArray_DIM(q,1)*sizeof(double);
        memmove(PyArray_DATA(out), PyArray_DATA(q), row*bytes);
        for (npy_intp i = row+1; i < n; i++) {
            if (lp[i] != -INFINITY) {
                memmove(PyArray_GETPTR1(out,row), PyArray_GETPTR1(q,i), bytes);
                row++;
            }
        }
    }
    return PyLong_FromSsize_t(row);
}

static PyObject *accept_split(PyObject *self, PyObject *args) {
    PyArrayObject *coords, *lp, *ll, *accepted, *active, *q, *fac, *new_lp, *new_ll;
    PyObject *cap;
    PyArrayObject *betas = NULL, *compact = NULL;
    if (!PyArg_ParseTuple(args, "O!O!O!O!O!O!O!O!O!O|O!O!",
            &PyArray_Type, &coords, &PyArray_Type, &lp, &PyArray_Type, &ll,
            &PyArray_Type, &accepted, &PyArray_Type, &active, &PyArray_Type, &q,
            &PyArray_Type, &fac, &PyArray_Type, &new_lp, &PyArray_Type, &new_ll, &cap,
            &PyArray_Type, &betas, &PyArray_Type, &compact)) return NULL;
    bitgen_t *bg = extract_bitgen(cap);
    if (!bg) return NULL;
    if (!array_ok(coords, 3, NPY_DOUBLE, 1) || !array_ok(q, 3, NPY_DOUBLE, 0)) {
        PyErr_SetString(PyExc_ValueError, "Invalid proposal arrays");
        return NULL;
    }
    npy_intp nt = PyArray_DIM(coords, 0), nw = PyArray_DIM(coords, 1);
    npy_intp nd = PyArray_DIM(coords, 2), ns = PyArray_DIM(q, 1);
    if (!split_ok(active, nt, nw) || PyArray_DIM(active, 1) != ns ||
        PyArray_DIM(q, 0) != nt || PyArray_DIM(q, 2) != nd ||
        !matrix_ok(lp, nt, nw, NPY_DOUBLE, 1) || !matrix_ok(ll, nt, nw, NPY_DOUBLE, 1) ||
        !matrix_ok(accepted, nt, nw, NPY_BOOL, 1) ||
        !matrix_ok(fac, nt, ns, NPY_DOUBLE, 0) || !matrix_ok(new_lp, nt, ns, NPY_DOUBLE, 0) ||
        !matrix_ok(new_ll, nt, ns, NPY_DOUBLE, 0)) {
        PyErr_SetString(PyExc_ValueError, "Invalid acceptance shapes or dtypes");
        return NULL;
    }
    if (betas) {
        /* Validate before consuming random numbers or committing any walker.
         * new_lp owns a copy of the prior; new_ll is reusable workspace. */
        if (!compact || !array_ok(compact, 1, NPY_DOUBLE, 0) ||
            !array_ok(betas, 1, NPY_DOUBLE, 0) || PyArray_SIZE(betas) != nt ||
            !PyArray_ISWRITEABLE(new_lp) || !PyArray_ISWRITEABLE(new_ll)) {
            PyErr_SetString(PyExc_ValueError, "Invalid tempered acceptance buffers");
            return NULL;
        }
        npy_intp k = 0, n = PyArray_SIZE(compact);
        double *prior = PyArray_DATA(new_lp), *like = PyArray_DATA(new_ll);
        const double *values = PyArray_DATA(compact), *beta = PyArray_DATA(betas);
        for (npy_intp t = 0; t < nt; t++) {
            for (npy_intp j = t*ns; j < (t+1)*ns; j++) {
                if (prior[j] == -INFINITY) { like[j] = -INFINITY; continue; }
                if (k == n) {
                    PyErr_SetString(PyExc_ValueError, "Too few supported likelihoods");
                    return NULL;
                }
                like[j] = values[k++];
                if (beta[t] != 0. || like[j] != -INFINITY) prior[j] += beta[t]*like[j];
                if (isnan(prior[j]) || prior[j] == INFINITY) {
                    PyErr_SetString(PyExc_ValueError, isnan(prior[j]) ?
                        "Probability function returned NaN" : "Probability function returned positive infinity");
                    return NULL;
                }
            }
        }
        if (k != n) {
            PyErr_SetString(PyExc_ValueError, "Too many supported likelihoods");
            return NULL;
        }
    }
    for (npy_intp t = 0; t < nt; t++) {
        for (npy_intp j = 0; j < ns; j++) {
            npy_intp w = *(npy_intp *)PyArray_GETPTR2(active, t, j);
            double prob = *(double *)PyArray_GETPTR2(new_lp, t, j);
            double diff = *(double *)PyArray_GETPTR2(fac, t, j) + prob - *(double *)PyArray_GETPTR2(lp, t, w);
            int ok = mh_accept(diff, bg->next_double(bg->state));
            *(npy_bool *)PyArray_GETPTR2(accepted, t, w) = ok;
            if (ok) {
                memmove(PyArray_GETPTR2(coords, t, w), PyArray_GETPTR2(q, t, j), nd*sizeof(double));
                *(double *)PyArray_GETPTR2(lp, t, w) = prob;
                *(double *)PyArray_GETPTR2(ll, t, w) = *(double *)PyArray_GETPTR2(new_ll, t, j);
            }
        }
    }
    Py_RETURN_NONE;
}

/* Traverse adjacent pairs sequentially: a walker may move more than once. */
static PyObject *temperature_swaps(PyObject *self, PyObject *args) {
    PyObject *coords, *lp, *ll, *cap, *scales;
    PyArrayObject *betas;
    int ascending;
    if (!PyArg_ParseTuple(args, "O!O!O!O!iOO", &PyList_Type, &coords, &PyList_Type, &lp,
            &PyList_Type, &ll, &PyArray_Type, &betas, &ascending, &scales, &cap)) return NULL;
    bitgen_t *bg = extract_bitgen(cap);
    if (!bg) return NULL;
    npy_intp nt = PyList_GET_SIZE(coords);
    if (nt < 2 || PyList_GET_SIZE(lp) != nt || PyList_GET_SIZE(ll) != nt ||
        !array_ok(betas, 1, NPY_DOUBLE, 0) || PyArray_SIZE(betas) != nt) {
        PyErr_SetString(PyExc_ValueError, "Invalid temperature ladder");
        return NULL;
    }
    npy_intp nw = 0, nd = 0;
    for (npy_intp t = 0; t < nt; t++) {
        PyArrayObject *x = (PyArrayObject *)PyList_GET_ITEM(coords,t);
        PyArrayObject *p = (PyArrayObject *)PyList_GET_ITEM(lp,t);
        PyArrayObject *l = (PyArrayObject *)PyList_GET_ITEM(ll,t);
        if (!array_ok(x, 2, NPY_DOUBLE, 1) || !array_ok(p, 1, NPY_DOUBLE, 1) ||
            !array_ok(l, 1, NPY_DOUBLE, 1)) Py_RETURN_NONE;
        if (!t) { nw = PyArray_DIM(x,0); nd = PyArray_DIM(x,1); }
        if (!nw || !nd || PyArray_DIM(x,0) != nw || PyArray_DIM(x,1) != nd ||
            PyArray_SIZE(p) != nw || PyArray_SIZE(l) != nw) {
            PyErr_SetString(PyExc_ValueError, "Invalid swap array dimensions");
            return NULL;
        }
    }
    const double *scale = NULL;
    if (scales != Py_None) {
        PyArrayObject *a = (PyArrayObject *)scales;
        if (!array_ok(a, 1, NPY_DOUBLE, 0) || PyArray_SIZE(a) != nd) {
            PyErr_SetString(PyExc_ValueError, "Invalid SMD scales");
            return NULL;
        }
        scale = PyArray_DATA(a);
    }
    npy_intp pairs = nt - 1;
    PyArrayObject *rates = (PyArrayObject *)PyArray_EMPTY(1, &pairs, NPY_DOUBLE, 0);
    PyArrayObject *smd = scale ? (PyArrayObject *)PyArray_EMPTY(1, &pairs, NPY_DOUBLE, 0) : NULL;
    double *scratch = scale ? PyMem_New(double, nw+nd) : NULL;
    if (!rates || (scale && (!smd || !scratch))) {
        Py_XDECREF(rates); Py_XDECREF(smd); PyMem_Free(scratch);
        return PyErr_NoMemory();
    }
    const double *beta = PyArray_DATA(betas);
    for (npy_intp i = 0; i < pairs; i++) {
        npy_intp h = ascending ? i+1 : pairs-i, c = h-1;
        double gap = beta[c] - beta[h];
        double *xh = PyArray_DATA((PyArrayObject *)PyList_GET_ITEM(coords,h));
        double *xc = PyArray_DATA((PyArrayObject *)PyList_GET_ITEM(coords,c));
        double *ph = PyArray_DATA((PyArrayObject *)PyList_GET_ITEM(lp,h));
        double *pc = PyArray_DATA((PyArrayObject *)PyList_GET_ITEM(lp,c));
        double *lh = PyArray_DATA((PyArrayObject *)PyList_GET_ITEM(ll,h));
        double *lc = PyArray_DATA((PyArrayObject *)PyList_GET_ITEM(ll,c));
        npy_intp count = 0;
        for (npy_intp j = 0; j < nw; j++) {
            if (!mh_accept(gap*(lh[j]-lc[j]), bg->next_double(bg->state))) continue;
            for (npy_intp d = 0; d < nd; d++) {
                npy_intp idx = j*nd+d;
                double a = xh[idx], b = xc[idx];
                if (scale) {
                    double dist = (a-b)/scale[d];
                    scratch[nw+d] = dist*dist;
                }
                xh[idx] = b; xc[idx] = a;
            }
            if (scale) scratch[count] = sqrt(numpy_pairwise_sum(scratch+nw, nd));
            double old = ph[j];
            ph[j] = pc[j] - gap*lc[j]; pc[j] = old + gap*lh[j];
            old = lh[j]; lh[j] = lc[j]; lc[j] = old;
            count++;
        }
        *(double *)PyArray_GETPTR1(rates,c) = (double)count/nw;
        if (scale) {
            memset(scratch+count, 0, (nw-count)*sizeof(double));
            *(double *)PyArray_GETPTR1(smd,c) = numpy_pairwise_sum(scratch,nw)/nw;
        }
    }
    PyMem_Free(scratch);
    if (!smd) return Py_BuildValue("NO", rates, Py_None);
    return Py_BuildValue("NN", rates, smd);
}

/* ------------------------------------------------------------------ */
/* 10. Parallel MBAR softmax + psum + symmetric cross + score_series   */
/* ------------------------------------------------------------------ */

typedef struct {
    const double *values;
    const double *beta;
    const double *f;
    double *score_series; /* NULL if not requested */
    double *psum_chunks;  /* nchunks * k */
    double *cross_chunks; /* nchunks * k * k */
    npy_intp k;
    npy_intp t;
    npy_intp w;
    npy_intp N;
    npy_intp chunk_size;
    size_t nchunks;
    int *errors;
} mbar_ctx_t;

static void mbar_series_worker(void *vctx, size_t tid) {
    mbar_ctx_t *ctx = (mbar_ctx_t *)vctx;
    npy_intp k = ctx->k;
    npy_intp t = ctx->t;
    npy_intp kw = k * ctx->w;
    size_t ntasks = ctx->nchunks;
    npy_intp s_start = (npy_intp)((size_t)t * tid / ntasks);
    npy_intp s_end = (npy_intp)((size_t)t * (tid + 1) / ntasks);

    double stack_z[64], stack_e[64], stack_acc[64];
    double *zbuf = k <= 64 ? stack_z : (double *)malloc((size_t)k * sizeof(double));
    double *ebuf = k <= 64 ? stack_e : (double *)malloc((size_t)k * sizeof(double));
    double *acc = k <= 64 ? stack_acc : (double *)malloc((size_t)k * sizeof(double));
    if (!zbuf || !ebuf || !acc) {
        ctx->errors[tid] = 1;
        if (k > 64) { free(zbuf); free(ebuf); free(acc); }
        return;
    }
    const double *beta = ctx->beta;
    const double *f = ctx->f;

    for (npy_intp s = s_start; s < s_end; s++) {
        memset(acc, 0, (size_t)k * sizeof(double));
        const double *vals = ctx->values + s * kw;
        for (npy_intp m = 0; m < kw; m++) {
            double v = vals[m];
            double z0 = v * beta[0] + f[0];
            zbuf[0] = z0;
            double zmax = z0;
            npy_intp argmax = 0;
            for (npy_intp j = 1; j < k; j++) {
                double z = v * beta[j] + f[j];
                zbuf[j] = z;
                if (z > zmax) {
                    zmax = z;
                    argmax = j;
                }
            }
            double sum_other;
            if (k >= 8) {
                for (npy_intp j = 0; j < k; j++) {
                    ebuf[j] = (j == argmax) ? 0.0 : exp(zbuf[j] - zmax);
                }
                sum_other = numpy_pairwise_sum(ebuf, k);
            } else {
                sum_other = 0.0;
                for (npy_intp j = 0; j < k; j++) {
                    if (j != argmax) {
                        sum_other += exp(zbuf[j] - zmax);
                    }
                }
            }
            double lse = zmax + log1p(sum_other);
            for (npy_intp j = 0; j < k; j++) {
                acc[j] += exp(zbuf[j] - lse);
            }
        }
        memcpy(ctx->score_series + s * k, acc, (size_t)k * sizeof(double));
    }

    if (zbuf != stack_z) free(zbuf);
    if (ebuf != stack_e) free(ebuf);
    if (acc != stack_acc) free(acc);
}

static void mbar_chunk_worker(void *vctx, size_t cid) {
    mbar_ctx_t *ctx = (mbar_ctx_t *)vctx;
    npy_intp k = ctx->k;
    npy_intp start = (npy_intp)cid * ctx->chunk_size;
    npy_intp stop = start + ctx->chunk_size;
    if (stop > ctx->N) stop = ctx->N;
    npy_intp len = stop - start;

    double *P = (double *)malloc((size_t)(len * k) * sizeof(double));
    double stack_z[64], stack_e[64];
    double *zbuf = k <= 64 ? stack_z : (double *)malloc((size_t)k * sizeof(double));
    double *ebuf = k <= 64 ? stack_e : (double *)malloc((size_t)k * sizeof(double));

    if (!P || !zbuf || !ebuf) {
        ctx->errors[cid] = 1;
        free(P);
        if (k > 64) { free(zbuf); free(ebuf); }
        return;
    }
    const double *vals = ctx->values + start;
    const double *beta = ctx->beta;
    const double *f = ctx->f;
    double *psum = ctx->psum_chunks + cid * (size_t)k;
    memset(psum, 0, (size_t)k * sizeof(double));

    /* Compute softmax using the shifted log-sum-exp formulation and accumulate psum */
    for (npy_intp m = 0; m < len; m++) {
        double v = vals[m];
        double z0 = v * beta[0] + f[0];
        zbuf[0] = z0;
        double zmax = z0;
        npy_intp argmax = 0;
        for (npy_intp j = 1; j < k; j++) {
            double z = v * beta[j] + f[j];
            zbuf[j] = z;
            if (z > zmax) {
                zmax = z;
                argmax = j;
            }
        }
        double sum_other;
        if (k >= 8) {
            for (npy_intp j = 0; j < k; j++) {
                ebuf[j] = (j == argmax) ? 0.0 : exp(zbuf[j] - zmax);
            }
            sum_other = numpy_pairwise_sum(ebuf, k);
        } else {
            sum_other = 0.0;
            for (npy_intp j = 0; j < k; j++) {
                if (j != argmax) {
                    sum_other += exp(zbuf[j] - zmax);
                }
            }
        }
        double lse = zmax + log1p(sum_other);
        double *prow = P + m * k;
        for (npy_intp j = 0; j < k; j++) {
            double pj = exp(zbuf[j] - lse);
            prow[j] = pj;
            psum[j] += pj;
        }
    }

    /* Compute P.T @ P into cross_chunks[cid] */
    double *cross = ctx->cross_chunks + cid * (size_t)(k * k);
#if defined(__APPLE__)
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                (int)k, (int)k, (int)len,
                1.0, P, (int)k, P, (int)k, 0.0, cross, (int)k);
#else
    memset(cross, 0, (size_t)(k * k) * sizeof(double));
    for (npy_intp m = 0; m < len; m++) {
        const double *prow = P + m * k;
        for (npy_intp a = 0; a < k; a++) {
            double pa = prow[a];
            double *crow = cross + a * k;
            for (npy_intp b = a; b < k; b++) {
                crow[b] += pa * prow[b];
            }
        }
    }
    for (npy_intp a = 0; a < k; a++) {
        for (npy_intp b = a + 1; b < k; b++) {
            cross[b * k + a] = cross[a * k + b];
        }
    }
#endif

    if (zbuf != stack_z) free(zbuf);
    if (ebuf != stack_e) free(ebuf);
    free(P);
}

static PyObject *py_mbar_eval(PyObject *self, PyObject *args) {
    PyObject *values_obj, *beta_obj, *f_obj;
    npy_intp k, t, w;
    int compute_series, use_parallel;
    if (!PyArg_ParseTuple(args, "OOOnnnii",
                          &values_obj, &beta_obj, &f_obj,
                          &k, &t, &w, &compute_series, &use_parallel)) {
        return NULL;
    }
    PyArrayObject *values = (PyArrayObject *)values_obj;
    PyArrayObject *beta = (PyArrayObject *)beta_obj;
    PyArrayObject *f = (PyArrayObject *)f_obj;

    if (!array_ok(values, 1, NPY_DOUBLE, 0) || !array_ok(beta, 1, NPY_DOUBLE, 0) ||
        !array_ok(f, 1, NPY_DOUBLE, 0) || k < 2 || t < 1 || w < 1 ||
        PyArray_SIZE(beta) != k || PyArray_SIZE(f) != k || k > INT_MAX ||
        (compute_series != 0 && compute_series != 2) ||
        PyArray_SIZE(values) % k || PyArray_SIZE(values)/k % t || PyArray_SIZE(values)/k/t != w) {
        PyErr_SetString(PyExc_ValueError, "Invalid MBAR inputs");
        return NULL;
    }
    npy_intp N = PyArray_SIZE(values);
    if (N > NPY_MAX_INTP / k || k > NPY_MAX_INTP / k / (npy_intp)sizeof(double)) return PyErr_NoMemory();
    npy_intp chunk_size = 20000;
    size_t nchunks = (size_t)((N + chunk_size - 1) / chunk_size);
    if (nchunks == 0) nchunks = 1;

    /* Fast path: compute_series == 2 returns ONLY exact sweep score_series */
    if (compute_series == 2) {
        npy_intp sdims[2] = { t, k };
        PyArrayObject *series_out = (PyArrayObject *)PyArray_EMPTY(2, sdims, NPY_DOUBLE, 0);
        if (!series_out) return NULL;
        size_t ntasks = (use_parallel && N * k >= 65536 && t >= 4)
                        ? (size_t)(t < 32 ? t : 32) : 1;
        mbar_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.values = (const double *)PyArray_DATA(values);
        ctx.beta = (const double *)PyArray_DATA(beta);
        ctx.f = (const double *)PyArray_DATA(f);
        ctx.score_series = (double *)PyArray_DATA(series_out);
        ctx.k = k;
        ctx.t = t;
        ctx.w = w;
        ctx.N = N;
        ctx.nchunks = ntasks;
        int errors[32] = {0};
        ctx.errors = errors;
        Py_BEGIN_ALLOW_THREADS
        parallel_for(ntasks, &ctx, mbar_series_worker);
        Py_END_ALLOW_THREADS
        for (size_t i = 0; i < ntasks; i++) {
            if (errors[i]) { Py_DECREF(series_out); return PyErr_NoMemory(); }
        }
        return (PyObject *)series_out;
    }

    npy_intp psum_dims[1] = { k };
    npy_intp cross_dims[2] = { k, k };
    PyArrayObject *psum_out = (PyArrayObject *)PyArray_ZEROS(1, psum_dims, NPY_DOUBLE, 0);
    PyArrayObject *cross_out = (PyArrayObject *)PyArray_ZEROS(2, cross_dims, NPY_DOUBLE, 0);
    if (!psum_out || !cross_out || nchunks > SIZE_MAX / (size_t)k / (size_t)k / sizeof(double)) {
        Py_XDECREF(psum_out); Py_XDECREF(cross_out);
        return PyErr_NoMemory();
    }
    double *psum_chunks = malloc(nchunks * (size_t)k * sizeof(double));
    double *cross_chunks = malloc(nchunks * (size_t)k * (size_t)k * sizeof(double));
    int *errors = calloc(nchunks, sizeof(int));
    if (!psum_chunks || !cross_chunks || !errors) {
        free(psum_chunks); free(cross_chunks); free(errors);
        Py_DECREF(psum_out); Py_DECREF(cross_out);
        return PyErr_NoMemory();
    }

    mbar_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.values = (const double *)PyArray_DATA(values);
    ctx.beta = (const double *)PyArray_DATA(beta);
    ctx.f = (const double *)PyArray_DATA(f);
    ctx.errors = errors;
    ctx.psum_chunks = psum_chunks;
    ctx.cross_chunks = cross_chunks;
    ctx.k = k;
    ctx.t = t;
    ctx.w = w;
    ctx.N = N;
    ctx.chunk_size = chunk_size;
    ctx.nchunks = nchunks;

    Py_BEGIN_ALLOW_THREADS
    if (use_parallel && nchunks >= 2 && N * k >= 65536) {
        parallel_for(nchunks, &ctx, mbar_chunk_worker);
    } else {
        for (size_t cid = 0; cid < nchunks; cid++) {
            mbar_chunk_worker(&ctx, cid);
        }
    }
    Py_END_ALLOW_THREADS
    for (size_t i = 0; i < nchunks; i++) {
        if (errors[i]) {
            free(errors); free(psum_chunks); free(cross_chunks);
            Py_DECREF(psum_out); Py_DECREF(cross_out);
            return PyErr_NoMemory();
        }
    }
    free(errors);

    double *psum = (double *)PyArray_DATA(psum_out);
    double *cross = (double *)PyArray_DATA(cross_out);

    for (size_t cid = 0; cid < nchunks; cid++) {
        const double *pc = psum_chunks + cid * (size_t)k;
        const double *cc = cross_chunks + cid * (size_t)(k * k);
        for (npy_intp j = 0; j < k; j++) {
            psum[j] += pc[j];
        }
        for (npy_intp a = 0; a < k; a++) {
            for (npy_intp b = 0; b < k; b++) {
                cross[a * k + b] += cc[a * k + b];
            }
        }
    }

    free(psum_chunks); free(cross_chunks);

    return Py_BuildValue("NN", psum_out, cross_out);
}

/* ------------------------------------------------------------------ */
/* 11. Parallel C BAR pairs solver (safeguarded Newton + Brent)        */
/* ------------------------------------------------------------------ */

static inline double c_expit(double x) {
    return 1.0 / (1.0 + exp(-x));
}

/* Quickselect for median of length n */
static double quickselect(double *arr, npy_intp n, npy_intp target) {
    npy_intp lo = 0, hi = n - 1;
    while (lo < hi) {
        npy_intp mid = lo + ((hi - lo) >> 1);
        /* Median-of-three pivot */
        if (arr[mid] < arr[lo]) { double tmp = arr[lo]; arr[lo] = arr[mid]; arr[mid] = tmp; }
        if (arr[hi] < arr[lo]) { double tmp = arr[lo]; arr[lo] = arr[hi]; arr[hi] = tmp; }
        if (arr[hi] < arr[mid]) { double tmp = arr[mid]; arr[mid] = arr[hi]; arr[hi] = tmp; }
        double pivot = arr[mid];
        npy_intp i = lo, j = hi;
        while (i <= j) {
            while (arr[i] < pivot) i++;
            while (arr[j] > pivot) j--;
            if (i <= j) {
                double tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
                i++; j--;
            }
        }
        if (target <= j) hi = j;
        else if (target >= i) lo = i;
        else return arr[target];
    }
    return arr[lo];
}

typedef struct {
    const double *L;
    const double *beta;
    npy_intp k;
    npy_intp t;
    npy_intp w;
    double tol;
    int maxiter;
    double *ratios;
    double *influences; /* (k-1, t) */
    double *overlaps;
    double *residuals;
    int *iterations;
    int *status; /* 0=ok, 1=nonconverged, 2=no_overlap, 3=out_of_memory */
} bar_ctx_t;

static double bar_eval_score(const double *a, const double *b, double *tmp_a, double *tmp_b,
                             npy_intp n, double x) {
    for (npy_intp i = 0; i < n; i++) {
        tmp_a[i] = c_expit(a[i] - x);
        tmp_b[i] = c_expit(x - b[i]);
    }
    return numpy_pairwise_sum(tmp_a, n) / (double)n - numpy_pairwise_sum(tmp_b, n) / (double)n;
}

static void bar_pair_worker(void *vctx, size_t pair_idx) {
    bar_ctx_t *ctx = (bar_ctx_t *)vctx;
    npy_intp p = (npy_intp)pair_idx;
    npy_intp t = ctx->t;
    npy_intp w = ctx->w;
    npy_intp n = t * w;
    double delta = ctx->beta[p + 1] - ctx->beta[p];
    const double *Lk = ctx->L + p * n;
    const double *Lk1 = ctx->L + (p + 1) * n;

    double *a = (double *)malloc((size_t)n * sizeof(double));
    double *b = (double *)malloc((size_t)n * sizeof(double));
    double *comb = (double *)malloc((size_t)(2 * n) * sizeof(double));
    if (!a || !b || !comb) {
        free(a); free(b); free(comb);
        ctx->status[p] = 3;
        return;
    }

    double min_v = INFINITY, max_v = -INFINITY;
    for (npy_intp i = 0; i < n; i++) {
        double av = delta * Lk[i];
        double bv = delta * Lk1[i];
        a[i] = av;
        b[i] = bv;
        comb[i] = av;
        comb[n + i] = bv;
        if (av < min_v) min_v = av;
        if (bv < min_v) min_v = bv;
        if (av > max_v) max_v = av;
        if (bv > max_v) max_v = bv;
    }
    /* Exact median of 2*n elements: average of elements n-1 and n */
    double hi_med = quickselect(comb, 2 * n, n);
    double lo_med = comb[0];
    for (npy_intp i = 1; i < n; i++) {
        if (comb[i] > lo_med) lo_med = comb[i];
    }
    double center = 0.5 * (lo_med + hi_med);

    for (npy_intp i = 0; i < n; i++) {
        a[i] -= center;
        b[i] -= center;
    }
    double xpre = (min_v - center) - 40.0;
    double xcur = (max_v - center) + 40.0;

    /* Reuse comb[0..n) and comb[n..2n) as tmp buffers for exact pairwise score */
    double *tmp_a = comb;
    double *tmp_b = comb + n;

    /* Exact SciPy brentq algorithm */
    double xtol = ctx->tol;
    double rtol = xtol > 4.0 * 2.2204460492503131e-16 ? xtol : 4.0 * 2.2204460492503131e-16;
    double fpre = bar_eval_score(a, b, tmp_a, tmp_b, n, xpre);
    double fcur = bar_eval_score(a, b, tmp_a, tmp_b, n, xcur);

    double xblk = 0.0, fblk = 0.0, spre = 0.0, scur = 0.0;
    int converged = 0;
    int iters = 0;
    double root = xcur;

    if (fpre == 0.0) {
        root = xpre;
        converged = 1;
    } else if (fcur == 0.0) {
        root = xcur;
        converged = 1;
    } else if (!((fpre < 0.0 && fcur > 0.0) || (fpre > 0.0 && fcur < 0.0))) {
        converged = 0;
    } else {
        for (int it = 0; it < ctx->maxiter; it++) {
            iters++;
            if (fpre != 0.0 && fcur != 0.0 && ((fpre < 0.0 && fcur > 0.0) || (fpre > 0.0 && fcur < 0.0))) {
                xblk = xpre;
                fblk = fpre;
                spre = scur = xcur - xpre;
            }
            if (fabs(fblk) < fabs(fcur)) {
                xpre = xcur;
                xcur = xblk;
                xblk = xpre;
                fpre = fcur;
                fcur = fblk;
                fblk = fpre;
            }
            double delta_tol = (xtol + rtol * fabs(xcur)) / 2.0;
            double sbis = (xblk - xcur) / 2.0;
            if (fcur == 0.0 || fabs(sbis) < delta_tol) {
                root = xcur;
                converged = 1;
                break;
            }
            if (fabs(spre) > delta_tol && fabs(fcur) < fabs(fpre)) {
                double stry;
                if (xpre == xblk) {
                    stry = -fcur * (xcur - xpre) / (fcur - fpre);
                } else {
                    double dpre = (fpre - fcur) / (xpre - xcur);
                    double dblk = (fblk - fcur) / (xblk - xcur);
                    stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre));
                }
                if (2.0 * fabs(stry) < fmin(fabs(spre), 3.0 * fabs(sbis) - delta_tol)) {
                    spre = scur;
                    scur = stry;
                } else {
                    spre = sbis;
                    scur = sbis;
                }
            } else {
                spre = sbis;
                scur = sbis;
            }
            xpre = xcur;
            fpre = fcur;
            if (fabs(scur) > delta_tol) {
                xcur += scur;
            } else {
                xcur += (sbis > 0.0 ? delta_tol : -delta_tol);
            }
            fcur = bar_eval_score(a, b, tmp_a, tmp_b, n, xcur);
        }
    }

    if (!converged) {
        free(a); free(b); free(comb);
        ctx->status[p] = 1;
        return;
    }

    /* Final single pass using exact pairwise sums matching SciPy/NumPy */
    double *inf_row = ctx->influences + p * t;
    double *dp_buf = a; /* reuse a/b after computing expits */
    double *dq_buf = b;
    for (npy_intp s = 0; s < t; s++) {
        npy_intp base = s * w;
        for (npy_intp j = 0; j < w; j++) {
            npy_intp idx = base + j;
            double da = a[idx] - root;
            double db = root - b[idx];
            double pv = c_expit(da);
            double qv = c_expit(db);
            tmp_a[idx] = pv;
            tmp_b[idx] = qv;
            dp_buf[idx] = pv * c_expit(-da);
            dq_buf[idx] = qv * c_expit(-db);
        }
        inf_row[s] = numpy_pairwise_sum(tmp_a + base, w) / (double)w
                   - numpy_pairwise_sum(tmp_b + base, w) / (double)w;
    }

    double deriv = numpy_pairwise_sum(dp_buf, n) / (double)n
                 + numpy_pairwise_sum(dq_buf, n) / (double)n;
    if (deriv <= 2.2250738585072014e-308) {
        free(a); free(b); free(comb);
        ctx->status[p] = 2;
        return;
    }
    for (npy_intp s = 0; s < t; s++) {
        inf_row[s] /= deriv;
    }

    double p_mean = numpy_pairwise_sum(tmp_a, n) / (double)n;
    double q_mean = numpy_pairwise_sum(tmp_b, n) / (double)n;
    ctx->ratios[p] = root + center;
    ctx->overlaps[p] = p_mean + q_mean;
    ctx->residuals[p] = fabs(p_mean - q_mean);
    ctx->iterations[p] = iters;
    ctx->status[p] = 0;

    free(a);
    free(b);
    free(comb);
}

static PyObject *py_bar_pairs(PyObject *self, PyObject *args) {
    PyObject *beta_obj, *L_obj;
    double tol;
    int maxiter, use_parallel;
    if (!PyArg_ParseTuple(args, "OOdii", &beta_obj, &L_obj, &tol, &maxiter, &use_parallel)) {
        return NULL;
    }
    PyArrayObject *beta = (PyArrayObject *)beta_obj;
    PyArrayObject *L = (PyArrayObject *)L_obj;
    if (!array_ok(beta, 1, NPY_DOUBLE, 0) || !array_ok(L, 3, NPY_DOUBLE, 0) ||
        PyArray_SIZE(beta) != PyArray_DIM(L, 0) || PyArray_SIZE(beta) < 2 ||
        !PyArray_SIZE(L) || tol <= 0. || maxiter < 1) {
        PyErr_SetString(PyExc_ValueError, "Invalid BAR inputs");
        return NULL;
    }
    npy_intp k = PyArray_DIM(L, 0);
    npy_intp t = PyArray_DIM(L, 1);
    npy_intp w = PyArray_DIM(L, 2);
    npy_intp m = k - 1;

    npy_intp m_dims[1] = { m };
    npy_intp inf_dims[2] = { m, t };
    PyArrayObject *ratios = (PyArrayObject *)PyArray_EMPTY(1, m_dims, NPY_DOUBLE, 0);
    PyArrayObject *inf_all = (PyArrayObject *)PyArray_EMPTY(2, inf_dims, NPY_DOUBLE, 0);
    PyArrayObject *overlaps = (PyArrayObject *)PyArray_EMPTY(1, m_dims, NPY_DOUBLE, 0);
    PyArrayObject *residuals = (PyArrayObject *)PyArray_EMPTY(1, m_dims, NPY_DOUBLE, 0);
    PyArrayObject *iters_arr = (PyArrayObject *)PyArray_EMPTY(1, m_dims, NPY_INT32, 0);
    int *status = (int *)calloc((size_t)m, sizeof(int));

    if (!ratios || !inf_all || !overlaps || !residuals || !iters_arr || !status) {
        free(status);
        Py_XDECREF(ratios); Py_XDECREF(inf_all); Py_XDECREF(overlaps);
        Py_XDECREF(residuals); Py_XDECREF(iters_arr);
        return PyErr_NoMemory();
    }

    bar_ctx_t ctx;
    ctx.L = (const double *)PyArray_DATA(L);
    ctx.beta = (const double *)PyArray_DATA(beta);
    ctx.k = k;
    ctx.t = t;
    ctx.w = w;
    ctx.tol = tol;
    ctx.maxiter = maxiter;
    ctx.ratios = (double *)PyArray_DATA(ratios);
    ctx.influences = (double *)PyArray_DATA(inf_all);
    ctx.overlaps = (double *)PyArray_DATA(overlaps);
    ctx.residuals = (double *)PyArray_DATA(residuals);
    ctx.iterations = (int *)PyArray_DATA(iters_arr);
    ctx.status = status;

    Py_BEGIN_ALLOW_THREADS
    if (use_parallel && m >= 2 && t * w >= 256) {
        parallel_for((size_t)m, &ctx, bar_pair_worker);
    } else {
        for (npy_intp p = 0; p < m; p++) {
            bar_pair_worker(&ctx, (size_t)p);
        }
    }
    Py_END_ALLOW_THREADS

    for (npy_intp p = 0; p < m; p++) {
        if (status[p] == 1 || status[p] == 3) {
            int oom = status[p] == 3;
            free(status);
            Py_DECREF(ratios); Py_DECREF(inf_all); Py_DECREF(overlaps);
            Py_DECREF(residuals); Py_DECREF(iters_arr);
            if (oom) return PyErr_NoMemory();
            PyErr_Format(PyExc_RuntimeError, "BAR failed to converge on adjacent interval %zd", (Py_ssize_t)p);
            return NULL;
        }
        if (status[p] == 2) {
            free(status);
            Py_DECREF(ratios); Py_DECREF(inf_all); Py_DECREF(overlaps);
            Py_DECREF(residuals); Py_DECREF(iters_arr);
            PyErr_Format(PyExc_ValueError,
                         "BAR has no observed overlap on interval %zd; the evidence ratio is unidentified",
                         (Py_ssize_t)p);
            return NULL;
        }
    }
    free(status);

    /* Sum influences across pairs into length-t vector */
    npy_intp t_dims[1] = { t };
    PyArrayObject *inf_sum = (PyArrayObject *)PyArray_ZEROS(1, t_dims, NPY_DOUBLE, 0);
    if (!inf_sum) {
        Py_DECREF(ratios); Py_DECREF(inf_all); Py_DECREF(overlaps);
        Py_DECREF(residuals); Py_DECREF(iters_arr);
        return NULL;
    }
    double *isum = (double *)PyArray_DATA(inf_sum);
    const double *iall = (const double *)PyArray_DATA(inf_all);
    for (npy_intp p = 0; p < m; p++) {
        const double *row = iall + p * t;
        for (npy_intp s = 0; s < t; s++) {
            isum[s] += row[s];
        }
    }
    Py_DECREF(inf_all);

    return Py_BuildValue("NNNNN", ratios, inf_sum, overlaps, residuals, iters_arr);
}

/* ------------------------------------------------------------------ */
/* Module registration                                                 */
/* ------------------------------------------------------------------ */

static PyMethodDef CKernelsMethods[] = {
    {"gather_valid", gather_valid, METH_VARARGS, "Compact the prior-supported proposal rows."},
    {"rate_adjustment", rate_adjustment, METH_VARARGS, "Compute SAR or SMD log-gap adjustments."},
    {"reweight", reweight, METH_VARARGS, "Update inverse temperatures and tempered log probabilities."},
    {"save_batch", save_batch, METH_VARARGS, "Append packed samples to in-memory histories."},
    {"split_indices", split_indices, METH_VARARGS, "Shuffle walker indices within each temperature."},
    {"stretch", stretch, METH_VARARGS, "Draw stretch proposals within each ensemble."},
    {"differential_evolution", differential_evolution, METH_VARARGS, "Fill DE proposals for selected ensembles."},
    {"de_snooker", de_snooker, METH_VARARGS, "Fill projected DE snooker proposals and log corrections."},
    {"accept_split", accept_split, METH_VARARGS, "Accept or reject red-blue proposals."},
    {"temperature_swaps", temperature_swaps, METH_VARARGS, "Swap adjacent ensembles."},
    {"mbar_eval", py_mbar_eval, METH_VARARGS,
     "Parallel C MBAR softmax, psum, symmetric cross, and optional sweep scores."},
    {"bar_pairs", py_bar_pairs, METH_VARARGS,
     "Parallel C adjacent BAR solver."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef ckernels_module = {
    PyModuleDef_HEAD_INIT,
    "_ckernels",
    "Native C11 kernels for reddemcee.",
    -1,
    CKernelsMethods,
    NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit__ckernels(void) {
    import_array();
    return PyModule_Create(&ckernels_module);
}
