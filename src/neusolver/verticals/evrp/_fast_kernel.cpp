// NeuSolver v0.6.0 C++20 hot-path acceleration kernel for EVRPTW-NL local search.
// Exposes a clean C ABI callable from Python ctypes with zero-copy contiguous NumPy arrays.

#include <cmath>
#include <cstdint>
#include <algorithm>

extern "C" {

void build_distance_matrix(
    const double* x,
    const double* y,
    const double* elev,
    int32_t n,
    double road_factor,
    double* dist_out,
    double* grade_out
) {
    for (int32_t i = 0; i < n; ++i) {
        const double xi = x[i];
        const double yi = y[i];
        const double ei = elev[i];
        const int32_t row = i * n;
        for (int32_t j = 0; j < n; ++j) {
            if (i == j) {
                dist_out[row + j] = 0.0;
                grade_out[row + j] = 0.0;
            } else {
                const double dx = x[j] - xi;
                const double dy = y[j] - yi;
                const double d = std::hypot(dx, dy) * road_factor;
                dist_out[row + j] = d;
                const double horiz_m = std::max(d * 1000.0, 1.0);
                grade_out[row + j] = (elev[j] - ei) / horiz_m;
            }
        }
    }
}

// Fast intra-route 2-opt scanner with forward time-window feasibility checking.
int32_t find_best_2opt_dist(
    const double* dist,
    int32_t n_nodes,
    const int32_t* route,
    int32_t route_len,
    int32_t depot_idx,
    const double* ready,
    const double* due,
    const double* service,
    double speed_kmpm,
    double max_route_min,
    double eps,
    int32_t* best_i,
    int32_t* best_j,
    double* best_delta
) {
    if (route_len < 2) return 0;
    int32_t found = 0;
    double b_delta = -eps;
    int32_t bi = -1, bj = -1;

    for (int32_t i = 0; i < route_len - 1; ++i) {
        const int32_t prev_node = (i == 0) ? depot_idx : route[i - 1];
        const int32_t node_i = route[i];
        const double d_prev_i = dist[prev_node * n_nodes + node_i];

        for (int32_t j = i + 1; j < route_len; ++j) {
            const int32_t node_j = route[j];
            const int32_t next_node = (j == route_len - 1) ? depot_idx : route[j + 1];
            const double d_j_next = dist[node_j * n_nodes + next_node];
            const double delta = (dist[prev_node * n_nodes + node_j] + dist[node_i * n_nodes + next_node]) - (d_prev_i + d_j_next);

            if (delta < b_delta) {
                double t = 0.0;
                int32_t cur = depot_idx;
                bool ok = true;
                for (int32_t p = 0; p < route_len; ++p) {
                    const int32_t nxt = (p >= i && p <= j) ? route[j - (p - i)] : route[p];
                    t += dist[cur * n_nodes + nxt] / speed_kmpm;
                    if (t > due[nxt] + 1e-8) { ok = false; break; }
                    if (t < ready[nxt]) t = ready[nxt];
                    t += service[nxt];
                    cur = nxt;
                }
                if (ok) {
                    t += dist[cur * n_nodes + depot_idx] / speed_kmpm;
                    if (t <= max_route_min + 1e-8) {
                        b_delta = delta;
                        bi = i;
                        bj = j;
                        found = 1;
                    }
                }
            }
        }
    }
    if (found) { *best_i = bi; *best_j = bj; *best_delta = b_delta; }
    return found;
}

// Fast intra-route Or-opt (chain length 1..max_seg_len) scanner with forward TW check.
int32_t find_best_or_opt_dist(
    const double* dist,
    int32_t n_nodes,
    const int32_t* route,
    int32_t route_len,
    int32_t depot_idx,
    const double* ready,
    const double* due,
    const double* service,
    double speed_kmpm,
    double max_route_min,
    int32_t max_seg_len,
    double eps,
    int32_t* best_start,
    int32_t* best_len,
    int32_t* best_insert,
    double* best_delta
) {
    if (route_len < 2) return 0;
    const int32_t seg_cap = std::min(max_seg_len, route_len - 1);
    int32_t found = 0;
    double b_delta = -eps;
    int32_t bs = -1, bl = -1, bi = -1;
    // Scratch buffer on stack for moderate routes (up to 512 stops), avoiding heap alloc.
    int32_t buf[512];
    if (route_len > 512) return 0;

    for (int32_t len = 1; len <= seg_cap; ++len) {
        for (int32_t s = 0; s <= route_len - len; ++s) {
            const int32_t e = s + len - 1;
            const int32_t src_prev = (s == 0) ? depot_idx : route[s - 1];
            const int32_t seg_first = route[s];
            const int32_t seg_last = route[e];
            const int32_t src_next = (e == route_len - 1) ? depot_idx : route[e + 1];
            const double rem_delta =
                dist[src_prev * n_nodes + src_next]
                - dist[src_prev * n_nodes + seg_first]
                - dist[seg_last * n_nodes + src_next];

            for (int32_t dst = 0; dst <= route_len; ++dst) {
                if (dst >= s && dst <= s + len) continue;
                const int32_t dst_prev = (dst == 0) ? depot_idx : route[dst - 1];
                const int32_t dst_next = (dst == route_len) ? depot_idx : route[dst];
                const double ins_delta =
                    dist[dst_prev * n_nodes + seg_first]
                    + dist[seg_last * n_nodes + dst_next]
                    - dist[dst_prev * n_nodes + dst_next];
                const double delta = rem_delta + ins_delta;
                if (delta >= b_delta) continue;

                // Build candidate route into stack buffer and verify forward TW feasibility.
                int32_t w = 0;
                if (dst < s) {
                    for (int32_t p = 0; p < dst; ++p) buf[w++] = route[p];
                    for (int32_t p = s; p <= e; ++p) buf[w++] = route[p];
                    for (int32_t p = dst; p < s; ++p) buf[w++] = route[p];
                    for (int32_t p = e + 1; p < route_len; ++p) buf[w++] = route[p];
                } else {
                    for (int32_t p = 0; p < s; ++p) buf[w++] = route[p];
                    for (int32_t p = e + 1; p < dst; ++p) buf[w++] = route[p];
                    for (int32_t p = s; p <= e; ++p) buf[w++] = route[p];
                    for (int32_t p = dst; p < route_len; ++p) buf[w++] = route[p];
                }

                double t = 0.0;
                int32_t cur = depot_idx;
                bool ok = true;
                for (int32_t p = 0; p < route_len; ++p) {
                    const int32_t nxt = buf[p];
                    t += dist[cur * n_nodes + nxt] / speed_kmpm;
                    if (t > due[nxt] + 1e-8) { ok = false; break; }
                    if (t < ready[nxt]) t = ready[nxt];
                    t += service[nxt];
                    cur = nxt;
                }
                if (ok) {
                    t += dist[cur * n_nodes + depot_idx] / speed_kmpm;
                    if (t <= max_route_min + 1e-8) {
                        b_delta = delta;
                        bs = s;
                        bl = len;
                        bi = dst;
                        found = 1;
                    }
                }
            }
        }
    }
    if (found) {
        *best_start = bs;
        *best_len = bl;
        *best_insert = bi;
        *best_delta = b_delta;
    }
    return found;
}

double delta_2opt_dist_o1(
    const double* dist, int32_t n_nodes,
    int32_t prev_node, int32_t node_i, int32_t node_j, int32_t next_node
) {
    return (dist[prev_node * n_nodes + node_j] + dist[node_i * n_nodes + next_node])
         - (dist[prev_node * n_nodes + node_i] + dist[node_j * n_nodes + next_node]);
}

double delta_relocate_dist_o1(
    const double* dist, int32_t n_nodes,
    int32_t src_prev, int32_t node_u, int32_t src_next,
    int32_t dst_prev, int32_t dst_next
) {
    const double rem = dist[src_prev * n_nodes + src_next] - dist[src_prev * n_nodes + node_u] - dist[node_u * n_nodes + src_next];
    const double ins = dist[dst_prev * n_nodes + node_u] + dist[node_u * n_nodes + dst_next] - dist[dst_prev * n_nodes + dst_next];
    return rem + ins;
}

double delta_swap_dist_o1(
    const double* dist, int32_t n_nodes,
    int32_t pa, int32_t u, int32_t qa,
    int32_t pb, int32_t v, int32_t qb
) {
    const double old_d = dist[pa * n_nodes + u] + dist[u * n_nodes + qa] + dist[pb * n_nodes + v] + dist[v * n_nodes + qb];
    const double new_d = dist[pa * n_nodes + v] + dist[v * n_nodes + qa] + dist[pb * n_nodes + u] + dist[u * n_nodes + qb];
    return new_d - old_d;
}

double delta_2opt_star_dist_o1(
    const double* dist, int32_t n_nodes,
    int32_t a1, int32_t a2, int32_t b1, int32_t b2
) {
    return (dist[a1 * n_nodes + b2] + dist[b1 * n_nodes + a2])
         - (dist[a1 * n_nodes + a2] + dist[b1 * n_nodes + b2]);
}

} // extern "C"
