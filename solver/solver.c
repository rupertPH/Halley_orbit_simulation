#include <stdio.h>
#include <stdlib.h>
#include <math.h>


typedef struct{
    double x, y, vx, vy;
}State2d;

typedef struct{
    double grav_const, sun_mass;
}Constants;


//----- Euler ----

void simulate_euler(double dt, double t_max, int sample_rate,
    Constants* constants, State2d* start_state, State2d* results)
{
    if (!constants || !start_state || !results) {
        fprintf(stderr, "Null pointer passed to simulate_euler\n");
        return;
    }

    double factor = constants->grav_const * constants->sun_mass; // G*M

    long long steps = (long long)(t_max / dt);
    int save_idx = 0;
    printf("[DEBUG C] simulate_euler: dt=%f, steps=%lld, sample_rate=%d\n", dt, steps, sample_rate);
    printf("[DEBUG C] initial state: x=%f, y=%f, vx=%f, vy=%f\n", start_state->x, start_state->y, start_state->vx, start_state->vy);

    State2d current_state = *start_state;

    results[0] = current_state;

    for (int step = 0; step < steps; step++) {


        if (step % sample_rate == 0) {
            results[save_idx++] = current_state;
        }

        double r = sqrt(current_state.x * current_state.x + current_state.y * current_state.y);

        if (r < 1e-8) {
            fprintf(stderr, "[DEBUG C] r too small\n");
            return;
        }

        double inv_r3 = 1.0 / ((r * r) * r);

        State2d next_state;

        next_state.x = current_state.x + current_state.vx * dt;
        next_state.y = current_state.y + current_state.vy * dt;

        next_state.vx = current_state.vx - factor * inv_r3 * current_state.x * dt;
        next_state.vy = current_state.vy - factor * inv_r3 * current_state.y * dt;

        current_state = next_state;

        if (step % (steps / 100) == 0) {
            printf("\r[DEBUG C] Progress: %d%%", (int)((long long)step * 100 / steps));
            fflush(stdout); 
        }
    }
}


//---- RK4 ----

inline static void rk_acceleration(double x, double y, double factor,
    double* ax, double* ay)
{
    double r = sqrt(x * x + y * y);
    if (r < 1e-8) {
        fprintf(stderr, "[DEBUG C] r too small in rk_acceleration\n");
        *ax = 0;
        *ay = 0;
        return;
    }
    double inv_r3 = 1.0 / ((r * r) * r);
    *ax = -factor * x * inv_r3;
    *ay = -factor * y * inv_r3;
}

void simulate_RK4(double dt, double t_max, int sample_rate,
    Constants* constants, State2d* start_state, State2d* results)
{
    if (!constants || !start_state || !results) {
        fprintf(stderr, "Null pointer passed to simulate_RK4\n");
        return;
    }

    double factor = constants->grav_const * constants->sun_mass; // G*M

    long long steps = (long long)(t_max / dt);
    int save_idx = 0;
    printf("[DEBUG C] simulate_RK4: dt=%f, steps=%lld\n", dt, steps);
     printf("[DEBUG C] initial state: x=%f, y=%f, vx=%f, vy=%f\n", start_state->x, start_state->y, start_state->vx, start_state->vy);

    State2d current_state = *start_state;

    results[0] = current_state;

    // RK4 coefficients h1 = dt, h2 = dt/2, h3 = dt/2, h4 = dt
    double half_dt = dt * 0.5;

    for(int step = 0; step < steps; step++) {

        if(step % sample_rate == 0) {
            results[save_idx++] = current_state;
        }

        double current_x = current_state.x;
        double current_y = current_state.y;
        double current_vx = current_state.vx;
        double current_vy = current_state.vy;

        //k1
        double k1_ax, k1_ay;
        double k1_vx = current_vx;
        double k1_vy = current_vy;
        rk_acceleration(current_x, current_y, factor, &k1_ax, &k1_ay);


        //k2
        double k2_ax, k2_ay;
        double k2_vx = current_vx + k1_ax * half_dt;
        double k2_vy = current_vy + k1_ay * half_dt;
        rk_acceleration(current_x + k1_vx * half_dt, current_y + k1_vy * half_dt, factor, &k2_ax, &k2_ay);

        //k3
        double k3_ax, k3_ay;
        double k3_vx = current_vx + k2_ax * half_dt;
        double k3_vy = current_vy + k2_ay * half_dt;
        rk_acceleration(current_x + k2_vx * half_dt, current_y + k2_vy * half_dt, factor, &k3_ax, &k3_ay);

        //k4
        double k4_ax, k4_ay;
        double k4_vx = current_vx + k3_ax * dt;
        double k4_vy = current_vy + k3_ay * dt;
        rk_acceleration(current_x + k3_vx * dt, current_y + k3_vy * dt, factor, &k4_ax, &k4_ay);

        State2d next_state;
        double dt_over_6 = dt / 6.0;
        next_state.x = current_x + dt_over_6 * (k1_vx + 2.0 * k2_vx + 2.0 * k3_vx + k4_vx);
        next_state.y = current_y + dt_over_6 * (k1_vy + 2.0 * k2_vy + 2.0 * k3_vy + k4_vy);
        next_state.vx = current_vx + dt_over_6 * (k1_ax + 2.0 * k2_ax + 2.0 * k3_ax + k4_ax);
        next_state.vy = current_vy + dt_over_6 * (k1_ay + 2.0 * k2_ay + 2.0 * k3_ay + k4_ay);

        current_state = next_state;

        if (step % (steps / 100) == 0) {
            printf("\r[DEBUG C] Progress: %d%%", (int)((long long)step * 100 / steps));
            fflush(stdout); 
        }

    }
}



