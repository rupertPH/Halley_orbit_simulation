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


    // -- step error --
inline static double euler_step_error(State2d state_after_dt, State2d state_after_half_steps)
{
    double err_position_x = fabs(state_after_dt.x - state_after_half_steps.x);
    double err_position_y = fabs(state_after_dt.y - state_after_half_steps.y);
    double err_velocity_x = fabs(state_after_dt.vx - state_after_half_steps.vx);
    double err_velocity_y = fabs(state_after_dt.vy - state_after_half_steps.vy);
    
    double err_position = fmax(err_position_x, err_position_y);
    double err_velocity = fmax(err_velocity_x, err_velocity_y);


    return fmax(err_position, err_velocity);

}

    //-- adjusted dt --
inline static double euler_adjusted_dt(double dt, double tol, double err) 
{ 
    if (err < 1e-16) err = 1e-16;

    double factor = 0.9*sqrt(tol / err);
    if (factor > 2) factor = 2;
    if (factor < 0.1) factor = 0.1; 
    return dt*factor; 
}


    // --- euler step ---
State2d euler_step(State2d input_state, double delta_t, double factor)
{
    double r = sqrt(input_state.x * input_state.x + input_state.y * input_state.y);

    if (r < 1e-8) {
        fprintf(stderr, "[WARNING C] r too small, setting r = 1e-8\n");
        r = 1e-8;
    }

    double inv_r3 = 1.0 / ((r * r) * r);

    State2d output_state;

    output_state.x = input_state.x + input_state.vx * delta_t;
    output_state.y = input_state.y + input_state.vy * delta_t;

    output_state.vx = input_state.vx - factor * inv_r3 * input_state.x * delta_t;
    output_state.vy = input_state.vy - factor * inv_r3 * input_state.y * delta_t;

    return output_state;
}
// --- euler simulation --- 
void simulate_euler(double dt, double t_max, double tol, 
    Constants* constants, State2d* start_state, State2d* results, double* dt_out)
{
    if (!constants || !start_state || !results) {
        fprintf(stderr, "Null pointer passed to simulate_euler\n");
        return;
    }

    double factor = constants->grav_const * constants->sun_mass; // G*M
    double t = 0;
    int save_idx = 1;
    double last_print = 0;
    printf("[DEBUG C] simulate_euler: initial dt=%f, t_max=%f\n", dt, t_max);
    printf("[DEBUG C] initial state: x=%f, y=%f, vx=%f, vy=%f\n", start_state->x, start_state->y, start_state->vx, start_state->vy);

    State2d current_state = *start_state;
    results[0] = current_state;

    while (t < t_max)
    {
        State2d state_after_dt;
        State2d state_after_half_dt;
        State2d state_after_half_steps;

        state_after_dt = euler_step(current_state, dt, factor);

        state_after_half_dt = euler_step(current_state, dt*0.5, factor);
        state_after_half_steps = euler_step(state_after_half_dt, dt*0.5, factor);

        double err = euler_step_error(state_after_dt, state_after_half_steps);
        if (err < tol) {
            current_state = state_after_half_steps;
            t += dt;
            results[save_idx] = current_state;
            dt_out[save_idx] = dt;
            save_idx++;
        }

        dt = euler_adjusted_dt(dt, tol, err);

        if (dt < 1e-12) {
        fprintf(stderr, "dt too small\n");
        break;
        }

        if (dt > 1e6) {
        fprintf(stderr, "dt too big\n");
        break;
        }

        double progress = t / t_max;

        if (progress - last_print >= 0.01) { 
            printf("\r[DEBUG C] Progress: %3d%% | t = %.3e | dt = %.3e | err = %.3e", (int)(progress * 100), t, dt, err);
            fflush(stdout);
            last_print = progress;
        }

    }

}


//-------RK4--------
    // ---- step error
inline static double rk4_step_error(State2d state_after_dt, State2d state_after_half_steps)
{
    double err_position_x = fabs(state_after_dt.x - state_after_half_steps.x);
    double err_position_y = fabs(state_after_dt.y - state_after_half_steps.y);
    double err_velocity_x = fabs(state_after_dt.vx - state_after_half_steps.vx);
    double err_velocity_y = fabs(state_after_dt.vy - state_after_half_steps.vy);
    
    double err_position = fmax(err_position_x, err_position_y);
    double err_velocity = fmax(err_velocity_x, err_velocity_y);


    return fmax(err_position, err_velocity) / 15.0;
}
    //---- adjusted dt ----
inline static double rk4_adjusted_dt(double dt, double tol, double err)
{
    if (err < 1e-16) err = 1e-16;
    double factor = 0.9*pow(tol/err, 0.2);
    if (factor > 2) factor = 2;
    if (factor < 0.1) factor = 0.1; 
    return dt*factor;
}


    // RK4 acceleration helper function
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


    // --- RK 4 step ---
State2d rk4_step(State2d input_state, double delta_t, double factor)
{
    double current_x = input_state.x;
    double current_y = input_state.y;
    double current_vx = input_state.vx;
    double current_vy = input_state.vy;

    double half_dt = 0.5 * delta_t;

    // k1
    double k1_ax, k1_ay;
    double k1_vx = current_vx;
    double k1_vy = current_vy;
    rk_acceleration(current_x, current_y, factor, &k1_ax, &k1_ay);

    // k2
    double k2_ax, k2_ay;
    double k2_vx = current_vx + k1_ax * half_dt;
    double k2_vy = current_vy + k1_ay * half_dt;
    rk_acceleration(current_x + k1_vx * half_dt, current_y + k1_vy * half_dt, factor, &k2_ax, &k2_ay);

    // k3
    double k3_ax, k3_ay;
    double k3_vx = current_vx + k2_ax * half_dt;
    double k3_vy = current_vy + k2_ay * half_dt;
    rk_acceleration(current_x + k2_vx * half_dt, current_y + k2_vy * half_dt, factor, &k3_ax, &k3_ay);

    // k4
    double k4_ax, k4_ay;
    double k4_vx = current_vx + k3_ax * delta_t;
    double k4_vy = current_vy + k3_ay * delta_t;
    rk_acceleration(current_x + k3_vx * delta_t, current_y + k3_vy * delta_t, factor, &k4_ax, &k4_ay);

    State2d next_state;
    double dt_over_6 = delta_t / 6.0;

    next_state.x  = current_x  + dt_over_6 * (k1_vx + 2.0*k2_vx + 2.0*k3_vx + k4_vx);
    next_state.y  = current_y  + dt_over_6 * (k1_vy + 2.0*k2_vy + 2.0*k3_vy + k4_vy);
    next_state.vx = current_vx + dt_over_6 * (k1_ax + 2.0*k2_ax + 2.0*k3_ax + k4_ax);
    next_state.vy = current_vy + dt_over_6 * (k1_ay + 2.0*k2_ay + 2.0*k3_ay + k4_ay);

    return next_state;
}

//----- RK4 simulation -----

void simulate_RK4(double dt, double t_max, double tol, 
    Constants* constants, State2d* start_state, State2d* results, double* dt_out)
{
    if (!constants || !start_state || !results) {
        fprintf(stderr, "Null pointer passed to simulate_RK4\n");
        return;
    }

    double factor = constants->grav_const * constants->sun_mass; // G*M
    double t = 0;
    int save_idx = 1;
    double last_print = 0;
    printf("[DEBUG C] simulate_rk4: initial dt=%f, t_max=%f\n", dt, t_max);
    printf("[DEBUG C] initial state: x=%f, y=%f, vx=%f, vy=%f\n", start_state->x, start_state->y, start_state->vx, start_state->vy);

    State2d current_state = *start_state;
    results[0] = current_state;

    while (t < t_max) 
    {
        State2d state_after_dt;
        State2d state_after_half_dt;
        State2d state_after_half_steps;

        state_after_dt = rk4_step(current_state, dt, factor);

        state_after_half_dt = rk4_step(current_state, dt*0.5, factor);
        state_after_half_steps = rk4_step(state_after_half_dt, dt*0.5, factor);

        double err = rk4_step_error(state_after_dt, state_after_half_steps);
        if (err < tol) {
            current_state = state_after_half_steps;
            t += dt;
            results[save_idx] = current_state;
            dt_out[save_idx] = dt;
            save_idx++;
        }

        dt = rk4_adjusted_dt(dt, tol, err);

        if (dt < 1e-12) {
        fprintf(stderr, "dt too small\n");
        break;
        }

        if (dt > 1e6) {
        fprintf(stderr, "dt too big\n");
        break;
        }

        double progress = t / t_max;

        if (progress - last_print >= 0.01) { 
            printf("\r[DEBUG C] Progress: %3d%% | t = %.3e | dt = %.3e | err = %.3e", (int)(progress * 100), t, dt, err);
            fflush(stdout);
            last_print = progress;
        }
        
    }
}
