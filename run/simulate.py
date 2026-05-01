print("Importing python modules...")
import os
from ctypes import *
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.ticker as ticker
import numpy as np
print("[OK]")


# ----Parameters----
dt = 1e-6 # [years]
t_max = 228 # [years]
initial_x = 0 # x [au]
initial_y = 0.586 # y [au]
initial_vx_SI = 54600 # Vx [m/s]
initial_vy_SI = 0 # Vy [m/s]
sun_mass = 1.989e30 # [kg]
grav_const_SI = 6.67430e-11 # [m^3 kg^-1 s^-2]
astronomical_unit = 149597870700 # [m]

# Convert initial velocity to AU/year
initial_vx = initial_vx_SI * (365.25 * 24 * 3600) / astronomical_unit
initial_vy = initial_vy_SI * (365.25 * 24 * 3600) / astronomical_unit
grav_const = grav_const_SI * (365.25 * 24 * 3600)**2 / astronomical_unit**3
# ------
print("Loading C library...")
PATH_to_solver = os.path.join(os.path.dirname(__file__),"..","solver/solver_lib.so")
LIB_solver = cdll.LoadLibrary(PATH_to_solver)
print("[OK]")

# ----Prototyping C functions ---

class State2d(Structure):
    _fields_ = [
        ("x", c_double),
        ("y", c_double),
        ("vx", c_double),
        ("vy", c_double)
    ]


class Constants(Structure):
    _fields_ = [
        ("grav_const", c_double),
        ("sun_mass", c_double),
    ]

simulate_euler = LIB_solver.simulate_euler
simulate_euler.argtypes = [c_double, c_double, c_int,
                           POINTER(Constants), POINTER(State2d), POINTER(State2d)]
simulate_euler.restype = None

simulate_RK4 = LIB_solver.simulate_RK4
simulate_RK4.argtypes = [c_double, c_double, c_int,
                         POINTER(Constants), POINTER(State2d), POINTER(State2d)]
simulate_RK4.restype = None

# ------

#---- Simulate ----
print("Simulating...\n")
print(f"Parameters: dt={dt} years, t_max={t_max} years\n")
print(f"initial_x={initial_x} au, initial_y={initial_y} au\n")
print(f"initial_vx={initial_vx:.4f} au/year, initial_vy={initial_vy:.4f} au/year\n")

steps = int(t_max / dt)
sample_rate = 100
saved_steps = (steps // sample_rate)
results = (State2d * saved_steps)()

consts = Constants(grav_const, sun_mass)
initial_state = State2d(c_double(initial_x), c_double(initial_y), c_double(initial_vx), c_double(initial_vy))

# print("[DEBUG py]" f"simulate_euler: dt={dt}, steps={steps}, sample_rate={sample_rate}, saved_steps={saved_steps}")
# simulate_euler(
#     c_double(dt),
#     c_double(t_max),
#     c_int(sample_rate),
#     byref(consts),
#     byref(initial_state),
#     results)

print("[DEBUG py]" f"simulate_RK4: dt={dt}, steps={steps}, sample_rate={sample_rate}, saved_steps={saved_steps}")
simulate_RK4(
    c_double(dt),
    c_double(t_max),
    c_int(sample_rate),
    byref(consts),
    byref(initial_state),
    results)


# Przekształcenie bufora na tablicę NumPy
# dtype=np.float64 odpowiada c_double (8 bajtów)
# reshape(-1, 4) grupuje dane w 4 kolumny: x, y, vx, vy
data = np.frombuffer(results, dtype=np.float64).reshape(-1, 4)
data = data[~(data == 0).all(axis=1)] # "0" removed

x_vals = data[:, 0]
y_vals = data[:, 1]
vx_vals = data[:, 2]
vy_vals = data[:, 3]

x_vals_SI = x_vals * astronomical_unit * 1e-3 # km
y_vals_SI = y_vals * astronomical_unit * 1e-3 # km
vx_vals_SI = vx_vals * (astronomical_unit * 1e-3) / (365.25 * 24 * 3600) #km/s
vy_vals_SI = vy_vals * (astronomical_unit * 1e-3) / (365.25 * 24 * 3600)
v_vals_SI = np.sqrt(vx_vals_SI**2 + vy_vals_SI**2)

r = np.sqrt(x_vals**2 + y_vals**2)
vsq = vx_vals**2 + vy_vals**2
potential_energy_V = -grav_const * sun_mass / r # per unit mass 
kinetic_energy_T = 0.5 * vsq # per unit mass 
total_energy_E = kinetic_energy_T + potential_energy_V

energy_drift = (total_energy_E - total_energy_E[0]) / abs(total_energy_E[0])

final_energy_drift = (total_energy_E[-1] - total_energy_E[0]) / abs(total_energy_E[0])
print(f"---->   Relative energy drift: {final_energy_drift:.2e} after {t_max} years (steps: {steps})\n")

print("[OK]")
#----

# ----Ploting----
print("Plotting results...\n")



t_vals = np.linspace(0, t_max, len(x_vals))


with PdfPages('plots/halley_rk4.pdf') as pdf:
    # y(x)
    print("Plotting trajectory y(x)...")
    plt.figure(figsize=(8, 8))
    plt.plot(x_vals, y_vals, label='Trajectory', color='blue')
    plt.axhline(0, color='black', lw=0.5)
    plt.axvline(0, color='black', lw=0.5)
    plt.xlabel('x [au]')
    plt.ylabel('y [au]')
    plt.title('Trajectory y(x) [au]')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(loc="upper right")
    plt.axis('equal')
    pdf.savefig()
    plt.close()

    #---

    plt.figure(figsize=(8, 8))
    plt.plot(x_vals_SI, y_vals_SI, label='Trajectory', color='lightblue')
    plt.axhline(0, color='black', lw=0.5)
    plt.axvline(0, color='black', lw=0.5)
    plt.xlabel('x [km]')
    plt.ylabel('y [km]')
    plt.title('Trajectory y(x) [km]')
    plt.grid(True, linestyle='--', alpha=0.7, which='minor')
    ax = plt.gca()
    ax.xaxis.set_major_locator(ticker.MaxNLocator(10))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(10))
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    plt.legend(loc="upper right")
    plt.axis('equal')
    pdf.savefig()
    plt.close()

    print("[OK]")

    # x(t) & y(t)
    print("Plotting x(t) and y(t)...")
    plt.figure(figsize=(10, 6))
    plt.subplot(2, 1, 1)
    plt.plot(t_vals, x_vals, color='r', label='x(t)')
    plt.ylabel('x [au]')
    plt.title('Position vs Time [au]')
    plt.grid(True)
    plt.legend(loc="lower center")

    plt.subplot(2, 1, 2)
    plt.plot(t_vals, y_vals, color='b', label='y(t)')
    plt.xlabel('time [years]')
    plt.ylabel('y [au]')
    plt.grid(True)
    plt.legend(loc="lower center")

    plt.tight_layout()
    pdf.savefig()
    plt.close()
    #---
    plt.figure(figsize=(10, 6))
    plt.subplot(2, 1, 1)
    plt.plot(t_vals, x_vals_SI, color='r', label='x(t)')
    plt.ylabel('x [km]')
    plt.title('Position vs Time [km vs years]')
    plt.grid(True)
    plt.legend(loc="lower center")

    plt.subplot(2, 1, 2)
    plt.plot(t_vals, y_vals_SI, color='b', label='y(t)')
    plt.xlabel('time [years]')
    plt.ylabel('y [km]')
    plt.grid(True)
    plt.legend(loc="lower center")

    plt.tight_layout()
    pdf.savefig()
    plt.close()


    print("[OK]")

    # v(t)
    print("Plotting v(t)...")
    plt.figure(figsize=(10, 4))
    plt.plot(t_vals, vx_vals_SI, color='dimgray', label='vx(t)')
    plt.plot(t_vals, vy_vals_SI, color='lightgray', label='vy(t)')
    plt.plot(t_vals, v_vals_SI, color='red', label='v(t)')
    plt.xlabel('time [years]')
    plt.ylabel('velocity [km/s]')
    plt.title('Velocity vs Time [km/s vs years]')
    plt.grid(True)
    plt.legend(loc="upper right")

    plt.tight_layout()
    pdf.savefig()
    plt.close()
    print("[OK]")

    # Relative energy drift
    print("Plotting relative energy drift...")
    plt.figure(figsize=(10, 4))
    plt.plot(t_vals, energy_drift, color='purple', label='Relative Energy Drift')
    plt.xlabel('time [years]')
    plt.ylabel('Relative Energy Drift')
    plt.title('Relative Energy Drift over Time')
    plt.grid(True)
    plt.legend(loc="upper right")
    plt.tight_layout()
    pdf.savefig()
    plt.close()
    print("[OK]")

print("[DONE]")
