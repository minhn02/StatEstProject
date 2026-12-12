import numpy as np
import sympy as sp

px, py, xdot, ydot = sp.symbols("p_x p_y xdot ydot", real=True)
w = sp.symbols("omega", real=True, nonzero=True)
t, tau, dt = sp.symbols("t tau Delta_t", positive=True)
vx, vy, vw = sp.symbols("v_x v_y v_omega", real=True)

X = sp.Matrix([px, py, xdot, ydot, w])
V = sp.Matrix([vx, vy, vw])

fc = sp.Matrix([xdot, ydot, -w * ydot + vx, w * xdot + vy, vw])
A = fc.jacobian(X).subs({vx: 0, vy: 0, vw: 0})  # df/dx
D = fc.jacobian(V)                              # df/dv

s, c = sp.sin(w * t), sp.cos(w * t)
f = sp.Matrix([
    px + (s * xdot - (1 - c) * ydot) / w,
    py + ((1 - c) * xdot + s * ydot) / w,
    c * xdot - s * ydot,
    s * xdot + c * ydot,
    w,
])

# STM
Phi_t = f.jacobian(X)  # Phi(t, 0)
F_sym = sp.simplify(Phi_t.subs(t, dt))

# PNTM
x_tau = dict(zip(X, f.subs(t, tau)))
Phi_dt_tau = Phi_t.subs(t, dt - tau).subs(x_tau, simultaneous=True)
Gamma_exact = sp.simplify((Phi_dt_tau @ D).applyfunc(lambda e: sp.integrate(e, (tau, 0, dt))))
G_t = Gamma_exact.subs(dt, t)


# results
sp.init_printing(use_unicode=True, wrap_line=False)
print("\nSTM:")
sp.pprint(F_sym)
print("\nPNTM:")
sp.pprint(Gamma_exact)