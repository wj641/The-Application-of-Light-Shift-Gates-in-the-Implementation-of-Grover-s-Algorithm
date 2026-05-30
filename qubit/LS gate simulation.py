from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, Operator
import numpy as np
import matplotlib.pyplot as plt
import os

#  LS
qc_ls = QuantumCircuit(2)
qc_ls.h(range(2))  # ( |00⟩+|01⟩+|10⟩+|11⟩ )/2
ls_unitary = Operator([
    [1, 0, 0, 0],    # |00⟩ → +|00⟩
    [0, -1, 0, 0],   # |01⟩ → -|01⟩
    [0, 0, -1, 0],   # |10⟩ → -|10⟩
    [0, 0, 0, 1]     # |11⟩ → +|11⟩
])
qc_ls.unitary(ls_unitary, range(2))
state_ls = Statevector.from_instruction(qc_ls)

# replacement
qc_alt = QuantumCircuit(2)
qc_alt.h(range(2))  # same as LS

# The X gate differentiates states, and the Z gate flips the phase.
qc_alt.x(1)               # Q1，|01⟩→|00⟩，|11⟩→|10⟩
qc_alt.cx(0, 1)           # Apply a π phase (×-1) to the state where Q1=1 (original abnormal state)
qc_alt.z(1)               # Apply a π phase (×-1) to the state where Q1=1 (original abnormal state)
qc_alt.cx(0, 1)           # Disentanglement

state_alt = Statevector.from_instruction(qc_alt)

# Verification
print("LS gate output state：")
print(f"|00⟩: {state_ls[0]}, |01⟩: {state_ls[1]}, |10⟩: {state_ls[2]}, |11⟩: {state_ls[3]}")
print("Alternative gate output state：")
print(f"|00⟩: {state_alt[0]}, |01⟩: {state_alt[1]}, |10⟩: {state_alt[2]}, |11⟩: {state_alt[3]}")
print("Numerical equivalence (ignoring floating-point errors）：", np.allclose(state_ls, state_alt, atol=1e-9))
print("Physical equivalence:", state_ls.equiv(state_alt))


# save
def draw_and_save_circuit(qc, circuit_name, save_path):
    

    qc_draw = qc.copy()
    qc_draw.add_register(QuantumCircuit(2, 2).clbits)  # qc_draw.add_register(QuantumCircuit(2, 2).clbits)  # Add 2 classical bits for measurement plotting
    qc_draw.measure(range(2), range(2))  
    
    qc_draw.draw(
        output='mpl',
        filename=save_path,
        plot_barriers=True,
        style='iqx', 
        scale=1.2     
    )
    plt.close()  


desktop_path = os.path.join(os.path.expanduser("~"), "Desktop")

# LS save
ls_save_path = os.path.join(desktop_path, "LS.png")
draw_and_save_circuit(qc_ls, "LS", ls_save_path)

# Save the decomposed alternative gate circuit diagram
alt_save_path = os.path.join(desktop_path, "Decomposed alternative gate circuit diagram.png")
draw_and_save_circuit(qc_alt, "Decomposed alternative gate circuit diagram", alt_save_path)

print(f"- LS：{ls_save_path}")
print(f"- Decomposed alternative gate circuit diagram：{alt_save_path}")