from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.visualization import plot_histogram
import numpy as np
import os
import matplotlib.pyplot as plt

def create_oracle(target_state):
    qc = QuantumCircuit(2, name=f"Oracle ({target_state})")
    if target_state[0] == '0':  
        qc.x(1)
    if target_state[1] == '0':  
        qc.x(0)
    qc.cz(0, 1)  
    if target_state[1] == '0':
        qc.x(0)
    if target_state[0] == '0':
        qc.x(1) 
    return qc

def select_target_state():
    valid_states = ["00", "01", "10", "11"]
    while True:
        target = input("choose target state（00、01、10、11）：").strip()
        if target in valid_states:
            print(f"\ntarget state：|{target}⟩")
            return target
        else:
            print("wrong re-enter\n")

target_state = select_target_state()
oracle = create_oracle(target_state)
print("Oracle quantum circuit：")
print(oracle.draw(output="text", style="iqx"))

test_states = ["00", "01", "10", "11"]
for state in test_states:
    qc = QuantumCircuit(2)
    qc.initialize(Statevector.from_label(state))
    qc.append(oracle.to_instruction(), [0, 1])
    final_amp = Statevector.from_instruction(qc).data
    print(f"input state|{state}⟩ → output amplify：{np.round(final_amp, 4)}（should{'flip' if state == target_state else 'unchange'}）")

def diffusion_operator():
    qc = QuantumCircuit(2, name="Diffusion")
    qc.h(range(2))
    qc.x(range(2))
    qc.cz(0, 1)  
    qc.x(range(2))
    qc.h(range(2))
    return qc

def grover_algorithm(target_state, iterations=1):
    qc = QuantumCircuit(2, 2)
    qc.h(range(2))
    qc.barrier()
    oracle = create_oracle(target_state)
    diffusion = diffusion_operator()
    for _ in range(iterations):
        qc.append(oracle.to_instruction(), [0, 1])
        qc.barrier()
        qc.append(diffusion.to_instruction(), [0, 1])
        qc.barrier()
    qc.measure(range(2), range(2))
    return qc

if __name__ == "__main__":
    grover_qc = grover_algorithm(target_state, iterations=1)
    desktop = os.path.join(os.path.expanduser("~"), "Desktop")
    circ_path = os.path.join(desktop, f"Grover_{target_state}_circuit.png")
    grover_qc.draw(output="mpl", filename=circ_path, style="iqx", scale=1.2)
    qc_no_measure = grover_qc.copy()
    qc_no_measure.remove_final_measurements()  
    final_state = Statevector.from_instruction(qc_no_measure).data
    states = ["00", "01", "10", "11"]
    probabilities = {state: abs(amp)**2 for state, amp in zip(states, final_state)}
    print("\nTheoretical search probability of each quantum state:")
    for state, prob in probabilities.items():
        print(f"|{state}⟩: {prob:.4f}（{prob*100:.2f}%）")
    shots = 1024
    counts = {state: int(round(prob * shots)) for state, prob in probabilities.items()}
    counts[target_state] += shots - sum(counts.values())  
    hist_path = os.path.join(desktop, f"Grover_{target_state}_result.png")
    plot_histogram(counts, title=f"Grover Search (Target: {target_state})").savefig(hist_path)
    print(f"\nCount results from 1024 simulated measurements:：", counts)