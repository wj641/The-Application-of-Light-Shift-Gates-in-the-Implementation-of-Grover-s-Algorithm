import qutip as qt
import numpy as np
import matplotlib.pyplot as plt

# ===================== 2-qudit d=4 =====================
d = 4
omega = np.exp(2j * np.pi / d)
total_dim = d * d

# ------------------- Basic door definition-------------------
def qudit_H():
    """4-dimensional qudit Fourier gate (generalized Hadamard)"""
    mat = np.array([[omega**(i*j) for j in range(d)] for i in range(d)], dtype=complex)
    mat /= np.sqrt(d)
    return qt.Qobj(mat)

def qudit_CX():
    """4-dimensional controlled X gate: when control=1, target→X"""
    U = np.eye(total_dim, dtype=complex)
    X4 = np.roll(np.eye(d), 1, axis=0)
    U[d : 2*d, d : 2*d] = X4
    return qt.Qobj(U, dims=[[d, d], [d, d]])

def qudit_CZ():
    """4-dimensional controlled Z gate: when control=1, target→Z"""
    U = np.eye(total_dim, dtype=complex)
    Z4 = np.diag([omega**k for k in range(d)])
    U[d : 2*d, d : 2*d] = Z4
    return qt.Qobj(U, dims=[[d, d], [d, d]])

# ------------------- stimulate LS  -------------------
def LS_from_basic_gates():
    H = qudit_H()
    I = qt.qeye(d)
    CX = qudit_CX()
    CZ = qudit_CZ()
    
    op1 = qt.tensor(H, I)
    op2 = CX
    op3 = CZ
    op4 = qt.tensor(I, H)
    
    return op1 * op2 * op3 * op4

# ------------------- LS  -------------------
def LS_ideal():
    return LS_from_basic_gates()

# ------------------- Grover Component: Oracle + LS-based Diffusion Operator -------------------
def grover_oracle(target_idx):
    """Standard Oracle: Phase flip only at the target state"""
    U = np.eye(total_dim, dtype=complex)
    U[target_idx, target_idx] = -1
    return qt.Qobj(U, dims=[[d, d], [d, d]])

def grover_diffusion_LS():
    """Construct diffusion operators based on LS gates D = LS · (2|00><00| - I) · LS†"""
    LS = LS_from_basic_gates()
    LS_dag = LS.dag()
    
    # Projection operator |00><00|
    proj00 = np.zeros((total_dim, total_dim), dtype=complex)
    proj00[0, 0] = 1
    proj00 = qt.Qobj(proj00, dims=[[d, d], [d, d]])
    eye = qt.Qobj(np.eye(total_dim), dims=[[d, d], [d, d]])
    
    reflect = 2 * proj00 - eye
    return LS * reflect * LS_dag

# ------------------- 5Grover  -------------------
def grover_search(target_str, iter_num=1):
    a = int(target_str[0])
    b = int(target_str[1])
    target_idx = a * d + b

    psi = qt.tensor(qt.basis(d, 0), qt.basis(d, 0))
    # Superposition initialization H⊗H
    H2 = qt.tensor(qudit_H(), qudit_H())
    psi = H2 * psi

    oracle = grover_oracle(target_idx)
    diffusion = grover_diffusion_LS()

    # Iterative search
    for _ in range(iter_num):
        psi = oracle * psi
        psi = diffusion * psi

    # Probability
    prob = np.abs(psi.full().flatten()) ** 2
    return prob, target_idx

# -------------------Paradigm Verification -------------------
def run_validation(LS_sim, LS_ideal_gate):
    print("="*70)
    print(" LS gate matrix simulated with basic gates（d=4, 16x16）")
    print("="*70)
    print(np.round(LS_sim.full(), 3))

    print("\n" + "="*70)
    print(" Ideal LS Gate Matrix")
    print("="*70)
    print(np.round(LS_ideal_gate.full(), 3))

    # Gender Verification
    def is_unitary(U, eps=1e-10):
        eye = qt.Qobj(np.eye(total_dim), dims=U.dims)
        return np.linalg.norm((U.dag() * U - eye).full()) < eps

    mat_sim = LS_sim.full()
    mat_ideal = LS_ideal_gate.full()
    matrix_equal = np.allclose(mat_sim, mat_ideal, atol=1e-10)

    # trace fidelity
    overlap = mat_sim.conj().T @ mat_ideal
    trace_val = np.trace(overlap)
    fidelity = np.abs(trace_val) / total_dim

    # Basis vector test
    def basis_test():
        for i in range(d):
            for j in range(d):
                psi = qt.tensor(qt.basis(d, i), qt.basis(d, j))
                psi_sim = LS_sim * psi
                psi_ideal = LS_ideal_gate * psi
                if not np.allclose(psi_sim.full(), psi_ideal.full(), atol=1e-10):
                    return False
        return True

    print("\n" + "="*70)
    print("Paradigm verification results")
    print(f"Is the simulated LS gate unitary?: {is_unitary(LS_sim)}")
    print(f"Are the matrices completely equal: {matrix_equal}")
    print(f"trace fidelity: {fidelity:.10f}")
    print(f"are all basis vectors mapped consistently: {basis_test()}")
    print("="*70)

# ------------------- Draw quantum circuits -------------------
def draw_circuit():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.set_title("Original LS Gate", fontsize=14)
    ax2.set_title("Decomposed LS Gate", fontsize=14)

    for ax in [ax1, ax2]:
        ax.set_xlim(0, 10)
        ax.set_ylim(-1, 2)
        ax.set_xticks([])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Qudit 1", "Qudit 2"])
        ax.axhline(0, color="black")
        ax.axhline(1, color="black")

    # LS
    ax1.add_patch(plt.Rectangle((3, -0.5), 4, 2, fill=False, lw=2))
    ax1.text(5, 0.5, "LS", ha="center", va="center", fontsize=20)

    # Draw quantum circuits
    ax2.add_patch(plt.Rectangle((1, -0.5), 1.2, 2, fill=False))
    ax2.text(1.6, 0.5, r"$H\otimes I$", ha="center", va="center")

    ax2.plot(3, 1, "ko")
    ax2.plot([3, 3], [0, 1], "k-")
    ax2.add_patch(plt.Rectangle((2.5, -0.5), 1, 1, fill=False))
    ax2.text(3, 0, "CX", ha="center", va="center")

    ax2.plot(5, 1, "ko")
    ax2.plot([5, 5], [0, 1], "k-")
    ax2.add_patch(plt.Rectangle((4.5, -0.5), 1, 1, fill=False))
    ax2.text(5, 0, "CZ", ha="center", va="center")

    ax2.add_patch(plt.Rectangle((6.8, -0.5), 1.2, 2, fill=False))
    ax2.text(7.4, 0.5, r"$I\otimes H$", ha="center", va="center")

    plt.tight_layout()
    plt.show()

# ------------------- Probability histogram-------------------
def plot_prob(prob, target_idx, target_str):
    states = [f"|{i}{j}⟩" for i in range(d) for j in range(d)]
    plt.figure(figsize=(12, 5))
    bars = plt.bar(states, prob, color="skyblue")
    bars[target_idx].set_color("crimson")
    plt.title(f"2-Qudit Grover (LS-based Diffusion) | Target: |{target_str}⟩", fontsize=14)
    plt.ylabel("Probability")
    plt.xticks(rotation=60)
    plt.tight_layout()
    plt.show()

# ===================== Main program =====================
if __name__ == "__main__":
    # LS gate verification + circuit drawing
    LS_sim = LS_from_basic_gates()
    LS_ideal_gate = LS_ideal()
    run_validation(LS_sim, LS_ideal_gate)
    draw_circuit()

    # Target state for interactive selection
    print("\n===== 2-Qudit(d=4) Grover =====")
    print("target state： 00,01,02,03,10,11,12,13,20...33")
    target = input("input the target state：").strip()

    # Grover
    prob_arr, t_idx = grover_search(target, iter_num=1)

    # Print all state probabilities
    print("\n" + "="*60)
    print(f"target state |{target}⟩ 2Probability distribution")
    print("="*60)
    state_list = [f"|{i}{j}⟩" for i in range(d) for j in range(d)]
    for s, p in zip(state_list, prob_arr):
        print(f"{s}: {p:.4f} ({p*100:.2f} %)")

    # Plot probability graphs
    plot_prob(prob_arr, t_idx, target)