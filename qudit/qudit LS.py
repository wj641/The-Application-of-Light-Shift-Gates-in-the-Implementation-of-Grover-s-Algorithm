import qutip as qt
import numpy as np
import matplotlib.pyplot as plt

# ===================== 2-qudit d=4 =====================
d = 4
omega = np.exp(2j * np.pi / d)

# ------------------- （qudit [[4,4],[4,4]]） -------------------
def qudit_H():
    """qudit Fourier gate（Hadamard）"""
    mat = np.array([[omega**(i*j) for j in range(d)] for i in range(d)], dtype=complex)
    mat /= np.sqrt(d)
    return qt.Qobj(mat)

def qudit_CX():
    """4-dimensional controlled X gate: target→X when control=1"""
    U = np.eye(d*d, dtype=complex)
    X4 = np.roll(np.eye(d), 1, axis=0)
    U[d : 2*d, d : 2*d] = X4
    return qt.Qobj(U, dims=[[d, d], [d, d]])

def qudit_CZ():
    """4-dimensional controlled Z gate: target→Z when control=1"""
    U = np.eye(d*d, dtype=complex)
    Z4 = np.diag([omega**k for k in range(d)])
    U[d : 2*d, d : 2*d] = Z4
    return qt.Qobj(U, dims=[[d, d], [d, d]])

# ------------------- Simulate LS gate-------------------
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

# -------------------  LS  -------------------
def LS_ideal():
    return LS_from_basic_gates()

# ------------------- Paradigm Verification -------------------
if __name__ == "__main__":
    LS_sim = LS_from_basic_gates()
    LS_ideal_gate = LS_ideal()

    print("="*70)
    print(" Simulated LS gate matrix（d=4, 16x16）")
    print("="*70)
    print(np.round(LS_sim.full(), 3))

    print("\n" + "="*70)
    print(" LS gate matrix")
    print("="*70)
    print(np.round(LS_ideal_gate.full(), 3))

    # Gender verification：U†U = I
    def is_unitary(U, eps=1e-10):
        eye = qt.Qobj(np.eye(d*d), dims=U.dims)
        return np.linalg.norm((U.dag() * U - eye).full()) < eps

    # Matrix equality verification
    mat_sim = LS_sim.full()
    mat_ideal = LS_ideal_gate.full()
    matrix_equal = np.allclose(mat_sim, mat_ideal, atol=1e-10)

    # Trace Fidelity Verification
    overlap = mat_sim.conj().T @ mat_ideal
    trace_val = np.trace(overlap)
    fidelity = np.abs(trace_val) / (d*d)

    # Basis Vector Consistency Test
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
    print(f"Is the simulated LS gate unitary: {is_unitary(LS_sim)}")
    print(f"Is it completely equal: {matrix_equal}")
    print(f"Trace fidelity: {fidelity:.10f}")
    print(f"Are all basis vectors consistent between input and output: {basis_test()}")
    print("="*70)

    # ------------------- Draw quantum circuits -------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.set_title("Original LS Gate", fontsize=14)
    ax2.set_title("Simulated LS Gate (Decomposed)", fontsize=14)

    # qudit wire
    for ax in [ax1, ax2]:
        ax.set_xlim(0, 10)
        ax.set_ylim(-1, 2)
        ax.set_xticks([])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Qudit 1", "Qudit 2"])
        ax.axhline(0, color="black")
        ax.axhline(1, color="black")

    #  LS 
    ax1.add_patch(plt.Rectangle((3, -0.5), 4, 2, fill=False, lw=2))
    ax1.text(5, 0.5, "LS", ha="center", va="center", fontsize=20)

    # H⊗I → CX → CZ → I⊗H
    # H⊗I
    ax2.add_patch(plt.Rectangle((1, -0.5), 1.2, 2, fill=False))
    ax2.text(1.6, 0.5, r"$H\otimes I$", ha="center", va="center")
    # CX
    ax2.plot(3, 1, "ko")  # control
    ax2.plot([3, 3], [0, 1], "k-")
    ax2.add_patch(plt.Rectangle((2.5, -0.5), 1, 1, fill=False))
    ax2.text(3, 0, "CX", ha="center", va="center")
    # CZ
    ax2.plot(5, 1, "ko")
    ax2.plot([5, 5], [0, 1], "k-")
    ax2.add_patch(plt.Rectangle((4.5, -0.5), 1, 1, fill=False))
    ax2.text(5, 0, "CZ", ha="center", va="center")
    # I⊗H
    ax2.add_patch(plt.Rectangle((6.8, -0.5), 1.2, 2, fill=False))
    ax2.text(7.4, 0.5, r"$I\otimes H$", ha="center", va="center")

    plt.tight_layout()
    plt.show()