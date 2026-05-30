import qutip as qt
import numpy as np
import matplotlib.pyplot as plt
import os

# ===================== qutrit Three-dimensional system =====================
DIM = 3  # qutrit d=3
DESKTOP_PATH = os.path.join(os.path.expanduser("~"), "Desktop")  

# ===================== Define fundamental qutrit quantum gates (three-dimensional) =====================
def qutrit_had(dim=DIM):
    """qutrit Hadamard gate"""
    omega = np.exp(2j * np.pi / dim)
    H = np.zeros((dim, dim), dtype=complex)
    for i in range(dim):
        for j in range(dim):
            H[i, j] = omega ** (i * j) / np.sqrt(dim)
    return qt.Qobj(H)

def qutrit_cx(control, target, dim=DIM):
    """CX gate in qutrit"""
    size = dim ** 2
    U = np.eye(size, dtype=complex)
    # qutrit CX: When the control state is |1⟩, the target state is incremented by 1 modulo 3
    for c in range(dim):
        for t in range(dim):
            if c == 1:
                idx1 = c * dim + t
                idx2 = c * dim + ((t + 1) % dim)
                U[idx1, idx1], U[idx1, idx2] = 0, 1
    return qt.Qobj(U, dims=[[dim, dim], [dim, dim]])

def qutrit_cz(control, target, dim=DIM):
    """CZ gate in qutrit"""
    omega = np.exp(2j * np.pi / dim)
    size = dim ** 2
    U = np.eye(size, dtype=complex)
    # tqutrit CZ: control |1⟩, apply phase ωᵗ to the target
    for c in range(dim):
        for t in range(dim):
            if c == 1:
                idx = c * dim + t
                U[idx, idx] *= omega ** t
    return qt.Qobj(U, dims=[[dim, dim], [dim, dim]])

# ===================== qutrit LS=====================
def qutrit_ls_gate(dim=DIM):
    """LS gate in qutrit system"""
    H3 = qutrit_had(dim)
    CZ = qutrit_cz(0, 1, dim)
    CX = qutrit_cx(0, 1, dim)
    # LS = H3⊗I · CX · CZ · I⊗H3
    ls = (qt.tensor(H3, qt.qeye(dim)) * CX * CZ * qt.tensor(qt.qeye(dim), H3))
    return ls

# ===================== Equivalent simulation of basic gates for LS gates =====================
def simulate_qutrit_ls(dim=DIM):
    """stimulate LS with H/CX/CZ"""
    H3 = qutrit_had(dim)
    CZ = qutrit_cz(0, 1, dim)
    CX = qutrit_cx(0, 1, dim)
    I = qt.qeye(dim)

    # ：LS = H3⊗I * CX * CZ * I⊗H3
    gate_seq = [
        qt.tensor(I, H3),       
        CZ,                  
        CX,                    
        qt.tensor(H3, I)       
    ]

    sim_matrix = gate_seq[0]
    for gate in gate_seq[1:]:
        sim_matrix = gate * sim_matrix

    return sim_matrix, gate_seq

# ===================== Paradigm verification =====================
def matrix_verification(mat1, mat2, tol=1e-10):
    """Unitary matrix paradigm verification: Determine whether two gates are completely equivalent"""
    diff = np.linalg.norm(mat1.full() - mat2.full())
    is_equal = diff < tol
    return is_equal, diff

def draw_qutrit_circuit(save_path=DESKTOP_PATH):
    """LS门 gate on the left，Equivalent basic gate circuit on the right"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))
    fig.suptitle("Qutrit LS Gate Equivalent Circuit Comparison", fontsize=14, fontweight='bold')

    # LS
    ax1.set_title("Standard Qutrit LS Gate", fontsize=12)
    ax1.axis('off')
    ax1.text(0.5, 0.75, 'Q0', ha='center', va='center', fontsize=11, fontweight='bold')
    ax1.text(0.5, 0.25, 'Q1', ha='center', va='center', fontsize=11, fontweight='bold')
    ax1.hlines([0.75, 0.25], 0.1, 0.9, lw=2, color='black')
    ax1.add_patch(plt.Rectangle((0.3, 0.15), 0.4, 0.6, color='lightblue', ec='black'))
    ax1.text(0.5, 0.5, 'LS Gate', ha='center', va='center', fontsize=11, fontweight='bold')

    # （H + CZ + CX + H）
    ax2.set_title("Equivalent Circuit (H + CZ + CX + H)", fontsize=12)
    ax2.axis('off')
    ax2.text(0.5, 0.75, 'Q0', ha='center', va='center', fontsize=11, fontweight='bold')
    ax2.text(0.5, 0.25, 'Q1', ha='center', va='center', fontsize=11, fontweight='bold')
    ax2.hlines([0.75, 0.25], 0.05, 0.95, lw=2, color='black')

    pos = [0.1, 0.25, 0.4, 0.55]
    # Q1: H
    ax2.add_patch(plt.Rectangle((pos[0]-0.04, 0.15), 0.08, 0.2, color='lightgreen', ec='black'))
    ax2.text(pos[0], 0.25, 'H', ha='center', va='center', fontsize=10)
    # CZ
    ax2.vlines(pos[1], 0.25, 0.75, lw=2, color='red')
    ax2.add_patch(plt.Circle((pos[1], 0.75), 0.02, color='red'))
    ax2.add_patch(plt.Circle((pos[1], 0.25), 0.02, color='red'))
    ax2.text(pos[1], 0.85, 'CZ', ha='center', va='center', fontsize=10, color='red')
    # CX
    ax2.vlines(pos[2], 0.25, 0.75, lw=2, color='orange')
    ax2.add_patch(plt.Circle((pos[2], 0.75), 0.02, color='orange'))
    ax2.add_patch(plt.Rectangle((pos[2]-0.02, 0.2), 0.04, 0.1, color='orange'))
    ax2.text(pos[2], 0.85, 'CX', ha='center', va='center', fontsize=10, color='orange')
    # Q0: H
    ax2.add_patch(plt.Rectangle((pos[3]-0.04, 0.65), 0.08, 0.2, color='lightgreen', ec='black'))
    ax2.text(pos[3], 0.75, 'H', ha='center', va='center', fontsize=10)

    plt.tight_layout()
    save_file = os.path.join(save_path, "qutrit_ls_equivalent_circuit.png")
    plt.savefig(save_file, dpi=300, bbox_inches='tight')
    print(f"\nQuantum circuit diagram saved：{save_file}")
    plt.close()

if __name__ == '__main__':
    print("=" * 60)
    print("          Qutrit LS Gate Equivalent Simulation (QuTiP)")
    print("=" * 60)

    ls_original = qutrit_ls_gate()
    print("\n Qutrit LS Matrix：")
    print(np.round(ls_original.full(), 3))

    ls_simulated, gate_seq = simulate_qutrit_ls()
    print("\n Equivalent Analog Gate Matrix（H+CX+CZ）：")
    print(np.round(ls_simulated.full(), 3))

    is_equivalent, error = matrix_verification(ls_original, ls_simulated)
    print("\n" + "=" * 60)
    print(" Matrix paradigm verification result:")
    print(f"Matrix error norm = {error:.2e}")
    print(f"The two gates are logically completely equivalent:{'Yes' if is_equivalent else 'No'}")
    print("=" * 60)

    draw_qutrit_circuit()