import qutip as qt
import numpy as np
import matplotlib.pyplot as plt
import os

DIM = 3
DESKTOP = os.path.join(os.path.expanduser("~"), "Desktop")

# =====================  qutrit  =====================
def qutrit_had():
    omega = np.exp(2j * np.pi / 3)
    H = np.array([[1, 1, 1],
                  [1, omega, omega**2],
                  [1, omega**2, omega]], dtype=complex) / np.sqrt(3)
    return qt.Qobj(H)

def qutrit_cx():
    U = np.eye(9, dtype=complex)
    U[3:6, 3:6] = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    return qt.Qobj(U, dims=[[3,3],[3,3]])

def qutrit_cz():
    omega = np.exp(2j * np.pi / 3)
    U = np.eye(9, dtype=complex)
    U[3,3] *= omega
    U[4,4] *= omega**2
    return qt.Qobj(U, dims=[[3,3],[3,3]])

# =====================  LS =====================
def LS_gate():
    H = qutrit_had()
    CX = qutrit_cx()
    CZ = qutrit_cz()
    I = qt.qeye(3)
    return qt.tensor(H, I) * CX * CZ * qt.tensor(I, H)

# ===================== Oracle=====================
def oracle(target):
    a, b = int(target[0]), int(target[1])
    idx = a * 3 + b
    U = np.eye(9, dtype=complex)
    U[idx, idx] = -1
    return qt.Qobj(U, dims=[[3,3],[3,3]])

# =====================  Diffusion Operator: Insert LS Gate=====================
def diffusion_with_LS():
    LS = LS_gate()       #  LS 门
    LS_dag = LS.dag()    # inverse LS门
    
    proj = np.zeros((9,9), dtype=complex)
    proj[0,0] = 1
    proj = qt.Qobj(proj, dims=[[3,3],[3,3]])
    eye = qt.Qobj(np.eye(9), dims=[[3,3],[3,3]])
    
    # Standard diffusion structure: LS · Reflection · LS†
    return LS * (2 * proj - eye) * LS_dag

# ===================== Grover  =====================
def grover(target):
    H2 = qt.tensor(qutrit_had(), qutrit_had())
    psi = qt.tensor(qt.basis(3,0), qt.basis(3,0))
    psi = H2 * psi

    psi = oracle(target) * psi
    psi = diffusion_with_LS() * psi  

    return np.abs(psi.full().flatten())**2

# ===================== output =====================
def plot_result(probs, target):
    states = [f"|{i}{j}⟩" for i in range(3) for j in range(3)]
    tgt_idx = int(target[0])*3 + int(target[1])

    print("\n" + "="*50)
    print(f"target state：|{target}⟩  2-qutrit Probability")
    print("="*50)
    for s, p in zip(states, probs):
        print(f"{s}: {p:.4f} ({p*100:.2f}%)")

    plt.figure(figsize=(10,5))
    bars = plt.bar(states, probs, color='skyblue')
    bars[tgt_idx].set_color('crimson')
    plt.title(f"Grover | LS gate | target state: |{target}⟩", fontsize=14)
    plt.ylabel("Probability")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(DESKTOP, "grover_ls_success.png"), dpi=300)
    plt.show()

# ===================== operation =====================
if __name__ == "__main__":
    print("="*60)
    print("    2-qutrit Grover | LS gate in diffusion | probability")
    print("="*60)
    target = input("input the target state（like 22）：").strip()
    probabilities = grover(target)
    plot_result(probabilities, target)