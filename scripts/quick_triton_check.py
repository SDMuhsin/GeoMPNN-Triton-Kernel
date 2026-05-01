"""Quick correctness check — just one M and small E."""
import sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def main():
    torch.manual_seed(0)
    device = "cuda"

    # Synthesize a tiny problem
    H = 64
    M = 16
    N_s = 100
    N_v = 200
    E = 256

    # Build a fake "edge_model"
    class FakeMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin1 = torch.nn.Linear(3 * H, H).to(device)
            self.lin2 = torch.nn.Linear(H, H).to(device)
    class FakeEM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.edge_mlp = FakeMLP()

    edge_model = FakeEM()

    # Create a plan with random coords/basis
    coords = torch.randn(N_s, M, device=device)
    basis = torch.randn(M, H, device=device)

    from geompnn.kernels.s2v_lr_pytorch import SurfacePrototypePlan, s2v_edge_model_lr
    plan = SurfacePrototypePlan(
        centroids=(coords @ basis).contiguous(),
        assignment=torch.arange(N_s, device=device, dtype=torch.long),
        coords=coords,
        basis=basis,
        M=M,
        n_surface=N_s,
    )

    # Random edge data
    src_ind = torch.randint(0, N_s, (E,), device=device, dtype=torch.long)
    tgt_ind = torch.randint(0, N_v, (E,), device=device, dtype=torch.long)
    edge_index = torch.stack([src_ind, tgt_ind])
    x_target = torch.randn(N_v, H, device=device)
    edge_attr = torch.randn(E, H, device=device)

    # PyTorch ref
    msg_ref = s2v_edge_model_lr(plan, edge_model, x_target, edge_attr, edge_index)

    # Triton
    print("Compiling Triton kernel...")
    from geompnn.kernels.s2v_lr_triton import s2v_edge_model_lr_triton
    msg_tri = s2v_edge_model_lr_triton(plan, edge_model, x_target, edge_attr, edge_index)
    print("Done compiling.")

    rel = ((msg_ref - msg_tri).abs().max() / (msg_ref.abs().max() + 1e-12)).item()
    print(f"M={M}: rel-max-diff = {rel:.3e}")
    print(f"  ref[0, :4] = {msg_ref[0, :4].cpu().tolist()}")
    print(f"  tri[0, :4] = {msg_tri[0, :4].cpu().tolist()}")


if __name__ == "__main__":
    main()
