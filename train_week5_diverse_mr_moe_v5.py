import random
import time
from pathlib import Path

import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset


# ============================================================
# 1. CONFIG
# ============================================================

SEED = 42

INPUT_DIM = 26
OUTPUT_DIM = 7
HIDDEN_DIM = 200
NUM_PHASES = 6

SEQ_LEN = 64
BATCH_SIZE = 32

MAX_EPOCHS = 10
PATIENCE = 10
LR = 1e-4

# V3 gate-supervision weights.
LAMBDA_GATE = 0.10
LAMBDA_BALANCE = 0.01

# V4 DAgger recovery.
# Recovery data are trained separately so they are not diluted
# by the much larger original BC dataset.
RECOVERY_PASSES = 1

DT = 0.02
TAU_MIN = 0.05

# Multi-rate continuous-time initialization.
TAU_FAST_INIT = 0.10
TAU_INTERMEDIATE_INIT = 0.50
TAU_SLOW_INIT = 2.00

HERE = Path(__file__).resolve().parent

FAST_FILE = HERE / "week5_fast_v4_100_success_demos.csv"

INTERMEDIATE_FILES = [
    HERE / "week5_intermediate_grasp_lift_100.csv",
    HERE / "week5_intermediate_transport_100_success_demos.csv",
    HERE / "week5_intermediate_placement_100_success_demos.csv",
    HERE / "week5_intermediate_return_home_100_success_demos.csv",
]

SLOW_FILE = HERE / "week5_slow_100_success_demos.csv"
FULL_FILE = HERE / "week5_v3_phase_full_task_100_success_demos.csv"

RECOVERY_FILE = (
    HERE / "week5_v5_dagger_recovery_d1_d2_10trials.csv"
)

FIXED_FULL_SPLIT_FILE = HERE / "week5_diverse_full_task_split_70_15_15.npz"

MODEL_FILE = HERE / "week5_diverse_mr_moe_v5_best.pt"
LAST_MODEL_FILE = HERE / "week5_diverse_mr_moe_v5_last.pt"
NORM_FILE = HERE / "week5_diverse_mr_moe_v5_norm.npz"
SPLIT_FILE = HERE / "week5_diverse_mr_moe_v5_split.npz"
HISTORY_FILE = HERE / "week5_diverse_mr_moe_v5_history.csv"
RESULTS_FILE = HERE / "week5_diverse_mr_moe_v5_results.txt"
FAST_PLOT = HERE / "week5_diverse_mr_moe_v5_fast_loss.png"
INTER_PLOT = HERE / "week5_diverse_mr_moe_v5_intermediate_loss.png"
SLOW_PLOT = HERE / "week5_diverse_mr_moe_v5_slow_loss.png"
FULL_PLOT = HERE / "week5_diverse_mr_moe_v5_overall_loss.png"


# ============================================================
# 2. REPRODUCIBILITY / DEVICE
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print("=" * 78)
print("WEEK 5 DIVERSE MR-MOE LIQUID TRAINING V3 — PHASE-AWARE GATING")
print("=" * 78)
print("Device:", DEVICE)


# ============================================================
# 3. COLUMNS
# ============================================================

OBS_COLS = [
    "q1", "q2", "q3", "q4", "q5", "q6", "q7",
    "dq1", "dq2", "dq3", "dq4", "dq5", "dq6", "dq7",
    "cube_x", "cube_y", "cube_z",
    "target_x", "target_y", "target_z",
    "gripper_state",
    "obstacle_x", "obstacle_y", "obstacle_z",
    "obstacle_distance",
    "obstacle_contact",
]

Q_COLS = [f"q{i}" for i in range(1, 8)]
ACTION_COLS = [f"action_q{i}" for i in range(1, 8)]


def main():
    # ============================================================
    # 4. LOAD
    # ============================================================

    fast_df = pd.read_csv(FAST_FILE)

    intermediate_frames = [
        pd.read_csv(p) for p in INTERMEDIATE_FILES
    ]

    slow_df = pd.read_csv(SLOW_FILE)
    full_df = pd.read_csv(FULL_FILE)

    print("\nData loaded:")
    print("Fast:", fast_df.shape)

    for p, frame in zip(INTERMEDIATE_FILES, intermediate_frames):
        print("Intermediate:", p.name, frame.shape)

    print("Slow:", slow_df.shape)
    print("Full:", full_df.shape)


    # ============================================================
    # 5. TRAJECTORY SPLIT
    # ============================================================

    def split_ids(frame):
        ids = np.array(sorted(frame["trajectory_id"].unique()))
        rng = np.random.default_rng(SEED)
        rng.shuffle(ids)

        n_train = int(round(0.80 * len(ids)))
        return ids[:n_train], ids[n_train:]


    fast_train_ids, fast_val_ids = split_ids(fast_df)

    intermediate_splits = [
        split_ids(frame)
        for frame in intermediate_frames
    ]

    slow_train_ids, slow_val_ids = split_ids(slow_df)

    # Frozen full-task 70/15/15 split.
    fixed_split = np.load(FIXED_FULL_SPLIT_FILE)
    full_train_ids = fixed_split["train_ids"].astype(np.int64)
    full_val_ids = fixed_split["val_ids"].astype(np.int64)
    full_test_ids = fixed_split["test_ids"].astype(np.int64)

    assert len(full_train_ids) == 70
    assert len(full_val_ids) == 15
    assert len(full_test_ids) == 15
    assert len(set(full_train_ids) & set(full_val_ids)) == 0
    assert len(set(full_train_ids) & set(full_test_ids)) == 0
    assert len(set(full_val_ids) & set(full_test_ids)) == 0

    np.savez(
        SPLIT_FILE,
        fast_train_ids=fast_train_ids,
        fast_val_ids=fast_val_ids,
        slow_train_ids=slow_train_ids,
        slow_val_ids=slow_val_ids,
        full_train_ids=full_train_ids,
        full_val_ids=full_val_ids,
        full_test_ids=full_test_ids,
        **{
            f"intermediate_{i}_train_ids": split[0]
            for i, split in enumerate(intermediate_splits)
        },
        **{
            f"intermediate_{i}_val_ids": split[1]
            for i, split in enumerate(intermediate_splits)
        },
    )

    print("\nTrajectory splits saved.")


    # ============================================================
    # 6. NORMALIZATION
    #
    # One common observation/action coordinate system.
    # Statistics are computed ONLY from full-task TRAIN trajectories.
    # ============================================================

    full_train_df = full_df[
        full_df["trajectory_id"].isin(full_train_ids)
    ].copy()

    X_norm = full_train_df[OBS_COLS].to_numpy(np.float32)

    Q_norm = full_train_df[Q_COLS].to_numpy(np.float32)
    A_norm = full_train_df[ACTION_COLS].to_numpy(np.float32)

    Y_norm = A_norm - Q_norm

    x_mean = X_norm.mean(axis=0)
    x_std = X_norm.std(axis=0)

    y_mean = Y_norm.mean(axis=0)
    y_std = Y_norm.std(axis=0)

    x_std[x_std < 1e-6] = 1.0
    y_std[y_std < 1e-6] = 1.0

    np.savez(
        NORM_FILE,
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
    )

    print("Normalization saved.")


    # ============================================================
    # 7. DATASETS
    # ============================================================

    class ActionSequenceDataset(Dataset):

        def __init__(self, frame, ids):

            self.samples = []

            for tid in ids:

                traj = frame[
                    frame["trajectory_id"] == tid
                ].sort_values("step")

                x = traj[OBS_COLS].to_numpy(np.float32)
                q = traj[Q_COLS].to_numpy(np.float32)
                a = traj[ACTION_COLS].to_numpy(np.float32)

                y = a - q

                x = (x - x_mean) / x_std
                y = (y - y_mean) / y_std

                for start in range(
                    0,
                    len(x) - SEQ_LEN + 1,
                    SEQ_LEN,
                ):
                    end = start + SEQ_LEN

                    self.samples.append(
                        (
                            torch.from_numpy(x[start:end]),
                            torch.from_numpy(y[start:end]),
                        )
                    )

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            return self.samples[idx]


    class FullPhaseActionSequenceDataset(Dataset):

        def __init__(self, frame, ids):

            self.samples = []

            if "phase_label" not in frame.columns:
                raise ValueError(
                    "V3 full-task dataset requires phase_label"
                )

            for tid in ids:

                traj = frame[
                    frame["trajectory_id"] == tid
                ].sort_values("step")

                x = traj[OBS_COLS].to_numpy(np.float32)
                q = traj[Q_COLS].to_numpy(np.float32)
                a = traj[ACTION_COLS].to_numpy(np.float32)
                phase = traj["phase_label"].to_numpy(np.int64).copy()

                y = a - q

                x = (x - x_mean) / x_std
                y = (y - y_mean) / y_std

                for start in range(
                    0,
                    len(x) - SEQ_LEN + 1,
                    SEQ_LEN,
                ):
                    end = start + SEQ_LEN

                    self.samples.append(
                        (
                            torch.from_numpy(x[start:end]),
                            torch.from_numpy(y[start:end]),
                            torch.from_numpy(phase[start:end]),
                        )
                    )

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            return self.samples[idx]



    class RecoverySequenceDataset(Dataset):
        """
        V4 DAgger recovery trajectories.

        Each trajectory remains independent.
        Hidden state therefore starts from zero for every
        64-step sequence exactly like original full-task training.
        """

        def __init__(self, frame):

            self.samples = []

            for tid in sorted(
                frame["trajectory_id"].unique()
            ):

                traj = frame[
                    frame["trajectory_id"] == tid
                ].sort_values("step")

                x = traj[
                    OBS_COLS
                ].to_numpy(np.float32)

                q = traj[
                    Q_COLS
                ].to_numpy(np.float32)

                a = traj[
                    ACTION_COLS
                ].to_numpy(np.float32)

                y = a - q

                # IMPORTANT:
                # Keep original V3 normalization.
                x = (x - x_mean) / x_std
                y = (y - y_mean) / y_std

                for start in range(
                    0,
                    len(x) - SEQ_LEN + 1,
                    SEQ_LEN,
                ):
                    end = start + SEQ_LEN

                    self.samples.append(
                        (
                            torch.from_numpy(
                                x[start:end]
                            ),
                            torch.from_numpy(
                                y[start:end]
                            ),
                        )
                    )

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            return self.samples[idx]


    class PhaseSequenceDataset(Dataset):

        def __init__(self, frame, ids):

            self.samples = []

            for tid in ids:

                traj = frame[
                    frame["trajectory_id"] == tid
                ].sort_values("step")

                x = traj[OBS_COLS].to_numpy(np.float32)
                phase = traj["slow_phase"].to_numpy(np.int64).copy()

                x = (x - x_mean) / x_std

                for start in range(
                    0,
                    len(x) - SEQ_LEN + 1,
                    SEQ_LEN,
                ):
                    end = start + SEQ_LEN

                    self.samples.append(
                        (
                            torch.from_numpy(x[start:end]),
                            torch.from_numpy(phase[start:end]),
                        )
                    )

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            return self.samples[idx]


    fast_train_ds = ActionSequenceDataset(
        fast_df,
        fast_train_ids,
    )

    fast_val_ds = ActionSequenceDataset(
        fast_df,
        fast_val_ids,
    )


    inter_train_parts = []
    inter_val_parts = []

    for frame, (train_ids, val_ids) in zip(
        intermediate_frames,
        intermediate_splits,
    ):
        inter_train_parts.append(
            ActionSequenceDataset(frame, train_ids)
        )
        inter_val_parts.append(
            ActionSequenceDataset(frame, val_ids)
        )

    inter_train_ds = ConcatDataset(inter_train_parts)
    inter_val_ds = ConcatDataset(inter_val_parts)


    slow_train_ds = PhaseSequenceDataset(
        slow_df,
        slow_train_ids,
    )

    slow_val_ds = PhaseSequenceDataset(
        slow_df,
        slow_val_ids,
    )


    recovery_df = pd.read_csv(
        RECOVERY_FILE
    )

    recovery_ds = RecoverySequenceDataset(
        recovery_df
    )


    full_train_ds = FullPhaseActionSequenceDataset(
        full_df,
        full_train_ids,
    )

    full_val_ds = FullPhaseActionSequenceDataset(
        full_df,
        full_val_ids,
    )

    full_test_ds = FullPhaseActionSequenceDataset(
        full_df,
        full_test_ids,
    )


    def loader(dataset, shuffle):
        return DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=shuffle,
        )


    fast_train_loader = loader(fast_train_ds, True)
    fast_val_loader = loader(fast_val_ds, False)

    inter_train_loader = loader(inter_train_ds, True)
    inter_val_loader = loader(inter_val_ds, False)

    slow_train_loader = loader(slow_train_ds, True)
    slow_val_loader = loader(slow_val_ds, False)

    full_train_loader = loader(full_train_ds, True)
    full_val_loader = loader(full_val_ds, False)
    full_test_loader = loader(full_test_ds, False)

    recovery_loader = loader(
        recovery_ds,
        True,
    )

    print("\nSequences:")
    print("Fast:", len(fast_train_ds), len(fast_val_ds))
    print("Intermediate:", len(inter_train_ds), len(inter_val_ds))
    print("Slow:", len(slow_train_ds), len(slow_val_ds))
    print("Full:", len(full_train_ds), len(full_val_ds), len(full_test_ds), "(train/val/test)")
    print(
        "V4 Recovery:",
        len(recovery_ds),
        "sequences |",
        RECOVERY_PASSES,
        "passes/epoch",
    )


    # ============================================================
    # 8. LIQUID EXPERT
    # ============================================================

    def inverse_softplus(y):
        return np.log(np.expm1(y))


    class LiquidExpert(nn.Module):

        def __init__(
            self,
            input_dim,
            hidden_dim,
            tau_init,
        ):
            super().__init__()

            if tau_init <= TAU_MIN:
                raise ValueError(
                    "tau_init must be greater than TAU_MIN"
                )

            self.hidden_dim = hidden_dim
            self.tau_init = tau_init

            self.input_layer = nn.Linear(
                input_dim,
                hidden_dim,
            )

            self.recurrent_layer = nn.Linear(
                hidden_dim,
                hidden_dim,
                bias=False,
            )

            self.tau_layer = nn.Linear(
                input_dim + hidden_dim,
                hidden_dim,
            )

            self.softplus = nn.Softplus()

            # Start all neurons near the desired expert time scale.
            nn.init.zeros_(self.tau_layer.weight)

            tau_bias = inverse_softplus(
                tau_init - TAU_MIN
            )

            nn.init.constant_(
                self.tau_layer.bias,
                float(tau_bias),
            )

        def forward_step(
            self,
            x,
            h,
            return_tau=False,
        ):

            candidate = torch.tanh(
                self.input_layer(x)
                +
                self.recurrent_layer(h)
            )

            tau_input = torch.cat(
                [x, h],
                dim=-1,
            )

            tau = (
                TAU_MIN
                +
                self.softplus(
                    self.tau_layer(tau_input)
                )
            )

            h_dot = (candidate - h) / tau

            h_new = h + DT * h_dot

            if return_tau:
                return h_new, tau

            return h_new


    # ============================================================
    # 9. SPECIALIZED MR-MOE
    # ============================================================

    class SpecializedMRMoE(nn.Module):

        def __init__(self):
            super().__init__()

            self.fast = LiquidExpert(
                INPUT_DIM,
                HIDDEN_DIM,
                TAU_FAST_INIT,
            )

            self.intermediate = LiquidExpert(
                INPUT_DIM,
                HIDDEN_DIM,
                TAU_INTERMEDIATE_INIT,
            )

            self.slow = LiquidExpert(
                INPUT_DIM,
                HIDDEN_DIM,
                TAU_SLOW_INIT,
            )

            # Expert-specific action heads for specialized supervision.
            self.fast_action_head = nn.Linear(
                HIDDEN_DIM,
                OUTPUT_DIM,
            )

            self.intermediate_action_head = nn.Linear(
                HIDDEN_DIM,
                OUTPUT_DIM,
            )

            # Slow semantic supervision.
            self.slow_phase_head = nn.Linear(
                HIDDEN_DIM,
                NUM_PHASES,
            )

            # Adaptive MoE gating.
            # V3 phase-aware gate:
            # current observation + Slow expert temporal state.
            self.gate = nn.Sequential(
                nn.Linear(INPUT_DIM + HIDDEN_DIM, 128),
                nn.ReLU(),
                nn.Linear(128, 3),
            )

            self.output_head = nn.Linear(
                HIDDEN_DIM,
                OUTPUT_DIM,
            )

        def run_expert(self, expert, x):

            batch_size, seq_len, _ = x.shape

            h = torch.zeros(
                batch_size,
                HIDDEN_DIM,
                device=x.device,
            )

            states = []
            taus = []

            for t in range(seq_len):

                h, tau = expert.forward_step(
                    x[:, t, :],
                    h,
                    return_tau=True,
                )

                states.append(h)
                taus.append(tau)

            return (
                torch.stack(states, dim=1),
                torch.stack(taus, dim=1),
            )

        def forward_fast(self, x):

            h, tau = self.run_expert(
                self.fast,
                x,
            )

            return self.fast_action_head(h), tau

        def forward_intermediate(self, x):

            h, tau = self.run_expert(
                self.intermediate,
                x,
            )

            return self.intermediate_action_head(h), tau

        def forward_slow(self, x):

            h, tau = self.run_expert(
                self.slow,
                x,
            )

            return self.slow_phase_head(h), tau

        def forward(self, x):

            h_fast, tau_fast = self.run_expert(
                self.fast,
                x,
            )

            h_inter, tau_inter = self.run_expert(
                self.intermediate,
                x,
            )

            h_slow, tau_slow = self.run_expert(
                self.slow,
                x,
            )

            gate_input = torch.cat(
                [x, h_slow],
                dim=-1,
            )

            alpha = torch.softmax(
                self.gate(gate_input),
                dim=-1,
            )

            h_fused = (
                alpha[:, :, 0:1] * h_fast
                +
                alpha[:, :, 1:2] * h_inter
                +
                alpha[:, :, 2:3] * h_slow
            )

            y = self.output_head(h_fused)

            return (
                y,
                alpha,
                tau_fast,
                tau_inter,
                tau_slow,
            )


    # ============================================================
    # 10. MODEL / LOSSES
    # ============================================================

    model = SpecializedMRMoE().to(DEVICE)

    # V5 starts from the trained V4 Epoch-10 checkpoint.
    V4_START_CHECKPOINT = (
        HERE / "week5_diverse_mr_moe_v4_last.pt"
    )

    v4_start = torch.load(
        V4_START_CHECKPOINT,
        map_location=DEVICE,
    )

    model.load_state_dict(
        v4_start["model_state_dict"]
    )

    print()
    print(
        "V5 initialized from V4 checkpoint epoch:",
        v4_start["epoch"],
    )
    print(
        "V4 starting validation loss:",
        v4_start["full_val_loss"],
    )
    print(
        "V4 starting recovery eval loss:",
        v4_start.get("recovery_eval_loss", "N/A"),
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
    )

    action_loss_fn = nn.MSELoss()

    # --------------------------------------------------------
    # V3 phase-aware soft routing targets.
    #
    # Fast remains available as the reflex/safety expert.
    # Intermediate dominates manipulation/motion.
    # Slow contributes temporal/task context.
    # --------------------------------------------------------
    gate_target_table = torch.tensor(
        [
            [0.15, 0.65, 0.20],  # 0 approach grasp
            [0.20, 0.70, 0.10],  # 1 grasp / lift
            [0.15, 0.70, 0.15],  # 2 transport
            [0.20, 0.65, 0.15],  # 3 place
            [0.25, 0.55, 0.20],  # 4 release
            [0.15, 0.60, 0.25],  # 5 return home
        ],
        dtype=torch.float32,
        device=DEVICE,
    )

    # Weak anti-collapse utilization prior.
    # This is deliberately NOT uniform 1/3,1/3,1/3.
    balance_prior = gate_target_table.mean(dim=0)

    def gate_regularization(gates, phase):

        target = gate_target_table[phase]

        eps = 1e-8

        # D_KL(target || predicted gate)
        gate_loss = (
            target
            * (
                torch.log(target + eps)
                - torch.log(gates + eps)
            )
        ).sum(dim=-1).mean()

        mean_gate = gates.mean(dim=(0, 1))

        balance_loss = (
            (mean_gate - balance_prior) ** 2
        ).sum()

        entropy = -(
            gates * torch.log(gates + eps)
        ).sum(dim=-1).mean()

        return (
            gate_loss,
            balance_loss,
            entropy,
        )

    # Compute phase weights from SLOW TRAIN trajectories only.
    slow_train_rows = slow_df[
        slow_df["trajectory_id"].isin(slow_train_ids)
    ]

    phase_counts = (
        slow_train_rows["slow_phase"]
        .value_counts()
        .reindex(range(NUM_PHASES), fill_value=0)
        .to_numpy(dtype=np.float32)
    )

    phase_weights = phase_counts.sum() / (
        NUM_PHASES * np.maximum(phase_counts, 1.0)
    )

    phase_weights = torch.tensor(
        phase_weights,
        dtype=torch.float32,
        device=DEVICE,
    )

    phase_loss_fn = nn.CrossEntropyLoss(
        weight=phase_weights,
    )

    print("\nInitial tau:")
    print("Fast:", TAU_FAST_INIT)
    print("Intermediate:", TAU_INTERMEDIATE_INIT)
    print("Slow:", TAU_SLOW_INIT)

    print("Phase class weights:", phase_weights.detach().cpu().numpy())

    num_params = sum(
        p.numel()
        for p in model.parameters()
    )

    print("Model parameters:", f"{num_params:,}")

    # Expert counts include each liquid core + its specialized head.
    fast_params = sum(p.numel() for p in model.fast.parameters()) + sum(p.numel() for p in model.fast_action_head.parameters())
    inter_params = sum(p.numel() for p in model.intermediate.parameters()) + sum(p.numel() for p in model.intermediate_action_head.parameters())
    slow_params = sum(p.numel() for p in model.slow.parameters()) + sum(p.numel() for p in model.slow_phase_head.parameters())
    shared_params = sum(p.numel() for p in model.gate.parameters()) + sum(p.numel() for p in model.output_head.parameters())

    print("\nParameter breakdown:")
    print("Fast expert (+ action head):", f"{fast_params:,}")
    print("Intermediate expert (+ action head):", f"{inter_params:,}")
    print("Slow expert (+ phase head):", f"{slow_params:,}")
    print("Shared gate + fused output head:", f"{shared_params:,}")
    print("TOTAL:", f"{num_params:,}")
    assert fast_params + inter_params + slow_params + shared_params == num_params


    # ============================================================
    # 11. TRAIN HELPERS
    # ============================================================

    def train_action_specialized(
        data_loader,
        forward_fn,
    ):

        total = 0.0
        count = 0

        for x, y in data_loader:

            x = x.to(DEVICE)
            y = y.to(DEVICE)

            optimizer.zero_grad()

            pred, _ = forward_fn(x)

            loss = action_loss_fn(pred, y)

            loss.backward()
            optimizer.step()

            total += loss.item() * x.size(0)
            count += x.size(0)

        return total / count


    def train_slow():

        total = 0.0
        count = 0

        for x, phase in slow_train_loader:

            x = x.to(DEVICE)
            phase = phase.to(DEVICE)

            optimizer.zero_grad()

            logits, _ = model.forward_slow(x)

            loss = phase_loss_fn(
                logits.reshape(-1, NUM_PHASES),
                phase.reshape(-1),
            )

            loss.backward()
            optimizer.step()

            total += loss.item() * x.size(0)
            count += x.size(0)

        return total / count


    def train_full():

        total = 0.0
        action_total = 0.0
        gate_total = 0.0
        balance_total = 0.0
        count = 0

        for x, y, phase in full_train_loader:

            x = x.to(DEVICE)
            y = y.to(DEVICE)
            phase = phase.to(DEVICE)

            optimizer.zero_grad()

            pred, gates, _, _, _ = model(x)

            action_loss = action_loss_fn(pred, y)

            gate_loss, balance_loss, _ = gate_regularization(
                gates,
                phase,
            )

            loss = (
                action_loss
                + LAMBDA_GATE * gate_loss
                + LAMBDA_BALANCE * balance_loss
            )

            loss.backward()
            optimizer.step()

            bs = x.size(0)

            total += loss.item() * bs
            action_total += action_loss.item() * bs
            gate_total += gate_loss.item() * bs
            balance_total += balance_loss.item() * bs
            count += bs

        return (
            total / count,
            action_total / count,
            gate_total / count,
            balance_total / count,
        )



    def train_recovery():

        total = 0.0
        count = 0

        for _ in range(RECOVERY_PASSES):

            for x, y in recovery_loader:

                x = x.to(DEVICE)
                y = y.to(DEVICE)

                optimizer.zero_grad()

                pred, _, _, _, _ = model(x)

                loss = action_loss_fn(
                    pred,
                    y,
                )

                loss.backward()
                optimizer.step()

                bs = x.size(0)

                total += loss.item() * bs
                count += bs

        return total / count



    @torch.no_grad()
    def validate_recovery():

        model.eval()

        total = 0.0
        count = 0

        for x, y in recovery_loader:

            x = x.to(DEVICE)
            y = y.to(DEVICE)

            pred, _, _, _, _ = model(x)

            loss = action_loss_fn(pred, y)

            bs = x.size(0)
            total += loss.item() * bs
            count += bs

        return total / count


    # ============================================================
    # 12. VALIDATION
    # ============================================================

    @torch.no_grad()
    def validate_action(data_loader, forward_fn):

        total = 0.0
        count = 0

        for x, y in data_loader:

            x = x.to(DEVICE)
            y = y.to(DEVICE)

            pred, _ = forward_fn(x)

            loss = action_loss_fn(pred, y)

            total += loss.item() * x.size(0)
            count += x.size(0)

        return total / count


    @torch.no_grad()
    def validate_slow():

        total = 0.0
        count = 0

        correct = 0
        samples = 0

        for x, phase in slow_val_loader:

            x = x.to(DEVICE)
            phase = phase.to(DEVICE)

            logits, _ = model.forward_slow(x)

            loss = phase_loss_fn(
                logits.reshape(-1, NUM_PHASES),
                phase.reshape(-1),
            )

            total += loss.item() * x.size(0)
            count += x.size(0)

            pred = logits.argmax(dim=-1)

            correct += (
                pred == phase
            ).sum().item()

            samples += phase.numel()

        return (
            total / count,
            correct / samples,
        )


    @torch.no_grad()
    def validate_full():

        total = 0.0
        action_total = 0.0
        gate_loss_total = 0.0
        balance_total = 0.0
        entropy_total = 0.0
        count = 0

        gate_sum = torch.zeros(3, device=DEVICE)
        gate_count = 0

        phase_gate_sum = torch.zeros(
            NUM_PHASES,
            3,
            device=DEVICE,
        )
        phase_gate_count = torch.zeros(
            NUM_PHASES,
            device=DEVICE,
        )

        tau_sum = torch.zeros(3, device=DEVICE)
        tau_count = 0

        for x, y, phase in full_val_loader:

            x = x.to(DEVICE)
            y = y.to(DEVICE)
            phase = phase.to(DEVICE)

            pred, gates, tf, ti, ts = model(x)

            action_loss = action_loss_fn(pred, y)

            gate_loss, balance_loss, entropy = gate_regularization(
                gates,
                phase,
            )

            loss = (
                action_loss
                + LAMBDA_GATE * gate_loss
                + LAMBDA_BALANCE * balance_loss
            )

            bs = x.size(0)

            total += loss.item() * bs
            action_total += action_loss.item() * bs
            gate_loss_total += gate_loss.item() * bs
            balance_total += balance_loss.item() * bs
            entropy_total += entropy.item() * bs
            count += bs

            gate_sum += gates.sum(dim=(0, 1))
            gate_count += gates.shape[0] * gates.shape[1]

            for phase_id in range(NUM_PHASES):
                mask = phase == phase_id

                if mask.any():
                    phase_gate_sum[phase_id] += (
                        gates[mask].sum(dim=0)
                    )
                    phase_gate_count[phase_id] += mask.sum()

            tau_sum[0] += tf.sum()
            tau_sum[1] += ti.sum()
            tau_sum[2] += ts.sum()

            tau_count += tf.numel()

        phase_gate_mean = (
            phase_gate_sum
            / phase_gate_count.clamp_min(1.0).unsqueeze(1)
        )

        return (
            total / count,
            action_total / count,
            gate_loss_total / count,
            balance_total / count,
            entropy_total / count,
            (gate_sum / gate_count).cpu().numpy(),
            phase_gate_mean.cpu().numpy(),
            (tau_sum / tau_count).cpu().numpy(),
        )


    @torch.no_grad()
    def evaluate_full_test():
        total = 0.0
        count = 0
        sqerr = np.zeros(OUTPUT_DIM, dtype=np.float64)
        n = 0
        y_mean_t = torch.tensor(y_mean, dtype=torch.float32, device=DEVICE)
        y_std_t = torch.tensor(y_std, dtype=torch.float32, device=DEVICE)

        for x, y, phase in full_test_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            pred, _, _, _, _ = model(x)
            loss = action_loss_fn(pred, y)
            total += loss.item() * x.size(0)
            count += x.size(0)

            pred_phys = pred * y_std_t + y_mean_t
            y_phys = y * y_std_t + y_mean_t
            err = (pred_phys - y_phys).detach().cpu().numpy()
            sqerr += np.sum(err ** 2, axis=(0, 1))
            n += err.shape[0] * err.shape[1]

        per_joint = np.sqrt(sqerr / n)
        overall = float(np.sqrt(sqerr.sum() / (n * OUTPUT_DIM)))
        return total / count, overall, per_joint


    # ============================================================
    # 13. TRAINING
    # ============================================================

    best_val = float("inf")
    patience = 0
    history = []
    training_start = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()

        fast_train_loss = train_action_specialized(
            fast_train_loader,
            model.forward_fast,
        )

        inter_train_loss = train_action_specialized(
            inter_train_loader,
            model.forward_intermediate,
        )

        slow_train_loss = train_slow()

        (
            full_train_loss,
            full_train_action_loss,
            full_train_gate_loss,
            full_train_balance_loss,
        ) = train_full()

        recovery_train_loss = train_recovery()

        model.eval()

        recovery_eval_loss = validate_recovery()

        fast_val_loss = validate_action(
            fast_val_loader,
            model.forward_fast,
        )

        inter_val_loss = validate_action(
            inter_val_loader,
            model.forward_intermediate,
        )

        slow_val_loss, slow_acc = validate_slow()

        (
            full_val_total_loss,
            full_val_action_loss,
            full_val_gate_loss,
            full_val_balance_loss,
            full_val_gate_entropy,
            gate_mean,
            phase_gate_mean,
            tau_mean,
        ) = validate_full()

        row = {
            "epoch": epoch,
            "fast_train_loss": fast_train_loss,
            "fast_val_loss": fast_val_loss,
            "inter_train_loss": inter_train_loss,
            "inter_val_loss": inter_val_loss,
            "slow_train_loss": slow_train_loss,
            "slow_val_loss": slow_val_loss,
            "slow_val_accuracy": slow_acc,
            "recovery_train_loss": recovery_train_loss,
            "recovery_eval_loss": recovery_eval_loss,
            "full_train_loss": full_train_loss,
            "full_train_action_loss": full_train_action_loss,
            "full_train_gate_loss": full_train_gate_loss,
            "full_train_balance_loss": full_train_balance_loss,

            "full_val_loss": full_val_action_loss,
            "full_val_total_loss": full_val_total_loss,
            "full_val_action_loss": full_val_action_loss,
            "full_val_gate_loss": full_val_gate_loss,
            "full_val_balance_loss": full_val_balance_loss,
            "full_val_gate_entropy": full_val_gate_entropy,

            "gate_fast": gate_mean[0],
            "gate_intermediate": gate_mean[1],
            "gate_slow": gate_mean[2],

            "phase0_gate_fast": phase_gate_mean[0, 0],
            "phase0_gate_intermediate": phase_gate_mean[0, 1],
            "phase0_gate_slow": phase_gate_mean[0, 2],

            "phase1_gate_fast": phase_gate_mean[1, 0],
            "phase1_gate_intermediate": phase_gate_mean[1, 1],
            "phase1_gate_slow": phase_gate_mean[1, 2],

            "phase2_gate_fast": phase_gate_mean[2, 0],
            "phase2_gate_intermediate": phase_gate_mean[2, 1],
            "phase2_gate_slow": phase_gate_mean[2, 2],

            "phase3_gate_fast": phase_gate_mean[3, 0],
            "phase3_gate_intermediate": phase_gate_mean[3, 1],
            "phase3_gate_slow": phase_gate_mean[3, 2],

            "phase4_gate_fast": phase_gate_mean[4, 0],
            "phase4_gate_intermediate": phase_gate_mean[4, 1],
            "phase4_gate_slow": phase_gate_mean[4, 2],

            "phase5_gate_fast": phase_gate_mean[5, 0],
            "phase5_gate_intermediate": phase_gate_mean[5, 1],
            "phase5_gate_slow": phase_gate_mean[5, 2],
            "tau_fast_mean": tau_mean[0],
            "tau_intermediate_mean": tau_mean[1],
            "tau_slow_mean": tau_mean[2],
        }

        history.append(row)

        print(
            f"Epoch {epoch:02d} | "
            f"F={fast_val_loss:.6f} | "
            f"I={inter_val_loss:.6f} | "
            f"S={slow_val_loss:.4f}/{slow_acc:.3f} | "
            f"REC_TRAIN={recovery_train_loss:.6f} | "
            f"REC_EVAL={recovery_eval_loss:.6f} | "
            f"FULL_ACT={full_val_action_loss:.6f} | "
            f"GKL={full_val_gate_loss:.4f} | "
            f"H={full_val_gate_entropy:.3f} | "
            f"gate=[{gate_mean[0]:.3f},"
            f"{gate_mean[1]:.3f},"
            f"{gate_mean[2]:.3f}] | "
            f"tau=[{tau_mean[0]:.3f},"
            f"{tau_mean[1]:.3f},"
            f"{tau_mean[2]:.3f}]"
        )

        print(
            "  phase gates | "
            f"P0=[{phase_gate_mean[0,0]:.2f},"
            f"{phase_gate_mean[0,1]:.2f},"
            f"{phase_gate_mean[0,2]:.2f}] "
            f"P1=[{phase_gate_mean[1,0]:.2f},"
            f"{phase_gate_mean[1,1]:.2f},"
            f"{phase_gate_mean[1,2]:.2f}] "
            f"P2=[{phase_gate_mean[2,0]:.2f},"
            f"{phase_gate_mean[2,1]:.2f},"
            f"{phase_gate_mean[2,2]:.2f}] "
            f"P3=[{phase_gate_mean[3,0]:.2f},"
            f"{phase_gate_mean[3,1]:.2f},"
            f"{phase_gate_mean[3,2]:.2f}] "
            f"P4=[{phase_gate_mean[4,0]:.2f},"
            f"{phase_gate_mean[4,1]:.2f},"
            f"{phase_gate_mean[4,2]:.2f}] "
            f"P5=[{phase_gate_mean[5,0]:.2f},"
            f"{phase_gate_mean[5,1]:.2f},"
            f"{phase_gate_mean[5,2]:.2f}]"
        )

        # Main model selection criterion:
        # held-out FULL-TASK validation action loss.
        # V4: always preserve the latest epoch as well.
        # This lets us evaluate the recovery-trained policy even when
        # frozen validation selects an earlier checkpoint.
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "full_val_loss": full_val_action_loss,
                "recovery_eval_loss": recovery_eval_loss,
                "lambda_gate": LAMBDA_GATE,
                "lambda_balance": LAMBDA_BALANCE,
                "recovery_passes": RECOVERY_PASSES,
                "learning_rate": LR,
            },
            LAST_MODEL_FILE,
        )

        if full_val_action_loss < best_val:

            best_val = full_val_action_loss
            patience = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "full_val_loss": full_val_action_loss,
                    "full_val_total_loss": full_val_total_loss,
                    "full_val_gate_loss": full_val_gate_loss,
                    "full_val_gate_entropy": full_val_gate_entropy,
                    "lambda_gate": LAMBDA_GATE,
                    "lambda_balance": LAMBDA_BALANCE,
                    "config": {
                        "hidden_dim": HIDDEN_DIM,
                        "seq_len": SEQ_LEN,
                        "dt": DT,
                        "tau_min": TAU_MIN,
                        "tau_fast_init": TAU_FAST_INIT,
                        "tau_intermediate_init": TAU_INTERMEDIATE_INIT,
                        "tau_slow_init": TAU_SLOW_INIT,
                        "lambda_gate": LAMBDA_GATE,
                        "lambda_balance": LAMBDA_BALANCE,
                        "gate_input": "observation_plus_slow_state",
                    },
                },
                MODEL_FILE,
            )

            print("  -> saved best full-task model")

        else:

            patience += 1

            print(
                f"  patience {patience}/{PATIENCE}"
            )

            if patience >= PATIENCE:
                print("\nEarly stopping.")
                break


    # ============================================================
    # 14. SAVE / PLOTS / FINAL TEST
    # ============================================================

    training_runtime_sec = time.perf_counter() - training_start
    history_df = pd.DataFrame(history)
    history_df.to_csv(HISTORY_FILE, index=False)

    def save_loss_plot(train_col, val_col, title, path):
        plt.figure(figsize=(8, 5))
        plt.plot(history_df["epoch"], history_df[train_col], label="Training Loss")
        plt.plot(history_df["epoch"], history_df[val_col], label="Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title(title)
        plt.legend()
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(path, dpi=200)
        plt.close()

    save_loss_plot("fast_train_loss", "fast_val_loss", "Fast Expert: Training vs Validation Loss", FAST_PLOT)
    save_loss_plot("inter_train_loss", "inter_val_loss", "Intermediate Expert: Training vs Validation Loss", INTER_PLOT)
    save_loss_plot("slow_train_loss", "slow_val_loss", "Slow Expert: Training vs Validation Loss", SLOW_PLOT)
    save_loss_plot("full_train_loss", "full_val_loss", "Overall MR-MoE: Training vs Validation Loss", FULL_PLOT)

    # Test is touched only after training/model selection is finished.
    checkpoint = torch.load(MODEL_FILE, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    test_norm_loss, test_rmse, test_joint_rmse = evaluate_full_test()

    epochs_run = len(history_df)
    sec_per_epoch = training_runtime_sec / max(epochs_run, 1)

    result_lines = [
        "=" * 78,
        "WEEK 5 DIVERSE MR-MOE V3 RESULTS",
        "=" * 78,
        f"Best epoch: {checkpoint['epoch']}",
        f"Best full validation loss: {checkpoint['full_val_loss']:.10f}",
        f"Test normalized MSE: {test_norm_loss:.10f}",
        f"Test overall delta-q RMSE (rad): {test_rmse:.10f}",
        "Test per-joint delta-q RMSE (rad): " + np.array2string(test_joint_rmse, precision=10),
        "",
        f"Fast expert (+ action head) parameters: {fast_params:,}",
        f"Intermediate expert (+ action head) parameters: {inter_params:,}",
        f"Slow expert (+ phase head) parameters: {slow_params:,}",
        f"Shared gate + fused output head parameters: {shared_params:,}",
        f"Total model parameters: {num_params:,}",
        "",
        f"Epochs run: {epochs_run}",
        f"Total training runtime (s): {training_runtime_sec:.2f}",
        f"Total training runtime (min): {training_runtime_sec/60.0:.2f}",
        f"Average seconds/epoch: {sec_per_epoch:.2f}",
    ]
    RESULTS_FILE.write_text("\n".join(result_lines) + "\n")

    print("\n" + "\n".join(result_lines))
    print("\nSaved plots:")
    print(FAST_PLOT)
    print(INTER_PLOT)
    print(SLOW_PLOT)
    print(FULL_PLOT)
    print("Results:", RESULTS_FILE)
    print("History:", HISTORY_FILE)
    print("Model:", MODEL_FILE)
    print("Normalization:", NORM_FILE)
    print("Split:", SPLIT_FILE)

if __name__ == "__main__":
    main()
