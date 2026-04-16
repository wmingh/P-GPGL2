import re
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import cdist, pdist
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset, TensorDataset

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pprz_data.pprz_data import DATA


FEATURE_COLUMNS = [
    "airspeed",
    "phi",
    "psi",
    "theta",
    "Ax",
    "Ay",
    "Az",
    "Gx",
    "Gy",
    "Gz",
    "C1",
    "C2",
]

DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "21_07_2020_Faulty_Daredevil_MultiClass_Sweep" / "20_07_21__07_00_27_SD.data"
DEFAULT_AIRCRAFT_ID = "20"
DEFAULT_TIME_SLICE = (400, 2600)
DEFAULT_MODE_FILTER = 2.0


class DualInputDataset(Dataset):
    def __init__(self, seq_inputs, gpgl_inputs, labels):
        self.seq_inputs = seq_inputs
        self.gpgl_inputs = gpgl_inputs
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return (self.seq_inputs[index], self.gpgl_inputs[index]), self.labels[index]


def patch_data_for_modern_pandas():
    if getattr(DATA, "_modern_pandas_patch_applied", False):
        return

    def combine_settings_dataframe_compat(self):
        settings = self.get_settings()
        frame = self.df_All.copy()
        frame[["m1", "m2", "add1", "add2"]] = np.nan

        if len(frame) == 0:
            return frame

        index_start = frame.index[0]
        for idx in range(len(settings.index)):
            row_idx = int(round(settings.index[idx] - index_start, 1) / self.sample_period)
            if row_idx < 0 or row_idx >= len(frame):
                continue
            row_label = frame.index[row_idx]
            frame.loc[row_label, ["m1", "m2", "add1", "add2"]] = [
                settings["m1"].iat[idx],
                settings["m2"].iat[idx],
                settings["add1"].iat[idx],
                settings["add2"].iat[idx],
            ]
        return frame

    def get_labelled_data_compat(self):
        frame = self.combine_settings_dataframe()
        if len(frame) > 0:
            first_index = frame.index[0]
            frame.loc[first_index, ["m1", "m2", "add1", "add2"]] = [1.0, 1.0, 0.0, 0.0]
        return frame.ffill()

    DATA.combine_settings_dataframe = combine_settings_dataframe_compat
    DATA.get_labelled_data = get_labelled_data_compat
    DATA._modern_pandas_patch_applied = True


patch_data_for_modern_pandas()


def iter_search_roots():
    module_dir = Path(__file__).resolve().parent
    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    runtime_dir = Path(main_file).resolve().parent if main_file else Path.cwd().resolve()
    cwd_dir = Path.cwd().resolve()

    roots = []
    for root in (runtime_dir, module_dir, runtime_dir.parent, module_dir.parent, cwd_dir, cwd_dir.parent):
        if root not in roots:
            roots.append(root)
    return roots


def file_contains_aircraft_messages(path, aircraft_id, max_lines=20000):
    pattern = re.compile(rf"^\S+\s+{re.escape(str(aircraft_id))}\s+[A-Z_]+")

    try:
        with Path(path).open("r", encoding="utf-8", errors="ignore") as handle:
            for line_index, line in enumerate(handle):
                if pattern.match(line):
                    return True
                if line_index + 1 >= max_lines:
                    break
    except OSError:
        return False

    return False


def resolve_data_path(path_text, aircraft_id):
    configured_path = Path(path_text)
    candidates = []
    seen = set()

    def add_candidate(candidate):
        candidate = Path(candidate)
        key = str(candidate)
        if key in seen:
            return
        seen.add(key)
        if candidate.exists() and candidate.is_file():
            candidates.append(candidate)

    for root in iter_search_roots():
        add_candidate(root / configured_path)

    file_name = configured_path.name
    for root in iter_search_roots():
        for base in (root / "data", root):
            if not base.exists() or not base.is_dir():
                continue
            try:
                for match in base.rglob(file_name):
                    add_candidate(match)
                    if len(candidates) >= 20:
                        break
            except OSError:
                continue
            if len(candidates) >= 20:
                break
        if len(candidates) >= 20:
            break

    for candidate in candidates:
        if file_contains_aircraft_messages(candidate, aircraft_id):
            if candidate != candidates[0]:
                print(f"Using fallback data file: {candidate}")
            return candidate

    if candidates:
        candidate_lines = "\n".join(f"  - {candidate}" for candidate in candidates[:10])
        raise ValueError(
            "Unable to find a usable Paparazzi data file.\n"
            f"Configured path: {path_text}\n"
            f"Aircraft id: {aircraft_id}\n"
            "Checked these existing candidates, but none contained matching flight messages:\n"
            f"{candidate_lines}"
        )

    raise FileNotFoundError(
        "Data file not found.\n"
        f"Configured path: {path_text}\n"
        "No matching file was found under the current runtime, module, or working-directory roots."
    )


def assign_multiclass_fault_labels(frame):
    frame = frame.copy()
    frame.columns = [str(column).strip() for column in frame.columns]
    frame = frame.assign(fault=0)

    cond1 = (frame["add1"] > 0.005) | (frame["add1"] < -0.005)
    cond2 = (frame["add2"] > 0.005) | (frame["add2"] < -0.005)
    cond3 = (frame["m1"] < 1.0) | (frame["m2"] < 1.0)
    frame.loc[cond1 | cond2 | cond3, "fault"] = 1

    for threshold, label in (
        (1.0, 2),
        (0.9, 3),
        (0.8, 4),
        (0.7, 5),
        (0.6, 6),
        (0.5, 7),
        (0.4, 8),
    ):
        frame.loc[frame["m2"] < threshold, "fault"] = label

    return frame


def build_time_windows(X, y, n_step=20):
    time_len, feature_count = X.shape
    if time_len <= n_step:
        raise ValueError(
            f"Not enough rows to build time history: got {time_len} rows with n_step={n_step}. "
            "Reduce n_step or provide more data after filtering."
        )

    windows = np.zeros((time_len - n_step, n_step, feature_count), dtype=np.float32)
    for end in range(n_step, time_len):
        windows[end - n_step] = X[end - n_step:end]

    return windows, y[n_step:]


def get_stratify_labels(y):
    y = np.asarray(y)
    if y.size == 0:
        return None
    _, counts = np.unique(y, return_counts=True)
    if counts.min() < 2:
        return None
    return y


def sample_training_pool(X, y, sample_size, random_state):
    total_samples = len(X)
    if total_samples == 0:
        raise ValueError("No samples are available after building the training pool.")

    if sample_size is None:
        return X, y

    if isinstance(sample_size, (int, np.integer)) and not isinstance(sample_size, bool):
        requested_size = int(sample_size)
        if requested_size <= 0:
            raise ValueError("sample_size must be a positive integer, a float in (0, 1], or None.")
        if requested_size >= total_samples:
            print(
                f"sample_size={requested_size} exceeds the available pool size {total_samples}; "
                "using the full pool instead."
            )
            return X, y
        train_size = requested_size
    else:
        requested_size = float(sample_size)
        if requested_size <= 0:
            raise ValueError("sample_size must be a positive integer, a float in (0, 1], or None.")
        if requested_size > 1.0:
            raise ValueError("sample_size as a float must be in the (0, 1] range.")
        if np.isclose(requested_size, 1.0):
            return X, y
        train_size = requested_size

    X_sampled, _, y_sampled, _ = train_test_split(
        X,
        y,
        train_size=train_size,
        random_state=random_state,
        stratify=get_stratify_labels(y),
    )
    return X_sampled, y_sampled


def push_layout_to_grid(pos, size):
    dist_mat = pdist(pos)
    scale = min(1.0 / dist_mat.min(), (size - 2) / (pos.max() - pos.min()))
    pos_grid = np.round(pos * scale).astype(int)
    pos_grid = pos_grid - pos_grid.min(axis=0) + [1, 1]

    mask = np.zeros((size, size), dtype=int)
    for point in pos_grid:
        mask[point[0], point[1]] += 1

    for _ in range(50):
        unique_pos, counts = np.unique(pos_grid, axis=0, return_counts=True)
        if counts.max() <= 1:
            break

        for overlap in unique_pos[counts > 1]:
            idx = np.argmin(cdist(pos_grid, [overlap]))
            row_down = max(overlap[0] - 1, 0)
            row_up = min(overlap[0] + 2, size)
            col_left = max(overlap[1] - 1, 0)
            col_right = min(overlap[1] + 2, size)
            nearby = mask[row_down:row_up, col_left:col_right]

            if nearby.min() == 0:
                target = np.unravel_index(np.argmin(nearby), nearby.shape)
                next_pos = target + np.array([row_down, col_left])
            else:
                empty_pos = np.argwhere(mask == 0)
                target = empty_pos[np.argmin(cdist(empty_pos, [overlap]))]
                direction = target - overlap
                next_pos = overlap + np.round(direction / np.linalg.norm(direction)).astype(int)

            pos_grid[idx] = next_pos
            mask[overlap[0], overlap[1]] -= 1
            mask[next_pos[0], next_pos[1]] += 1

    return pos_grid.astype(np.int64)


def build_uav_prior():
    feature_to_idx = {name: idx for idx, name in enumerate(FEATURE_COLUMNS)}
    prior = np.zeros((len(FEATURE_COLUMNS), len(FEATURE_COLUMNS)), dtype=np.float32)

    def add_edge(a, b, weight):
        i = feature_to_idx[a]
        j = feature_to_idx[b]
        prior[i, j] = weight
        prior[j, i] = weight

    add_edge("phi", "Gz", 0.9)
    add_edge("theta", "C2", 0.8)
    add_edge("Ax", "Az", 0.7)
    add_edge("C1", "C2", 0.7)
    add_edge("Gx", "C1", 0.6)
    add_edge("theta", "C1", 0.6)
    add_edge("Az", "Gy", 0.4)
    add_edge("theta", "Gx", 0.4)
    add_edge("Gx", "C2", 0.4)
    add_edge("Ay", "Az", 0.3)
    add_edge("airspeed", "C2", 0.3)
    add_edge("airspeed", "Gy", 0.2)
    add_edge("phi", "Ay", 0.2)
    add_edge("Ay", "Gz", 0.2)
    add_edge("airspeed", "C1", 0.2)

    np.fill_diagonal(prior, 0.0)
    return prior


class GraphPrior(nn.Module):
    def __init__(self, n_nodes, device, k=None, beta=0.8, bias=2.0, init_std=0.05):
        super().__init__()
        self.k = k
        self.beta = beta
        self.bias = bias
        self.W = nn.Parameter(torch.randn(n_nodes, n_nodes, device=device) * init_std)
        self.register_buffer("P", torch.tensor(build_uav_prior(), dtype=torch.float32, device=device))

    def symmetric_topk_mask(self, adj):
        if not self.k or self.k <= 0:
            return torch.ones_like(adj)

        k = min(self.k, adj.size(1))
        mask = torch.zeros_like(adj)
        _, indices = (adj + torch.rand_like(adj) * 0.01).topk(k, dim=1)
        mask.scatter_(1, indices, 1.0)
        mask = ((mask + mask.t()) > 0).float()
        return mask - torch.diag(torch.diag(mask))

    def forward(self):
        adj = 0.5 * (self.W + self.W.t())
        adj = F.softplus(adj + self.beta * self.P - self.bias)
        adj = adj - torch.diag(torch.diag(adj))

        if self.k and self.k > 0:
            adj = adj * self.symmetric_topk_mask(adj)
            adj = 0.5 * (adj + adj.t())
            adj = adj - torch.diag(torch.diag(adj))

        return adj


class GCLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, adj, X):
        adj = adj + torch.eye(adj.size(0), device=adj.device)
        hidden = self.linear(X)
        norm = adj.sum(1).pow(-0.5)
        return norm[None, :] * adj * norm[:, None] @ hidden


class GPGLGraphLearner(nn.Module):
    def __init__(
        self,
        n_nodes,
        window_size,
        n_hidden=1024,
        k=None,
        beta=0.8,
        bias=2.0,
        init_std=0.05,
        device="cpu",
    ):
        super().__init__()
        self.device = torch.device(device)
        self.graph = GraphPrior(
            n_nodes=n_nodes,
            device=self.device,
            k=k,
            beta=beta,
            bias=bias,
            init_std=init_std,
        )
        self.register_buffer("z", torch.ones(n_nodes, n_nodes, device=self.device) - torch.eye(n_nodes, device=self.device))
        self.conv1 = GCLayer(window_size, n_hidden)
        self.bn1 = nn.BatchNorm1d(n_nodes)
        self.conv2 = GCLayer(n_hidden, n_hidden)
        self.bn2 = nn.BatchNorm1d(n_nodes)
        self.fc = nn.Linear(n_hidden, 2)

    def adjacency(self):
        return self.graph() * self.z

    def forward(self, X):
        X = X.to(self.device)
        adj = self.adjacency()

        hidden = self.conv1(adj, X).relu()
        hidden = self.bn1(hidden)
        skip, _ = torch.min(hidden, dim=1)

        hidden = self.conv2(adj, hidden).relu()
        hidden = self.bn2(hidden)
        hidden, _ = torch.min(hidden, dim=1)

        return self.fc(hidden + skip)


def adjacency_to_layout(A, size=5):
    A = np.asarray(A, dtype=np.float32)
    A = 0.5 * (A + A.T)
    np.fill_diagonal(A, 0.0)
    if A.max() > 0:
        A = A / A.max()

    pos_dict = nx.spring_layout(nx.from_numpy_array(A), weight="weight", seed=42, dim=2)
    pos = np.array([pos_dict[i] for i in range(A.shape[0])], dtype=np.float32)
    pos = pos + 1e-6 * np.arange(len(pos), dtype=np.float32)[:, None]
    return push_layout_to_grid(pos.astype(np.float64), int(size))


def windows_to_gpgl_input(X, gpgl_coords, H=5, W=5):
    if torch.is_tensor(X):
        X = X.detach().cpu().numpy()

    X = np.asarray(X, dtype=np.float32)
    gpgl_coords = np.asarray(gpgl_coords, dtype=np.int64)
    if gpgl_coords.min() >= 1:
        gpgl_coords = gpgl_coords - 1

    grid = np.zeros((X.shape[0], X.shape[1], H, W), dtype=np.float32)
    for feature_idx, (row, col) in enumerate(gpgl_coords):
        grid[:, :, row, col] = X[:, :, feature_idx]

    mask = np.zeros((H, W), dtype=np.float32)
    mask[gpgl_coords[:, 0], gpgl_coords[:, 1]] = 1.0

    gpgl_input = np.zeros((X.shape[0], X.shape[1] + 1, H, W), dtype=np.float32)
    gpgl_input[:, :X.shape[1]] = grid
    gpgl_input[:, -1] = mask
    return gpgl_input


def to_gnn_windows(X):
    X = np.asarray(X, dtype=np.float32)
    return np.transpose(X, (0, 2, 1))


def summarize_graph(A, top_k_edges=5, active_threshold=1e-8):
    A = np.asarray(A, dtype=np.float32)
    A = 0.5 * (A + A.T)
    np.fill_diagonal(A, 0.0)

    n_nodes = A.shape[0]
    upper_mask = np.triu(np.ones_like(A, dtype=bool), k=1)
    upper_values = A[upper_mask]
    active_values = upper_values[upper_values > active_threshold]

    total_edges = int(n_nodes * (n_nodes - 1) / 2)
    active_edges = int(active_values.size)
    density = active_edges / total_edges if total_edges > 0 else 0.0

    if active_edges > 0:
        edge_mean = float(active_values.mean())
        edge_std = float(active_values.std())
        edge_min = float(active_values.min())
        edge_max = float(active_values.max())
    else:
        edge_mean = edge_std = edge_min = edge_max = 0.0

    degree = A.sum(axis=1)
    isolated_nodes = int(np.sum(degree <= active_threshold))
    symmetry_error = float(np.abs(A - A.T).max())
    spectral_radius = float(np.max(np.linalg.eigvalsh(A))) if n_nodes > 0 else 0.0

    graph = nx.from_numpy_array((A > active_threshold).astype(np.int32))
    connected_components = nx.number_connected_components(graph)

    edges = []
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if A[i, j] > active_threshold:
                edges.append((i, j, float(A[i, j])))
    edges.sort(key=lambda item: item[2], reverse=True)

    print("\n===== GPGL Graph A Summary =====")
    print(
        f"Nodes: {n_nodes} | Active edges: {active_edges}/{total_edges} | "
        f"Density: {density:.4f} | Connected components: {connected_components}"
    )
    print(
        f"Edge weights (active only): mean={edge_mean:.4f}, std={edge_std:.4f}, "
        f"min={edge_min:.4f}, max={edge_max:.4f}"
    )
    print(
        f"Node degree: mean={degree.mean():.4f}, std={degree.std():.4f}, "
        f"min={degree.min():.4f}, max={degree.max():.4f}, isolated={isolated_nodes}"
    )
    print(f"Symmetry error(max|A-A^T|): {symmetry_error:.6f} | Spectral radius: {spectral_radius:.4f}")
    if edges:
        print("Top edges:")
        for idx, (i, j, weight) in enumerate(edges[:top_k_edges], start=1):
            print(f"  {idx}. ({i}, {j}) -> {weight:.4f}")
    else:
        print("Top edges: none")


def fit_gpgl_layout(
    X_train,
    y_train,
    cache_path=None,
    force_retrain=False,
    window_size=20,
    n_epochs=40,
    batch_size=512,
    n_hidden=1024,
    k=None,
    lr=0.001,
    beta=0.8,
    bias=2.0,
    init_std=0.05,
    num_workers=0,
    device=None,
):
    if cache_path and cache_path.exists() and not force_retrain:
        print(f"Loading cached GPGL matrix from: {cache_path}")
        cache = np.load(cache_path)
        if "gpgl_coords" in cache:
            if "A" in cache:
                summarize_graph(cache["A"])
            return cache["gpgl_coords"].astype(np.int64)
        if "A" in cache:
            summarize_graph(cache["A"])
            return adjacency_to_layout(cache["A"], size=5)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train_gnn = to_gnn_windows(X_train)
    y_train = np.asarray(y_train, dtype=np.int64)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train_gnn), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = GPGLGraphLearner(
        n_nodes=X_train_gnn.shape[1],
        window_size=window_size,
        n_hidden=n_hidden,
        k=k,
        beta=beta,
        bias=bias,
        init_std=init_std,
        device=device,
    ).to(device)
    optimizer = Adam(model.parameters(), lr=lr)
    class_weight = torch.tensor([1, 1], dtype=torch.float32, device=device)

    model.train()
    for _ in range(n_epochs):
        for train_ts, train_label in train_loader:
            logits = model(train_ts)
            loss = F.cross_entropy(logits, train_label.to(device), weight=class_weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    final_A = model.adjacency().detach().cpu().numpy()
    summarize_graph(final_A)
    gpgl_coords = adjacency_to_layout(final_A, size=5)

    if cache_path:
        np.savez(cache_path, A=final_A, gpgl_coords=gpgl_coords)
        print(f"Saved GPGL matrix to: {cache_path}")

    return gpgl_coords


def build_gpgl_sets(
    X_train,
    y_train,
    X_val,
    X_test,
    gpgl_coords=None,
    cache_path=None,
    force_retrain=False,
    window_size=20,
    n_epochs=40,
    batch_size=512,
    n_hidden=1024,
    k=None,
    lr=0.001,
    beta=0.8,
    bias=2.0,
    init_std=0.05,
    num_workers=0,
    device=None,
):
    if gpgl_coords is None:
        gpgl_coords = fit_gpgl_layout(
            X_train=X_train,
            y_train=y_train,
            cache_path=cache_path,
            force_retrain=force_retrain,
            window_size=window_size,
            n_epochs=n_epochs,
            batch_size=batch_size,
            n_hidden=n_hidden,
            k=k,
            lr=lr,
            beta=beta,
            bias=bias,
            init_std=init_std,
            num_workers=num_workers,
            device=device,
        )

    return (
        windows_to_gpgl_input(X_train, gpgl_coords),
        windows_to_gpgl_input(X_val, gpgl_coords),
        windows_to_gpgl_input(X_test, gpgl_coords),
        gpgl_coords,
    )


def load_dataloaders(cfg):
    data_path = resolve_data_path(DEFAULT_DATA_PATH, DEFAULT_AIRCRAFT_ID)
    gpgl_cache_path = Path(cfg.gpgl_cache_path)
    if not gpgl_cache_path.is_absolute():
        gpgl_cache_path = PROJECT_ROOT / gpgl_cache_path

    print(f"Using data file: {data_path}")

    raw_data = DATA(str(data_path), DEFAULT_AIRCRAFT_ID, data_type="flight", sample_period=0.1)
    frame = raw_data.get_labelled_data()
    frame = frame.loc[DEFAULT_TIME_SLICE[0]:DEFAULT_TIME_SLICE[1]].copy()
    if len(frame) == 0:
        raise ValueError(
            f"Empty time slice selected: [{DEFAULT_TIME_SLICE[0]}:{DEFAULT_TIME_SLICE[1]}]. "
            "Please check the dataset time index or adjust the configured slice."
        )

    frame = assign_multiclass_fault_labels(frame)
    frame = frame[frame["mode"] == DEFAULT_MODE_FILTER]
    if len(frame) == 0:
        raise ValueError(f"No samples remain after applying mode == {DEFAULT_MODE_FILTER}.")

    X_all_raw = frame[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_all = frame["fault"].to_numpy(dtype=np.int64)
    X_all, y_all = build_time_windows(X_all_raw, y_all, n_step=int(cfg.n_step))

    split_seed = cfg.seed if cfg.data_split_seed is None else int(cfg.data_split_seed)

    X_gpgl_train_raw, _, y_gpgl_train_multiclass, _ = train_test_split(
        X_all,
        y_all,
        train_size=0.8,
        random_state=split_seed,
        stratify=get_stratify_labels(y_all),
    )
    y_gpgl_train = (y_gpgl_train_multiclass > 0).astype(np.int64)

    X_pool, X_test_raw, y_pool, y_test_raw = train_test_split(
        X_all,
        y_all,
        test_size=0.1,
        random_state=split_seed,
        stratify=get_stratify_labels(y_all),
    )

    X_sampled, y_sampled = sample_training_pool(
        X_pool,
        y_pool,
        sample_size=cfg.sample_size,
        random_state=split_seed,
    )

    X_train_raw, X_val_raw, y_train_raw, y_val_raw = train_test_split(
        X_sampled,
        y_sampled,
        train_size=0.7,
        test_size=0.3,
        random_state=split_seed,
        stratify=get_stratify_labels(y_sampled),
    )

    n_features = X_all.shape[-1]
    gpgl_scaler = preprocessing.StandardScaler()
    X_gpgl_train = gpgl_scaler.fit_transform(X_gpgl_train_raw.reshape(-1, n_features)).reshape(X_gpgl_train_raw.shape)
    gpgl_coords = fit_gpgl_layout(
        X_train=X_gpgl_train,
        y_train=y_gpgl_train,
        cache_path=gpgl_cache_path,
        force_retrain=bool(cfg.gpgl_force_retrain),
        window_size=int(cfg.n_step),
        n_epochs=int(cfg.gpgl_pretrain_epochs),
        batch_size=int(cfg.gpgl_batch_size),
        n_hidden=int(cfg.gpgl_n_hidden),
        k=cfg.gpgl_k,
        lr=float(cfg.gpgl_lr),
        beta=float(cfg.gpgl_beta),
        bias=float(cfg.gpgl_bias),
        init_std=float(cfg.gpgl_init_std),
        num_workers=cfg.num_workers,
    )

    scaler = preprocessing.StandardScaler()
    X_train = scaler.fit_transform(X_train_raw.reshape(-1, n_features)).reshape(X_train_raw.shape)
    X_val = scaler.transform(X_val_raw.reshape(-1, n_features)).reshape(X_val_raw.shape)
    X_test = scaler.transform(X_test_raw.reshape(-1, n_features)).reshape(X_test_raw.shape)

    y_train = y_train_raw.astype(np.int64)
    y_val = y_val_raw.astype(np.int64)
    y_test = y_test_raw.astype(np.int64)

    X_train_gpgl, X_val_gpgl, X_test_gpgl, _ = build_gpgl_sets(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        X_test=X_test,
        gpgl_coords=gpgl_coords,
        window_size=int(cfg.n_step),
        n_epochs=int(cfg.gpgl_pretrain_epochs),
        batch_size=int(cfg.gpgl_batch_size),
        n_hidden=int(cfg.gpgl_n_hidden),
        k=cfg.gpgl_k,
        lr=float(cfg.gpgl_lr),
        beta=float(cfg.gpgl_beta),
        bias=float(cfg.gpgl_bias),
        init_std=float(cfg.gpgl_init_std),
        num_workers=cfg.num_workers,
    )

    train_dataset = DualInputDataset(
        torch.FloatTensor(X_train),
        torch.FloatTensor(X_train_gpgl),
        torch.LongTensor(y_train),
    )
    val_dataset = DualInputDataset(
        torch.FloatTensor(X_val),
        torch.FloatTensor(X_val_gpgl),
        torch.LongTensor(y_val),
    )
    test_dataset = DualInputDataset(
        torch.FloatTensor(X_test),
        torch.FloatTensor(X_test_gpgl),
        torch.LongTensor(y_test),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader, test_loader
