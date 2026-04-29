"""
=============================================================================
ĐỒ ÁN TỐT NGHIỆP
Tên: Mô phỏng kiến trúc Node-Agent sử dụng học liên bang
     cho bài toán dự báo lưu lượng giao thông ngắn hạn
=============================================================================
PIPELINE HOÀN CHỈNH — 1 FILE DUY NHẤT
-----------------------------------------------------------------------------
Quy tắc đặt tên file JSON:
    data_reduce_YYYYMMDD_S.json  →  buổi Sáng  (6:30–7:30)
    data_reduce_YYYYMMDD_T.json  →  buổi Trưa  (12:00–13:00)
    data_reduce_YYYYMMDD_C.json  →  buổi Chiều (17:00–18:00)

Cấu trúc thư mục (ĐẶT TẤT CẢ FILE JSON CÙNG CẤP VỚI SCRIPT NÀY):
    project/
    ├── traffic_pipeline.py          ← script này
    ├── data_reduce_20260406_S.json
    ├── data_reduce_20260406_T.json
    ├── data_reduce_20260406_C.json
    ├── data_reduce_20260407_S.json
    ├── ... (tổng 15 file cho 5 ngày)
    └── output/
         ├── sang/                   ← kết quả buổi sáng
         ├── trua/                   ← kết quả buổi trưa
         ├── chieu/                  ← kết quả buổi chiều
         └── comparison_report.csv   ← so sánh 3 khung giờ

Cài đặt:
    pip install pandas numpy

Chạy:
    python traffic_pipeline.py

=============================================================================
"""

import csv
import glob
import json
import math
import os
import random
import time
from collections import defaultdict
from datetime import datetime

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# THAM SỐ TOÀN CỤC
# ─────────────────────────────────────────────────────────────────────────────

# ── Q-Learning ──
ALPHA    = 0.1      # learning rate
GAMMA    = 0.9      # discount factor
EPSILON  = 0.2      # tỉ lệ khám phá ban đầu
EPISODES = 500      # số vòng lặp huấn luyện

# ── Rời rạc hoá trạng thái ──
# congestion_ratio = currentSpeed / freeFlowSpeed ∈ [0, 1]
STATE_BINS   = [0.3, 0.5, 0.7, 1.01]   # ngưỡng phân chia
NUM_STATES   = len(STATE_BINS)           # 4 trạng thái
NUM_ACTIONS  = 4                         # dự báo 4 mức
STATE_LABELS = {0: "SEVERE", 1: "HIGH", 2: "MEDIUM", 3: "LOW"}

# ── Federated Learning ──
FL_ROUNDS    = 5    # số vòng giao tiếp
FL_LOCAL_STEPS = 2  # số bước fine-tune sau mỗi vòng

# ── Quy tắc tên file ──
SESSION_MAP = {"S": "sang", "T": "trua", "C": "chieu"}
SESSION_LABEL = {
    "sang":  "Buổi sáng (6:30–7:30)",
    "trua":  "Buổi trưa (12:00–13:00)",
    "chieu": "Buổi chiều (17:00–18:00)",
}


# =============================================================================
# PHẦN 1: TIỆN ÍCH CHUNG
# =============================================================================

def log(msg: str, indent: int = 0) -> None:
    prefix = "  " * indent
    print(f"{prefix}{msg}")


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    """Khoảng cách (km) giữa 2 toạ độ GPS."""
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1))
         * math.cos(math.radians(lat2))
         * math.sin(dlon / 2) ** 2)
    return R * 2 * math.asin(math.sqrt(a))


def congestion_to_state(ratio: float) -> int:
    """congestion_ratio → state id ∈ {0,1,2,3}."""
    for i, thr in enumerate(STATE_BINS):
        if ratio <= thr:
            return i
    return NUM_STATES - 1


def write_csv(rows: list[dict], path: str) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def safe_filename(name: str) -> str:
    """Chuyển tên segment thành tên file an toàn."""
    return name.replace(" ", "_").replace("/", "-")


# =============================================================================
# PHẦN 2: ĐỌC & PHÂN TÍCH JSON TOMTOM
# =============================================================================

def load_snapshots(json_paths: list[str]) -> list[dict]:
    """Đọc nhiều file JSON, trả về list snapshot."""
    snaps = []
    for p in json_paths:
        with open(p, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, list):
            snaps.extend(raw)
        else:
            snaps.append(raw)
    return snaps


def extract_records(snapshots: list[dict]) -> list[dict]:
    """
    Chuyển list snapshot → list bản ghi phẳng.
    Mỗi bản ghi = (timestamp, road, segment, các chỉ số).
    """
    records = []
    for snap in snapshots:
        ts_str = snap["snapshot_timestamp"]
        ts = datetime.strptime(ts_str, "%d/%m/%Y %H:%M:%S")
        unit = snap.get("unit", "KMPH")

        for road, rd in snap["flow_data"].items():
            direction = rd.get("direction", "")
            for seg, sd in rd["flow_data"].items():
                fsd = sd["flowSegmentData"]
                coords = fsd["coordinates"]["coordinate"]

                cur_speed  = fsd["currentSpeed"]
                free_speed = fsd["freeFlowSpeed"]
                congestion = cur_speed / free_speed if free_speed > 0 else 0.0
                delay_sec  = fsd["currentTravelTime"] - fsd["freeFlowTravelTime"]
                length_km  = haversine_km(
                    coords[0]["latitude"], coords[0]["longitude"],
                    coords[-1]["latitude"], coords[-1]["longitude"],
                )

                records.append({
                    "timestamp":          ts_str,
                    "timestamp_dt":       ts.isoformat(),
                    "date":               ts.strftime("%d/%m/%Y"),
                    "hour":               ts.hour,
                    "minute":             ts.minute,
                    "road":               road,
                    "segment":            seg,
                    "direction":          direction,
                    "frc":                fsd["frc"],
                    "unit":               unit,
                    "currentSpeed":       cur_speed,
                    "freeFlowSpeed":      free_speed,
                    "currentTravelTime":  fsd["currentTravelTime"],
                    "freeFlowTravelTime": fsd["freeFlowTravelTime"],
                    "congestion_ratio":   round(congestion, 4),
                    "delay_sec":          delay_sec,
                    "roadClosure":        int(fsd["roadClosure"]),
                    "confidence":         fsd["confidence"],
                    "length_km":          round(length_km, 4),
                    "start_lat":          coords[0]["latitude"],
                    "start_lon":          coords[0]["longitude"],
                    "end_lat":            coords[-1]["latitude"],
                    "end_lon":            coords[-1]["longitude"],
                })

    records.sort(key=lambda r: (r["timestamp_dt"], r["road"], r["segment"]))
    return records


def build_graph(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """
    Xây đồ thị từ danh sách segment.
    Node  = segment (đoạn đường có dữ liệu đo).
    Edge  = 2 node kết nối nếu cùng đường HOẶC điểm cuối gần nhau (≤2 km).
    """
    THRESHOLD_KM = 2.0

    seg_meta: dict[str, dict] = {}
    for r in records:
        seg = r["segment"]
        if seg not in seg_meta:
            seg_meta[seg] = {
                "node_id":   len(seg_meta),
                "segment":   seg,
                "road":      r["road"],
                "direction": r["direction"],
                "frc":       r["frc"],
                "length_km": r["length_km"],
                "start_lat": r["start_lat"],
                "start_lon": r["start_lon"],
                "end_lat":   r["end_lat"],
                "end_lon":   r["end_lon"],
            }

    nodes = sorted(seg_meta.values(), key=lambda x: x["node_id"])
    edges = []
    for i, u in enumerate(nodes):
        for j, v in enumerate(nodes):
            if i == j:
                continue
            if u["road"] == v["road"]:
                edge_type = "same_road"
            elif haversine_km(u["end_lat"], u["end_lon"],
                              v["start_lat"], v["start_lon"]) < THRESHOLD_KM:
                edge_type = "junction"
            else:
                continue
            edges.append({
                "src_id":      u["node_id"],
                "dst_id":      v["node_id"],
                "src_segment": u["segment"],
                "dst_segment": v["segment"],
                "edge_type":   edge_type,
            })
    return nodes, edges


# =============================================================================
# PHẦN 3: Q-LEARNING AGENT  : Tabular Q-Learning cơ bản
# =============================================================================

class QAgent:
    """Q-Learning Agent cho 1 node (segment)."""

    def __init__(self, node_id: str):
        self.node_id = node_id
        self.q_table = np.zeros((NUM_STATES, NUM_ACTIONS))
        self.epsilon  = EPSILON

    def choose_action(self, state: int) -> int:
        if random.random() < self.epsilon:
            return random.randint(0, NUM_ACTIONS - 1)
        return int(np.argmax(self.q_table[state]))

    def update(self, s: int, a: int, r: float, ns: int) -> None:
        """Bellman update: Q(s,a) ← Q(s,a) + α[r + γ·maxQ(s',a') - Q(s,a)]"""
        td = r + GAMMA * np.max(self.q_table[ns]) - self.q_table[s, a]
        self.q_table[s, a] += ALPHA * td

    @staticmethod
    def reward(predicted: int, actual: int) -> float:
        delta = abs(predicted - actual)
        return 1.0 if delta == 0 else -float(delta)

    def train(self, time_series: list[float]) -> dict:
        """Huấn luyện trên chuỗi congestion_ratio theo thời gian."""
        ep_rewards = []
        for _ in range(EPISODES):
            total = 0.0
            for t in range(len(time_series) - 1):
                s  = congestion_to_state(time_series[t])
                ns = congestion_to_state(time_series[t + 1])
                a  = self.choose_action(s)
                r  = self.reward(a, ns)
                self.update(s, a, r, ns)
                total += r
            self.epsilon = max(0.01, self.epsilon * 0.995)
            ep_rewards.append(total)

        # Đánh giá greedy
        preds = []
        for t in range(len(time_series) - 1):
            s  = congestion_to_state(time_series[t])
            a  = int(np.argmax(self.q_table[s]))
            ns = congestion_to_state(time_series[t + 1])
            preds.append(a == ns)

        acc = sum(preds) / len(preds) if preds else 0.0
        return {
            "accuracy":       round(acc, 4),
            "avg_reward_50":  round(float(np.mean(ep_rewards[-50:])), 4),
            "predictions":    preds,
        }

    def local_update_from_global(self, global_q: np.ndarray,
                                  time_series: list[float],
                                  steps: int = FL_LOCAL_STEPS) -> None:
        """Fine-tune từ Q-table toàn cục (dùng sau mỗi vòng FL)."""
        self.q_table = global_q.copy()
        for _ in range(steps):
            for t in range(len(time_series) - 1):
                s  = congestion_to_state(time_series[t])
                ns = congestion_to_state(time_series[t + 1])
                a  = int(np.argmax(self.q_table[s]))
                r  = self.reward(a, ns)
                self.update(s, a, r, ns)


# =============================================================================
# PHẦN 4: FEDERATED LEARNING : dùng FedAvg (McMahan 2017)
# =============================================================================

def fedavg(tables: dict[str, np.ndarray],
           weights: dict[str, float]) -> np.ndarray:
    """
    Federated Averaging (McMahan et al., 2017):
        Q_global = Σ_i  (n_i / Σ n_j) · Q_i
    """
    total = sum(weights.values())
    if total == 0:
        return np.zeros((NUM_STATES, NUM_ACTIONS))
    g = np.zeros((NUM_STATES, NUM_ACTIONS))
    for key, q in tables.items():
        g += (weights.get(key, 1.0) / total) * q
    return g


def evaluate(q_table: np.ndarray, time_series: list[float]) -> float:
    """Đánh giá accuracy của Q-table trên chuỗi thời gian (greedy)."""
    correct = 0
    n = len(time_series) - 1
    for t in range(n):
        s  = congestion_to_state(time_series[t])
        a  = int(np.argmax(q_table[s]))
        ns = congestion_to_state(time_series[t + 1])
        correct += a == ns
    return correct / n if n > 0 else 0.0


def run_federated(agents: dict[str, QAgent],
                  node_series: dict[str, list[float]],
                  seg_to_key: dict[str, str]) -> tuple[np.ndarray, list[float]]:
    """
    Chạy FL_ROUNDS vòng Federated Learning.
    Trả về (global_q_table, danh sách avg_accuracy mỗi vòng).
    """
    weights = {key: len(node_series[seg])
               for seg, key in seg_to_key.items()}
    round_accs = []

    for fl_round in range(1, FL_ROUNDS + 1):
        # Thu Q-table từ các node
        local_tables = {key: agents[key].q_table
                        for key in agents}

        # Tổng hợp FedAvg
        global_q = fedavg(local_tables, weights)

        # Phát lại và fine-tune cục bộ
        for seg, key in seg_to_key.items():
            agents[key].local_update_from_global(
                global_q, node_series[seg])

        # Đánh giá vòng này
        accs = [evaluate(agents[key].q_table, node_series[seg])
                for seg, key in seg_to_key.items()]
        avg_acc = float(np.mean(accs))
        round_accs.append(avg_acc)
        log(f"Round {fl_round}/{FL_ROUNDS}: avg accuracy = {avg_acc:.1%}", 2)

    return global_q, round_accs


# =============================================================================
# PHẦN 5: PIPELINE MỘT PHIÊN (1 KHUNG GIỜ)
# =============================================================================

def run_session(session_key: str,
                json_paths: list[str],
                out_dir: str) -> dict:
    """
    Chạy toàn bộ pipeline cho 1 khung giờ:
    JSON → records → Q-Learning → Federated Learning → lưu kết quả.

    Trả về dict thống kê để so sánh sau.
    """
    label = SESSION_LABEL[session_key]
    log(f"\n{'═'*60}")
    log(f"KHUNG GIỜ: {label}")
    log(f"Số file JSON: {len(json_paths)}")
    log(f"{'═'*60}")

    os.makedirs(out_dir, exist_ok=True)

    # ── 1. Đọc & chuyển đổi ──
    log("1. Đọc JSON & chuyển sang CSV...", 1)
    snapshots = load_snapshots(json_paths)
    records   = extract_records(snapshots)
    nodes, edges = build_graph(records)

    log(f"Snapshots  : {len(snapshots)}", 2)
    log(f"Bản ghi    : {len(records)}", 2)
    log(f"Nodes (đỉnh): {len(nodes)}", 2)
    log(f"Edges (cạnh): {len(edges)}", 2)

    write_csv(records, f"{out_dir}/traffic_data.csv")
    write_csv(nodes,   f"{out_dir}/graph_nodes.csv")
    write_csv(edges,   f"{out_dir}/graph_edges.csv")

    # ── 2. Chuỗi thời gian cho từng node ──
    node_series: dict[str, list[float]] = defaultdict(list)
    for r in records:
        node_series[r["segment"]].append(r["congestion_ratio"])
    for seg in node_series:
        # Đã sort theo timestamp_dt từ extract_records → giữ thứ tự
        pass

    # Map tên segment → key file an toàn
    seg_to_key = {seg: safe_filename(seg) for seg in node_series}

    # ── 3. Q-Learning cục bộ ──
    log("2. Q-Learning tại từng node...", 1)
    agents: dict[str, QAgent] = {}
    local_results = []

    for seg, key in sorted(seg_to_key.items()):
        ts = node_series[seg]
        if len(ts) < 2:
            log(f"SKIP {seg}: chỉ có {len(ts)} điểm", 2)
            continue

        agent = QAgent(node_id=seg)
        res   = agent.train(ts)
        agents[key] = agent

        log(f"[{seg[:35]:35s}] acc={res['accuracy']:.1%} "
            f"reward={res['avg_reward_50']:.2f} "
            f"T={len(ts)}", 2)
        local_results.append({
            "segment":         seg,
            "road":            records[0]["road"] if records else "",
            "num_timesteps":   len(ts),
            "accuracy_local":  res["accuracy"],
            "avg_reward_50":   res["avg_reward_50"],
        })

    # Lấy road đúng cho từng segment
    road_map = {r["segment"]: r["road"] for r in records}
    for row in local_results:
        row["road"] = road_map.get(row["segment"], "")

    avg_local_acc = float(np.mean([r["accuracy_local"] for r in local_results]))
    log(f"Accuracy cục bộ trung bình: {avg_local_acc:.1%}", 1)

    # ── 4. Federated Learning ──
    log("3. Federated Learning (FedAvg)...", 1)
    # Chỉ dùng các agent đã huấn luyện
    seg_to_key_trained = {seg: key for seg, key in seg_to_key.items()
                          if key in agents}
    global_q, round_accs = run_federated(
        agents, node_series, seg_to_key_trained)

    avg_fl_acc = round_accs[-1] if round_accs else 0.0
    log(f"Accuracy sau FL: {avg_fl_acc:.1%}", 1)

    # ── 5. Ghi kết quả ──
    # Q-tables
    qt_dir = f"{out_dir}/q_tables"
    os.makedirs(qt_dir, exist_ok=True)
    for key, agent in agents.items():
        np.save(f"{qt_dir}/{key}.npy", agent.q_table)
    np.save(f"{out_dir}/global_q_table.npy", global_q)

    # Bảng so sánh local vs FL
    comparison = []
    for seg, key in sorted(seg_to_key_trained.items()):
        acc_before = next((r["accuracy_local"] for r in local_results
                           if r["segment"] == seg), 0.0)
        acc_after  = evaluate(agents[key].q_table, node_series[seg])
        comparison.append({
            "segment":                  seg,
            "road":                     road_map.get(seg, ""),
            "num_timesteps":            len(node_series[seg]),
            "accuracy_before_fl":       round(acc_before, 4),
            "accuracy_after_fl":        round(acc_after, 4),
            "improvement":              round(acc_after - acc_before, 4),
            "state_label_dominant": STATE_LABELS[
                int(np.mean([congestion_to_state(v)
                             for v in node_series[seg]]) + 0.5)],
        })
    write_csv(comparison, f"{out_dir}/fl_comparison.csv")

    # Lịch sử vòng FL
    rounds_rows = [{"round": i + 1, "avg_accuracy": round(a, 4)}
                   for i, a in enumerate(round_accs)]
    write_csv(rounds_rows, f"{out_dir}/fl_rounds.csv")

    # Q-table toàn cục dạng JSON
    summary = {
        "session":          session_key,
        "session_label":    label,
        "num_nodes":        len(agents),
        "num_snapshots":    len(snapshots),
        "avg_accuracy_local": round(avg_local_acc, 4),
        "avg_accuracy_fl":    round(avg_fl_acc, 4),
        "improvement":        round(avg_fl_acc - avg_local_acc, 4),
        "fl_rounds":          FL_ROUNDS,
        "aggregation":        "FedAvg",
        "state_labels":       STATE_LABELS,
        "global_q_table":     global_q.tolist(),
    }
    with open(f"{out_dir}/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    log(f"Kết quả → {out_dir}/", 1)
    return summary


# =============================================================================
# PHẦN 6: BÁO CÁO SO SÁNH 3 KHUNG GIỜ
# =============================================================================

def write_comparison_report(summaries: dict[str, dict],
                             out_path: str) -> None:
    """Ghi bảng so sánh accuracy 3 khung giờ ra CSV."""
    rows = []
    for key in ["sang", "trua", "chieu"]:
        if key not in summaries:
            continue
        s = summaries[key]
        rows.append({
            "khung_gio":          SESSION_LABEL[key],
            "so_node":            s["num_nodes"],
            "so_snapshot":        s["num_snapshots"],
            "accuracy_local":     f"{s['avg_accuracy_local']:.1%}",
            "accuracy_sau_fl":    f"{s['avg_accuracy_fl']:.1%}",
            "cai_thien":          f"{s['improvement']:+.1%}",
            "nhan_xet":           _nhan_xet(s),
        })
    write_csv(rows, out_path)


def _nhan_xet(s: dict) -> str:
    imp = s["improvement"]
    acc = s["avg_accuracy_fl"]
    if imp > 0.05:
        return "FL cải thiện rõ rệt"
    elif imp > 0:
        return "FL cải thiện nhẹ"
    elif imp == 0:
        return "FL không đổi"
    elif acc >= 0.85:
        return "FL giảm nhẹ nhưng vẫn tốt"
    else:
        return "FL chưa hội tụ — cần thêm dữ liệu"


def print_final_report(summaries: dict[str, dict]) -> None:
    """In bảng so sánh ra console."""
    print(f"\n{'═'*70}")
    print("  BÁO CÁO SO SÁNH 3 KHUNG GIỜ")
    print(f"{'═'*70}")
    print(f"  {'Khung giờ':<32} {'Local':>8} {'Sau FL':>8} {'Δ':>7}  Nhận xét")
    print(f"  {'-'*64}")
    for key in ["sang", "trua", "chieu"]:
        if key not in summaries:
            continue
        s = summaries[key]
        label = SESSION_LABEL[key]
        print(f"  {label:<32} "
              f"{s['avg_accuracy_local']:>7.1%} "
              f"{s['avg_accuracy_fl']:>7.1%} "
              f"{s['improvement']:>+6.1%}  "
              f"{_nhan_xet(s)}")
    print(f"{'═'*70}\n")


# =============================================================================
# PHẦN 7: MAIN
# =============================================================================

def find_json_files() -> dict[str, list[str]]:
    """
    Tìm tất cả file JSON theo quy tắc:
        data_reduce_YYYYMMDD_S/T/C.json
    Trả về dict: {"sang": [...], "trua": [...], "chieu": [...]}
    """
    session_files: dict[str, list[str]] = {"sang": [], "trua": [], "chieu": []}

    # Tìm trong thư mục hiện tại
    for path in sorted(glob.glob("data_reduce_*.json")):
        fname = os.path.basename(path)
        # Lấy suffix: ký tự cuối trước .json, ví dụ _S, _T, _C
        parts = fname.replace(".json", "").split("_")
        if not parts:
            continue
        suffix = parts[-1].upper()   # "S", "T", hoặc "C"
        if suffix in SESSION_MAP:
            session_files[SESSION_MAP[suffix]].append(path)

    return session_files


def main():
    t_start = time.time()

    print(f"\n{'═'*70}")
    print("  TRAFFIC PIPELINE — Node-Agent Federated Learning")
    print("  Đồ án tốt nghiệp")
    print(f"{'═'*70}")

    # ── Tìm file JSON ──
    session_files = find_json_files()
    total_files   = sum(len(v) for v in session_files.values())

    if total_files == 0:
        print("\n[LỖI] Không tìm thấy file JSON nào!")
        print("Đặt các file data_reduce_YYYYMMDD_S/T/C.json")
        print("cùng thư mục với traffic_pipeline.py")
        return

    print(f"\nTìm thấy {total_files} file JSON:")
    for key in ["sang", "trua", "chieu"]:
        files = session_files[key]
        if files:
            dates = sorted(set(
                os.path.basename(f).split("_")[2] for f in files))
            print(f"  {SESSION_LABEL[key]}: {len(files)} file "
                  f"(ngày: {', '.join(dates)})")
        else:
            print(f"  {SESSION_LABEL[key]}: không có file")

    # ── Chạy từng khung giờ ──
    summaries: dict[str, dict] = {}
    for key in ["sang", "trua", "chieu"]:
        files = session_files[key]
        if not files:
            print(f"\n[SKIP] {SESSION_LABEL[key]}: không có file JSON")
            continue
        out_dir = f"output/{key}"
        summary = run_session(key, files, out_dir)
        summaries[key] = summary

    # ── Báo cáo so sánh ──
    if summaries:
        write_comparison_report(summaries, "output/comparison_report.csv")
        print_final_report(summaries)

    elapsed = time.time() - t_start
    print(f"Tổng thời gian chạy: {elapsed:.1f}s")
    print(f"\nCác file đầu ra:")
    for key in ["sang", "trua", "chieu"]:
        if key in summaries:
            print(f"  output/{key}/traffic_data.csv     — dữ liệu giao thông")
            print(f"  output/{key}/graph_nodes.csv      — đỉnh đồ thị")
            print(f"  output/{key}/graph_edges.csv      — cạnh đồ thị")
            print(f"  output/{key}/fl_comparison.csv    — local vs FL")
            print(f"  output/{key}/fl_rounds.csv        — tiến trình FL")
            print(f"  output/{key}/global_q_table.npy   — Q-table toàn cục")
            print(f"  output/{key}/summary.json         — tổng kết")
    print(f"  output/comparison_report.csv      — so sánh 3 khung giờ")
    print()


if __name__ == "__main__":
    main()