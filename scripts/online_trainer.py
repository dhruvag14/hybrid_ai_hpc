import os
import csv
import torch
import torch.nn as nn
import torch.optim as optim
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '../ai_models'))
from rl_agent import ACTION_NAMES, N_ACTIONS, STATE_DIM, LoadBalancingPPOAgent

# Experience rows written by src/ai_engine.cpp (rank 0). Every value is
# measured: state (STATE_DIM values, D-053), action (0 greedy plan, 1 diffusion
# plan, 2 single move, 3 approximate, 4 none), next state, cycle time when the
# decision was taken, mean cycle time until the next decision, mean measured
# approximation error / error limit.
COLS = ([f's{i}' for i in range(STATE_DIM)] + ['action'] + [f'n{i}' for i in range(STATE_DIM)]
        + ['t_before', 't_after', 'err_after', 'episode'])
REWARD_WINDOW = 5     # decisions over which an action's outcome is measured (D-054)


def compute_reward(row, window):
    """Reward from measured outcomes only (D-033, D-054): +10 x relative
    reduction of the step time, minus 2.5 x the measured approximation error
    relative to the limit (capped at 2x). The outcome is averaged over the
    next REWARD_WINDOW decisions of the same run: a migration costs time at
    once and pays off over the following steps, so a one-step reward taught
    the agent to do nothing."""
    t_after = sum(r['t_after'] for r in window) / len(window)
    err = sum(r['err_after'] for r in window) / len(window)
    speedup = (row['t_before'] - t_after) / row['t_before'] if row['t_before'] > 0 else 0.0
    return 10.0 * speedup - 2.5 * min(err, 2.0)


def parse_row(parts):
    """One experience row -> dict, or None (malformed or old-format rows)."""
    if not parts or len(parts) < len(COLS):
        return None
    try:
        row = dict(zip(COLS, (float(v) for v in parts[:len(COLS)])))
        row['action'] = int(row['action'])
        return row
    except ValueError:
        return None


def load_experience(path):
    """Load experience.csv using stdlib csv. Returns list-of-dicts or None."""
    rows = []
    with open(path, 'r', newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        first = next(reader, None)
        if first is None:
            return None
        # First row is the header (or data in hand-made files)
        if first[0].strip().lower() != COLS[0]:
            row = parse_row(first)
            if row:
                rows.append(row)
        for parts in reader:
            row = parse_row(parts)
            if row:
                rows.append(row)
    return rows if rows else None


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def embed_onnx_weights(path):
    """Rewrite an ONNX file with all tensors inline.

    Newer torch exporters write weights to a side file (<name>.onnx.data) that
    the next export overwrites in place, while the simulator may be loading
    the live model. A single self-contained file can be swapped atomically.
    """
    try:
        import onnx
    except ImportError:
        return
    model = onnx.load(path)  # pulls in any external data next to the file
    onnx.save_model(model, path, save_as_external_data=False)
    data_file = path + ".data"
    if os.path.exists(data_file):
        os.remove(data_file)


def train_online():
    experience_path = os.path.join(PROJECT_ROOT, "results", "experience.csv")
    if not os.path.exists(experience_path):
        print("No experience.csv found. Skipping online training.")
        return

    try:
        data = load_experience(experience_path)
    except Exception as e:
        print(f"Error reading experience.csv: {e}")
        return

    if data is None or len(data) < 2:
        print("Not enough experience. Skipping online training.")
        return

    # Attach rewards
    for k, row in enumerate(data):
        window = [r for r in data[k:k + REWARD_WINDOW] if r['episode'] == row['episode']]
        row['reward'] = compute_reward(row, window)

    agent = LoadBalancingPPOAgent()
    weights_path = os.path.join(PROJECT_ROOT, "ai_models", "rl_agent_weights.pth")
    if os.path.exists(weights_path):
        try:
            agent.load_state_dict(torch.load(weights_path, weights_only=True))
        except TypeError:
            agent.load_state_dict(torch.load(weights_path))

    # One-step actor-critic (advantage policy gradient) on the logged
    # transitions: a few small epochs per trigger, advantage = normalised
    # reward - critic value (DECISION_LOG D-023). Not PPO despite the class name.
    optimizer = optim.Adam(agent.parameters(), lr=3e-4)
    EPOCHS = 10

    states = torch.tensor([[r[f's{i}'] for i in range(STATE_DIM)] for r in data], dtype=torch.float32)
    actions = torch.tensor([r['action'] for r in data], dtype=torch.long)
    rewards = torch.tensor([r['reward'] for r in data], dtype=torch.float32)

    # Normalize rewards
    if rewards.std() > 0:
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-8)

    for _ in range(EPOCHS):
        optimizer.zero_grad()
        logits, values = agent.evaluate(states)
        values = values.squeeze(-1)

        critic_loss = nn.MSELoss()(values, rewards)
        advantages = (rewards - values).detach()
        dist = torch.distributions.Categorical(logits=logits)
        log_probs = dist.log_prob(actions)
        actor_loss = -(log_probs * advantages).mean()
        entropy = dist.entropy().mean()
        loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy

        loss.backward()
        optimizer.step()

    print(f"[Online Learning] Trained on {len(data)} samples. Loss: {loss.item():.4f}")

    tmp_weights = weights_path + ".tmp"
    torch.save(agent.state_dict(), tmp_weights)
    os.replace(tmp_weights, weights_path)
    print(f"[Online Learning] Updated raw PyTorch weights at {weights_path}.")

    agent.eval()
    dummy_input = torch.zeros(1, STATE_DIM)

    project_root = PROJECT_ROOT
    temp_onnx = os.path.join(project_root, "ai_models", "rl_agent_temp.onnx")
    final_onnx = os.path.join(project_root, "ai_models", "rl_agent.onnx")

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exported = False
        try:
            torch.onnx.export(
                agent, dummy_input, temp_onnx,
                export_params=True, opset_version=14, dynamo=False,
                do_constant_folding=True,
                input_names=['state'], output_names=['action']
            )
            exported = True
        except TypeError:
            try:
                torch.onnx.export(
                    agent, dummy_input, temp_onnx,
                    export_params=True, opset_version=11,
                    do_constant_folding=True,
                    input_names=['state'], output_names=['action']
                )
                exported = True
            except Exception as e_inner:
                print(f"[Online Learning] Warning: Legacy ONNX export failed: {e_inner}")
        except Exception as e:
            print(f"[Online Learning] Warning: Primary ONNX export failed: {e}")
            try:
                torch.onnx.export(
                    agent, dummy_input, temp_onnx,
                    export_params=True, opset_version=11,
                    input_names=['state'], output_names=['action']
                )
                exported = True
            except Exception as e2:
                print(f"[Online Learning] Fallback ONNX export also failed: {e2}")

    if exported and os.path.exists(temp_onnx):
        embed_onnx_weights(temp_onnx)
        # Atomic swap: the simulator's mtime-based reload sees either the old
        # file or the complete new one, never a partial write.
        os.replace(temp_onnx, final_onnx)
        print(f"[Online Learning] Exported updated ONNX model to {final_onnx}")
    else:
        print("[Online Learning] Notice: Retaining active ONNX model for this cycle.")

    # Number of online updates this campaign: the simulator's guided
    # exploration decays with it (D-054).
    counter = os.path.join(project_root, "ai_models", "rl_updates.txt")
    try:
        n_prev = int(open(counter).read().strip() or 0)
    except (OSError, ValueError):
        n_prev = 0
    tmp_counter = counter + ".tmp"
    with open(tmp_counter, "w") as cf:
        cf.write(str(n_prev + 1))
    os.replace(tmp_counter, counter)

    # Record learning history
    import datetime
    history_file = os.path.join(project_root, "results", "online_learning_history.csv")
    ts = datetime.datetime.now().isoformat()
    counts = [sum(1 for r in data if r['action'] == a) for a in range(N_ACTIONS)]
    mean_rew = sum(r['reward'] for r in data) / len(data)

    header_needed = not os.path.exists(history_file)
    with open(history_file, "a", newline='', encoding='utf-8') as hf:
        if header_needed:
            hf.write("timestamp,samples,total_loss,actor_loss,critic_loss,entropy,mean_reward,"
                     + ",".join(f"act_{n}" for n in ACTION_NAMES) + "\n")
        hf.write(f"{ts},{len(data)},{loss.item():.6f},{actor_loss.item():.6f},{critic_loss.item():.6f},"
                 f"{entropy.item():.6f},{mean_rew:.4f}," + ",".join(str(c) for c in counts) + "\n")

    # Rolling buffer — keep last 5000 rows. Written to a temp file and swapped
    # in, because the simulator keeps appending to experience.csv meanwhile.
    # Rows appended between our read and the swap are dropped (acceptable for
    # a rolling buffer); a truncated half-written file is not.
    if len(data) > 5000:
        data = data[-5000:]
        tmp_exp = experience_path + ".tmp"
        with open(tmp_exp, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(COLS)
            for row in data:
                writer.writerow([row[c] for c in COLS])
        os.replace(tmp_exp, experience_path)


if __name__ == "__main__":
    train_online()
