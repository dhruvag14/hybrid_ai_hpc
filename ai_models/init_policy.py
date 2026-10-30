"""
init_policy.py
==============
Write a NEUTRAL starting policy for the hybrid-ai balancer:
uniform action probabilities over the five strategies (greedy plan,
diffusion plan, single move, approximate, no action; D-053) and a zero value
estimate, for every state.

The previous starting point was pre-trained on a synthetic Python
environment (offline_trainer.py, retired 2026-10-22, DECISION_LOG D-033), so
the agent began with assumptions that were never measured. With a neutral
start, everything the policy learns comes from measured outcomes on the
cluster (online_trainer.py).

    python ai_models/init_policy.py      (needs torch + onnx)

Outputs ai_models/rl_agent_weights.pth and a self-contained
ai_models/rl_agent.onnx (input "state" [1,STATE_DIM], output "action" [1,N_ACTIONS]).
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rl_agent import N_ACTIONS, STATE_DIM, LoadBalancingPPOAgent  # noqa: E402


def main():
    torch.manual_seed(0)
    agent = LoadBalancingPPOAgent()
    with torch.no_grad():
        # Hidden layers keep their random init (so learning can break the
        # symmetry); the heads are zeroed so every state starts uniform.
        agent.actor_head.weight.zero_()
        agent.actor_head.bias.zero_()
        agent.critic_head.weight.zero_()
        agent.critic_head.bias.zero_()
    agent.eval()

    weights = os.path.join(HERE, "rl_agent_weights.pth")
    torch.save(agent.state_dict(), weights)

    onnx_path = os.path.join(HERE, "rl_agent.onnx")
    tmp = onnx_path + ".tmp.onnx"
    torch.onnx.export(agent, torch.zeros(1, STATE_DIM), tmp, export_params=True, opset_version=14,
                      dynamo=False, do_constant_folding=True,
                      input_names=["state"], output_names=["action"])
    try:
        import onnx
        model = onnx.load(tmp)
        onnx.save_model(model, tmp, save_as_external_data=False)
    except ImportError:
        pass
    if os.path.exists(tmp + ".data"):
        os.remove(tmp + ".data")
    os.replace(tmp, onnx_path)

    with torch.no_grad():
        p = torch.softmax(agent(torch.rand(5, STATE_DIM)), dim=1)
    print(f"probabilities for 5 random states (should all be 1/{N_ACTIONS}):")
    print(p.numpy().round(4))
    print(f"wrote {weights}\nwrote {onnx_path}")


if __name__ == "__main__":
    main()
