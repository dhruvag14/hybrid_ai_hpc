import torch
import torch.nn as nn
import torch.nn.functional as F

# Must match RL_STATE_DIM / RL_ACTIONS in src/ai_engine.h (D-053).
STATE_DIM = 7     # imbalance, transfer, error/limit, resolution, predicted net: greedy, diffusion, approx
N_ACTIONS = 5     # greedy plan, diffusion plan, single move, approximate, none
ACTION_NAMES = ["greedy", "diffusion", "single", "approx", "none"]


class LoadBalancingPPOAgent(nn.Module):
    """
    Proximal Policy Optimization (PPO) Actor-Critic Agent.
    """
    def __init__(self, state_dim=STATE_DIM, action_dim=N_ACTIONS):
        super(LoadBalancingPPOAgent, self).__init__()
        
        # Shared feature extractor
        self.fc1 = nn.Linear(state_dim, 32)
        self.fc2 = nn.Linear(32, 32)
        
        # Actor head (Policy)
        self.actor_head = nn.Linear(32, action_dim)
        
        # Critic head (Value function)
        self.critic_head = nn.Linear(32, 1)

    def forward(self, state):
        # C++ libtorch calls forward(). Returns logits so argmax(1) works!
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.actor_head(x)

    def evaluate(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        logits = self.actor_head(x)
        value = self.critic_head(x)
        return logits, value

    def get_best_action(self, state):
        with torch.no_grad():
            logits = self.forward(state)
            return torch.argmax(logits, dim=1).item()

if __name__ == "__main__":
    agent = LoadBalancingPPOAgent()
    print(agent)
    state = torch.zeros(1, STATE_DIM)
    print("action for a zero state:", ACTION_NAMES[agent.get_best_action(state)])
