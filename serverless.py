# serverless_rl_wandb.py
import random
import numpy as np
import wandb

# Initialize W&B project
wandb.init(project="dummy-serverless-rl", name="ai-pm-rollouts")

# Dummy environment simulating meeting outputs
def generate_mock_meeting(num_actions=5):
    return [{
        "priority": random.random(),
        "confidence": random.random(),
        "dup_score": random.random() * 0.5
    } for _ in range(num_actions)]

# Dummy agent: returns adjustments in [-1,1]
def dummy_agent(state):
    return np.random.uniform(-1, 1, size=len(state))

# Simulate reward calculation
def compute_reward(candidates, adjustments):
    factuality = novelty = actionability = priority_agreement = 0.0
    n = len(candidates)
    for c, adj in zip(candidates, adjustments):
        accepted = adj > 0
        factuality += c["confidence"] * (1.0 if accepted else 0.2)
        novelty += (1.0 - c["dup_score"]) if accepted else 0.1
        actionability += ((c["confidence"] + c["priority"]) / 2.0) * (1.0 if accepted else 0.1)
        desired_sign = 1.0 if c["priority"] > 0.5 else -1.0
        priority_agreement += max(0.0, 1.0 - abs(desired_sign - np.sign(adj if adj != 0 else -0.1)))
    factuality /= n
    novelty /= n
    actionability /= n
    priority_agreement /= n
    reward = 1.5*factuality + 1.0*novelty + 1.2*actionability + 1.3*priority_agreement
    reward += random.gauss(0, 0.02)
    return reward, {"factuality": factuality, "novelty": novelty,
                    "actionability": actionability, "priority_agreement": priority_agreement}

# Main loop: log rollouts to W&B (serverless style)
for episode in range(20):
    candidates = generate_mock_meeting()
    adjustments = dummy_agent(candidates)
    reward, signals = compute_reward(candidates, adjustments)

    # Log rollout to W&B
    wandb.log({
        "episode": episode,
        "reward": reward,
        "factuality": signals["factuality"],
        "novelty": signals["novelty"],
        "actionability": signals["actionability"],
        "priority_agreement": signals["priority_agreement"],
        "adjustments": adjustments.tolist()
    })

print("Dummy serverless RL rollouts logged to W&B!")
