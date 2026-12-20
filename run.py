import gymnasium as gym
FULL = False
import math
import numpy as np
from collections import deque
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


class QLearningAgent:
    def __init__(
        self,
        env,
        buckets=(40, 40),
        alpha=0.05,
        gamma=0.99,
        epsilon_strategy='exponential',
        episodes=100000,
        seed=400
    ):
        self.env = env
        self.buckets = buckets
        self.alpha = alpha
        self.gamma = gamma
        self.episodes = episodes
        self.epsilon_strategy = epsilon_strategy
        self.seed = seed

        self.rng = np.random.default_rng(seed)
        self.env.action_space.seed(seed)

        self.lower_bounds = self.env.observation_space.low
        self.upper_bounds = self.env.observation_space.high

        self.Q_table = np.zeros(self.buckets + (self.env.action_space.n,))
        self.visit_counts = np.zeros(self.buckets)

        self.threshold = self.env.spec.reward_threshold
        print('threshold:', self.threshold)

    def reset_env(self, episode=0):
        reset_result = self.env.reset(seed=self.seed + episode)

        if isinstance(reset_result, tuple):
            obs = reset_result[0]
        else:
            obs = reset_result

        return obs

    def discretize_state(self, obs):
        """
        Convert continuous observation to a discrete state.
        Maps each continuous dimension to a bucket index using linear scaling.
        """
        state = []
        for i in range(len(obs)):
            ratio = (obs[i] - self.lower_bounds[i]) / (
                self.upper_bounds[i] - self.lower_bounds[i]
            )
            bucket_idx = int(ratio * self.buckets[i])
            bucket_idx = np.clip(bucket_idx, 0, self.buckets[i] - 1)
            state.append(bucket_idx)
        return tuple(state)

    def choose_action(self, state, epsilon):
        """
        Select an action using epsilon-greedy policy.
        - With probability epsilon: random action (exploration)
        - Otherwise: greedy action argmax Q(s, a) (exploitation)
        """
        if self.rng.random() < epsilon:
            return self.env.action_space.sample()
        else:
            return int(np.argmax(self.Q_table[state]))

    def get_epsilon(self, episode):
        """
        Return epsilon for current episode based on chosen decay strategy.
        All strategies decay from 1.0 to a minimum of 0.01.
        """
        min_epsilon = 0.01
        max_epsilon = 1.0

        if self.epsilon_strategy == 'constant':
            return 0.1

        elif self.epsilon_strategy == 'linear':
            epsilon = max_epsilon - (max_epsilon - min_epsilon) * (episode / self.episodes)
            return max(epsilon, min_epsilon)

        elif self.epsilon_strategy == 'logarithmic':
            epsilon = max_epsilon / math.log(episode + math.e)
            return max(epsilon, min_epsilon)

        elif self.epsilon_strategy == 'exponential':
            decay_rate = 5.0 / self.episodes  
            epsilon = max_epsilon * math.exp(-decay_rate * episode)
            return max(epsilon, min_epsilon)

        else:
            return min_epsilon

    def train(self):
        """
        Train the Q-learning agent.
        Runs training loop for self.episodes episodes, updating Q-table each step.
        Stops early if average reward exceeds the environment threshold.
        """
        scores_window = deque(maxlen=100)

        scores_array = []
        avg_scores_array = []
        epsilons_array = []
        shaped_scores_array = []

        for episode in range(self.episodes):
            obs = self.reset_env(episode)
            state = self.discretize_state(obs)

            epsilon = self.get_epsilon(episode)

            done = False
            total_env_reward = 0.0 

            while not done:
                action = self.choose_action(state, epsilon)

                step_result = self.env.step(action)
                if len(step_result) == 4:
                    next_obs, reward, done, _ = step_result
                else:
                    next_obs, reward, terminated, truncated, _ = step_result
                    done = terminated or truncated

                next_state = self.discretize_state(next_obs)

                self.visit_counts[next_state] += 1

                best_next_q = np.max(self.Q_table[next_state])
                td_target = reward + self.gamma * best_next_q * (not done)
                td_error = td_target - self.Q_table[state][action]
                self.Q_table[state][action] += self.alpha * td_error

                total_env_reward += reward
                state = next_state

            scores_array.append(total_env_reward)
            shaped_scores_array.append(total_env_reward)  # Same as env reward here
            scores_window.append(total_env_reward)
            epsilons_array.append(epsilon)

            avg = np.mean(scores_window)
            avg_scores_array.append(avg)

            if (episode + 1) % 10000 == 0:
                print(f'Episode {episode+1:6d} | Avg Score: {avg:7.2f} | Epsilon: {epsilon:.4f}')

            if self.threshold is not None and avg >= self.threshold and len(scores_window) == 100:
                print(f'\nEnvironment solved at episode {episode+1}! Avg score: {avg:.2f}')
                break

        return scores_array, avg_scores_array, epsilons_array, shaped_scores_array

    def evaluate(self, episodes=100):
        """
        Evaluate the trained agent without any exploration (epsilon=0).
        The agent always selects the greedy action: argmax Q(s, a).
        Returns a list of total rewards for each evaluation episode.
        """
        eval_scores = []

        for episode in range(episodes):
            obs = self.reset_env(episode + self.episodes + 1000)  # Different seeds from training
            state = self.discretize_state(obs)
            done = False
            total_reward = 0.0

            while not done:
                action = int(np.argmax(self.Q_table[state]))

                step_result = self.env.step(action)
                if len(step_result) == 4:
                    next_obs, reward, done, _ = step_result
                else:
                    next_obs, reward, terminated, truncated, _ = step_result
                    done = terminated or truncated

                state = self.discretize_state(next_obs)
                total_reward += reward

            eval_scores.append(total_reward)

        return eval_scores


env = gym.make('MountainCar-v0')

visual_agent = QLearningAgent(
    env, 
    buckets=(40, 40), 
    epsilon_strategy='exponential', 
    episodes=500000 if FULL else 40,
    seed=400)


scores, avg_scores, epsilons, shaped_scores = visual_agent.train()


fig, axes = plt.subplots(2, 1, figsize=(14, 10))

# Plot 1: Episode rewards + moving average
ax1 = axes[0]
ax1.plot(scores, alpha=0.3, color='steelblue', label='Episode Reward')
ax1.plot(avg_scores, color='darkorange', linewidth=2, label='100-Episode Moving Avg')
if visual_agent.threshold is not None:
    ax1.axhline(y=visual_agent.threshold, color='green', linestyle='--', label=f'Threshold ({visual_agent.threshold})')
ax1.set_xlabel('Episode')
ax1.set_ylabel('Reward')
ax1.set_title('Training Rewards Over Episodes')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: Epsilon decay
ax2 = axes[1]
ax2.plot(epsilons, color='crimson', linewidth=1)
ax2.set_xlabel('Episode')
ax2.set_ylabel('Epsilon')
ax2.set_title('Epsilon Decay Over Episodes')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_curves.png', dpi=150, bbox_inches='tight')
plt.show()


eval_scores = visual_agent.evaluate(episodes=100)

print("Evaluation without exploration")
print("Mean evaluation score:", np.mean(eval_scores))
print("Best evaluation score:", np.max(eval_scores))
print("Worst evaluation score:", np.min(eval_scores))


def plot_training_result(scores, avg_scores, epsilons, title):
    """
    Plot training performance: episode rewards, moving average, and epsilon decay.
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 9))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    # plot 1: Rewards
    axes[0].plot(scores, alpha=0.25, color='steelblue', label='Episode Reward')
    axes[0].plot(avg_scores, color='darkorange', linewidth=2, label='100-Ep Moving Avg')
    axes[0].axhline(y=-110, color='green', linestyle='--', linewidth=1.5, label='Solve Threshold (-110)')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Reward')
    axes[0].set_title('Episode Rewards & Moving Average')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # plot 2: Epsilon
    axes[1].plot(epsilons, color='crimson', linewidth=1)
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Epsilon')
    axes[1].set_title('Epsilon Schedule')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    safe_title = title.replace(':','').replace(' ', '_').replace('/', '_')
    plt.savefig(f'plot_{safe_title}.png', dpi=120, bbox_inches='tight')
    plt.show()


def run_epsilon_experiments(episodes=100000, buckets=(40, 40), seed=400):
    """
    Run experiments comparing 4 epsilon decay strategies:
    constant, linear, logarithmic, exponential.
    Trains an agent for each strategy, plots individual results,
    and creates a final comparison plot.
    """
    strategies = ['constant', 'linear', 'logarithmic', 'exponential']
    results = {}

    print("--- Running Epsilon Strategy Experiments ---")

    for strategy in strategies:
        print(f"\nTraining with strategy: {strategy}")
        env = gym.make('MountainCar-v0')
        agent = QLearningAgent(
            env,
            buckets=buckets,
            epsilon_strategy=strategy,
            episodes=episodes,
            seed=seed
        )
        sc, avg_sc, eps, _ = agent.train()
        env.close()

        results[strategy] = {
            'scores': sc,
            'avg_scores': avg_sc,
            'epsilons': eps,
            'agent': agent
        }

        plot_training_result(sc, avg_sc, eps, f'Strategy: {strategy}')

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    colors = ['steelblue', 'darkorange', 'green', 'purple']

    for i, strategy in enumerate(strategies):
        axes[0].plot(results[strategy]['avg_scores'], label=strategy, color=colors[i], linewidth=1.5)
        axes[1].plot(results[strategy]['epsilons'], label=strategy, color=colors[i], linewidth=1.5)

    axes[0].axhline(y=-110, color='red', linestyle='--', linewidth=1, label='Threshold')
    axes[0].set_title('Comparison: Moving Average Reward (all strategies)')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Avg Reward (100-ep)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title('Comparison: Epsilon Schedule (all strategies)')
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Epsilon')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle('Epsilon Strategy Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('epsilon_strategy_comparison.png', dpi=120, bbox_inches='tight')
    plt.show()

    return results


def run_bucket_experiments(episodes=100000, seed=400):
    """
    Compare the effect of discretization granularity:
    small grid (5x5) vs large grid (100x100).
    """
    grids = [(5, 5), (100, 100)]
    results = {}

    print("\n--- Running Discretization Bucket Experiments ---")

    for grid in grids:
        print(f"\nTraining with grid: {grid}")
        env = gym.make('MountainCar-v0')
        agent = QLearningAgent(
            env,
            buckets=grid,
            epsilon_strategy='exponential',
            episodes=episodes,
            seed=seed
        )
        sc, avg_sc, eps, _ = agent.train()
        env.close()

        results[str(grid)] = {
            'scores': sc,
            'avg_scores': avg_sc,
            'epsilons': eps,
            'agent': agent
        }

        plot_training_result(sc, avg_sc, eps, f'Buckets: {grid}')

    # Comparison plot
    plt.figure(figsize=(12, 5))
    colors = ['steelblue', 'darkorange']
    for i, grid in enumerate(grids):
        plt.plot(results[str(grid)]['avg_scores'], label=f'Grid {grid}', color=colors[i], linewidth=1.5)
    plt.axhline(y=-110, color='red', linestyle='--', linewidth=1, label='Threshold (-110)')
    plt.title('Comparison: Different Discretization Bucket Sizes')
    plt.xlabel('Episode')
    plt.ylabel('Avg Reward (100-ep Moving Avg)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('bucket_comparison.png', dpi=120, bbox_inches='tight')
    plt.show()

    return results


epsilon_results = run_epsilon_experiments(
    episodes=100000 if FULL else 15,
    buckets=(40, 40),
    seed=400
)


bucket_results = run_bucket_experiments(
    episodes=100000 if FULL else 15,
    seed=400
)


def plot_value_function(agent):
    """
    Plot the learned state-value function V(s) = max_a Q(s, a) as a 3D surface.
    Only plots states that have been visited at least a few times during training.
    Unvisited states are shown as NaN (transparent gaps in the surface).
    """
    n_pos, n_vel = agent.buckets

    V = np.max(agent.Q_table, axis=2) 

    visit_threshold = 3
    V_masked = V.copy().astype(float)
    V_masked[agent.visit_counts < visit_threshold] = np.nan

    pos_low, vel_low = agent.lower_bounds
    pos_high, vel_high = agent.upper_bounds
    positions = np.linspace(pos_low, pos_high, n_pos)
    velocities = np.linspace(vel_low, vel_high, n_vel)

    Pos, Vel = np.meshgrid(positions, velocities, indexing='ij')

    # 3D surface plot
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    surf = ax.plot_surface(
        Pos, Vel, V_masked,
        cmap='viridis',
        edgecolor='none',
        alpha=0.9
    )

    ax.set_xlabel('Position', fontsize=11)
    ax.set_ylabel('Velocity', fontsize=11)
    ax.set_zlabel('V(s) = max_a Q(s,a)', fontsize=11)
    ax.set_title('Learned Value Function V(s)\n(NaN = unvisited states)', fontsize=13)

    fig.colorbar(surf, ax=ax, shrink=0.5, label='V(s)')
    plt.tight_layout()
    plt.savefig('value_function_3d.png', dpi=150, bbox_inches='tight')
    plt.show()
    print(f"States visited: {np.sum(agent.visit_counts >= visit_threshold)} / {n_pos * n_vel}")


plot_value_function(visual_agent)


class ShapedCarAgent:
    def __init__(self, env, buckets=(40, 40), alpha=0.1, gamma=0.99, episodes=2000, mode='original', seed=400):
        self.env = env
        self.buckets = buckets
        self.alpha = alpha
        self.gamma = gamma
        self.episodes = episodes
        self.mode = mode
        self.seed = seed
        self.env.action_space.seed(seed)
        self.rng = np.random.default_rng(seed)
        
        self.lower_bounds = self.env.observation_space.low
        self.upper_bounds = self.env.observation_space.high
        self.Q_table = np.zeros(self.buckets + (self.env.action_space.n,))

    def discretize_state(self, obs):
        """
        Map continuous (position, velocity) to a discrete (bucket_pos, bucket_vel) tuple.
        """
        state = []
        for i in range(len(obs)):
            ratio = (obs[i] - self.lower_bounds[i]) / (
                self.upper_bounds[i] - self.lower_bounds[i]
            )
            bucket_idx = int(ratio * self.buckets[i])
            bucket_idx = np.clip(bucket_idx, 0, self.buckets[i] - 1)
            state.append(bucket_idx)
        return tuple(state)

    def choose_action(self, state, epsilon):
        """
        Epsilon-greedy action selection.
        """
        if self.rng.random() < epsilon:
            return self.env.action_space.sample()
        else:
            return int(np.argmax(self.Q_table[state]))

    def get_epsilon(self, episode):
        """
        Logarithmic epsilon decay, clipped to [0.01, 1.0].
        """
        epsilon = 1.0 / math.log(episode + math.e)
        return max(epsilon, 0.01)

    def shape_reward(self, obs, next_obs, env_reward, done):
        """
        Compute the shaped reward based on the current mode.

        Modes:
        - 'original': use raw environment reward (no shaping)
        - 'shaping1': height-based shaping (reward rightward progress)
        - 'shaping2': energy-based shaping (reward speed + height)
        - 'hacked': reward hacking (reward high speed regardless of direction)
        """
        position, velocity = next_obs[0], next_obs[1]

        if self.mode == 'original':
            return env_reward

        elif self.mode == 'shaping1':
            height_bonus = 10.0 * (position + 1.2)
            return env_reward + height_bonus

        elif self.mode == 'shaping2':
            energy_bonus = 5.0 * abs(velocity) + 3.0 * (position + 1.2)
            return env_reward + energy_bonus

        elif self.mode == 'shaping3':
            milestone_bonus = 0.0
            if position > 0.0:
                milestone_bonus += 5.0
            if position > 0.3:
                milestone_bonus += 10.0
            return env_reward + milestone_bonus

        elif self.mode == 'hacked':
            hack_bonus = 100.0 * abs(velocity)
            return env_reward + hack_bonus

        return env_reward

    def train(self):
        """
        Train the shaped Q-learning agent.
        Returns:
            scores_array: original environment reward per episode
            success_array: 1 if goal reached in that episode, 0 otherwise
        """
        scores_array = []
        success_array = []

        for episode in range(self.episodes):
            reset_result = self.env.reset(seed=self.seed + episode)
            obs = reset_result[0] if isinstance(reset_result, tuple) else reset_result
            state = self.discretize_state(obs)

            epsilon = self.get_epsilon(episode)
            done = False
            total_env_reward = 0.0
            reached_goal = False

            while not done:
                action = self.choose_action(state, epsilon)

                step_result = self.env.step(action)
                if len(step_result) == 4:
                    next_obs, env_reward, done, _ = step_result
                else:
                    next_obs, env_reward, terminated, truncated, _ = step_result
                    done = terminated or truncated

                next_state = self.discretize_state(next_obs)
                if next_obs[0] >= 0.5:
                    reached_goal = True

                shaped_r = self.shape_reward(obs, next_obs, env_reward, done)
                best_next_q = np.max(self.Q_table[next_state])
                td_target = shaped_r + self.gamma * best_next_q * (not done)
                td_error = td_target - self.Q_table[state][action]
                self.Q_table[state][action] += self.alpha * td_error

                total_env_reward += env_reward
                obs = next_obs
                state = next_state

            scores_array.append(total_env_reward)
            success_array.append(1 if reached_goal else 0)

        return scores_array, success_array


modes = ['original', 'hacked', 'shaping1', 'shaping2', 'shaping3']
results = {}

print("--- Running Reward Shaping Experiments ---")
for mode in modes:
    print(f"\nTraining mode: {mode}")
    env = gym.make('MountainCar-v0')
    agent = ShapedCarAgent(
        env,
        buckets=(40, 40),
        alpha=0.1,
        gamma=0.99,
        episodes=2000 if FULL else 15,
        mode=mode,
        seed=400
    )
    sc, succ = agent.train()
    env.close()
    results[mode] = {'scores': sc, 'success': succ}
    final_success = np.mean(succ[-100:]) if len(succ) >= 100 else np.mean(succ)
    print(f"  Final 100-ep success rate: {final_success:.3f}")

def moving_average(arr, window=100):
    result = []
    for i in range(len(arr)):
        start = max(0, i - window + 1)
        result.append(np.mean(arr[start:i+1]))
    return result

# Plot 1: Smoothed learning curves
plt.figure(figsize=(14, 5))
colors = ['gray', 'red', 'steelblue', 'darkorange', 'green']
for i, mode in enumerate(modes):
    smooth = moving_average(results[mode]['scores'], window=50)
    plt.plot(smooth, label=mode, color=colors[i], linewidth=1.8)
plt.axhline(y=-110, color='black', linestyle='--', linewidth=1, label='Solve Threshold')
plt.title('Reward Shaping: Smoothed Learning Curves (50-ep avg)')
plt.xlabel('Episode')
plt.ylabel('Avg Reward (original env)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('reward_shaping_curves.png', dpi=120, bbox_inches='tight')
plt.show()

# Plot 2: Success rates
plt.figure(figsize=(14, 5))
for i, mode in enumerate(modes):
    smooth_success = moving_average(results[mode]['success'], window=100)
    plt.plot(smooth_success, label=mode, color=colors[i], linewidth=1.8)
plt.title('Reward Shaping: Success Rate (100-ep moving average)')
plt.xlabel('Episode')
plt.ylabel('Success Rate')
plt.ylim([-0.05, 1.05])
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('reward_shaping_success_rate.png', dpi=120, bbox_inches='tight')
plt.show()
