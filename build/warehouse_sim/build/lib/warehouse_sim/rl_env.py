import os
import numpy as np
import tensorflow as tf

# Save models here (used by robot_node)
PATH = "src/warehouse_sim/warehouse_sim/rl_model"


# ---------------- ENVIRONMENT ----------------
class WarehouseRLEnv:
    """Minimal 2D warehouse navigation environment."""
    def __init__(self):
        self.state_dim = 4   # [x, y, dx, dy]
        self.action_dim = 4  # up, down, left, right
        self.max_steps = 200
        self.step_size = 0.05
        self.reset()

    def reset(self, goal=None):
        self.pos = np.random.uniform(0, 1, size=(2,))
        self.robot_pos = self.pos.copy()
        self.goal = np.random.uniform(0, 1, size=(2,)) if goal is None else np.array(goal)
        self.steps = 0
        return self._get_state()

    def step(self, action):
        dx, dy = 0.0, 0.0
        if action == 0: dy = self.step_size
        elif action == 1: dy = -self.step_size
        elif action == 2: dx = -self.step_size
        elif action == 3: dx = self.step_size

        self.pos += np.array([dx, dy])
        self.pos = np.clip(self.pos, 0, 1)
        self.robot_pos = self.pos.copy() 
        self.steps += 1

        dist = np.linalg.norm(self.goal - self.pos)
        done = (dist < 0.05) or (self.steps >= self.max_steps)
        reward = np.clip(1.0 - dist - 0.01 * self.steps / self.max_steps, -1.0, 1.0)

        return self._get_state(), reward, done, {"pos": self.pos.copy(), "goal": self.goal.copy(), "dist": dist}

    def _get_state(self):
        return np.concatenate([self.pos, self.goal - self.pos]).astype(np.float32)


# ---------------- MODEL ----------------
class DQNAgent(tf.keras.Model):
    """Lightweight DQN network."""
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = tf.keras.Sequential([
            tf.keras.layers.InputLayer((state_dim,)),
            tf.keras.layers.Dense(64, activation='relu'),
            tf.keras.layers.Dense(64, activation='relu'),
            tf.keras.layers.Dense(action_dim)
        ])

    def call(self, x):
        return self.net(x)


# ---------------- TRAINER ----------------
class RLTrainer:
    def __init__(self, model_path=PATH):
        self.env = WarehouseRLEnv()
        self.model_path = os.path.join(model_path, "rl_model.keras")
        os.makedirs(model_path, exist_ok=True)

        self.gamma = 0.95
        self.eps = 1.0
        self.eps_min = 0.05
        self.eps_decay = 0.995
        self.buffer = []
        self.batch_size = 64

        self.model = DQNAgent(4, 4)
        self.target_model = DQNAgent(4, 4)
        self.update_target()

        self.optimizer = tf.keras.optimizers.Adam(1e-3)
        self.loss_fn = tf.keras.losses.MeanSquaredError()

    def update_target(self):
        self.target_model.set_weights(self.model.get_weights())

    def act(self, state):
        if np.random.rand() < self.eps:
            return np.random.randint(4)
        q_vals = self.model(np.array([state], dtype=np.float32))
        return int(tf.argmax(q_vals[0]))

    def remember(self, s, a, r, s2, d):
        self.buffer.append((s, a, r, s2, d))
        if len(self.buffer) > 5000:
            self.buffer.pop(0)

    def replay(self):
        if len(self.buffer) < self.batch_size:
            return None

        idx = np.random.choice(len(self.buffer), self.batch_size, replace=False)
        s, a, r, s2, d = zip(*[self.buffer[i] for i in idx])
        s, s2 = np.array(s), np.array(s2)
        r, d = np.array(r), np.array(d)

        q = self.model(s)
        q_next = self.target_model(s2)
        target = q.numpy()

        for i in range(self.batch_size):
            target[i, a[i]] = r[i] + self.gamma * np.max(q_next[i]) * (1 - d[i])

        with tf.GradientTape() as tape:
            q_pred = self.model(s)
            loss = self.loss_fn(target, q_pred)
        grads = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
        return float(loss.numpy())

    def train(self, episodes=300):
        for ep in range(episodes):
            s = self.env.reset()
            total_r = 0
            for _ in range(self.env.max_steps):
                a = self.act(s)
                s2, r, d, _ = self.env.step(a)
                self.remember(s, a, r, s2, d)
                loss = self.replay()
                s = s2
                total_r += r
                if d:
                    break

            if ep % 5 == 0:
                self.update_target()
            self.eps = max(self.eps * self.eps_decay, self.eps_min)

            if ep % 50 == 0 and ep > 0:
                self.model.save(os.path.join(PATH, f"checkpoint_ep{ep}.keras"))

            print(f"[Ep {ep}] Reward={total_r:.2f} eps={self.eps:.2f}")
        self.model.save(self.model_path)
        print(f"Model saved to {self.model_path}")


# ---------------- ENTRY POINT ----------------
def main():
    trainer = RLTrainer(PATH)
    trainer.train(episodes=300)


if __name__ == "__main__":
    main()
