import os
import numpy as np
import tensorflow as tf
import keras

PATH = "src/warehouse_sim/warehouse_sim/rl_model"
class WarehouseRLEnv:
    def __init__(self):
        self.state_dim = 4   # [x, y, dx, dy]
        self.action_dim = 4  # up, down, left, right
        self.max_steps = 200
        self.reset()

    def reset(self):
        self.pos = np.random.uniform(0, 1, size=(2,))
        self.goal = np.random.uniform(0, 1, size=(2,))
        self.steps = 0
        return self._get_state()

    def step(self, action):
        dx, dy = 0, 0
        if action == 0: dy = 0.05   # up
        elif action == 1: dy = -0.05
        elif action == 2: dx = -0.05
        elif action == 3: dx = 0.05
        self.pos += np.array([dx, dy])
        self.pos = np.clip(self.pos, 0, 1)
        self.steps += 1
        done = self.steps >= self.max_steps or np.linalg.norm(self.goal - self.pos) < 0.05
        # reward = 1.0 - np.linalg.norm(self.goal - self.pos)
        reward = np.clip(1.0 - np.linalg.norm(self.goal - self.pos), -1.0, 1.0)

        return self._get_state(), reward, done, {}

    def _get_state(self):
        return np.concatenate([self.pos, self.goal - self.pos])

@keras.saving.register_keras_serializable(package="warehouse_sim")
class DQNAgent(tf.keras.Model):
    def __init__(self, state_dim, action_dim, name="DQNAgent", **kwargs):
        super().__init__()
        self.net = tf.keras.Sequential([
            tf.keras.layers.InputLayer((state_dim,)),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dense(action_dim, activation=None)
        ])

    def call(self, x):
        return self.net(x)


class RLTrainer:
    def __init__(self, model_path=PATH):
        self.env = WarehouseRLEnv()
        self.model_path = os.path.join(model_path, "rl_model.keras")
        os.makedirs(model_path, exist_ok=True)
        self.gamma = 0.95
        self.eps = 1.0
        self.eps_min = 0.1
        self.eps_decay = 0.999
        self.buffer = []
        self.batch_size = 64
        self.model = DQNAgent(4, 4)
        self.target_model = DQNAgent(4, 4)
        self.optimizer = tf.keras.optimizers.Adam(1e-3)
        self.loss_fn = tf.keras.losses.MeanSquaredError()
        self.update_target()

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
            return
        minibatch = np.random.choice(len(self.buffer), self.batch_size, replace=False)
        s, a, r, s2, d = zip(*[self.buffer[i] for i in minibatch])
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
        # 
        # self.eps = max(self.eps - 0.0005, self.eps_min)  # slower linear decay
        return float(loss.numpy())

    def train(self, episodes=500):
        for ep in range(episodes):
            s = self.env.reset()
            total_r = 0
            for _ in range(self.env.max_steps):
                a = self.act(s)
                s2, r, d, _ = self.env.step(a)
                self.remember(s, a, r, s2, d)
                s = s2
                total_r += r
                loss = self.replay()
                if d: break
            # if ep % 10 == 0:
            #     self.update_target()
            if ep % 5 == 0:
                self.update_target()
                
            self.eps = max(self.eps * self.eps_decay, self.eps_min)
            
            if ep % 50 == 0 and ep > 0:
                self.model.save(os.path.join(PATH, f"rl_checkpoint_ep{ep}.keras"))
            print(f"[Ep {ep}] Reward={total_r:.2f} eps={self.eps:.2f}")
        self.model.save(self.model_path)
        print(f"Model saved to {self.model_path}")

def main():
    trainer = RLTrainer(model_path=PATH )
    trainer.train(episodes=300)

if __name__ == "__main__":
    main()

