import argparse
import random
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

# ---------------- Hiperparametros ----------------
EPISODES = 1000          # maximo de episodios
GAMMA = 0.99             # factor de descuento
LR = 3e-4                # learning rate de Adam (mas bajo = mas estable)
BATCH_SIZE = 128         # muestras por actualizacion
BUFFER_SIZE = 100_000    # grande, para no olvidar los estados "malos" antiguos
HIDDEN = 256            # neuronas por capa oculta (2 capas)

EPS_START = 1.0          # exploracion inicial (100% aleatoria)
EPS_END = 0.01           # exploracion minima (baja, el ruido limita la puntuacion)
EPS_DECAY = 0.99         # se multiplica por este valor cada episodio

TAU = 0.005                  # actualizacion suave de la red objetivo en cada paso
SOLVED_SCORE = 490           # puntuacion media a alcanzar en la evaluacion
EVAL_EVERY = 10              # cada cuantos episodios se evalua la politica
EVAL_EPISODES = 10           # episodios (sin exploracion) por evaluacion
LOG_WINDOW = 50              # ventana para la media de entrenamiento que se imprime
MODEL_PATH = "cartpole_dqn.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_network(state_dim, action_dim):
    return nn.Sequential(
        nn.Linear(state_dim, HIDDEN), nn.ReLU(),
        nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
        nn.Linear(HIDDEN, action_dim),
    ).to(device)


def to_tensor(x, dtype=torch.float32):
    return torch.tensor(np.array(x), dtype=dtype, device=device)


def evaluate(policy, env, episodes):
    results = []
    for _ in range(episodes):
        state, _ = env.reset()
        total, done = 0, False
        while not done:
            with torch.no_grad():
                action = policy(to_tensor(state)).argmax().item()
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total += reward
        results.append(total)
    return np.mean(results)


def train():
    env = gym.make("CartPole-v1")
    eval_env = gym.make("CartPole-v1")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    policy = make_network(state_dim, action_dim)
    target = make_network(state_dim, action_dim)
    target.load_state_dict(policy.state_dict())

    optimizer = torch.optim.Adam(policy.parameters(), lr=LR)
    buffer = deque(maxlen=BUFFER_SIZE)       # guarda tuplas (s, a, r, s2, terminado)
    scores = deque(maxlen=LOG_WINDOW)
    epsilon = EPS_START
    best_eval = 0

    for ep in range(1, EPISODES + 1):
        state, _ = env.reset() 
        total, done = 0, False

        while not done:
            #1- Elegir accion (epsilon-greedy)
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    action = policy(to_tensor(state)).argmax().item()

            #2- Ejecutar accion y guardar la experiencia
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated #terminated es un final real. truncated es el limite de tiempo
            buffer.append((state, action, reward, next_state, float(terminated)))
            state = next_state
            total += reward

            #3- Aprender de un lote aleatorio
            if len(buffer) >= BATCH_SIZE:
                batch = random.sample(buffer, BATCH_SIZE)
                s, a, r, s2, d = zip(*batch)
                s, s2 = to_tensor(s), to_tensor(s2)
                a = to_tensor(a, torch.int64).unsqueeze(1)
                r = to_tensor(r).unsqueeze(1)
                d = to_tensor(d).unsqueeze(1)

                q = policy(s).gather(1, a)                       # Q(s, a) actual
                with torch.no_grad():
                    next_q = target(s2).max(1, keepdim=True)[0]
                    expected = r + GAMMA * next_q * (1 - d)      #objetivo de Bellman

                loss = nn.functional.smooth_l1_loss(q, expected)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 10)
                optimizer.step()

            #4- Acercar poco a poco la red objetivo a la principal (actualizacion suave)
            for tp, pp in zip(target.parameters(), policy.parameters()):
                tp.data.mul_(1 - TAU).add_(pp.data, alpha=TAU)

        epsilon = max(EPS_END, epsilon * EPS_DECAY)
        scores.append(total)
        avg = np.mean(scores)


        if ep % EVAL_EVERY == 0:
            eval_score = evaluate(policy, eval_env, EVAL_EPISODES)
            print(f"Episodio {ep:4d} | entrenamiento {avg:6.1f} | evaluacion {eval_score:6.1f} | eps {epsilon:.3f}")

            if eval_score > best_eval:
                best_eval = eval_score
                torch.save(policy.state_dict(), MODEL_PATH)

            if eval_score >= SOLVED_SCORE:
                print(f"Resuelto en {ep} episodios")
                break

    print(f"Mejor evaluacion: {best_eval:.1f} | modelo guardado en {MODEL_PATH}")
    env.close()
    eval_env.close()


def watch():
    env = gym.make("CartPole-v1", render_mode="human")
    policy = make_network(env.observation_space.shape[0], env.action_space.n)
    policy.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    policy.eval()

    for ep in range(1, 6):
        state, _ = env.reset()
        total, done = 0, False
        while not done:
            with torch.no_grad():
                action = policy(to_tensor(state)).argmax().item()
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total += reward
        print(f"Episodio {ep}: puntos {total}")
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true", help="ver jugar al modelo guardado")
    args = parser.parse_args()
    watch() if args.watch else train()