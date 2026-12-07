"""Команды для обучения и проверки одного динозавра."""

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import numpy as np

from brain import Agent, Network
from chrome_game import GAME_URL, Runner, chrome_game, show_game

PROJECT = Path(__file__).resolve().parent
MODEL = PROJECT / "wayou_dqn_weights.npz"
TRAIN_CAP = 800
DEFAULT_TRAIN_RATE = 75
EVALUATION_CAP = 2400
VALIDATION_SEEDS = tuple(range(20_001, 20_009))
TEST_SEEDS = tuple(range(30_001, 30_025))


def evaluate(page, policy, seeds, limit=EVALUATION_CAP):
    """Измеряем средний и медианный результат на одинаковых последовательностях."""
    scores = []
    chrome_scores = []
    capped = 0
    for seed in seeds:
        game = Runner(page, seed)
        observation = game.observe()
        for _ in range(limit):
            observation, _, crashed = game.step(policy(observation))
            if crashed:
                break
        else:
            # else выполняется, только если цикл прошёл весь лимит без break.
            capped += 1
        scores.append(game.passed)
        chrome_scores.append(game.score)
    return {
        "episodes": len(scores),
        "mean_obstacles": round(statistics.mean(scores), 3),
        "median_obstacles": statistics.median(scores),
        "max_obstacles": max(scores),
        "reached_step_limit": capped,
        "step_limit": limit,
        "scores": scores,
        "chrome_scores": chrome_scores,
        "mean_chrome_score": round(statistics.mean(chrome_scores), 3),
        "max_chrome_score": max(chrome_scores),
    }


def train(page, episodes, seed, steps_per_second=DEFAULT_TRAIN_RATE):
    """Начинаем со случайных весов и сохраняем модель с лучшей проверкой."""
    started = time.perf_counter()
    agent = Agent(seed)
    # Это контрольная сеть до первого обновления. Тестовые игры вне обучения.
    untrained = evaluate(page, agent.online.action, TEST_SEEDS)
    best_mean = -1
    best_episode = 0
    best_time = 0.0
    training_steps = 0
    pacing_started = time.perf_counter()

    with (PROJECT / "wayou_training_stats.csv").open("w", newline="", encoding="utf-8") as log:
        writer = csv.writer(log)
        writer.writerow(("episode", "steps", "passed", "reward", "epsilon", "seconds", "crashed"))
        for episode in range(1, episodes + 1):
            game = Runner(page, seed + episode)
            state = game.observe()
            total = 0.0
            # Уменьшаем случайность от 1 до 0.025 в первой половине обучения.
            epsilon = max(0.025, 1 - (episode - 1) / max(episodes * 0.55, 1))
            for step in range(1, TRAIN_CAP + 1):
                action = agent.choose(state, epsilon)
                successor, reward, crashed = game.step(action)
                agent.learn(state, action, reward, successor, crashed, crashed or step == TRAIN_CAP)
                if steps_per_second:
                    # Каждый кадр имеет срок по общему таймеру. Время вычислений
                    # учитывается, поэтому оно не прибавляется к паузе целиком.
                    deadline = pacing_started + (training_steps + step) / steps_per_second
                    remaining = deadline - time.perf_counter()
                    if remaining > 0:
                        time.sleep(remaining)
                total += reward
                state = successor
                if crashed:
                    break
            training_steps += step
            elapsed = time.perf_counter() - started
            writer.writerow((episode, step, game.passed, round(total, 4), round(epsilon, 4),
                             round(elapsed, 4), int(crashed)))
            # На проверочных последовательностях веса не меняются.
            if episode % 100 == 0 or episode == episodes:
                validation = evaluate(page, agent.online.action, VALIDATION_SEEDS)
                mean = validation["mean_obstacles"]
                if mean > best_mean:
                    # Сохраняем лучший по валидации снимок, даже если следующие хуже.
                    best_mean = mean
                    best_episode = episode
                    best_time = elapsed
                    agent.online.save(MODEL)
                log.flush()
                print(f"Эпизод {episode}/{episodes}. Проверка: {mean:.2f}; время {elapsed:.1f} с.",
                      flush=True)

    seconds = time.perf_counter() - started
    agent.online.load(MODEL)
    trained = evaluate(page, agent.online.action, TEST_SEEDS)
    # Финальная выборка не участвует в выборе весов. Тест не входит во время обучения.
    report = dict(environment=GAME_URL, seed=seed, training_episodes=episodes, training_steps=training_steps,
                  steps_per_second=steps_per_second,
                  gradient_updates=agent.online.updates, training_seconds=round(seconds, 3),
                  best_checkpoint_episode=best_episode, checkpoint_seconds=round(best_time, 3),
                  validation_mean=best_mean, untrained=untrained, trained=trained)
    (PROJECT / "wayou_training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="play", choices=("train", "play", "eval"))
    parser.add_argument("--episodes", type=int, default=5000, help="Число тренировочных забегов")
    parser.add_argument("--seed", type=int, default=42, help="Начальное число генератора")
    parser.add_argument("--steps-per-second", type=int, default=DEFAULT_TRAIN_RATE,
                        help="Темп обучения, 0 — без ожидания (по умолчанию 75)")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("Seed должен быть целым числом от 0 до 2**32 − 1.")
    if args.mode == "train":
        if args.episodes < 1 or args.episodes + args.seed >= VALIDATION_SEEDS[0]:
            parser.error("Число эпизодов должно быть положительным, а их seed — ниже контрольных.")
        if args.steps_per_second < 0:
            parser.error("Темп должен быть неотрицательным.")
        with chrome_game(headless=True) as page:
            train(page, args.episodes, args.seed, args.steps_per_second)
        return

    if not MODEL.exists():
        parser.error("Нет wayou_dqn_weights.npz. Сначала выполните python dino.py train.")
    # Для проверки и окна достаточно одной сети с уже обученными весами.
    network = Network(np.random.default_rng(args.seed))
    network.load(MODEL)
    if args.mode == "eval":
        with chrome_game(headless=True) as page:
            print(json.dumps(evaluate(page, network.action, TEST_SEEDS), ensure_ascii=False, indent=2))
    else:
        show_game(network.action, args.seed)


if __name__ == "__main__":
    main()
