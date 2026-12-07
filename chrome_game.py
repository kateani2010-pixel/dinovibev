"""Подключение обучающего цикла к T-Rex Runner из примера преподавателя."""

import shutil
import time
from contextlib import contextmanager, suppress
from pathlib import Path

from playwright.sync_api import Error, sync_playwright

GAME_URL = "https://wayou.github.io/t-rex-runner/"


def launch_browser(chromium, headless):
    """Запускает установленный Chrome, системный Chromium или Chromium Playwright."""
    candidates = [("Google Chrome", {"channel": "chrome"})]
    paths = dict.fromkeys(filter(None, (shutil.which("chromium"), shutil.which("chromium-browser"))))
    for path in paths:
        candidates.append((path, {"executable_path": path}))
    candidates.append(("Chromium Playwright", {}))

    errors = []
    for name, options in candidates:
        try:
            return chromium.launch(headless=headless, **options)
        except Error as error:
            errors.append(f"{name}: {str(error).splitlines()[0]}")

    raise RuntimeError(
        "Не удалось запустить браузер. Установите системный Chromium "
        "или выполните: ./.venv-linux/bin/python -m playwright install chromium\n"
        + "\n".join(errors)
    )


class Runner:
    """Сохраняет интерфейс observe/step, обращаясь к игре Wayou."""

    def __init__(self, page, seed):
        self.page = page
        self.state = page.evaluate("seed => window.dinoBridge.reset(seed)", seed)

    @property
    def passed(self):
        return self.state["passed"]

    @property
    def score(self):
        return self.state["score"]

    def observe(self):
        return self.state["observation"]

    def step(self, action):
        self.state = self.page.evaluate("action => window.dinoBridge.step(action)", action)
        return self.observe(), self.state["reward"], self.state["crashed"]


@contextmanager
def chrome_game(headless):
    """Открывает одну вкладку и отдаёт её для всех забегов."""
    with sync_playwright() as playwright:
        browser = launch_browser(playwright.chromium, headless)
        try:
            page = browser.new_page(viewport={"width": 800, "height": 600})
            page.goto(GAME_URL, wait_until="domcontentloaded", timeout=25000)
            page.locator(".runner-canvas").wait_for(timeout=10000)
            page.wait_for_function("() => Boolean(window.Runner?.instance_?.tRex)")
            source = Path(__file__).with_name("chrome_bridge.js").read_text(encoding="utf-8-sig")
            page.evaluate(source)
            yield page
        finally:
            with suppress(Error):
                browser.close()


def show_game(policy, seed):
    """Показывает игру в окне браузера и перезапускает забег после столкновения."""
    try:
        with chrome_game(headless=False) as page:
            while not page.is_closed():
                game = Runner(page, seed)
                crashed = False
                while not crashed and not page.is_closed():
                    started = time.monotonic()
                    _, _, crashed = game.step(policy(game.observe()))
                    time.sleep(max(0, 0.05 - (time.monotonic() - started)))
                if not page.is_closed():
                    print(f"Очки игры: {game.score}; препятствия: {game.passed}", flush=True)
                    time.sleep(1)
                    seed += 1
    except Error as error:
        if "closed" not in str(error).lower():
            raise
    except KeyboardInterrupt:
        pass
