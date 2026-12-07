() => {
    const game = window.Runner.instance_;
    const rex = game.tRex;
    const frameMs = 16.6875;
    let now = 0;
    let randomState = 0;
    let passed = 0;
    let counted = new WeakSet();

    function random() {
        randomState = (Math.imul(1664525, randomState) + 1013904223) >>> 0;
        return randomState / 4294967296;
    }

    // Playwright вызывает кадры сам. Оригинальный update по-прежнему
    // рассчитывает физику, столкновения, препятствия, очки и рисует игру.
    cancelAnimationFrame(game.raqId);
    game.raqId = 0;
    game.scheduleNextUpdate = () => {};
    const addObstacle = game.horizon.addNewObstacle;
    game.horizon.addNewObstacle = function (...args) {
        const oldRandom = Math.random;
        try {
            Math.random = random;
            return addObstacle.apply(this, args);
        } finally {
            Math.random = oldRandom;
        }
    };
    // Переключение фокуса Chrome не должно сбрасывать прыжок агента.
    game.onVisibilityChange = () => {};
    game.activated = true;
    game.startGame();
    game.containerEl.style.width = game.dimensions.WIDTH + "px";

    function reset(seed) {
        now = 0;
        randomState = seed >>> 0;
        passed = 0;
        counted = new WeakSet();
        game.horizon.obstacleHistory.length = 0;
        // restart ожидает панель завершившейся игры. На первом запуске
        // создаём её штатным методом; после лимита он также останавливает забег.
        if (!game.gameOverPanel || !game.crashed) game.gameOver();
        game.restart();
        return snapshot();
    }

    function snapshot(reward = 0) {
        const obstacles = game.horizon.obstacles;
        const nearest = obstacles.find(o => o.xPos + o.width > rex.xPos);
        let kind = "";
        if (nearest) {
            kind = nearest.typeConfig.type === "PTERODACTYL"
                ? nearest.yPos >= 90 ? "low" : nearest.yPos >= 65 ? "middle" : "high"
                : "cactus";
        }
        // Те же девять входов: два геометрических признака, скорость,
        // прыжок и четыре индикатора типа препятствия.
        const speed = game.currentSpeed;
        const distance = nearest ? nearest.xPos - rex.xPos - rex.config.WIDTH : speed * 30;
        return {
            observation: [
                distance / speed / 30,
                nearest ? nearest.width / speed / 6 : 0,
                speed / 10,
                (rex.groundYPos - rex.yPos) / 52,
                rex.jumping ? -rex.jumpVelocity / 11 : 0,
                ...["cactus", "low", "middle", "high"].map(x => Number(kind === x))
            ],
            passed,
            score: game.distanceMeter.getActualDistance(Math.ceil(game.distanceRan)),
            crashed: game.crashed,
            reward,
        };
    }

    function step(action) {
        const wasPassed = passed;
        const oldClock = performance.now;
        const jump = action === 1 && !rex.jumping;
        const duck = action === 2 && !rex.jumping;
        try {
            performance.now = () => now;
            if (rex.ducking !== duck) rex.setDuck(duck);
            if (jump) rex.startJump(game.currentSpeed);
            for (let frame = 0; frame < 3 && !game.crashed; frame++) {
                // Фиксированный шаг времени делает результаты воспроизводимыми.
                now += frameMs;
                game.time = now - frameMs;
                const visible = game.horizon.obstacles.slice();
                game.update();
                if (game.crashed) break;
                for (const obstacle of visible) {
                    if (obstacle.xPos + obstacle.width <= rex.xPos && !counted.has(obstacle)) {
                        counted.add(obstacle);
                        passed++;
                    }
                }
            }
        } finally {
            performance.now = oldClock;
        }
        return snapshot(game.crashed ? -1 : 0.005 - 0.025 * jump - 0.006 * duck + 0.5 * (passed - wasPassed));
    }

    window.dinoBridge = {reset, step};
}
