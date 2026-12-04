import os, sys, time, logging, threading
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from .binance import Binance
from .config import Settings, load_json, save_json
from .feed import SymbolFeed
from .strategy import analyze, format_text
from .chart import render
from .telegram_bot import Telegram, poll_loop
from .tracker import Tracker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("main")


def main():
    token, chat = os.environ["BOT_TOKEN"], os.environ["CHAT_ID"]
    run_min = float(os.getenv("RUN_MINUTES", "340"))
    deadline = time.time() + run_min * 60
    settings, tg, cli, tracker = Settings(), Telegram(token, chat), Binance(os.getenv("BINANCE_MODE")), Tracker()
    feeds, last_sent = {}, load_json("last_sent", {})
    universe, uni_t, cycle = [], 0, {"n": 0, "t": None, "sent": 0}
    offset_store = load_json("tg_offset", {})
    stop = threading.Event()

    def on_command(cmd):
        if cmd == "/stats": return tracker.report()
        if cmd == "/open": return tracker.open_report()
        if cmd == "/reset":
            tracker.reset(); return "🧹 Статистика и открытые сделки сброшены."
        c = settings.get()
        return (f"ℹ️ Статус\nРынок данных: {cli.mode} | монет: {len(universe)}\nПоследний цикл: {cycle['t']}\n"
                f"Циклов за запуск: {cycle['n']} | сигналов за запуск: {cycle['sent']}\n"
                f"Открыто сделок: {len(tracker.open)}\nМонеты: {', '.join(universe[:12])}{'…' if len(universe) > 12 else ''}\n"
                f"Запуск завершится ~{pd.Timestamp(deadline, unit='s', tz='UTC'):%H:%M} UTC и сразу перезапустится.")

    threading.Thread(target=poll_loop, args=(tg, settings, stop, on_command, offset_store), daemon=True).start()
    tg.send(f"▶️ Order Flow бот запущен (источник данных: {cli.mode}). /settings — меню, /stats — статистика, /open — открытые сделки.")

    def process(sym):
        cfg = settings.get()
        f = feeds.setdefault(sym, SymbolFeed(sym, cli))
        f.refresh(cfg["use_heatmap"], cfg["va_pct"])
        d = f.build(cfg)
        if d is None:
            return
        for s in analyze(d, cfg):
            key = f"{s.sym}:{s.side}"
            now = time.time()
            if now - last_sent.get(key, 0) < cfg["cooldown_min"] * 60:
                continue
            last_sent[key] = now
            save_json("last_sent", last_sent)
            head, body = format_text(s)
            try:
                png = render(s, d.df, d.ref, d.heat if cfg["use_heatmap"] else None)
                tg.photo(png, head)
            except Exception as e:
                log.exception("chart failed: %s", e)
                tg.send(head)
            tg.send(body)
            tracker.add(s)
            cycle["sent"] += 1

    while time.time() < deadline:
        t0 = time.time()
        cfg = settings.get()
        try:
            if cfg["enabled"]:
                if not universe or t0 - uni_t > 1800 or len(universe) != cfg["top_n"]:
                    universe, uni_t = cli.top_symbols(cfg["top_n"]), t0
                with ThreadPoolExecutor(4) as ex:
                    list(ex.map(lambda s: _safe(process, s), universe))
            tracker.update(cli, lambda m: tg.send(m))
            cycle["n"] += 1; cycle["t"] = pd.Timestamp.now(tz="UTC").strftime("%H:%M:%S UTC")
            save_json("tg_offset", offset_store)
        except Exception:
            log.exception("cycle failed")
        time.sleep(max(5, 60 - (time.time() - t0)))
    stop.set()
    save_json("tg_offset", offset_store)
    tg.send("🔄 Окно запуска закончилось, стартует следующий запуск (настройки и сделки сохранены).")


def _safe(fn, s):
    try:
        fn(s)
    except Exception as e:
        logging.getLogger("main").warning("%s: %s", s, e)


if __name__ == "__main__":
    main()
