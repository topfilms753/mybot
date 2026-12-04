import time, logging, threading
import requests

log = logging.getLogger("tg")


class Telegram:
    def __init__(self, token, chat_id):
        self.base = f"https://api.telegram.org/bot{token}"
        self.chat = str(chat_id)
        self.s = requests.Session()

    def _post(self, method, **kw):
        try:
            r = self.s.post(f"{self.base}/{method}", timeout=kw.pop("timeout", 30), **kw)
            return r.json()
        except Exception as e:
            log.warning("tg %s failed: %s", method, e)
            return {}

    def send(self, text, markup=None):
        res = None
        chunks = [text[i:i + 3900] for i in range(0, len(text), 3900)] or [""]
        for i, ch in enumerate(chunks):
            data = {"chat_id": self.chat, "text": ch, "disable_web_page_preview": True}
            if markup and i == len(chunks) - 1:
                import json; data["reply_markup"] = json.dumps(markup)
            res = self._post("sendMessage", data=data)
        return res

    def photo(self, png, caption=""):
        return self._post("sendPhoto", data={"chat_id": self.chat, "caption": caption[:1000]},
                          files={"photo": ("chart.png", png, "image/png")}, timeout=60)

    def edit(self, mid, text, markup):
        import json
        return self._post("editMessageText", data={"chat_id": self.chat, "message_id": mid, "text": text,
                                                   "reply_markup": json.dumps(markup)})

    def answer(self, cb_id, text=""):
        return self._post("answerCallbackQuery", data={"callback_query_id": cb_id, "text": text})

    def updates(self, offset, timeout=25):
        try:
            r = self.s.get(f"{self.base}/getUpdates", params={"offset": offset, "timeout": timeout}, timeout=timeout + 10)
            return r.json().get("result", [])
        except Exception:
            time.sleep(3)
            return []


def _on(v): return "✅" if v else "⬜"


def build_menu(cfg):
    tf = lambda t: [{"text": ("● " if cfg["entry_tf"] == t else "") + t, "callback_data": f"set:entry_tf:{t}"}]
    rr = lambda v: {"text": ("● " if cfg["rr_target"] == v else "") + f"1:{v:g}", "callback_data": f"set:rr_target:{v}"}
    n = lambda v: {"text": ("● " if cfg["top_n"] == v else "") + f"{v}", "callback_data": f"set:top_n:{v}"}
    kb = [
        [{"text": ("⏸ Выключить" if cfg["enabled"] else "▶️ Включить"), "callback_data": "tog:enabled"}],
        [{"text": "ТФ входа:", "callback_data": "noop"}] + tf("1m") + tf("5m") + tf("15m"),
        [{"text": "RR цель:", "callback_data": "noop"}, rr(1.5), rr(2.0), rr(2.5)],
        [{"text": "Мин. оценка:", "callback_data": "noop"}, {"text": "−", "callback_data": "adj:min_score:-1"},
         {"text": str(cfg["min_score"]), "callback_data": "noop"}, {"text": "+", "callback_data": "adj:min_score:1"}],
        [{"text": f"{_on(cfg['allow_long'])} Лонги", "callback_data": "tog:allow_long"},
         {"text": f"{_on(cfg['allow_short'])} Шорты", "callback_data": "tog:allow_short"}],
        [{"text": f"{_on(cfg['setup_fade'])} Fade", "callback_data": "tog:setup_fade"},
         {"text": f"{_on(cfg['setup_breakout'])} Пробой", "callback_data": "tog:setup_breakout"},
         {"text": f"{_on(cfg['setup_lvn'])} LVN", "callback_data": "tog:setup_lvn"}],
        [{"text": f"{_on(cfg['use_heatmap'])} Тепловая карта (стакан)", "callback_data": "tog:use_heatmap"}],
        [{"text": "Монет (топ по объёму):", "callback_data": "noop"}, n(10), n(15), n(25)],
        [{"text": "Мин. RR:", "callback_data": "noop"}, {"text": "−0.25", "callback_data": "adjf:min_rr:-0.25"},
         {"text": f"{cfg['min_rr']:g}", "callback_data": "noop"}, {"text": "+0.25", "callback_data": "adjf:min_rr:0.25"}],
        [{"text": "Макс. стоп (ATR):", "callback_data": "noop"}, {"text": "−0.5", "callback_data": "adjf:max_risk_atr:-0.5"},
         {"text": f"{cfg['max_risk_atr']:g}", "callback_data": "noop"}, {"text": "+0.5", "callback_data": "adjf:max_risk_atr:0.5"}],
        [{"text": "Value Area %:", "callback_data": "noop"}] + [
            {"text": ("● " if cfg["va_pct"] == v else "") + str(v), "callback_data": f"set:va_pct:{v}"} for v in (68, 70, 80)],
        [{"text": "Кулдаун:", "callback_data": "noop"}, {"text": "−15", "callback_data": "adj:cooldown_min:-15"},
         {"text": f"{cfg['cooldown_min']} мин", "callback_data": "noop"}, {"text": "+15", "callback_data": "adj:cooldown_min:15"}],
        [{"text": "📊 Статистика", "callback_data": "cmd:stats"}, {"text": "📂 Открытые", "callback_data": "cmd:open"}],
        [{"text": "🧹 Сбросить статистику", "callback_data": "cmd:reset"}],
    ]
    text = ("⚙️ Настройки Order Flow бота\n"
            f"Статус: {'работает' if cfg['enabled'] else 'на паузе'} | ТФ {cfg['entry_tf']} | RR 1:{cfg['rr_target']:g} | "
            f"мин. оценка {cfg['min_score']}/16")
    return text, {"inline_keyboard": kb}


def handle_callback(data, settings):
    parts = data.split(":")
    cfg = settings.get()
    if parts[0] == "tog":
        settings.set(parts[1], not cfg[parts[1]])
    elif parts[0] == "set":
        v = parts[2]
        if parts[1] in ("rr_target",): v = float(v)
        elif parts[1] in ("top_n", "va_pct"): v = int(v)
        settings.set(parts[1], v)
    elif parts[0] == "adjf":
        lim = {"min_rr": (1.0, 3.0), "max_risk_atr": (1.0, 6.0)}[parts[1]]
        settings.set(parts[1], round(max(lim[0], min(lim[1], cfg[parts[1]] + float(parts[2]))), 2))
    elif parts[0] == "adj":
        lim = {"min_score": (3, 12), "cooldown_min": (0, 240)}[parts[1]]
        settings.set(parts[1], max(lim[0], min(lim[1], cfg[parts[1]] + int(parts[2]))))


def poll_loop(tg, settings, stop, on_command, offset_store):
    """Long-poll Telegram; only the owner chat is obeyed."""
    offset = offset_store.get("offset", 0)
    while not stop.is_set():
        for u in tg.updates(offset):
            offset = u["update_id"] + 1
            offset_store["offset"] = offset
            try:
                if "callback_query" in u:
                    cq = u["callback_query"]
                    if str(cq["message"]["chat"]["id"]) != tg.chat:
                        continue
                    if cq["data"].startswith("cmd:"):
                        tg.send(on_command("/" + cq["data"][4:]))
                    elif cq["data"] != "noop":
                        handle_callback(cq["data"], settings)
                    text, kb = build_menu(settings.get())
                    tg.edit(cq["message"]["message_id"], text, kb)
                    tg.answer(cq["id"])
                elif "message" in u and str(u["message"]["chat"]["id"]) == tg.chat:
                    txt = (u["message"].get("text") or "").split()[0:1]
                    cmd = txt[0].split("@")[0] if txt else ""
                    if cmd in ("/start", "/settings", "/menu"):
                        text, kb = build_menu(settings.get())
                        tg.send(text, kb)
                    elif cmd in ("/status", "/stats", "/open", "/reset"):
                        tg.send(on_command(cmd))
            except Exception as e:
                log.warning("update error: %s", e)
