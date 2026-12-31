#!/usr/bin/env python3
"""End-to-end check of the fcitx5 addon through fcitx5's D-Bus frontend.

Run it with `crates/fcitx5/tests/run-dbus-harness.sh`, which starts a private
fcitx5 on its own D-Bus session with only Sweet IME enabled, so the desktop's
input method is not touched.
"""

import os
from pathlib import Path
import sys
import time

import dbus
import dbus.mainloop.glib
import dbus.service
from gi.repository import GLib

PREEDIT = 1 << 1
PASSWORD = 1 << 3
FORMATTED_PREEDIT = 1 << 4
SURROUNDING_TEXT = 1 << 6
SENSITIVE = 1 << 36
CLIENT_SIDE_INPUT_PANEL = 1 << 39

SHIFT = 1 << 0
CTRL = 1 << 2
ALT = 1 << 3

KEYSYMS = {
    " ": 0x20,
    "space": 0x20,
    "Return": 0xFF0D,
    "Escape": 0xFF1B,
    "BackSpace": 0xFF08,
    "Tab": 0xFF09,
    "Down": 0xFF54,
    "F7": 0xFFC4,
    "Zenkaku_Hankaku": 0xFF2A,
    "Alt_L": 0xFFE9,
    "Alt_R": 0xFFEA,
}

dbus.mainloop.glib.DBusGMainLoop(set_as_default=True)
bus = dbus.SessionBus()

for _ in range(100):
    if bus.name_has_owner("org.fcitx.Fcitx5"):
        break
    time.sleep(0.1)
else:
    sys.exit("fcitx5 did not start")

im = dbus.Interface(bus.get_object("org.fcitx.Fcitx5", "/org/freedesktop/portal/inputmethod"),
                    "org.fcitx.Fcitx.InputMethod1")
path, _uuid = im.CreateInputContext([("program", "sweet-harness")])
ic = dbus.Interface(bus.get_object("org.fcitx.Fcitx5", path), "org.fcitx.Fcitx.InputContext1")
controller = dbus.Interface(bus.get_object("org.fcitx.Fcitx5", "/controller"), "org.fcitx.Fcitx.Controller1")

state = {"commit": "", "preedit": "", "candidates": [], "cursor": -1, "aux": "", "mode_tip": ""}


def on_commit(text):
    state["commit"] += str(text)


def on_preedit(spans, _cursor):
    state["preedit"] = "".join(str(s) for s, _ in spans)


def on_ui(preedit, _cursor, aux_up, aux_down, candidates, index, *_rest):
    state["candidates"] = [str(text) for _, text in candidates]
    state["cursor"] = int(index)
    state["aux"] = "".join(str(s) for s, _ in aux_down)
    state["mode_tip"] = "".join(str(s) for s, _ in aux_up)


ic.connect_to_signal("CommitString", on_commit)
ic.connect_to_signal("UpdateFormattedPreedit", on_preedit)
ic.connect_to_signal("UpdateClientSideUI", on_ui)

ic.SetCapability(dbus.UInt64(PREEDIT | FORMATTED_PREEDIT | CLIENT_SIDE_INPUT_PANEL))
ic.FocusIn()
controller.SetCurrentIM("sweetime")


def pump(seconds=0.05):
    end = time.time() + seconds
    ctx = GLib.MainContext.default()
    while time.time() < end:
        while ctx.pending():
            ctx.iteration(False)
        time.sleep(0.005)


def key_event(name, mods=0, released=False):
    sym = KEYSYMS.get(name, ord(name[0]) if len(name) == 1 else None)
    return bool(ic.ProcessKeyEvent(
        dbus.UInt32(sym), dbus.UInt32(0), dbus.UInt32(mods), released, dbus.UInt32(0)))


def key(name, mods=0):
    eaten = key_event(name, mods)
    key_event(name, mods, released=True)
    pump()
    return bool(eaten)


def type_str(text):
    for ch in text:
        key(ch, SHIFT if ch.isupper() else 0)


def clear():
    state.update(commit="", preedit="", candidates=[], cursor=-1, aux="")


failures = 0


def check(name, got, want):
    global failures
    ok = got == want
    failures += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got!r}" + ("" if ok else f" (want {want!r})"))


pump(0.3)
check("current input method", str(controller.CurrentInputMethod()), "sweetime")

# fcitx5-configtool runs an external option as a command unless it is an
# fcitx://config/addon/ URI, which needs a Qt config plugin.
_value, descriptions = controller.GetConfig("fcitx://config/addon/sweetime")
external = [str(props.get("External", ""))
            for _type, options in descriptions
            for name, _kind, _desc, _default, props in options
            if str(name) == "Settings"]
check("settings button runs the settings app",
      [uri.split("/")[-1] for uri in external if not uri.startswith("fcitx://")], ["sweet-settings"])

type_str("kisha")
check("live Ctrl+Backspace consumed", key("BackSpace", CTRL), True)
check("last live segment cleared", state["preedit"], "")
key("a")
check("typing after live deletion", (state["commit"], state["preedit"]), ("", "あ"))
key("Escape")
key("Escape")
clear()

type_str("kyouhatenki")
key("Tab")
check("Tab selects a prediction", state["cursor"], 0)
check("prediction Ctrl+Backspace consumed", key("BackSpace", CTRL), True)
check("prediction keeps earlier segment", state["preedit"], "今日は")
key("a")
after_delete = (state["commit"], state["preedit"])
key("Escape")
key("Escape")
clear()
type_str("kyouhaa")
check("typing after prediction deletion", after_delete, ("", state["preedit"]))
key("Escape")
key("Escape")
clear()

type_str("kyouhaiitenkidesune")
check("live preedit", state["preedit"], "今日はいい天気ですね")
key("Return")
check("commit live conversion", state["commit"], "今日はいい天気ですね")
check("preedit cleared", state["preedit"], "")

clear()
type_str("nihongo")
check("live before alphabet", state["preedit"], "日本語")
key("l")
check("live on alphabet switch", state["preedit"], "日本語")
type_str("Linux")
check("live during alphabet input", (state["preedit"], state["commit"]), ("日本語Linux", ""))
key("j", CTRL)
check("live on kana switch", state["preedit"], "日本語Linux")
key("Return")
check("commit mixed live conversion", state["commit"], "日本語Linux")

clear()
type_str("kisha")
key("space")
key("space")
check("candidate list shown", len(state["candidates"]) > 1, True)
check("second candidate selected", state["cursor"], 1)
check("footer", state["aux"].startswith("2 / "), True)
picked = state["candidates"][1] if len(state["candidates"]) > 1 else ""
key("Return")
check("commit chosen candidate", state["commit"], picked)

clear()
type_str("arigat")
check("suggestions shown", "ありがとう" in state["candidates"], True)
check("suggestions not selected", state["cursor"], -1)
key("Tab")
key("Return")
check("commit suggestion", state["commit"].startswith("ありがとう"), True)

clear()
type_str("ko-hi-")
key("F7")
key("Return")
check("katakana (F7)", state["commit"], "コーヒー")

clear()
type_str("kana")
key("Escape")
key("Escape")
check("escape cancels", (state["preedit"], state["commit"]), ("", ""))

clear()
check("zenkaku/hankaku turns off", key("Zenkaku_Hankaku"), True)
check("off passes keys through", key("a"), False)
key("Zenkaku_Hankaku")
type_str("kana")
key("Return")
check("on again", state["commit"], "かな")

clear()
key("T", SHIFT)
type_str("est")
key("space")
check("shift starts English", state["commit"], "Test ")

clear()
type_str("nginx")
key("space")
key("Return")
check("technical spelling", state["commit"], "Nginx")

clear()
ic.FocusOut()
ic.FocusIn()
# Submit the first press immediately after focus, without pumping the UI.
check("first letter after refocus starts composing", key_event("k"), True)
key_event("k", released=True)
type_str("onnichiha")
key("Return")
check("first letter participates in kana conversion", state["commit"], "こんにちは")

check("left Alt press passes through", key_event("Alt_L"), False)
check("left Alt release passes through", key_event("Alt_L", ALT, released=True), False)
check("left Alt tap switched the IME off", key("a"), False)
key_event("Alt_R")
check("Alt chord passes through", key("x", ALT), False)
key_event("Alt_R", ALT, released=True)
check("chord left the IME off", key("a"), False)
key_event("Alt_R")
key_event("Alt_R", ALT, released=True)
check("right Alt tap switched the IME on", key("a"), True)

key("Escape")
settings = Path(os.environ["XDG_CONFIG_HOME"]) / "sweet-ime" / "config.toml"
# Preserve the [keymap] section migrated from keymap.txt when rewriting [options].
base_config = settings.read_text(encoding="utf-8") if settings.exists() else ""


def write_options(body: str):
    prefix = f"{base_config.rstrip()}\n\n" if base_config.strip() else ""
    previous = settings.stat().st_mtime_ns if settings.exists() else None
    settings.write_text(f"{prefix}[options]\n{body}\n", encoding="utf-8")
    # SettingsWatch compares modification times. Consecutive undo settings
    # can be written in the same clock tick on WSL.
    if settings.stat().st_mtime_ns == previous:
        os.utime(settings, ns=(previous, previous + 1_000_000_000))


for enabled in (True, False, True):
    write_options(f"mode_indicator = {'true' if enabled else 'false'}")
    pump(0.6)  # The addon checks for settings changes at most twice per second.
    for method in ("keyboard-us", "sweetime"):
        state["mode_tip"] = ""
        controller.SetCurrentIM(method)
        pump()
        check(f"switched to {method}", str(controller.CurrentInputMethod()), method)
        check(f"mode tip for {method} with indicator {'on' if enabled else 'off'}",
              bool(state["mode_tip"]), enabled)



# The status area menu, which the tray icon's right-click menu lists. Act as
# a kimpanel panel to read the entries and trigger them.
class Panel(dbus.service.Object):
    def __init__(self):
        self.properties = []
        super().__init__(bus, "/org/kde/impanel")

    @dbus.service.signal("org.kde.impanel")
    def PanelCreated(self):
        pass

    @dbus.service.signal("org.kde.impanel", signature="s")
    def TriggerProperty(self, _key):
        pass


panel = Panel()


def on_register_properties(properties):
    panel.properties = [str(p) for p in properties]


bus.add_signal_receiver(on_register_properties, signal_name="RegisterProperties",
                        dbus_interface="org.kde.kimpanel.inputmethod")
panel_name = dbus.service.BusName("org.kde.impanel", bus)
pump(0.3)
panel.PanelCreated()
ic.FocusOut()
ic.FocusIn()
pump(0.3)
# Each property is "key:label:icon:hint".
menu = {p.split(":")[1]: p.split(":")[0] for p in panel.properties
        if p.startswith("/Fcitx/sweetime-")}
MENU_LABELS = ["ローマ字", "直接入力", "プライベートモード", "設定", "Sweet IME について"]
check("status area menu entries", list(menu), MENU_LABELS)


def trigger(label):
    panel.TriggerProperty(menu[label])
    # The signal reaches fcitx5 asynchronously; give it time to act.
    pump(0.5)


if list(menu) == MENU_LABELS:
    trigger("直接入力")
    check("menu turns the IME off", key("a"), False)
    trigger("ローマ字")
    check("menu turns the IME on", key("a"), True)
    key("Escape")
    trigger("プライベートモード")
    check("menu saves private mode", "private_mode = true" in settings.read_text(encoding="utf-8"),
          True)
    trigger("プライベートモード")
    check("menu turns private mode off",
          "private_mode = false" in settings.read_text(encoding="utf-8"), True)

# The on-screen keyboard service (io.github.sweetime.Keyboard1).
keyboard = dbus.Interface(bus.get_object("org.fcitx.Fcitx5", "/sweetime/keyboard"),
                          "io.github.sweetime.Keyboard1")
keyboard_states = []
bus.add_signal_receiver(lambda *a: keyboard_states.append(tuple(bool(x) for x in a)),
                        signal_name="StateChanged", dbus_interface="io.github.sweetime.Keyboard1",
                        path="/sweetime/keyboard")
keyboard_modes = []
bus.add_signal_receiver(lambda japanese: keyboard_modes.append(bool(japanese)),
                        signal_name="ModeChanged", dbus_interface="io.github.sweetime.Keyboard1",
                        path="/sweetime/keyboard")
deleted = []
ic.connect_to_signal("DeleteSurroundingText", lambda offset, n: deleted.append((int(offset), int(n))))


def keyboard_state():
    return tuple(bool(x) for x in keyboard.GetState())


def last_keyboard_state():
    return keyboard_states[-1] if keyboard_states else None


def set_surrounding(text):
    ic.SetSurroundingText(text, dbus.UInt32(len(text)), dbus.UInt32(len(text)))
    pump()


# Keep the reading as typed, so the checks do not depend on conversion.
write_options("live_conversion = false\nsuggestions = false")
pump(0.6)
controller.SetCurrentIM("sweetime")
capabilities = PREEDIT | FORMATTED_PREEDIT | CLIENT_SIDE_INPUT_PANEL | SURROUNDING_TEXT
ic.SetCapability(dbus.UInt64(capabilities))
set_surrounding("あいう")
key("Escape")
clear()
check("keyboard state when idle", keyboard_state(), (False, False, False))
check("idle Ctrl+J", key("j", CTRL), True)
check("idle Ctrl+G", key("g", CTRL), False)
check("AltGr+l passes through", key("l", 1 << 7), False)
# Sensitive fields can keep the IME active even when password fields do not.
ic.SetCapability(dbus.UInt64(capabilities | SENSITIVE))
check("sensitive field enters alphabet", key("l"), True)
check("sensitive field passes through letters", key("a"), False)
check("sensitive field returns to kana", key("j", CTRL), True)
key("a")
check("sensitive field composes kana", state["preedit"], "あ")
key("Escape")
clear()
ic.SetCapability(dbus.UInt64(capabilities))
check("enter alphabet", key("l"), True)
check("enter alphabet tip", state["mode_tip"], "英")
check("alphabet keeps IME open", bool(keyboard.GetMode()), True)
for name in ["q", "l", "space", "Return", "BackSpace"]:
    check("direct " + name, key(name), False)
ic.Reset()
check("reset keeps alphabet", key("a"), False)
original = ic
ic.FocusOut()
for program, eaten in [("sweet-harness", False), ("another-program", True)]:
    path2, _ = im.CreateInputContext([("program", program)])
    ic = dbus.Interface(bus.get_object("org.fcitx.Fcitx5", path2), "org.fcitx.Fcitx.InputContext1")
    ic.SetCapability(dbus.UInt64(capabilities))
    ic.FocusIn()
    controller.SetCurrentIM("sweetime")
    check("recreated context " + program, key("a"), eaten)
    ic.FocusOut()
    ic.DestroyIC()
ic = original
ic.FocusIn()
controller.SetCurrentIM("sweetime")
check("return to kana", key("j", CTRL), True)
check("return to kana tip", state["mode_tip"], "あ")
type_str("watashihalLinux")
key("j", CTRL)
type_str("wotsukau")
check("mixed preedit", (state["preedit"], state["commit"]), ("わたしはLinuxをつかう", ""))
key("Return")
check("mixed commit", state["commit"], "わたしはLinuxをつかう")
clear()
type_str("kanaq")
check("q katakana", state["preedit"], "カナ")
key("g", CTRL)
check("Ctrl+G reading", state["preedit"], "かな")
key("g", CTRL)
check("Ctrl+G cancel", (state["preedit"], state["commit"]), ("", ""))
type_str("kisha")
key("space")
key("space")
check("second candidate", state["cursor"], 1)
key("g", CTRL)
check("previous candidate", state["cursor"], 0)
key("g", CTRL)
check("cancel first candidate", state["preedit"], "きしゃ")
key("g", CTRL)
clear()
type_str("ka")
check("keyboard state while composing", last_keyboard_state(), (True, False, False))
check("kana variant handled", bool(keyboard.KanaVariant()), True)
pump()
check("kana variant turns か into が", state["preedit"], "が")
key("space")
check("keyboard state while converting", (last_keyboard_state() or ())[:2], (True, True))
key("Return")
committed = state["commit"]
check("keyboard state after commit", last_keyboard_state(), (False, False, True))
set_surrounding("あいう" + committed)
ic.SetCapability(dbus.UInt64(capabilities | PASSWORD))
check("undo refuses a newly private field", bool(keyboard.Undo()), False)
ic.SetCapability(dbus.UInt64(capabilities))
write_options("live_conversion = false\nsuggestions = false\nundo_commit = false")
check("undo honors the changed setting without a key event", bool(keyboard.Undo()), False)
write_options("live_conversion = false\nsuggestions = false")
check("undo handled", bool(keyboard.Undo()), True)
pump()
check("undo deletes the commit", deleted[-1:], [(-len(committed), len(committed))])
check("undo restores the reading", state["preedit"], "が")
check("keyboard state after undo", keyboard_state(), (True, False, False))
key("Escape")
clear()
set_surrounding("あいう")
type_str("ka")
key("Return")
set_surrounding("べつの文")
check("undo refuses a changed document", bool(keyboard.Undo()), False)
check("half space handled", bool(keyboard.HalfSpace()), True)
pump()
check("half space commits a space", state["commit"].endswith(" "), True)
check("keyboard mode is Japanese", bool(keyboard.GetMode()), True)
keyboard_modes.clear()
check("set mode to direct input", bool(keyboard.SetMode(False)), True)
pump()
check("keyboard mode after SetMode(false)", bool(keyboard.GetMode()), False)
check("ModeChanged after SetMode(false)", keyboard_modes[-1:], [False])
check("direct input passes keys through", key("a"), False)
check("set mode to Japanese", bool(keyboard.SetMode(True)), True)
pump()
check("ModeChanged after SetMode(true)", keyboard_modes[-1:], [True])
check("set mode to the current mode", bool(keyboard.SetMode(True)), True)
keyboard_modes.clear()
# Keys Sweet IME handles itself (the harness keymap: LeftAlt off, RightAlt on).
key_event("Alt_L")
key_event("Alt_L", ALT, released=True)
pump()
check("ModeChanged after the off key", keyboard_modes[-1:], [False])
check("ModeChanged after the off key tip", state["mode_tip"], "A")
check("keyboard mode after the off key", bool(keyboard.GetMode()), False)
key_event("Alt_R")
key_event("Alt_R", ALT, released=True)
pump()
check("ModeChanged after the on key", keyboard_modes[-1:], [True])
# fcitx5 takes Zenkaku_Hankaku as its trigger key and switches input methods.
key("Zenkaku_Hankaku")
check("ModeChanged when fcitx5 switches away", keyboard_modes[-1:], [False])
key("Zenkaku_Hankaku")
check("ModeChanged when fcitx5 switches back", keyboard_modes[-1:], [True])
controller.SetCurrentIM("keyboard-us")
pump()
check("keyboard state with another input method", keyboard_state(), (False, False, False))
check("keyboard mode with another input method", bool(keyboard.GetMode()), False)
check("set mode with another input method", bool(keyboard.SetMode(True)), False)
check("kana variant with another input method", bool(keyboard.KanaVariant()), False)
check("half space with another input method", bool(keyboard.HalfSpace()), False)
check("undo with another input method", bool(keyboard.Undo()), False)
controller.SetCurrentIM("sweetime")
pump()

print("ALL PASSED" if failures == 0 else f"{failures} FAILED")
sys.exit(1 if failures else 0)
