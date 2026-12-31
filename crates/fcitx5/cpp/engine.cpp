// Sweet IME input method engine for fcitx5.
//
// A thin frontend: key events go to the Rust engine (sweet_ime.h), and the
// resulting commit text, preedit and candidate page are shown through
// fcitx5's input panel. Candidate windows are drawn by fcitx5 (classicui on
// Wayland compositors with input-method-v2, such as niri).

#include <fcitx-config/configuration.h>
#include <fcitx-config/iniparser.h>
#include <fcitx-config/rawconfig.h>
#include <fcitx-utils/dbus/bus.h>
#include <fcitx-utils/dbus/objectvtable.h>
#include <fcitx-utils/eventdispatcher.h>
#include <fcitx-utils/key.h>
#include <fcitx-utils/log.h>
#include <fcitx-utils/misc.h>
#include <fcitx-utils/utf8.h>
#include <fcitx/action.h>
#include <fcitx/addonfactory.h>
#include <fcitx/addoninstance.h>
#include <fcitx/addonmanager.h>
#include <fcitx/candidatelist.h>
#include <fcitx/globalconfig.h>
#include <fcitx/inputcontext.h>
#include <fcitx/inputcontextmanager.h>
#include <fcitx/inputcontextproperty.h>
#include <fcitx/inputmethodengine.h>
#include <fcitx/inputmethodmanager.h>
#include <fcitx/inputpanel.h>
#include <fcitx/instance.h>
#include <fcitx/statusarea.h>
#include <fcitx/text.h>
#include <fcitx/userinterface.h>
#include <fcitx/userinterfacemanager.h>

#include "segments.h"

#include <cstdlib>
#include <dlfcn.h>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "sweet_ime.h"

#ifndef SWEET_SETTINGS_PATH
#define SWEET_SETTINGS_PATH "sweet-settings"
#endif

namespace {

FCITX_DEFINE_LOG_CATEGORY(sweet_log, "sweetime");
#define SWEET_DEBUG() FCITX_LOGC(sweet_log, Debug)
#define SWEET_WARN() FCITX_LOGC(sweet_log, Warn)

constexpr std::string_view SWEET_INPUT_METHOD = "sweetime";

// fcitx5-configtool runs a command given as an external option itself. It
// hands an fcitx://config/addon/ URI to a Qt config plugin instead, and
// Sweet IME has none.
FCITX_CONFIGURATION(
    SweetConfig,
    fcitx::ExternalOption settings{this, "Settings", "Sweet IME の設定", SWEET_SETTINGS_PATH};);

class SweetEngine;

} // namespace

// The dbus addon's public header declares this function. Some distributions
// ship that header only in a separate development package, so declare it
// here, as fcitx5's own addons see it. The macro opens namespace fcitx.
FCITX_ADDON_DECLARE_FUNCTION(DBusModule, bus, fcitx::dbus::Bus *());

namespace {

/// io.github.sweetime.Keyboard1 at /sweetime/keyboard on fcitx5's bus
/// connection: the keys and state an on-screen keyboard cannot get from
/// keysyms or the virtual keyboard panel. Every call works on the most
/// recent input context and does nothing unless Sweet IME is its input
/// method.
/// The session bus policy controls which clients can send keyboard requests.
class SweetKeyboardService : public fcitx::dbus::ObjectVTable<SweetKeyboardService> {
public:
    explicit SweetKeyboardService(SweetEngine *engine) : engine_(engine) {}

    bool kanaVariant();
    bool halfSpace();
    bool undo();
    std::tuple<bool, bool, bool> getState();
    bool getMode();
    bool setMode(bool japanese);

private:
    SweetEngine *engine_;

    FCITX_OBJECT_VTABLE_METHOD(kanaVariant, "KanaVariant", "", "b");
    FCITX_OBJECT_VTABLE_METHOD(halfSpace, "HalfSpace", "", "b");
    FCITX_OBJECT_VTABLE_METHOD(undo, "Undo", "", "b");
    FCITX_OBJECT_VTABLE_METHOD(getState, "GetState", "", "bbb");
    FCITX_OBJECT_VTABLE_METHOD(getMode, "GetMode", "", "b");
    FCITX_OBJECT_VTABLE_METHOD(setMode, "SetMode", "b", "b");

public:
    FCITX_OBJECT_VTABLE_SIGNAL(stateChanged, "StateChanged", "bbb");
    // Japanese input (true) or direct input (false).
    FCITX_OBJECT_VTABLE_SIGNAL(modeChanged, "ModeChanged", "b");
};

/// An entry in the status area, which the tray icon's right-click menu
/// lists. The entries match the Windows taskbar menu without its separators,
/// which kimpanel would show as blank entries.
class SweetMenuAction : public fcitx::Action {
public:
    using Activate = std::function<void(fcitx::InputContext *)>;
    using Checked = std::function<bool(fcitx::InputContext *)>;

    SweetMenuAction(std::string text, Activate activate, Checked checked = {})
        : text_(std::move(text)), activate_(std::move(activate)), checked_(std::move(checked)) {
        setCheckable(static_cast<bool>(checked_));
    }

    std::string shortText(fcitx::InputContext *) const override { return text_; }
    std::string icon(fcitx::InputContext *) const override { return {}; }
    bool isChecked(fcitx::InputContext *ic) const override { return ic && checked_ && checked_(ic); }
    void activate(fcitx::InputContext *ic) override {
        if (ic) {
            activate_(ic);
        }
    }

private:
    std::string text_;
    Activate activate_;
    Checked checked_;
};

/// Identifies an input context for the live-conversion callback, which
/// runs on a worker thread and may outlive the context.
struct NotifyTarget {
    SweetEngine *engine;
    fcitx::ICUUID uuid;
};

class SweetState : public fcitx::InputContextProperty {
public:
    SweetState(SweetEngine *engine, fcitx::InputContext &ic);
    ~SweetState() override { sweet_context_free(ctx_); }
    SweetState(const SweetState &) = delete;
    SweetState &operator=(const SweetState &) = delete;

    SweetContext *ctx() const { return ctx_; }
    void resetKeys() {
        if (ctx_) {
            sweet_reset_modifier_tap(ctx_);
        }
        firstLetter_ = true;
    }
    bool takeFirstLetter() { return std::exchange(firstLetter_, false); }
    bool switchedToKeyboard = false;

private:
    SweetContext *ctx_;
    NotifyTarget target_;
    bool firstLetter_ = true;
};

class SweetEngine : public fcitx::InputMethodEngineV2 {
public:
    explicit SweetEngine(fcitx::Instance *instance)
        : instance_(instance),
          factory_(std::in_place, [this](fcitx::InputContext &ic) { return new SweetState(this, ic); }) {
        if (!sweet_init()) {
            SWEET_WARN() << "system.dict not found; Sweet IME will pass keys through";
        }
        instance_->inputContextManager().registerProperty("sweetimeState", &*factory_);
        instance_->inputContextManager().registerProperty(sweetime::kSegmentsProperty,
                                                          &segmentsFactory_);
        switchWatcher_ = instance_->watchEvent(
            fcitx::EventType::InputContextSwitchInputMethod, fcitx::EventWatcherPhase::PostInputMethod,
            [this](fcitx::Event &base) {
                const auto &event = static_cast<const fcitx::InputContextSwitchInputMethodEvent &>(base);
                auto *ic = event.inputContext();
                const auto method = instance_->inputMethod(ic);
                if (event.oldInputMethod() == SWEET_INPUT_METHOD || method == SWEET_INPUT_METHOD) {
                    state(ic)->switchedToKeyboard = method.starts_with("keyboard-");
                }
            });
        // Older fcitx5 versions queue the same notification for display
        // after the update event but do not expose the flush event yet.
#ifdef SWEET_HAVE_FLUSH_UI_EVENT
        constexpr auto panelEventType = fcitx::EventType::InputContextFlushUI;
        using PanelEvent = fcitx::InputContextFlushUIEvent;
#else
        constexpr auto panelEventType = fcitx::EventType::InputContextUpdateUI;
        using PanelEvent = fcitx::InputContextUpdateUIEvent;
#endif
        panelWatcher_ = instance_->watchEvent(
            panelEventType, fcitx::EventWatcherPhase::PreInputMethod,
            [this](fcitx::Event &base) {
                const auto &event = static_cast<const PanelEvent &>(base);
                if (event.component() == fcitx::UserInterfaceComponent::InputPanel) {
                    suppressModeTip(event.inputContext());
                }
            });
        auto &ui = instance_->userInterfaceManager();
        ui.registerAction("sweetime-roman", &romanAction_);
        ui.registerAction("sweetime-direct", &directAction_);
        ui.registerAction("sweetime-private", &privateAction_);
        ui.registerAction("sweetime-settings", &settingsAction_);
        ui.registerAction("sweetime-about", &aboutAction_);
        // The dbus addon is optional: without it there is no keyboard service.
        if (auto *dbus = instance_->addonManager().addon("dbus", true)) {
            auto *bus = dbus->call<fcitx::IDBusModule::bus>();
            if (!bus || !bus->addObjectVTable("/sweetime/keyboard", "io.github.sweetime.Keyboard1",
                                              keyboardService_)) {
                SWEET_WARN() << "Could not register the on-screen keyboard service";
            }
        }
        dispatcher_.attach(&instance_->eventLoop());
        checkForUpdate();
    }

    ~SweetEngine() override {
        // fcitx5 is exiting or restarting: send what is pending.
        sweet_feedback_flush();
        // Destroy the property factory first so every SweetState frees its
        // context and clears its live-notify callback before dispatcher_ is
        // detached and destroyed.
        factory_.reset();
        dispatcher_.detach();
    }

    void keyEvent(const fcitx::InputMethodEntry &, fcitx::KeyEvent &event) override {
        auto *ic = event.inputContext();
        auto *input = state(ic);
        auto *ctx = input->ctx();
        if (!ctx) {
            return;
        }
        // Not normalized: normalize() drops Shift from Shift+letter, which
        // starts a temporary English word.
        const fcitx::Key key = event.rawKey();
        const auto states = key.states();
        uint32_t mods = event.isRelease() ? SWEET_MOD_RELEASE : 0;
        if (states.test(fcitx::KeyState::Super) || states.test(fcitx::KeyState::Super2) ||
            states.test(fcitx::KeyState::Mod5)) { // AltGr on XKB layouts
            mods |= SWEET_MOD_SUPER;
        }
        if (states.test(fcitx::KeyState::Shift)) {
            mods |= SWEET_MOD_SHIFT;
        }
        if (states.test(fcitx::KeyState::Ctrl)) {
            mods |= SWEET_MOD_CTRL;
        }
        if (states.test(fcitx::KeyState::Alt)) {
            mods |= SWEET_MOD_ALT;
        }
        const uint32_t sym = static_cast<uint32_t>(key.sym());
        const uint32_t unicode = fcitx::Key::keySymToUnicode(key.sym());
        if (!event.isRelease() && !key.isModifier()) {
            prepareKey(ic, ctx);
        }
        // Backspace right after committing a reading with letters left in
        // it (とーkん): edit the reading again instead of deleting ん.
        if (!event.isRelease() && key.sym() == FcitxKey_BackSpace && (mods & ~SWEET_MOD_RELEASE) == 0 &&
            sweet_backspace_reopens(ctx) && takeBackCommit(ic, true)) {
            event.filterAndAccept();
            return;
        }
        const uint32_t r = sweet_process_key(ctx, sym, unicode, mods, allowCloud(ic));
        if (!event.isRelease() &&
            ((unicode >= 'a' && unicode <= 'z') || (unicode >= 'A' && unicode <= 'Z')) &&
            input->takeFirstLetter()) {
            SWEET_DEBUG() << "First letter after input-context activation: open=" << sweet_is_open(ctx)
                          << " modifiers=" << mods << " consumed=" << !!(r & SWEET_RESULT_CONSUMED);
        }
        if (!(r & SWEET_RESULT_CONSUMED)) {
            return;
        }
        // Modifier presses go to the client, so send the matching release too.
        if (!event.isRelease()) {
            event.filterAndAccept();
        }
        updateUI(ic, ctx);
        if (r & SWEET_RESULT_MODE_CHANGED) {
            const auto &program = ic->program();
            if (!program.empty()) {
                if (sweet_is_alphabet(ctx)) {
                    alphabetPrograms_.insert(program);
                } else {
                    alphabetPrograms_.erase(program);
                }
            }
            modeChanged(ic, ctx);
        }
    }

    void activate(const fcitx::InputMethodEntry &, fcitx::InputContextEvent &event) override {
        auto *ic = event.inputContext();
        auto *input = state(ic);
        input->resetKeys();
        if (auto *ctx = input->ctx()) {
            const auto &program = ic->program();
            sweet_activate_desktop(ctx, program.empty() ? sweet_is_alphabet(ctx)
                                                        : alphabetPrograms_.count(program) != 0);
            sweet_set_private(ctx, privateField(ic));
        }
        auto &status = ic->statusArea();
        status.clearGroup(fcitx::StatusGroup::InputMethod);
        for (auto *action : menuActions()) {
            status.addAction(fcitx::StatusGroup::InputMethod, action);
        }
        ic->updateUserInterface(fcitx::UserInterfaceComponent::StatusArea);
        notifyKeyboardState(ic, true);
        notifyKeyboardMode(ic, true);
    }

    void deactivate(const fcitx::InputMethodEntry &, fcitx::InputContextEvent &event) override {
        // Focus moved away or another input method was chosen: keep the
        // text, as Windows does.
        auto *ic = event.inputContext();
        auto *input = state(ic);
        input->resetKeys();
        auto *ctx = input->ctx();
        if (ctx && sweet_is_active(ctx)) {
            sweet_set_private(ctx, privateField(ic));
            sweet_set_feedback_field(ctx, feedbackField(ic));
            sweet_commit_all(ctx);
            updateUI(ic, ctx);
        }
        // Sweet IME no longer handles this context.
        sendKeyboardState({false, false, false}, true);
        sendKeyboardMode(false, true);
        // After a minute without typing, keep only the shared, memory-mapped
        // model weights, as an application in the background does on Windows.
        sweet_release_memory_when_idle();
    }

    void reset(const fcitx::InputMethodEntry &, fcitx::InputContextEvent &event) override {
        auto *ic = event.inputContext();
        auto *input = state(ic);
        input->resetKeys();
        auto *ctx = input->ctx();
        if (ctx && sweet_is_active(ctx)) {
            sweet_set_private(ctx, privateField(ic));
            sweet_set_feedback_field(ctx, feedbackField(ic));
            sweet_commit_all(ctx);
            updateUI(ic, ctx);
        }
        notifyKeyboardState(ic, true);
        notifyKeyboardMode(ic, true);
    }

    std::string subModeLabelImpl(const fcitx::InputMethodEntry &, fcitx::InputContext &ic) override {
        auto *ctx = state(&ic)->ctx();
        if (!ctx || !sweet_is_open(ctx)) {
            return "A";
        }
        return sweet_is_alphabet(ctx) ? "英" : "あ";
    }

    const fcitx::Configuration *getConfig() const override { return &config_; }

    /// A candidate was clicked (absolute index).
    void selectCandidate(fcitx::InputContext *ic, uint32_t index) {
        auto *ctx = state(ic)->ctx();
        if (ctx) {
            // The field may have become sensitive while the candidate window
            // was open; refresh both flags before the commit can be reported.
            sweet_set_private(ctx, privateField(ic));
            sweet_set_feedback_field(ctx, feedbackField(ic));
        }
        if (ctx && sweet_select_candidate(ctx, index)) {
            updateUI(ic, ctx);
        }
    }

    // On-screen keyboard service (SweetKeyboardService).

    /// The focused input context Sweet IME handles, or null.
    fcitx::InputContext *keyboardTarget() {
        auto *ic = instance_->mostRecentInputContext();
        if (!ic || !ic->hasFocus() || instance_->inputMethodEngine(ic) != this) {
            return nullptr;
        }
        return state(ic)->ctx() ? ic : nullptr;
    }

    bool keyboardSpecial(uint32_t kind) {
        auto *ic = keyboardTarget();
        if (!ic) {
            return false;
        }
        auto *ctx = state(ic)->ctx();
        prepareKey(ic, ctx);
        const uint32_t r = sweet_process_special(ctx, kind, allowCloud(ic));
        if (r & SWEET_RESULT_CONSUMED) {
            updateUI(ic, ctx);
            return true;
        }
        if (kind == SWEET_SPECIAL_HALF_SPACE) {
            // Direct input: type the space itself.
            ic->commitString(" ");
            notifyKeyboardState(ic, false);
            return true;
        }
        return false;
    }

    /// Takes the last commit back into the reading, once the document is
    /// reported to still have it right before the caret. A true result means
    /// deletion was requested; the frontend does not acknowledge deletion.
    bool keyboardUndo() {
        auto *ic = keyboardTarget();
        return ic && takeBackCommit(ic, false);
    }

    /// Deletes the last commit before the caret, once the document shows it
    /// is still there, and edits its reading again: as it was (`reopen`
    /// false) or without its last key (Backspace on とーkん).
    bool takeBackCommit(fcitx::InputContext *ic, bool reopen) {
        if (!canVerifyUndo(ic)) {
            return false;
        }
        auto *ctx = state(ic)->ctx();
        if (!ctx) {
            return false;
        }
        sweet_set_private(ctx, privateField(ic));
        const char *text = sweet_undoable_commit(ctx);
        if (!text || !*text) {
            return false;
        }
        const std::string commit(text);
        const auto &surrounding = ic->surroundingText();
        const std::string &document = surrounding.text();
        const auto commitLength = fcitx::utf8::length(commit);
        const auto documentLength = fcitx::utf8::length(document);
        const auto cursor = surrounding.cursor();
        if (commitLength == fcitx::utf8::INVALID_LENGTH || documentLength == fcitx::utf8::INVALID_LENGTH ||
            surrounding.anchor() != cursor || cursor > documentLength || cursor < commitLength) {
            return false;
        }
        const auto begin = fcitx::utf8::nextNChar(document.begin(), cursor - commitLength);
        const auto end = fcitx::utf8::nextNChar(begin, commitLength);
        if (std::string_view(&*begin, end - begin) != commit) {
            return false;
        }
        if (!(reopen ? sweet_reopen_commit(ctx) : sweet_undo_commit(ctx))) {
            return false;
        }
        ic->deleteSurroundingText(-static_cast<int>(commitLength), commitLength);
        updateUI(ic, ctx);
        return true;
    }

    bool keyboardMode() {
        auto *ic = keyboardTarget();
        return ic && sweet_is_open(state(ic)->ctx());
    }

    bool keyboardSetMode(bool japanese) {
        auto *ic = keyboardTarget();
        if (!ic) {
            return false;
        }
        // As the status area menu's ローマ字 and 直接入力 do.
        setMode(ic, japanese);
        return sweet_is_open(state(ic)->ctx()) == japanese;
    }

    /// Sends ModeChanged for `ic` when its mode differs from the last one
    /// sent, or always with `force` (the focused context changed).
    void notifyKeyboardMode(fcitx::InputContext *ic, bool force) {
        if (ic != instance_->mostRecentInputContext()) {
            return;
        }
        sendKeyboardMode(keyboardMode(), force);
    }

    void sendKeyboardMode(bool japanese, bool force) {
        if (!force && lastKeyboardMode_ == japanese) {
            return;
        }
        lastKeyboardMode_ = japanese;
        if (keyboardService_.isRegistered()) {
            keyboardService_.modeChanged(japanese);
        }
    }

    std::tuple<bool, bool, bool> keyboardState() {
        auto *ic = keyboardTarget();
        if (!ic) {
            return {false, false, false};
        }
        const uint32_t bits = sweet_keyboard_state(state(ic)->ctx());
        return {(bits & SWEET_STATE_COMPOSING) != 0, (bits & SWEET_STATE_CONVERTING) != 0,
                (bits & SWEET_STATE_CAN_UNDO) != 0 && canVerifyUndo(ic)};
    }

    /// Sends StateChanged for `ic` when its state differs from the last one
    /// sent, or always with `force` (the focused context changed).
    void notifyKeyboardState(fcitx::InputContext *ic, bool force) {
        if (ic != instance_->mostRecentInputContext()) {
            return;
        }
        sendKeyboardState(keyboardState(), force);
    }

    void sendKeyboardState(std::tuple<bool, bool, bool> state, bool force) {
        if (!force && lastKeyboardState_ == state) {
            return;
        }
        lastKeyboardState_ = state;
        if (keyboardService_.isRegistered()) {
            keyboardService_.stateChanged(std::get<0>(state), std::get<1>(state), std::get<2>(state));
        }
    }

    /// Worker thread: a refined live conversion is ready.
    static void onLiveReady(void *user) {
        auto target = *static_cast<NotifyTarget *>(user);
        target.engine->dispatcher_.schedule([target]() { target.engine->applyLive(target.uuid); });
    }

private:
    SweetState *state(fcitx::InputContext *ic) { return ic->propertyFor(&*factory_); }

    std::vector<fcitx::Action *> menuActions() {
        return {&romanAction_, &directAction_, &privateAction_, &settingsAction_, &aboutAction_};
    }

    bool isOpen(fcitx::InputContext *ic) {
        auto *ctx = state(ic)->ctx();
        return ctx && sweet_is_open(ctx);
    }

    bool isPrivateMode(fcitx::InputContext *ic) {
        auto *ctx = state(ic)->ctx();
        return ctx && sweet_private_mode(ctx);
    }

    /// The status area menu chose ローマ字 (open) or 直接入力.
    void setMode(fcitx::InputContext *ic, bool open) {
        auto *ctx = state(ic)->ctx();
        if (!ctx || sweet_is_open(ctx) == open) {
            return;
        }
        // Turning the IME off commits the composition, as the toggle key does.
        sweet_set_private(ctx, privateField(ic));
        sweet_set_feedback_field(ctx, feedbackField(ic));
        sweet_set_open(ctx, open);
        updateUI(ic, ctx);
        modeChanged(ic, ctx);
    }

    void modeChanged(fcitx::InputContext *ic, SweetContext *ctx) {
        ic->updateUserInterface(fcitx::UserInterfaceComponent::StatusArea);
        updateMenu(ic);
        notifyKeyboardMode(ic, false);
        // The "show input mode" setting controls this popup badge, like
        // the caret badge on Windows. The panel label stays as it is.
        if (sweet_mode_indicator(ctx)) {
            instance_->showInputMethodInformation(ic);
        }
    }

    void togglePrivateMode(fcitx::InputContext *ic) {
        auto *ctx = state(ic)->ctx();
        if (!ctx) {
            return;
        }
        if (!sweet_set_private_mode(ctx, !sweet_private_mode(ctx))) {
            SWEET_WARN() << "Could not save the private mode setting; it applies to this window only";
        }
        updateMenu(ic);
    }

    void updateMenu(fcitx::InputContext *ic) {
        for (auto *action : menuActions()) {
            action->update(ic);
        }
    }

    void suppressModeTip(fcitx::InputContext *ic) {
        const auto *entry = instance_->inputMethodEntry(ic);
        if (!entry) {
            return;
        }
        const auto &method = entry->uniqueName();
        if (method != SWEET_INPUT_METHOD &&
            (!method.starts_with("keyboard-") || !std::exchange(state(ic)->switchedToKeyboard, false))) {
            return;
        }
        auto *ctx = state(ic)->ctx();
        if (!ctx || sweet_mode_indicator(ctx)) {
            return;
        }

        const bool compact = instance_->globalConfig().compactInputMethodInformation();
        const auto label = compact ? instance_->inputMethodLabel(ic) : std::string();
        const auto &name = label.empty() ? entry->name() : label;
        const auto isModeTip = [&](const fcitx::Text &text) {
            if (text.empty()) {
                return false;
            }
            const auto message = text.toString();
            // Group-qualified tips append the same input method name.
            return message == name ||
                   (!compact && instance_->inputMethodManager().groupCount() > 1 &&
                    message.ends_with(": " + name));
        };

        auto &panel = ic->inputPanel();
        // fcitx5 5.1.22 moved its tip from aux up to a separate overlay.
        // Resolve the newer API at runtime for builds with older headers.
        using GetOverlay = const fcitx::Text &(*)(const fcitx::InputPanel *);
        using SetOverlay = void (*)(fcitx::InputPanel *, fcitx::Text);
        static const auto getOverlay = reinterpret_cast<GetOverlay>(
            dlsym(RTLD_DEFAULT, "_ZNK5fcitx10InputPanel14overlayMessageEv"));
        static const auto setOverlay = reinterpret_cast<SetOverlay>(
            dlsym(RTLD_DEFAULT, "_ZN5fcitx10InputPanel17setOverlayMessageENS_4TextE"));
        if (getOverlay && setOverlay) {
            if (isModeTip(getOverlay(&panel))) {
                setOverlay(&panel, fcitx::Text());
            }
        } else if (isModeTip(panel.auxUp())) {
            panel.setAuxUp(fcitx::Text());
        }
    }

    static bool allowCloud(fcitx::InputContext *ic) {
        const auto flags = ic->capabilityFlags();
        return !flags.test(fcitx::CapabilityFlag::Password) &&
               !flags.test(fcitx::CapabilityFlag::Sensitive);
    }

    /// Password and sensitive fields must not have conversions learned.
    static bool privateField(fcitx::InputContext *ic) {
        const auto flags = ic->capabilityFlags();
        return flags.test(fcitx::CapabilityFlag::Password) ||
               flags.test(fcitx::CapabilityFlag::Sensitive);
    }

    /// Alpha feedback is collected only from plain text fields: not from
    /// passwords, sensitive or private fields, or fields for addresses,
    /// names, numbers or other special purposes.
    static bool feedbackField(fcitx::InputContext *ic) {
        const auto flags = ic->capabilityFlags();
        for (auto flag : {fcitx::CapabilityFlag::Password, fcitx::CapabilityFlag::Sensitive,
                          fcitx::CapabilityFlag::Email, fcitx::CapabilityFlag::Url,
                          fcitx::CapabilityFlag::Name, fcitx::CapabilityFlag::Dialable,
                          fcitx::CapabilityFlag::Number, fcitx::CapabilityFlag::Digit,
                          fcitx::CapabilityFlag::Date, fcitx::CapabilityFlag::Time,
                          fcitx::CapabilityFlag::Terminal}) {
            if (flags.test(flag)) {
                return false;
            }
        }
        return true;
    }

    void applyLive(const fcitx::ICUUID &uuid) {
        auto *ic = instance_->inputContextManager().findByUUID(uuid);
        if (!ic || instance_->inputMethodEngine(ic) != this) {
            return;
        }
        auto *ctx = state(ic)->ctx();
        if (ctx && sweet_apply_live(ctx, allowCloud(ic))) {
            updateUI(ic, ctx);
        }
    }

    /// Only a document that reports the text around the caret can show
    /// that the last commit is still there to take back.
    static bool canVerifyUndo(fcitx::InputContext *ic) {
        return ic->capabilityFlags().test(fcitx::CapabilityFlag::SurroundingText) &&
               ic->surroundingText().isValid();
    }

    /// What keyEvent sets before the engine sees a key.
    void prepareKey(fcitx::InputContext *ic, SweetContext *ctx) {
        if (sweet_is_open(ctx)) {
            const bool priv = privateField(ic);
            sweet_set_feedback_field(ctx, feedbackField(ic));
            sweet_set_private(ctx, priv);
            if (priv) {
                sweet_set_left_context(ctx, "");
            } else if (!sweet_is_active(ctx)) {
                setLeftContext(ic, ctx);
            }
        }
    }

    void setLeftContext(fcitx::InputContext *ic, SweetContext *ctx) {
        std::string left;
        if (ic->capabilityFlags().test(fcitx::CapabilityFlag::SurroundingText) && ic->surroundingText().isValid()) {
            const auto &st = ic->surroundingText();
            const std::string &text = st.text();
            const auto len = fcitx::utf8::length(text);
            if (len != fcitx::utf8::INVALID_LENGTH && st.cursor() <= len) {
                auto end = fcitx::utf8::nextNChar(text.begin(), st.cursor());
                left.assign(text.begin(), end);
            }
        }
        // A client can send an arbitrarily long surrounding text; keep only
        // the tail so the shared IME process cannot be made to hold megabytes.
        constexpr size_t MAX_LEFT_CONTEXT = 4000;
        if (left.size() > MAX_LEFT_CONTEXT) {
            left.erase(0, left.size() - MAX_LEFT_CONTEXT);
            while (!left.empty() &&
                   (static_cast<unsigned char>(left.front()) & 0xC0) == 0x80) {
                left.erase(0, 1);
            }
        }
        sweet_set_left_context(ctx, left.c_str());
    }

    void updateUI(fcitx::InputContext *ic, SweetContext *ctx);

    // The settings app checks GitHub at most once a day, honors the
    // automatic check setting, and shows a desktop notification.
    static void checkForUpdate() {
        if (std::getenv("SWEET_NO_UPDATE_CHECK") == nullptr) {
            fcitx::startProcess({SWEET_SETTINGS_PATH, "--check-update"});
        }
    }

    fcitx::Instance *instance_;
    fcitx::EventDispatcher dispatcher_;
    std::optional<fcitx::FactoryFor<SweetState>> factory_;
    fcitx::FactoryFor<sweetime::SegmentsProperty> segmentsFactory_{
        [](fcitx::InputContext &) { return new sweetime::SegmentsProperty; }};
    SweetConfig config_;
    std::unique_ptr<fcitx::HandlerTableEntry<fcitx::EventHandler>> switchWatcher_;
    std::unique_ptr<fcitx::HandlerTableEntry<fcitx::EventHandler>> panelWatcher_;
    SweetKeyboardService keyboardService_{this};
    std::optional<std::tuple<bool, bool, bool>> lastKeyboardState_;
    std::optional<bool> lastKeyboardMode_;
    // Clients can recreate the context on Enter. Never share their text.
    std::unordered_set<std::string> alphabetPrograms_;
    SweetMenuAction romanAction_{
        "ローマ字", [this](fcitx::InputContext *ic) { setMode(ic, true); },
        [this](fcitx::InputContext *ic) { return isOpen(ic); }};
    SweetMenuAction directAction_{
        "直接入力", [this](fcitx::InputContext *ic) { setMode(ic, false); },
        [this](fcitx::InputContext *ic) { return !isOpen(ic); }};
    SweetMenuAction privateAction_{
        "プライベートモード", [this](fcitx::InputContext *ic) { togglePrivateMode(ic); },
        [this](fcitx::InputContext *ic) { return isPrivateMode(ic); }};
    SweetMenuAction settingsAction_{"設定", [](fcitx::InputContext *) {
                                        fcitx::startProcess({SWEET_SETTINGS_PATH});
                                    }};
    SweetMenuAction aboutAction_{"Sweet IME について", [](fcitx::InputContext *) {
                                     fcitx::startProcess({SWEET_SETTINGS_PATH, "--page", "about"});
                                 }};
};

SweetState::SweetState(SweetEngine *engine, fcitx::InputContext &ic)
    : ctx_(sweet_context_new()), target_{engine, ic.uuid()} {
    if (ctx_) {
        sweet_context_set_notify(ctx_, &SweetEngine::onLiveReady, &target_);
    }
}

class SweetCandidateWord : public fcitx::CandidateWord {
public:
    SweetCandidateWord(SweetEngine *engine, const char *text, uint32_t index)
        : fcitx::CandidateWord(fcitx::Text(text)), engine_(engine), index_(index) {}

    void select(fcitx::InputContext *ic) const override { engine_->selectCandidate(ic, index_); }

private:
    SweetEngine *engine_;
    uint32_t index_;
};

void SweetEngine::updateUI(fcitx::InputContext *ic, SweetContext *ctx) {
    const char *commit = sweet_commit_text(ctx);
    if (commit && commit[0] != '\0') {
        ic->commitString(commit);
    }
    auto &panel = ic->inputPanel();
    panel.reset();

    const char *prePtr = sweet_preedit_text(ctx);
    const std::string_view pre = prePtr ? std::string_view(prePtr) : std::string_view{};
    fcitx::Text text;
    auto &segments = ic->propertyFor(&segmentsFactory_)->segments;
    segments.clear();
    const uint32_t spans = sweet_preedit_span_count(ctx);
    for (uint32_t i = 0; i < spans; ++i) {
        uint32_t start = 0, end = 0, attr = 0;
        sweet_preedit_span(ctx, i, &start, &end, &attr);
        if (start > end || end > pre.size()) {
            continue;
        }
        fcitx::TextFormatFlags fmt = fcitx::TextFormatFlag::Underline;
        if (attr == SWEET_SPAN_FOCUSED) {
            fmt |= fcitx::TextFormatFlag::HighLight;
        }
        std::string part(pre.substr(start, end - start));
        segments.push_back({part, attr == SWEET_SPAN_FOCUSED});
        text.append(std::move(part), fmt);
    }
    const uint32_t caret = std::min<uint32_t>(sweet_preedit_caret(ctx), static_cast<uint32_t>(pre.size()));
    text.setCursor(static_cast<int>(caret));
    if (ic->capabilityFlags().test(fcitx::CapabilityFlag::Preedit)) {
        panel.setClientPreedit(text);
    } else {
        panel.setPreedit(text);
    }
    // The typed keys (konnnitiha) above the candidates, like on Windows.
    const char *typed = sweet_typed_input(ctx);
    if (typed && typed[0] != '\0') {
        panel.setAuxUp(fcitx::Text(typed));
    }

    const uint32_t n = sweet_candidate_count(ctx);
    if (n > 0) {
        static constexpr const char *kNumberLabels[] = {
            "1. ", "2. ", "3. ", "4. ", "5. ", "6. ", "7. ", "8. ", "9. ",
        };
        const bool suggestion = sweet_candidate_kind(ctx) == 1;
        const uint32_t first = sweet_candidate_page_start(ctx);
        auto list = std::make_unique<fcitx::CommonCandidateList>();
        list->setLayoutHint(fcitx::CandidateLayoutHint::Vertical);
        list->setPageSize(static_cast<int>(n));
        std::vector<std::string> labels;
        labels.reserve(n);
        for (uint32_t i = 0; i < n; ++i) {
            list->append<SweetCandidateWord>(this, sweet_candidate(ctx, i), first + i);
            // Digits type text while predictions are shown, so no labels.
            if (suggestion) {
                labels.emplace_back();
            } else if (i < std::size(kNumberLabels)) {
                labels.emplace_back(kNumberLabels[i]);
            } else {
                labels.push_back(std::to_string(i + 1) + ". ");
            }
        }
        list->setLabels(labels);
        const int cursor = sweet_candidate_cursor(ctx);
        if (cursor >= 0 && cursor < static_cast<int>(n)) {
            list->setGlobalCursorIndex(cursor);
        }
        panel.setCandidateList(std::move(list));
        const std::string footer =
            suggestion ? "Tab で選択"
                       : std::to_string(first + static_cast<uint32_t>(std::max(cursor, 0)) + 1) + " / " +
                             std::to_string(sweet_candidate_total(ctx));
        panel.setAuxDown(fcitx::Text(footer));
    }
    ic->updatePreedit();
    ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
    notifyKeyboardState(ic, false);
}

bool SweetKeyboardService::kanaVariant() { return engine_->keyboardSpecial(SWEET_SPECIAL_KANA_VARIANT); }

bool SweetKeyboardService::halfSpace() { return engine_->keyboardSpecial(SWEET_SPECIAL_HALF_SPACE); }

bool SweetKeyboardService::undo() { return engine_->keyboardUndo(); }

std::tuple<bool, bool, bool> SweetKeyboardService::getState() { return engine_->keyboardState(); }

bool SweetKeyboardService::getMode() { return engine_->keyboardMode(); }

bool SweetKeyboardService::setMode(bool japanese) { return engine_->keyboardSetMode(japanese); }

class SweetEngineFactory : public fcitx::AddonFactory {
public:
    fcitx::AddonInstance *create(fcitx::AddonManager *manager) override {
        return new SweetEngine(manager->instance());
    }
};

} // namespace

FCITX_ADDON_FACTORY(SweetEngineFactory);
