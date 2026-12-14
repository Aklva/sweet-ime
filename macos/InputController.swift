import AppKit
import Carbon
import InputMethodKit

private let noReplacement = NSRange(location: NSNotFound, length: 0)

/// One underlined run of the composition, in UTF-16 offsets.
struct Span: Equatable {
    let start: Int
    let end: Int
    let focused: Bool
}

/// The state the engine reports after each change (crates/macos snapshot).
struct Snapshot {
    var commit = ""
    var preedit = ""
    var caret = 0
    var spans: [Span] = []
    var candidates: [String] = []
    var selected: Int?
    var footer: String?
}

func snapshot(_ context: OpaquePointer) -> Snapshot? {
    guard let raw = sweet_macos_snapshot(context) else { return nil }
    let data = Data(bytes: raw, count: strlen(raw))
    guard let state = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
        return nil
    }
    var result = Snapshot()
    result.commit = state["commit"] as? String ?? ""
    result.preedit = state["preedit"] as? String ?? ""
    result.caret = (state["caret"] as? NSNumber)?.intValue ?? 0
    result.spans = (state["spans"] as? [[Any]] ?? []).compactMap { span in
        guard span.count == 3, let start = span[0] as? Int, let end = span[1] as? Int,
            let focused = span[2] as? Bool
        else { return nil }
        return Span(start: start, end: end, focused: focused)
    }
    result.candidates = state["candidates"] as? [String] ?? []
    result.selected = (state["selected"] as? NSNumber)?.intValue
    result.footer = state["footer"] as? String
    return result
}

/// The shared keymap uses Windows virtual keys. Use the keyboard layout's
/// unshifted characters for letters and symbols, and Carbon codes for editing keys.
private func virtualKey(_ event: NSEvent) -> UInt16 {
    switch Int(event.keyCode) {
    case kVK_Return, kVK_ANSI_KeypadEnter: return 0x0D
    case kVK_Tab: return 0x09
    case kVK_Space: return 0x20
    case kVK_Delete: return 0x08
    case kVK_ForwardDelete: return 0x2E
    case kVK_Escape: return 0x1B
    case kVK_LeftArrow: return 0x25
    case kVK_UpArrow: return 0x26
    case kVK_RightArrow: return 0x27
    case kVK_DownArrow: return 0x28
    case kVK_Home: return 0x24
    case kVK_End: return 0x23
    case kVK_PageUp: return 0x21
    case kVK_PageDown: return 0x22
    case kVK_F1: return 0x70
    case kVK_F2: return 0x71
    case kVK_F3: return 0x72
    case kVK_F4: return 0x73
    case kVK_F5: return 0x74
    case kVK_F6: return 0x75
    case kVK_F7: return 0x76
    case kVK_F8: return 0x77
    case kVK_F9: return 0x78
    case kVK_F10: return 0x79
    case kVK_F11: return 0x7A
    case kVK_F12: return 0x7B
    // The numeric keypad, as VK_NUMPAD0..VK_DIVIDE.
    case kVK_ANSI_Keypad0: return 0x60
    case kVK_ANSI_Keypad1: return 0x61
    case kVK_ANSI_Keypad2: return 0x62
    case kVK_ANSI_Keypad3: return 0x63
    case kVK_ANSI_Keypad4: return 0x64
    case kVK_ANSI_Keypad5: return 0x65
    case kVK_ANSI_Keypad6: return 0x66
    case kVK_ANSI_Keypad7: return 0x67
    case kVK_ANSI_Keypad8: return 0x68
    case kVK_ANSI_Keypad9: return 0x69
    case kVK_ANSI_KeypadMultiply: return 0x6A
    case kVK_ANSI_KeypadPlus: return 0x6B
    case kVK_ANSI_KeypadMinus: return 0x6D
    case kVK_ANSI_KeypadDecimal: return 0x6E
    case kVK_ANSI_KeypadDivide: return 0x6F
    case kVK_JIS_Eisu: return 0xF0
    case kVK_JIS_Kana: return 0xF2
    default: break
    }
    let unshifted =
        event.modifierFlags.isDisjoint(with: [.shift, .control, .option])
        ? event.characters : event.characters(byApplyingModifiers: [])
    guard let units = unshifted?.utf16, units.count == 1, var ch = units.first else { return 0 }
    if ch >= 0x61 && ch <= 0x7A { ch -= 0x20 }  // a-z to A-Z
    if (0x41...0x5A).contains(ch) || (0x30...0x39).contains(ch) { return ch }
    switch ch {
    case 0x3B: return 0xBA  // ;
    case 0x3D: return 0xBB  // =
    case 0x2C: return 0xBC  // ,
    case 0x2D: return 0xBD  // -
    case 0x2E: return 0xBE  // .
    case 0x2F: return 0xBF  // /
    case 0x60: return 0xC0  // `
    case 0x5B: return 0xDB  // [
    case 0x5C: return 0xDC  // \
    case 0x5D: return 0xDD  // ]
    case 0x27: return 0xDE  // '
    default: return 0
    }
}

private func handleModifier(_ context: OpaquePointer, _ event: NSEvent) -> Bool {
    let key: (vk: UInt16, side: UInt, family: NSEvent.ModifierFlags)
    switch Int(event.keyCode) {
    case kVK_Shift: key = (0xA0, UInt(NX_DEVICELSHIFTKEYMASK), .shift)
    case kVK_RightShift: key = (0xA1, UInt(NX_DEVICERSHIFTKEYMASK), .shift)
    case kVK_Control: key = (0xA2, UInt(NX_DEVICELCTLKEYMASK), .control)
    case kVK_RightControl: key = (0xA3, UInt(NX_DEVICERCTLKEYMASK), .control)
    case kVK_Option: key = (0xA4, UInt(NX_DEVICELALTKEYMASK), .option)
    case kVK_RightOption: key = (0xA5, UInt(NX_DEVICERALTKEYMASK), .option)
    default: return sweet_macos_modifier(context, 0, true, false)
    }
    let modifiers: NSEvent.ModifierFlags = [.shift, .control, .option, .command, .function]
    let sides =
        UInt(NX_DEVICELSHIFTKEYMASK) | UInt(NX_DEVICERSHIFTKEYMASK) | UInt(NX_DEVICELCTLKEYMASK)
        | UInt(NX_DEVICERCTLKEYMASK) | UInt(NX_DEVICELALTKEYMASK) | UInt(NX_DEVICERALTKEYMASK)
    let flags = event.modifierFlags.rawValue
    let others = modifiers.subtracting(key.family).rawValue
    let alone = (flags & others) == 0 && (flags & sides & ~key.side) == 0
    return sweet_macos_modifier(context, key.vk, (flags & key.side) != 0, alone)
}

/// Lets the engine's worker thread reach the controller without keeping it
/// alive: the context holds a retained token, the token a weak controller.
final class NotifyToken: NSObject {
    weak var controller: SweetInputController?
}

@objc(SweetInputController)
final class SweetInputController: IMKInputController {
    private var context: OpaquePointer?
    private var panel: CandidatePanel?
    private var notifyToken: Unmanaged<NotifyToken>?
    private var marked = false
    private var lastPreedit: String?
    private var lastSpans: [Span]?
    private var lastCaret = 0
    private var lastAnchorIndex = 0
    private var lastAnchorRect = NSRect.zero
    private var hasLastAnchor = false

    override init!(server: IMKServer!, delegate: Any!, client inputClient: Any!) {
        super.init(server: server, delegate: delegate, client: inputClient)
        context = sweet_macos_new()
        if let context {
            let token = NotifyToken()
            token.controller = self
            let retained = Unmanaged.passRetained(token)
            notifyToken = retained
            sweet_macos_set_notify(context, { user in
                guard let user else { return }
                let token = Unmanaged<NotifyToken>.fromOpaque(user).takeUnretainedValue()
                DispatchQueue.main.async {
                    token.controller?.applyLiveUpdate()
                }
            }, retained.toOpaque())
        }
    }

    deinit {
        panel?.hide(animated: false)
        if let context {
            sweet_macos_set_notify(context, nil, nil)
            sweet_macos_free(context)
        }
        notifyToken?.release()
    }

    override func recognizedEvents(_ sender: Any!) -> Int {
        Int(NSEvent.EventTypeMask([.keyDown, .flagsChanged]).rawValue)
    }

    override func activateServer(_ sender: Any!) {
        super.activateServer(sender)
        if IsSecureEventInputEnabled() {
            discardComposition(sender as? IMKTextInput)
            return
        }
        if let context { sweet_macos_activate(context) }
    }

    override func deactivateServer(_ sender: Any!) {
        if marked || panel?.isShowing == true {
            commitComposition(sender)
        }
        hasLastAnchor = false
        lastPreedit = nil
        lastSpans = nil
        // Keep only the shared, memory-mapped model weights until the next
        // conversion, as an application in the background does on Windows.
        sweet_macos_release_memory()
        super.deactivateServer(sender)
    }

    private func forgetComposition() {
        marked = false
        hasLastAnchor = false
        lastPreedit = nil
        lastSpans = nil
    }

    private func discardComposition(_ client: IMKTextInput? = nil) {
        let hadMarked = marked
        if let context { sweet_macos_finish(context, false) }
        panel?.hide()
        forgetComposition()
        if hadMarked {
            (client ?? self.client())?.setMarkedText(
                "", selectionRange: NSRange(location: 0, length: 0), replacementRange: noReplacement)
        }
    }

    override func commitComposition(_ sender: Any!) {
        guard let context else { return }
        if IsSecureEventInputEnabled() {
            discardComposition(sender as? IMKTextInput)
            return
        }
        sweet_macos_finish(context, true)
        publish(to: sender as? IMKTextInput)
    }

    override func handle(_ event: NSEvent!, client sender: Any!) -> Bool {
        guard let context, let event else { return false }
        if IsSecureEventInputEnabled() {
            discardComposition(sender as? IMKTextInput)
            return false
        }
        if event.type == .flagsChanged {
            if handleModifier(context, event) {
                publish(to: sender as? IMKTextInput)
            }
            return false
        }
        guard event.type == .keyDown else { return false }
        let flags = event.modifierFlags
        if flags.contains(.command) { return false }
        let modifiers: UInt8 =
            (flags.contains(.shift) ? 1 : 0) | (flags.contains(.control) ? 2 : 0)
            | (flags.contains(.option) ? 4 : 0)
        let units = event.characters?.utf16
        let ch = units?.count == 1 ? UInt32(units!.first!) : 0
        guard sweet_macos_key(context, virtualKey(event), ch, modifiers) else { return false }
        publish(to: sender as? IMKTextInput)
        return true
    }

    func applyLiveUpdate() {
        guard let context else { return }
        guard let textInput = self.client(), !IsSecureEventInputEnabled() else {
            discardComposition()
            return
        }
        if sweet_macos_apply_live(context) { publish(to: textInput) }
    }

    private func publish(to client: IMKTextInput?) {
        guard let context, let state = snapshot(context) else { return }
        let targetClient = client ?? self.client()
        var anchorIndex = 0
        if !state.commit.isEmpty {
            forgetComposition()
            targetClient?.insertText(state.commit, replacementRange: noReplacement)
        }
        var preeditUnchanged = false
        if !state.preedit.isEmpty {
            for span in state.spans where span.focused {
                anchorIndex = span.start
            }
            preeditUnchanged =
                marked && lastCaret == state.caret && lastPreedit == state.preedit
                && lastSpans == state.spans
            if !preeditUnchanged {
                let text = NSMutableAttributedString(string: state.preedit)
                let totalLen = text.length
                for span in state.spans {
                    let start = max(0, min(span.start, totalLen))
                    let end = max(start, min(span.end, totalLen))
                    if end > start {
                        let style: NSUnderlineStyle = span.focused ? .thick : .single
                        text.addAttribute(
                            .underlineStyle, value: style.rawValue,
                            range: NSRange(location: start, length: end - start))
                    }
                }
                let caret = max(0, min(state.caret, totalLen))
                marked = true
                lastPreedit = state.preedit
                lastSpans = state.spans
                lastCaret = state.caret
                targetClient?.setMarkedText(
                    text, selectionRange: NSRange(location: caret, length: 0),
                    replacementRange: noReplacement)
            }
        } else if marked {
            forgetComposition()
            targetClient?.setMarkedText(
                "", selectionRange: NSRange(location: 0, length: 0), replacementRange: noReplacement)
        }
        if state.candidates.isEmpty {
            hasLastAnchor = false
            panel?.hide()
            return
        }

        var anchor = NSRect.zero
        if panel?.isShowing == true && hasLastAnchor && preeditUnchanged
            && anchorIndex == lastAnchorIndex
        {
            anchor = lastAnchorRect
        } else {
            _ = targetClient?.attributes(forCharacterIndex: anchorIndex, lineHeightRectangle: &anchor)
            if anchor.width <= 0 && anchor.height <= 0 && anchorIndex != 0 {
                _ = targetClient?.attributes(forCharacterIndex: 0, lineHeightRectangle: &anchor)
            }
            if anchor.width <= 0 && anchor.height <= 0 {
                hasLastAnchor = false
                panel?.hide()
                return
            }
            lastAnchorIndex = anchorIndex
            lastAnchorRect = anchor
            hasLastAnchor = true
        }
        if panel == nil {
            panel = CandidatePanel { [weak self] row in
                self?.selectCandidateRow(row)
            }
        }
        panel?.show(
            candidates: state.candidates, selected: state.selected, footer: state.footer,
            anchor: anchor)
    }

    private func selectCandidateRow(_ row: Int) {
        guard let context else { return }
        guard let textInput = self.client(), !IsSecureEventInputEnabled() else {
            discardComposition()
            return
        }
        if sweet_macos_select(context, row) { publish(to: textInput) }
    }

    // The input menu matches the Windows taskbar menu. InputMethodKit asks for
    // it each time the menu opens, so the check marks show the current state.
    override func menu() -> NSMenu! {
        let menu = NSMenu(title: "Sweet IME")
        let enabled = context.map { sweet_macos_enabled($0) } ?? false
        let privateMode = context.map { sweet_macos_private_mode($0) } ?? false
        addMenuItem("ローマ字", #selector(selectRoman(_:)), checked: enabled, to: menu)
        addMenuItem("直接入力", #selector(selectDirect(_:)), checked: !enabled, to: menu)
        menu.addItem(.separator())
        addMenuItem("プライベートモード", #selector(togglePrivateMode(_:)), checked: privateMode, to: menu)
        menu.addItem(.separator())
        addMenuItem("設定…", #selector(openSettings(_:)), checked: false, to: menu)
        addMenuItem("Sweet IME について", #selector(openAbout(_:)), checked: false, to: menu)
        return menu
    }

    private func addMenuItem(_ title: String, _ action: Selector, checked: Bool, to menu: NSMenu) {
        let item = menu.addItem(withTitle: title, action: action, keyEquivalent: "")
        item.target = self
        item.state = checked ? .on : .off
    }

    private func setEnabledFromMenu(_ enabled: Bool) {
        guard let context, sweet_macos_enabled(context) != enabled else { return }
        // During secure input the composition is dropped, as commitComposition
        // does, instead of being inserted.
        let secure = IsSecureEventInputEnabled()
        if !enabled && secure { discardComposition() }
        // Turning the IME off commits the composition, as the toggle key does.
        sweet_macos_set_enabled(context, enabled)
        if !enabled && !secure { publish(to: self.client()) }
    }

    @objc func selectRoman(_ sender: Any?) {
        setEnabledFromMenu(true)
    }

    @objc func selectDirect(_ sender: Any?) {
        setEnabledFromMenu(false)
    }

    @objc func togglePrivateMode(_ sender: Any?) {
        guard let context else { return }
        if !sweet_macos_set_private_mode(context, !sweet_macos_private_mode(context)) {
            NSLog("Sweet IME could not save the private mode setting; it applies until the input method restarts")
        }
    }

    private func openSettingsPage(_ page: String?) {
        guard let url = Bundle.main.url(forResource: "Sweet IME Settings", withExtension: "app") else {
            return
        }
        // A running Settings app is only activated and keeps its arguments, so
        // it reads the page request from a file when it gets focus.
        if let page { _ = sweet_macos_request_settings_page(page) }
        NSWorkspace.shared.openApplication(
            at: url, configuration: NSWorkspace.OpenConfiguration(), completionHandler: nil)
    }

    @objc func openSettings(_ sender: Any?) {
        openSettingsPage(nil)
    }

    @objc func openAbout(_ sender: Any?) {
        openSettingsPage("about")
    }
}
