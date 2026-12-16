import ApplicationServices
import AppKit
import Carbon
import Foundation
import ImageIO
import Darwin

// --- Human-like randomness for anti-detection ---

/// Box-Muller transform: produces normally distributed random values.
func gaussianRandom(mean: Double = 0, stddev: Double = 1) -> Double {
    let u1 = Double.random(in: Double.leastNonzeroMagnitude...1)
    let u2 = Double.random(in: 0...1)
    return mean + stddev * sqrt(-2 * log(u1)) * cos(2 * .pi * u2)
}

/// Gaussian random clamped to a safe range.
func clampedGaussian(mean: Double, stddev: Double, lo: Double, hi: Double) -> Double {
    return min(hi, max(lo, gaussianRandom(mean: mean, stddev: stddev)))
}

// Native input for an existing regular Chrome window. The interactive CLI and
// the agent RPC share these functions. No Playwright, CDP, or noVNC dependency.

struct BrowserWindow {
    let id: CGWindowID
    let ownerPID: pid_t
    let title: String
    let bounds: CGRect

    static func visibleChromeWindows() -> [BrowserWindow] {
        guard let raw = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID)
            as? [[String: Any]] else { return [] }
        return raw.compactMap { info in
            guard (info[kCGWindowOwnerName as String] as? String) == "Google Chrome",
                  (info[kCGWindowLayer as String] as? NSNumber)?.intValue == 0,
                  let number = info[kCGWindowNumber as String] as? NSNumber,
                  let ownerPID = (info[kCGWindowOwnerPID as String] as? NSNumber)?.int32Value,
                  let dictionary = info[kCGWindowBounds as String] as? NSDictionary,
                  let bounds = CGRect(dictionaryRepresentation: dictionary as CFDictionary),
                  bounds.width >= 200, bounds.height >= 150 else { return nil }
            return BrowserWindow(id: CGWindowID(number.uint32Value),
                                 ownerPID: ownerPID,
                                 title: info[kCGWindowName as String] as? String ?? "(untitled)",
                                 bounds: bounds)
        }
    }
}

struct Capture {
    let width: Int
    let height: Int
    let bounds: CGRect
    let windowBounds: CGRect
    let path: URL
}

enum ControllerError: Error, CustomStringConvertible {
    case message(String)
    var description: String {
        switch self { case .message(let value): return value }
    }
}

func requireAccessibility() throws {
    guard AXIsProcessTrusted() else {
        throw ControllerError.message("Accessibility permission is required. Open System Settings → Privacy & Security → Accessibility, enable this Terminal app, then restart the program.")
    }
}

func currentWindow(_ id: CGWindowID) throws -> BrowserWindow {
    guard let found = BrowserWindow.visibleChromeWindows().first(where: { $0.id == id }) else {
        throw ControllerError.message("Chrome window \(id) is no longer visible. Run 'list' and select a window again.")
    }
    return found
}

func selectedWindowIsFront(_ id: CGWindowID) -> Bool {
    guard let selected = BrowserWindow.visibleChromeWindows().first(where: { $0.id == id }),
          NSWorkspace.shared.frontmostApplication?.processIdentifier == selected.ownerPID else {
        return false
    }
    guard let raw = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID)
        as? [[String: Any]] else { return false }
    for info in raw {
        guard (info[kCGWindowLayer as String] as? NSNumber)?.intValue == 0,
              let number = info[kCGWindowNumber as String] as? NSNumber,
              let dictionary = info[kCGWindowBounds as String] as? NSDictionary,
              let bounds = CGRect(dictionaryRepresentation: dictionary as CFDictionary),
              bounds.width >= 200, bounds.height >= 150 else { continue }
        return number.uint32Value == id
    }
    return false
}

func newTabHasKeyboardFocus(_ id: CGWindowID) -> Bool {
    // The address bar's suggestion panel can sit above the browser window
    // in the WindowServer list. Use the foreground app and its first titled window.
    guard let foregroundPID = NSWorkspace.shared.frontmostApplication?.processIdentifier,
          let window = BrowserWindow.visibleChromeWindows().first(where: {
              $0.ownerPID == foregroundPID && !$0.title.isEmpty && $0.title != "(untitled)"
          }) else { return false }
    return window.id == id && window.title == "New Tab"
}

func frontWindowSummary() -> String {
    guard let raw = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID)
        as? [[String: Any]] else { return "window list unavailable" }
    let names = raw.filter { ($0[kCGWindowLayer as String] as? NSNumber)?.intValue == 0 }
        .prefix(5).map { info in
            let owner = info[kCGWindowOwnerName as String] as? String ?? "?"
            let id = (info[kCGWindowNumber as String] as? NSNumber)?.uint32Value ?? 0
            let title = info[kCGWindowName as String] as? String ?? ""
            return "\(owner) #\(id) \(title)"
        }
    return names.joined(separator: " | ")
}

func raiseSelectedWindow(_ id: CGWindowID) throws {
    guard let raw = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID)
        as? [[String: Any]] else { return }
    guard let info = raw.first(where: { ($0[kCGWindowNumber as String] as? NSNumber)?.uint32Value == id }),
          let pid = (info[kCGWindowOwnerPID as String] as? NSNumber)?.int32Value,
          let dictionary = info[kCGWindowBounds as String] as? NSDictionary,
          let target = CGRect(dictionaryRepresentation: dictionary as CFDictionary) else { return }
    let app = AXUIElementCreateApplication(pid)
    _ = NSRunningApplication(processIdentifier: pid)?.activate()
    _ = AXUIElementSetAttributeValue(app, kAXFrontmostAttribute as CFString, kCFBooleanTrue)
    var rawWindows: CFTypeRef?
    guard AXUIElementCopyAttributeValue(app, kAXWindowsAttribute as CFString, &rawWindows) == .success,
          let windows = rawWindows as? [AXUIElement] else { return }
    for window in windows {
        var rawPosition: CFTypeRef?
        var rawSize: CFTypeRef?
        guard AXUIElementCopyAttributeValue(window, kAXPositionAttribute as CFString, &rawPosition) == .success,
              AXUIElementCopyAttributeValue(window, kAXSizeAttribute as CFString, &rawSize) == .success,
              let positionValue = rawPosition, let sizeValue = rawSize else { continue }
        var position = CGPoint.zero
        var size = CGSize.zero
        guard AXValueGetValue(positionValue as! AXValue, .cgPoint, &position),
              AXValueGetValue(sizeValue as! AXValue, .cgSize, &size) else { continue }
        let frame = CGRect(origin: position, size: size)
        if abs(frame.minX - target.minX) < 5 && abs(frame.minY - target.minY) < 5 &&
            abs(frame.width - target.width) < 5 && abs(frame.height - target.height) < 5 {
            let result = AXUIElementPerformAction(window, kAXRaiseAction as CFString)
            if result != .success {
                throw ControllerError.message("Accessibility could not raise Chrome window \(id): \(result.rawValue)")
            }
            return
        }
    }
}

func requireFrontWindow(_ id: CGWindowID) throws -> BrowserWindow {
    if !selectedWindowIsFront(id) {
        do {
            try raiseSelectedWindow(id)
        } catch {
            print("Automatic focus failed: \(error)")
        }
        let deadline = Date().addingTimeInterval(8)
        var prompted = false
        while !selectedWindowIsFront(id) && Date() < deadline {
            if !prompted && Date() > deadline.addingTimeInterval(-6) {
                print("Bring Chrome window \(id) to the front now; waiting up to 6 seconds…")
                prompted = true
            }
            usleep(100_000)
        }
    }
    guard selectedWindowIsFront(id) else {
        throw ControllerError.message("Chrome window \(id) did not come to the front. macOS reports: \(frontWindowSummary())")
    }
    return try currentWindow(id)
}

func captureWindow(_ window: BrowserWindow, output: URL) throws -> Capture {
    try FileManager.default.createDirectory(at: output.deletingLastPathComponent(), withIntermediateDirectories: true)
    let process = Process()
    process.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
    process.arguments = ["-x", "-o", "-l", String(window.id), output.path]
    try process.run()
    process.waitUntilExit()
    guard process.terminationStatus == 0,
          let source = CGImageSourceCreateWithURL(output as CFURL, nil),
          let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
        throw ControllerError.message("Screen capture failed. Grant Screen Recording to this Terminal app in System Settings → Privacy & Security, then restart it.")
    }
    // Chrome can expose its content frame to WindowServer while screencapture
    // also includes the toolbar above it. Preserve the backing-pixel scale and
    // anchor the image at the window's bottom edge instead of stretching it.
    let scale = Double(image.width) / window.bounds.width
    let imageHeight = Double(image.height) / scale
    let imageBounds = CGRect(x: window.bounds.minX, y: window.bounds.maxY - imageHeight,
                             width: window.bounds.width, height: imageHeight)
    return Capture(width: image.width, height: image.height, bounds: imageBounds,
                   windowBounds: window.bounds, path: output)
}

func webAreaBounds(_ window: BrowserWindow, url: String) -> CGRect? {
    // AXWebArea exposes the actual page viewport, excluding Chrome's toolbars
    // and any left/right side panel. Match the URL to exclude the chat iframe.
    let app = AXUIElementCreateApplication(window.ownerPID)
    AXUIElementSetMessagingTimeout(app, 0.5)
    _ = AXUIElementSetAttributeValue(app, "AXManualAccessibility" as CFString, kCFBooleanTrue)
    _ = AXUIElementSetAttributeValue(app, "AXEnhancedUserInterface" as CFString, kCFBooleanTrue)
    func value(_ node: AXUIElement, _ name: String) -> CFTypeRef? {
        var result: CFTypeRef?
        return AXUIElementCopyAttributeValue(node, name as CFString, &result) == .success ? result : nil
    }
    func frame(_ node: AXUIElement) -> CGRect? {
        guard let p = value(node, kAXPositionAttribute), let s = value(node, kAXSizeAttribute),
              CFGetTypeID(p) == AXValueGetTypeID(), CFGetTypeID(s) == AXValueGetTypeID() else { return nil }
        var position = CGPoint.zero
        var size = CGSize.zero
        guard AXValueGetValue(p as! AXValue, .cgPoint, &position),
              AXValueGetValue(s as! AXValue, .cgSize, &size) else { return nil }
        return CGRect(origin: position, size: size)
    }
    guard let windows = value(app, kAXWindowsAttribute) as? [AXUIElement],
          let selected = windows.first(where: { node in
              guard let rect = frame(node) else { return false }
              return abs(rect.width - window.bounds.width) < 5 &&
                     abs(rect.maxY - window.bounds.maxY) < 5 &&
                     abs(rect.minX - window.bounds.minX) < 5
          }) else { return nil }
    var queue: [(AXUIElement, Int)] = [(selected, 0)]
    var index = 0
    while index < queue.count && index < 800 {
        let (node, depth) = queue[index]
        index += 1
        if (value(node, kAXRoleAttribute) as? String) == "AXWebArea" {
            let raw = value(node, kAXURLAttribute)
            let address = (raw as? URL)?.absoluteString ?? (raw as? String) ?? ""
            // Chrome may omit a client-side route fragment from AXURL.
            if (address.components(separatedBy: "#").first == url.components(separatedBy: "#").first || address.hasPrefix("chrome-error:")),
               let rect = frame(node), rect.width > 0, rect.height > 0 { return rect }
            continue
        }
        if depth < 10, let children = value(node, kAXChildrenAttribute) as? [AXUIElement] {
            queue.append(contentsOf: children.prefix(100).map { ($0, depth + 1) })
        }
    }
    return nil
}

func postMouse(_ kind: CGEventType, at point: CGPoint, clickCount: Int64 = 1) throws {
    guard let event = CGEvent(mouseEventSource: nil, mouseType: kind,
                              mouseCursorPosition: point, mouseButton: .left) else {
        throw ControllerError.message("Could not create mouse event.")
    }
    if kind == .leftMouseDown || kind == .leftMouseUp {
        event.setIntegerValueField(.mouseEventClickState, value: clickCount)
    }
    event.post(tap: .cghidEventTap)
}

func smoothMove(to target: CGPoint, from origin: CGPoint? = nil,
                eventKind: CGEventType = .mouseMoved) throws {
    let start = origin ?? CGEvent(source: nil)?.location ?? target
    let distance = hypot(target.x - start.x, target.y - start.y)
    if distance < 2 { try postMouse(eventKind, at: target); return }

    // Adaptive step count with slight randomness
    let steps = max(15, min(70, Int(distance / 12) + Int.random(in: -3...5)))

    // Quadratic Bézier control point perpendicular to the straight line.
    // This makes the cursor travel along a subtle arc instead of a ruler-straight path.
    let dx = target.x - start.x
    let dy = target.y - start.y
    let perpX = -dy / distance
    let perpY = dx / distance
    let curvature = clampedGaussian(mean: 0, stddev: distance * 0.15,
                                     lo: -distance * 0.35, hi: distance * 0.35)
    let control = CGPoint(x: (start.x + target.x) / 2 + perpX * curvature,
                          y: (start.y + target.y) / 2 + perpY * curvature)

    // Overshoot for longer moves (>200px): ~15% chance, then correct back.
    let doOvershoot = distance > 200 && Double.random(in: 0...1) < 0.15
    let overshootPx = doOvershoot
        ? clampedGaussian(mean: 6, stddev: 3, lo: 3, hi: 12) : 0
    let effectiveTarget = doOvershoot
        ? CGPoint(x: target.x + (dx / distance) * overshootPx,
                  y: target.y + (dy / distance) * overshootPx)
        : target

    for index in 1...steps {
        let t = Double(index) / Double(steps)
        // Quadratic Bézier: B(t) = (1-t)²·P0 + 2(1-t)t·P1 + t²·P2
        let u = 1 - t
        let bx = u * u * start.x + 2 * u * t * control.x + t * t * effectiveTarget.x
        let by = u * u * start.y + 2 * u * t * control.y + t * t * effectiveTarget.y

        // Micro-jitter: subtle hand tremor (±0.5-1.5px), fading at start and end
        let tremor = sin(t * .pi) * clampedGaussian(mean: 0.8, stddev: 0.4, lo: 0.2, hi: 1.8)
        let jx = gaussianRandom() * tremor
        let jy = gaussianRandom() * tremor

        let point = CGPoint(x: bx + jx, y: by + jy)
        try postMouse(eventKind, at: point)

        // Variable timing: faster in the middle, slower at endpoints
        let speedFactor = 0.7 + 0.6 * sin(t * .pi)
        let baseDelay = UInt32(Double.random(in: 7_000...15_000) / speedFactor)
        usleep(baseDelay)

        // Occasional micro-pause (~3%): human hesitation
        if Double.random(in: 0...1) < 0.03 {
            usleep(UInt32.random(in: 15_000...45_000))
        }
    }

    // Overshoot correction: drift back to the real target
    if doOvershoot {
        let correctionSteps = Int.random(in: 4...8)
        for index in 1...correctionSteps {
            let ct = Double(index) / Double(correctionSteps)
            let point = CGPoint(
                x: effectiveTarget.x + (target.x - effectiveTarget.x) * ct + gaussianRandom() * 0.3,
                y: effectiveTarget.y + (target.y - effectiveTarget.y) * ct + gaussianRandom() * 0.3)
            try postMouse(eventKind, at: point)
            usleep(UInt32.random(in: 10_000...18_000))
        }
    }

    // Finish at the intended target after the randomized path and correction.
    try postMouse(eventKind, at: target)

    // Settle delay with variance
    usleep(UInt32(clampedGaussian(mean: 110_000, stddev: 40_000, lo: 50_000, hi: 200_000)))
}

func screenPoint(window: BrowserWindow, capture: Capture, imageX: Double, imageY: Double) throws -> CGPoint {
    let active = try requireFrontWindow(window.id)
    guard active.bounds.equalTo(capture.windowBounds) else {
        throw ControllerError.message("Window moved or resized since the screenshot. Capture it again before clicking.")
    }
    guard imageX >= 0, imageY >= 0,
          imageX < Double(capture.width), imageY < Double(capture.height) else {
        throw ControllerError.message("Click coordinates must be inside the last screenshot (\(capture.width)×\(capture.height) pixels).")
    }
    return CGPoint(x: capture.bounds.minX + imageX / Double(capture.width) * capture.bounds.width,
                   y: capture.bounds.minY + imageY / Double(capture.height) * capture.bounds.height)
}

func click(window: BrowserWindow, capture: Capture, imageX: Double, imageY: Double,
           count: Int = 1, holdMilliseconds: UInt32? = nil) throws {
    try requireAccessibility()
    let rawPoint = try screenPoint(window: window, capture: capture, imageX: imageX, imageY: imageY)
    // Click position fuzzing: ±1-3px like a real finger/hand (never exact center)
    let point = CGPoint(
        x: rawPoint.x + clampedGaussian(mean: 0, stddev: 1.5, lo: -3, hi: 3),
        y: rawPoint.y + clampedGaussian(mean: 0, stddev: 1.5, lo: -3, hi: 3))
    try smoothMove(to: point)
    for index in 1...count {
        guard selectedWindowIsFront(window.id), try currentWindow(window.id).bounds.equalTo(capture.windowBounds) else {
            throw ControllerError.message("Chrome moved or lost focus before the click.")
        }
        // Natural pre-click micro-settle
        usleep(UInt32(clampedGaussian(mean: 35_000, stddev: 15_000, lo: 10_000, hi: 70_000)))
        try postMouse(.leftMouseDown, at: point, clickCount: Int64(index))
        // Gaussian hold duration centered around 75ms
        let holdDuration = holdMilliseconds.map { $0 * 1000 }
            ?? UInt32(clampedGaussian(mean: 75_000, stddev: 20_000, lo: 40_000, hi: 130_000))
        usleep(holdDuration)
        try postMouse(.leftMouseUp, at: point, clickCount: Int64(index))
        if index < count {
            usleep(UInt32(clampedGaussian(mean: 80_000, stddev: 15_000, lo: 50_000, hi: 120_000)))
        }
    }
}

func drag(window: BrowserWindow, capture: Capture, coordinates: [Double]) throws {
    try requireAccessibility()
    let start = try screenPoint(window: window, capture: capture, imageX: coordinates[0], imageY: coordinates[1])
    let end = try screenPoint(window: window, capture: capture, imageX: coordinates[2], imageY: coordinates[3])
    try smoothMove(to: start)
    guard selectedWindowIsFront(window.id), try currentWindow(window.id).bounds.equalTo(capture.windowBounds) else {
        throw ControllerError.message("Chrome moved or lost focus before the drag.")
    }
    try postMouse(.leftMouseDown, at: start)
    defer { try? postMouse(.leftMouseUp, at: CGEvent(source: nil)?.location ?? end) }
    try smoothMove(to: end, from: start, eventKind: .leftMouseDragged)
}

func postKey(code: CGKeyCode, modifiers: CGEventFlags = []) throws {
    for down in [true, false] {
        guard let event = CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: down) else {
            throw ControllerError.message("Could not create keyboard event.")
        }
        event.flags = down ? modifiers : []
        event.post(tap: .cghidEventTap)
        usleep(down ? 45_000 : 35_000)
    }
}

func postKeyShortcut(_ argument: String) throws {
    let parts = argument.lowercased().split(separator: "+", omittingEmptySubsequences: false)
    let modifiers: [Substring: CGEventFlags] = ["cmd": .maskCommand, "ctrl": .maskControl,
        "alt": .maskAlternate, "shift": .maskShift, "meta": .maskCommand]
    let namedKeys: [Substring: CGKeyCode] = ["return": 36, "enter": 36, "tab": 48, "backspace": 51,
        "escape": 53, "home": 115, "end": 119, "delete": 117,
        "left": 123, "right": 124, "down": 125, "up": 126,
        "arrowleft": 123, "arrowright": 124, "arrowdown": 125, "arrowup": 126]
    guard (1...4).contains(parts.count), let last = parts.last else {
        throw ControllerError.message("Use a key or shortcut such as 'tab' or 'cmd+a'.")
    }
    var flags = CGEventFlags()
    for name in parts.dropLast() {
        guard let flag = modifiers[name], !flags.contains(flag) else {
            throw ControllerError.message("Use cmd, ctrl, alt, or shift as shortcut modifiers.")
        }
        flags.insert(flag)
    }
    if let code = namedKeys[last] {
        try postKey(code: code, modifiers: flags)
        return
    }
    let ansiCodes = [kVK_ANSI_A, kVK_ANSI_B, kVK_ANSI_C, kVK_ANSI_D, kVK_ANSI_E,
        kVK_ANSI_F, kVK_ANSI_G, kVK_ANSI_H, kVK_ANSI_I, kVK_ANSI_J, kVK_ANSI_K,
        kVK_ANSI_L, kVK_ANSI_M, kVK_ANSI_N, kVK_ANSI_O, kVK_ANSI_P, kVK_ANSI_Q,
        kVK_ANSI_R, kVK_ANSI_S, kVK_ANSI_T, kVK_ANSI_U, kVK_ANSI_V, kVK_ANSI_W,
        kVK_ANSI_X, kVK_ANSI_Y, kVK_ANSI_Z, kVK_ANSI_0, kVK_ANSI_1, kVK_ANSI_2,
        kVK_ANSI_3, kVK_ANSI_4, kVK_ANSI_5, kVK_ANSI_6, kVK_ANSI_7, kVK_ANSI_8, kVK_ANSI_9]
    let characters = Array("abcdefghijklmnopqrstuvwxyz0123456789")
    guard last.count == 1, let character = last.first,
          let index = characters.firstIndex(of: character) else {
        throw ControllerError.message("Unsupported keyboard key.")
    }
    try postKey(code: CGKeyCode(ansiCodes[index]), modifiers: flags)
}

func waitForTitle(_ expected: String, windowID: CGWindowID, seconds: Double = 8) throws {
    let deadline = Date().addingTimeInterval(seconds)
    repeat {
        if try currentWindow(windowID).title == expected { return }
        usleep(100_000)
    } while Date() < deadline
    throw ControllerError.message("Expected Chrome title '\(expected)', but saw '\(try currentWindow(windowID).title)'. Inspect the active tab in Chrome window \(windowID).")
}

func searchInNewTab(_ query: String, windowID: CGWindowID) throws {
    try requireAccessibility()
    guard CGPreflightScreenCaptureAccess() else {
        throw ControllerError.message("Screen Recording permission is required to verify the selected tab.")
    }
    var searchURL = URLComponents()
    searchURL.scheme = "https"
    searchURL.host = "www.google.com"
    searchURL.path = "/search"
    searchURL.queryItems = [URLQueryItem(name: "q", value: query)]
    guard let url = searchURL.url else {
        throw ControllerError.message("Could not construct the search URL.")
    }

    let active = try requireFrontWindow(windowID)
    guard active.title != "(untitled)" && !active.title.isEmpty else {
        throw ControllerError.message("Select an existing page in this Chrome window so the controller can verify that a new tab opens.")
    }
    if active.title != "New Tab" {
        try postKey(code: 17, modifiers: .maskCommand) // Command-T
        try waitForTitle("New Tab", windowID: windowID, seconds: 4)
    }
    guard newTabHasKeyboardFocus(windowID) else {
        throw ControllerError.message("The new tab in Chrome window \(windowID) does not have keyboard focus.")
    }

    try postKey(code: 37, modifiers: .maskCommand) // Command-L
    try postText(url.absoluteString) { newTabHasKeyboardFocus(windowID) }
    guard newTabHasKeyboardFocus(windowID) else {
        throw ControllerError.message("The new tab lost focus before the search was submitted.")
    }
    try postKey(code: 36) // Return
    try waitForTitle("\(query) - Google Search", windowID: windowID, seconds: 15)
    print("Opened search results for \(query) in Chrome window \(windowID).")
}

func smokeTest(windowID: CGWindowID) throws {
    let terminal = NSWorkspace.shared.frontmostApplication?.bundleIdentifier == "com.apple.Terminal"
        ? NSWorkspace.shared.frontmostApplication : nil
    defer { _ = terminal?.activate() }
    try requireAccessibility()
    guard CGPreflightScreenCaptureAccess() else {
        throw ControllerError.message("Screen Recording permission is required for this Terminal app.")
    }
    let executablePath = CommandLine.arguments[0]
    let resolvedExecutable = executablePath.hasPrefix("/") ? executablePath :
        (FileManager.default.currentDirectoryPath as NSString).appendingPathComponent(executablePath)
    let project = URL(fileURLWithPath: resolvedExecutable).standardizedFileURL
        .deletingLastPathComponent().deletingLastPathComponent()
    let fixture = project.appendingPathComponent("smoke_fixture.html")
    guard FileManager.default.fileExists(atPath: fixture.path) else {
        throw ControllerError.message("Missing smoke_fixture.html beside the controller source folder.")
    }
    let selected = try currentWindow(windowID)
    guard selected.title == "Native Controller Ready" else {
        throw ControllerError.message("Open \(fixture.absoluteString) in the existing tab of Chrome window \(windowID), then rerun. Current title: '\(selected.title)'.")
    }
    let active = try requireFrontWindow(windowID)
    guard active.title == "Native Controller Ready" else {
        throw ControllerError.message("The smoke fixture lost focus. Select its tab and rerun.")
    }
    let captures = project.appendingPathComponent("captures", isDirectory: true)
    let before = try captureWindow(active, output: captures.appendingPathComponent("smoke-before.png"))
    try click(window: active, capture: before,
              imageX: Double(before.width) / 2, imageY: Double(before.height) / 2)
    try waitForTitle("Native Controller Click OK", windowID: windowID)
    usleep(250_000) // Let the fixture focus its text field.
    try typeText("native-input-42", windowID: windowID)
    try waitForTitle("Native Controller Type OK", windowID: windowID)
    let after = try captureWindow(currentWindow(windowID), output: captures.appendingPathComponent("smoke-after.png"))
    print("PASS: native click and paced typing reached ordinary Chrome.")
    print("Evidence: \(before.path.path), \(after.path.path)")
    print("The test tab can be closed normally.")
}

func typeText(_ text: String, windowID: CGWindowID) throws {
    try requireAccessibility()
    _ = try requireFrontWindow(windowID)
    try postText(text) { selectedWindowIsFront(windowID) }
}

func postText(_ text: String, hasKeyboardFocus: () -> Bool) throws {
    let characters = Array(text)
    for (index, character) in characters.enumerated() {
        guard hasKeyboardFocus() else {
            throw ControllerError.message("The selected Chrome window lost focus while typing.")
        }
        var units = Array(String(character).utf16)
        for down in [true, false] {
            guard let event = CGEvent(keyboardEventSource: nil, virtualKey: 0, keyDown: down) else {
                throw ControllerError.message("Could not create text event.")
            }
            event.keyboardSetUnicodeString(stringLength: units.count, unicodeString: &units)
            event.flags = []
            event.post(tap: .cghidEventTap)
            // Gaussian press/release timing
            let delay = down
                ? UInt32(clampedGaussian(mean: 52_000, stddev: 18_000, lo: 25_000, hi: 95_000))
                : UInt32(clampedGaussian(mean: 32_000, stddev: 10_000, lo: 15_000, hi: 55_000))
            usleep(delay)
        }
        // Inter-key delay: longer after spaces and punctuation (word boundaries)
        let isWordBoundary = " .,!?;:".contains(character)
        let nextIsSame = index + 1 < characters.count && characters[index + 1] == character
        let baseMean: Double = isWordBoundary ? 120_000 : (nextIsSame ? 40_000 : 65_000)
        let interKey = UInt32(clampedGaussian(mean: baseMean, stddev: baseMean * 0.3,
                                              lo: 20_000, hi: 200_000))
        usleep(interKey)

        // Occasional thinking pause (~4%, more likely at word boundaries)
        if Double.random(in: 0...1) < (isWordBoundary ? 0.08 : 0.04) {
            usleep(UInt32(clampedGaussian(mean: 250_000, stddev: 100_000, lo: 100_000, hi: 500_000)))
        }
    }
}

func scroll(vertical: Int32, horizontal: Int32 = 0, windowID: CGWindowID) throws {
    try requireAccessibility()
    _ = try requireFrontWindow(windowID)
    let distance = max(abs(Int(vertical)), abs(Int(horizontal)))
    guard distance > 0 else { return }
    let count = min(25, max(1, (distance + 39) / 40))
    for index in 0..<count {
        guard selectedWindowIsFront(windowID) else { throw ControllerError.message("Chrome lost focus while scrolling.") }
        let dy = (Int(vertical) * (index + 1) / count) - (Int(vertical) * index / count)
        let dx = (Int(horizontal) * (index + 1) / count) - (Int(horizontal) * index / count)
        guard let event = CGEvent(scrollWheelEvent2Source: nil, units: .pixel,
                                  wheelCount: 2, wheel1: Int32(clamping: -dy),
                                  wheel2: Int32(clamping: -dx), wheel3: 0) else {
            throw ControllerError.message("Could not create scroll event.")
        }
        event.post(tap: .cghidEventTap)
        // Variable scroll timing: Gaussian-distributed with occasional pauses
        usleep(UInt32(clampedGaussian(mean: 26_000, stddev: 8_000, lo: 12_000, hi: 45_000)))
        if Double.random(in: 0...1) < 0.05 {
            usleep(UInt32.random(in: 30_000...80_000))
        }
    }
}

func privateLine() -> String? {
    print("Text (hidden): ", terminator: "")
    fflush(stdout)
    var original = termios()
    guard tcgetattr(STDIN_FILENO, &original) == 0 else { return readLine() }
    var hidden = original
    hidden.c_lflag &= ~tcflag_t(ECHO)
    _ = tcsetattr(STDIN_FILENO, TCSANOW, &hidden)
    defer { _ = tcsetattr(STDIN_FILENO, TCSANOW, &original); print() }
    return readLine()
}

func printWindows() {
    let windows = BrowserWindow.visibleChromeWindows()
    if windows.isEmpty { print("No visible Google Chrome windows found.") }
    for window in windows {
        print("\(window.id)  \(Int(window.bounds.width))×\(Int(window.bounds.height)) pt  \(window.title)")
    }
}

// Machine-readable entry point for the agent. It uses the same native input
// functions as the interactive CLI and never starts or attaches CDP.
func agentRPC() throws {
    guard let line = readLine(), let data = line.data(using: .utf8),
          let request = try JSONSerialization.jsonObject(with: data) as? [String: Any],
          let command = request["command"] as? String else {
        throw ControllerError.message("Expected one JSON request with a command")
    }
    let result: [String: Any]
    if command == "windows" {
        result = ["windows": BrowserWindow.visibleChromeWindows().map { window in
            ["id": Int(window.id), "title": window.title,
             "front": selectedWindowIsFront(window.id)] as [String: Any]
        }]
    } else if command == "pointer" {
        let position = CGEvent(source: nil)?.location ?? .zero
        var details: [String: Any] = [
            "x": position.x, "y": position.y,
            "frontmost_app": NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? ""
        ]
        if AXIsProcessTrusted() {
            var hit: AXUIElement?
            let status = AXUIElementCopyElementAtPosition(
                AXUIElementCreateSystemWide(), Float(position.x), Float(position.y), &hit)
            if status == .success, let hit {
                var attributes: [String: String] = [:]
                for (key, name) in [
                    ("role", kAXRoleAttribute), ("title", kAXTitleAttribute),
                    ("description", kAXDescriptionAttribute), ("value", kAXValueAttribute)
                ] {
                    var value: CFTypeRef?
                    if AXUIElementCopyAttributeValue(hit, name as CFString, &value) == .success,
                       let text = value as? String {
                        attributes[key] = String(text.prefix(160))
                    }
                }
                details["ax_hit"] = attributes
            } else {
                details["ax_error"] = status.rawValue
            }
        }
        result = details
    } else {
        guard let number = request["window_id"] as? NSNumber else {
            throw ControllerError.message("window_id is required")
        }
        let id = CGWindowID(number.uint32Value)
        let window = try currentWindow(id)
        if command == "viewport" {
            guard let url = request["url"] as? String else {
                throw ControllerError.message("url is required")
            }
            try requireAccessibility()
            if let rect = webAreaBounds(window, url: url) {
                result = ["available": true, "bounds": ["x": rect.minX, "y": rect.minY,
                            "width": rect.width, "height": rect.height]]
            } else { result = ["available": false] }
        } else if command == "capture" {
            guard let path = request["path"] as? String, !path.isEmpty else {
                throw ControllerError.message("capture path is required")
            }
            let capture = try captureWindow(window, output: URL(fileURLWithPath: path))
            result = ["path": capture.path.path, "width": capture.width,
                      "height": capture.height,
                      "bounds": ["x": capture.bounds.minX, "y": capture.bounds.minY,
                                 "width": capture.bounds.width, "height": capture.bounds.height],
                      "window_bounds": ["x": capture.windowBounds.minX, "y": capture.windowBounds.minY,
                                        "width": capture.windowBounds.width, "height": capture.windowBounds.height]]
        } else if command == "type" {
            guard let value = request["text"] as? String else {
                throw ControllerError.message("text is required")
            }
            try typeText(value, windowID: id)
            result = ["dispatched": true]
        } else if command == "key" {
            guard let value = request["key"] as? String else {
                throw ControllerError.message("key is required")
            }
            try requireAccessibility()
            _ = try requireFrontWindow(id)
            try postKeyShortcut(value)
            result = ["dispatched": true]
        } else if command == "scroll" {
            guard let vertical = request["vertical"] as? Int,
                  let horizontal = request["horizontal"] as? Int,
                  abs(vertical) <= 10000, abs(horizontal) <= 10000 else {
                throw ControllerError.message("valid scroll offsets are required")
            }
            try scroll(vertical: Int32(vertical), horizontal: Int32(horizontal), windowID: id)
            result = ["dispatched": true]
        } else if ["click", "doubleclick", "hover", "drag", "hold"].contains(command) {
            guard let snapshot = request["snapshot"] as? [String: Any],
                  let width = snapshot["width"] as? Int,
                  let height = snapshot["height"] as? Int,
                  let rawBounds = snapshot["bounds"] as? [String: Any],
                  let bx = rawBounds["x"] as? Double,
                  let by = rawBounds["y"] as? Double,
                  let bw = rawBounds["width"] as? Double,
                  let bh = rawBounds["height"] as? Double,
                  let x = request["x"] as? Double,
                  let y = request["y"] as? Double,
                  width > 0, height > 0, bw > 0, bh > 0 else {
                throw ControllerError.message("valid snapshot and coordinates are required")
            }
            var windowBounds = CGRect(x: bx, y: by, width: bw, height: bh)
            if let frame = snapshot["window_bounds"] as? [String: Double],
               let fx = frame["x"], let fy = frame["y"],
               let fw = frame["width"], let fh = frame["height"] {
                windowBounds = CGRect(x: fx, y: fy, width: fw, height: fh)
            }
            let capture = Capture(width: width, height: height,
                                  bounds: CGRect(x: bx, y: by, width: bw, height: bh),
                                  windowBounds: windowBounds,
                                  path: URL(fileURLWithPath: "/dev/null"))
            if command == "drag" {
                guard let endX = request["end_x"] as? Double,
                      let endY = request["end_y"] as? Double else {
                    throw ControllerError.message("drag end coordinates are required")
                }
                try drag(window: window, capture: capture, coordinates: [x, y, endX, endY])
            } else if command == "hover" {
                try requireAccessibility()
                let point = try screenPoint(window: window, capture: capture,
                                            imageX: x, imageY: y)
                try smoothMove(to: point)
            } else {
                let hold: UInt32?
                if command == "hold" {
                    guard let milliseconds = request["milliseconds"] as? Int,
                          (1...30000).contains(milliseconds) else {
                        throw ControllerError.message("hold must be 1-30000 milliseconds")
                    }
                    hold = UInt32(milliseconds)
                } else { hold = nil }
                try click(window: window, capture: capture, imageX: x, imageY: y,
                          count: command == "doubleclick" ? 2 : 1,
                          holdMilliseconds: hold)
            }
            result = ["dispatched": true]
        } else {
            throw ControllerError.message("Unknown agent command")
        }
    }
    let output = try JSONSerialization.data(withJSONObject: result, options: [.sortedKeys])
    print(String(decoding: output, as: UTF8.self))
}

func run() throws {
    let args = Array(CommandLine.arguments.dropFirst())
    if args.first == "agent-rpc" { try agentRPC(); return }
    if args.first == "list" { printWindows(); return }
    if args.first == "permissions" {
        print("Accessibility: \(AXIsProcessTrusted() ? "granted" : "missing")")
        print("Screen Recording: \(CGPreflightScreenCaptureAccess() ? "granted" : "missing")")
        return
    }
    if args.first == "search" {
        let query = args.dropFirst(2).joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        guard args.count >= 3, let id = UInt32(args[1]), !query.isEmpty else {
            throw ControllerError.message("Usage: chrome-controller search WINDOW_ID QUERY")
        }
        try searchInNewTab(query, windowID: id)
        return
    }
    if args.first == "smoke-test", args.count == 2 {
        let id: CGWindowID
        if args[1] == "front" {
            guard let first = BrowserWindow.visibleChromeWindows().first else {
                throw ControllerError.message("No visible Chrome window found.")
            }
            id = first.id
            print("Using front Chrome window \(id).")
        } else if let parsed = UInt32(args[1]) {
            id = CGWindowID(parsed)
        } else {
            throw ControllerError.message("Usage: smoke-test front | smoke-test WINDOW_ID")
        }
        try smokeTest(windowID: id)
        return
    }
    guard args.first == "run", args.count == 2, let id = UInt32(args[1]) else {
        print("Usage: chrome-controller list | permissions | smoke-test WINDOW_ID | search WINDOW_ID QUERY | run WINDOW_ID")
        return
    }
    var selectedID = CGWindowID(id)
    _ = try currentWindow(selectedID)
    var lastCapture: Capture?
    print("Selected Chrome window \(selectedID). Type 'help' for commands. Bring it to the front before input.")
    while true {
        print("chrome> ", terminator: "")
        fflush(stdout)
        guard let raw = readLine() else { break }
        let parts = raw.split(separator: " ", omittingEmptySubsequences: true).map(String.init)
        guard let command = parts.first else { continue }
        do {
            switch command {
            case "help":
                print("list | use WINDOW_ID | capture [PATH] | click X Y | doubleclick X Y | hold X Y MS | hover X Y | drag X Y X2 Y2 | type TEXT | type-private | key KEY | scroll VERTICAL [HORIZONTAL] | quit")
                print("Click X,Y are pixels in the latest captured PNG. 'scroll 400' moves down. Text is never logged by this program.")
            case "list": printWindows()
            case "use":
                guard parts.count == 2, let newID = UInt32(parts[1]) else { throw ControllerError.message("Usage: use WINDOW_ID") }
                _ = try currentWindow(CGWindowID(newID))
                selectedID = CGWindowID(newID)
                lastCapture = nil
                print("Selected \(selectedID). Capture before clicking.")
            case "capture":
                let path = parts.count >= 2 ? parts.dropFirst().joined(separator: " ") : "captures/latest.png"
                let output = URL(fileURLWithPath: path, relativeTo: URL(fileURLWithPath: FileManager.default.currentDirectoryPath)).standardizedFileURL
                lastCapture = try captureWindow(currentWindow(selectedID), output: output)
                print("Saved \(lastCapture!.width)×\(lastCapture!.height) image: \(output.path)")
            case "click", "doubleclick", "hold", "hover", "drag":
                let expected = command == "drag" ? 4 : command == "hold" ? 3 : 2
                let values = parts.dropFirst().compactMap { Double($0) }
                guard parts.count == expected + 1, values.count == expected,
                      values.allSatisfy(\.isFinite), let image = lastCapture else {
                    throw ControllerError.message("Capture first and provide the required screenshot coordinates.")
                }
                let current = try currentWindow(selectedID)
                if command == "drag" {
                    try drag(window: current, capture: image, coordinates: values)
                } else if command == "hover" {
                    try requireAccessibility()
                    let point = try screenPoint(window: current, capture: image, imageX: values[0], imageY: values[1])
                    try smoothMove(to: point)
                } else {
                    let hold = command == "hold" ? UInt32(exactly: values[2]) : nil
                    if command == "hold" && !(hold.map { (1...5000).contains($0) } ?? false) {
                        throw ControllerError.message("Hold duration must be an integer from 1 to 5000 milliseconds.")
                    }
                    try click(window: current, capture: image, imageX: values[0], imageY: values[1],
                              count: command == "doubleclick" ? 2 : 1, holdMilliseconds: hold)
                }
                lastCapture = nil
                print("Action dispatched. Capture again to inspect the result.")
            case "type":
                guard parts.count >= 2 else { throw ControllerError.message("Usage: type TEXT") }
                try typeText(parts.dropFirst().joined(separator: " "), windowID: selectedID)
                print("Typed \(parts.dropFirst().joined(separator: " ").count) characters.")
            case "type-private":
                guard let value = privateLine() else { throw ControllerError.message("No text read.") }
                try typeText(value, windowID: selectedID)
                print("Typed hidden text.")
            case "key":
                guard parts.count == 2 else { throw ControllerError.message("Usage: key KEY or key cmd+a") }
                try requireAccessibility()
                _ = try requireFrontWindow(selectedID)
                try postKeyShortcut(parts[1])
                print("Key sent.")
            case "scroll":
                guard (2...3).contains(parts.count), let vertical = Int32(parts[1]),
                      let horizontal = parts.count == 3 ? Int32(parts[2]) : 0 else {
                    throw ControllerError.message("Usage: scroll VERTICAL [HORIZONTAL] (positive is down or right)")
                }
                try scroll(vertical: vertical, horizontal: horizontal, windowID: selectedID)
                lastCapture = nil
                print("Scrolled. Capture again to inspect the result.")
            case "quit", "exit": return
            default: print("Unknown command. Type 'help'.")
            }
        } catch { print("Stopped: \(error)") }
    }
}

do { try run() } catch { fputs("Error: \(error)\n", stderr); exit(1) }
