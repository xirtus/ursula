import AppKit
import SwiftUI

final class UrsulaGlassAppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApplication.shared.setActivationPolicy(.regular)
        NSApplication.shared.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }
}

@main
struct UrsulaGlassApp: App {
    @NSApplicationDelegateAdaptor(UrsulaGlassAppDelegate.self) private var appDelegate

    var body: some Scene {
        WindowGroup("URSULA · Liquid Glass Workstation") {
            ContentView()
                .frame(minWidth: 1180, minHeight: 760)
                .preferredColorScheme(.dark)
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 1320, height: 840)
    }
}
