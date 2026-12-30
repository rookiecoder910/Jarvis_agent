# Luna for Android

Native Kotlin companion for Ultron on Windows. Android 9 or newer. The desktop runs the task engine. The phone renders the companion on-device and uses the same Blender artwork. Pat, drag, preview animations and float Luna even without an SSH link.

## Pair your phone

1. Start sshd in Termux. Verify the phone host key when connecting manually from the PC the first time. Keep Termux running.
2. Close any existing desktop Ultron session after saving work. Run the launcher in a Windows terminal at the repository root. Substitute your Termux account and phone address.

    python link_luna.py USER@PHONE_IP --install

3. Enter the SSH password in the terminal. The launcher uses reverse forwards bound to phone loopback. It transfers the APK, checks SHA-256 and asks Android to open its installer. If Android blocks the prompt, use the termux-open command printed by the launcher. Review the installer request and approve it yourself.
4. Open Luna. Pair with the eight digits printed in the Windows terminal. The code expires after 15 minutes or six attempts. A new desktop session needs a fresh pairing. The mobile connection lets the phone submit requests using the desktop's configured access. Only pair a trusted phone.
5. Try Status, then tap Speak, review the transcription and tap Send. Handoff changes the presenter for a pending task. Scroll inside the reply to keep Luna and the controls in view.

## Floating mode

Tap **Float Luna** and choose a mode.

- **Mini window** uses Android Picture-in-Picture and needs no display-over-apps permission. Drag the square window to reposition it. Use Android’s expand or close controls to leave this mode.
- **Transparent pet** uses an optional overlay. Tap **Open settings**, select Luna in Android's app list, grant display-over-apps access if desired and return to Luna. The pet starts automatically. Drag to move, pat her head or tap her feet to open the app. Hide her from the notification or the app.

If Android shows **App was denied access**, review [Android's restricted settings guidance](https://support.google.com/android/answer/12623953). The overlay is optional. Only allow restricted settings for an app you trust. Chat, speech and the reaction gallery work without this permission.

## Reconnect

Keep the SSH terminal open. If SSH drops while the same Ultron process is running, use:

    python link_luna.py USER@PHONE_IP --reconnect

After restarting Windows or closing Ultron, run the launcher without --install for a new session. To revoke the connection, close the SSH tunnel and exit desktop Ultron. Forget link removes the phone's stored session token. The normal ultron.py launcher does not enable this bridge.

## Scope

The bridge uses 127.0.0.1 port 48762. Installation uses a separate temporary reverse forward on port 48763. No LAN HTTP listener or SSH password is saved. The Android activity or floating overlay must be running for status updates. The desktop remains responsible for its own permissions. The phone does not run a general Android accessibility controller or listen continuously. Speech input uses the Android recognizer. Voice playback requests up to 650 characters from Ultron's speech engine, then falls back to Android TTS if needed. Providers may process text or speech online. Tap Voice on to mute.

## Build from the repository root

Install the desktop Python dependencies, a suitable JDK, Android SDK platform 36 and set ANDROID_HOME. The debug build is for personal testing and is signed by the local Android debug keystore. Keep the same signing key for updates.

    python mobile/export_art.py
    mobile\gradlew.bat -p mobile assembleDebug
    New-Item -ItemType Directory -Force output
    Copy-Item mobile/build/outputs/apk/debug/Luna-debug.apk output/Luna.apk
    python -m unittest test_ultron_mobile test_ultron_coordinator

If the PC link is unavailable, Luna still has her local animation gallery and touch reactions. The desktop bridge keeps the most recent 64 mobile requests in memory for the current session.
