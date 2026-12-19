#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
app="$HOME/Applications/My Agents Calendar.app"
mkdir -p "$app/Contents/MacOS"
cat > "$app/Contents/Info.plist" <<'PLIST'
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>dev.aiagate.my-agents.calendar</string>
<key>CFBundleName</key><string>My Agents Calendar</string>
<key>CFBundleExecutable</key><string>CalendarReader</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>LSUIElement</key><true/>
<key>NSCalendarsFullAccessUsageDescription</key>
<string>my-agents が予定の件名と日時を読み取り、会話で利用します。依頼に応じて予定を作成・編集・削除します。</string>
</dict></plist>
PLIST
swiftc src/my_agents/agents/harness/mac_calendar.swift -o "$app/Contents/MacOS/CalendarReader"
codesign --force --sign - "$app"
